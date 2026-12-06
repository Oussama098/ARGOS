"""Integration tests of event reconciliation (PostgreSQL) and of the
idempotent BKT persistence (Neo4j).

The tests are skipped if a database is unreachable. They leave the
databases unchanged: test events are deleted and the Neo4j learner state
is restored.
"""

import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

psycopg = pytest.importorskip("psycopg")

from persistence.checkpoints_store import build_postgres_uri  # noqa: E402
from reactive.event_store import (  # noqa: E402
    EventAlreadyFailed,
    EventAlreadyProcessing,
    EventStore,
)


# ============================================================
# POSTGRESQL : EVENT STORE
# ============================================================

@pytest.fixture
def store():
    try:
        event_store = EventStore()
        event_store.setup()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    created = []
    event_store.created = created
    yield event_store

    with psycopg.connect(build_postgres_uri()) as conn:
        conn.execute(
            "DELETE FROM reactive_events WHERE event_id = ANY(%s)",
            (created,),
        )


def new_event(store):
    event_id = f"test-{uuid.uuid4()}"
    store.created.append(event_id)
    return event_id


def test_failed_event_is_retried_only_if_session_did_not_move(store):
    event_id = new_event(store)

    assert store.claim(event_id, "S1", "hash") is None
    store.fail(event_id, checkpoint_id="CP_1", error="RuntimeError: boom")

    with pytest.raises(EventAlreadyFailed):
        store.claim(event_id, "S1", "hash")

    # The session moved since the failure: retry refused.
    assert store.retry_failed(event_id, "CP_2") is False
    # Unknown checkpoint: retry refused.
    assert store.retry_failed(event_id, None) is False
    # Same checkpoint: retry accepted, event back in processing.
    assert store.retry_failed(event_id, "CP_1") is True
    # A second concurrent retry cannot win (status is now processing).
    assert store.retry_failed(event_id, "CP_1") is False

    store.complete(event_id, {"ok": True})
    assert store.claim(event_id, "S1", "hash") == {"ok": True}


def test_retry_stops_after_max_attempts(store):
    event_id = new_event(store)
    store.max_attempts = 2

    store.claim(event_id, "S1", "hash")                 # attempt 1
    store.fail(event_id, checkpoint_id="CP")
    assert store.retry_failed(event_id, "CP") is True   # attempt 2
    store.fail(event_id, checkpoint_id="CP")
    assert store.retry_failed(event_id, "CP") is False  # limit reached


def test_abandoned_processing_event_is_reclaimed(store):
    event_id = new_event(store)
    store.processing_timeout_seconds = 60

    assert store.claim(event_id, "S1", "hash") is None

    # Still recent: considered in progress.
    with pytest.raises(EventAlreadyProcessing):
        store.claim(event_id, "S1", "hash")

    # Simulate a crash: the event stayed "processing" for 10 minutes.
    with psycopg.connect(build_postgres_uri()) as conn:
        conn.execute(
            "UPDATE reactive_events SET updated_at = NOW() - INTERVAL "
            "'10 minutes' WHERE event_id = %s",
            (event_id,),
        )

    assert store.claim(event_id, "S1", "hash") is None   # reclaimed

    # Immediately after the reclaim it is in progress again.
    with pytest.raises(EventAlreadyProcessing):
        store.claim(event_id, "S1", "hash")


# ============================================================
# NEO4J : IDEMPOTENT BKT PERSISTENCE
# ============================================================

@pytest.fixture
def repository_and_node():
    # These tests write (then restore) a LearnerState node. They are
    # opt-in so that a test campaign never modifies Neo4j by default.
    if os.getenv("ALLOW_NEO4J_WRITE_TESTS") != "1":
        pytest.skip("Neo4j write tests disabled (set ALLOW_NEO4J_WRITE_TESTS=1).")

    neo4j = pytest.importorskip("neo4j")
    from learner_model.learner_state_repository import (
        LearnerStateRepository,
    )

    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not (uri and user and password):
        pytest.skip("Neo4j is not configured.")

    try:
        repository = LearnerStateRepository(uri, user, password)
        with repository.driver.session() as session:
            record = session.run(
                "MATCH (l:LearnerState) "
                "RETURN l.student_id AS s, l.concept_id AS c, "
                "l.mastery_probability AS m, l.mastery_level AS lv, "
                "l.last_update_key AS k, l.last_updated_at AS t "
                "LIMIT 1"
            ).single()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Neo4j unavailable: {exc}")

    if record is None:
        pytest.skip("No LearnerState node in Neo4j.")

    yield repository, record

    # Restore the original node exactly.
    with repository.driver.session() as session:
        session.run(
            "MATCH (l:LearnerState {student_id: $s, concept_id: $c}) "
            "SET l.mastery_probability = $m, l.mastery_level = $lv, "
            "l.last_update_key = $k, l.last_updated_at = $t",
            s=record["s"], c=record["c"], m=record["m"], lv=record["lv"],
            k=record["k"], t=record["t"],
        )
    repository.close()


def test_neo4j_update_with_same_key_is_applied_once(repository_and_node):
    repository, node = repository_and_node
    key = f"test-session:{uuid.uuid4()}:0:{node['c']}"

    first = repository.update_mastery(
        node["s"], node["c"], 0.4321, "low", update_key=key)
    second = repository.update_mastery(
        node["s"], node["c"], 0.9999, "mastered", update_key=key)

    assert first["already_applied"] is False
    assert first["mastery_probability"] == pytest.approx(0.4321)

    # Replay with the same key: ignored, stored value returned.
    assert second["already_applied"] is True
    assert second["mastery_probability"] == pytest.approx(0.4321)
    assert second["mastery_level"] == "low"

    # A new key (next cycle) is applied.
    third = repository.update_mastery(
        node["s"], node["c"], 0.5555, "developing",
        update_key=key + ":next")
    assert third["already_applied"] is False
    assert third["mastery_probability"] == pytest.approx(0.5555)


def test_neo4j_update_without_key_is_always_applied(repository_and_node):
    repository, node = repository_and_node

    first = repository.update_mastery(node["s"], node["c"], 0.11, "low")
    second = repository.update_mastery(node["s"], node["c"], 0.22, "low")

    assert first["already_applied"] is False
    assert second["already_applied"] is False
    assert second["mastery_probability"] == pytest.approx(0.22)
