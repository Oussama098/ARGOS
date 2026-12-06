
import hashlib
import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from persistence.checkpoints_store import build_postgres_uri


# An event left in "processing" longer than this delay is considered
# abandoned (for example after a server crash) and can be reclaimed.
DEFAULT_PROCESSING_TIMEOUT_SECONDS = 600

# Maximum number of processing attempts for one event
# (first attempt + automatic retries of a failed event).
DEFAULT_MAX_ATTEMPTS = 3


class DuplicateEventConflict(Exception):
    pass


class EventAlreadyProcessing(Exception):
    pass


class EventAlreadyFailed(Exception):
    pass


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


class EventStore:
    def __init__(self) -> None:
        self.uri = build_postgres_uri()
        self.processing_timeout_seconds = _env_int(
            "EVENT_PROCESSING_TIMEOUT_SECONDS",
            DEFAULT_PROCESSING_TIMEOUT_SECONDS,
        )
        self.max_attempts = _env_int(
            "EVENT_MAX_ATTEMPTS",
            DEFAULT_MAX_ATTEMPTS,
        )

    def setup(self) -> None:
        with psycopg.connect(self.uri) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS reactive_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK (status IN (
                            'processing', 'completed', 'failed'
                        )),
                    response_json JSONB,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            # Reconciliation columns (idempotent migration).
            conn.execute("""
                ALTER TABLE reactive_events
                    ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 1,
                    ADD COLUMN IF NOT EXISTS failure_checkpoint_id TEXT,
                    ADD COLUMN IF NOT EXISTS last_error TEXT
            """)

    @staticmethod
    def payload_hash(event: Any) -> str:
        serialized = json.dumps(
            event.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def claim(
        self,
        event_id: str,
        session_id: str,
        payload_hash: str,
    ) -> dict[str, Any] | None:
        """Register the event or detect a duplicate.

        Returns None when the caller must process the event, or the
        cached response of an already completed event.

        An event stuck in "processing" for longer than the processing
        timeout (crash of the server during processing) is reclaimed
        atomically and processed again.
        """
        with psycopg.connect(self.uri) as conn:
            inserted = conn.execute(
                """
                INSERT INTO reactive_events (
                    event_id, session_id, payload_hash, status
                )
                VALUES (%s, %s, %s, 'processing')
                ON CONFLICT (event_id) DO NOTHING
                RETURNING event_id
                """,
                (event_id, session_id, payload_hash),
            ).fetchone()

            if inserted:
                return None

            existing = conn.execute(
                """
                SELECT session_id, payload_hash, status, response_json
                FROM reactive_events
                WHERE event_id = %s
                """,
                (event_id,),
            ).fetchone()

            if existing is None:
                raise RuntimeError("Event record not found after conflict.")

            saved_session, saved_hash, status, response = existing

            if saved_session != session_id or saved_hash != payload_hash:
                raise DuplicateEventConflict(
                    "event_id was reused with different event data."
                )

            if status == "completed":
                return response

            if status == "failed":
                raise EventAlreadyFailed(
                    "This event failed previously and needs reconciliation."
                )

            # status == "processing": reclaim it only if abandoned.
            reclaimed = conn.execute(
                """
                UPDATE reactive_events
                SET updated_at = NOW(),
                    attempts = attempts + 1
                WHERE event_id = %s
                  AND status = 'processing'
                  AND attempts < %s
                  AND updated_at < NOW() - make_interval(secs => %s)
                RETURNING event_id
                """,
                (event_id, self.max_attempts, self.processing_timeout_seconds),
            ).fetchone()

            if reclaimed:
                return None

            raise EventAlreadyProcessing(
                "This event is already being processed."
            )

    def retry_failed(
        self,
        event_id: str,
        current_checkpoint_id: str | None,
    ) -> bool:
        """Reconcile a failed event by processing it again.

        The retry is allowed only if the learning session has not moved
        since the failure (same LangGraph checkpoint). This guarantees
        that an old answer is never applied to a newer question.
        The status transition failed -> processing is atomic, so only
        one concurrent request can win the retry.
        """
        if current_checkpoint_id is None:
            return False

        with psycopg.connect(self.uri) as conn:
            row = conn.execute(
                """
                UPDATE reactive_events
                SET status = 'processing',
                    attempts = attempts + 1,
                    updated_at = NOW()
                WHERE event_id = %s
                  AND status = 'failed'
                  AND attempts < %s
                  AND failure_checkpoint_id = %s
                RETURNING event_id
                """,
                (event_id, self.max_attempts, current_checkpoint_id),
            ).fetchone()

            return row is not None

    def complete(
        self,
        event_id: str,
        response: dict[str, Any],
    ) -> None:
        with psycopg.connect(self.uri) as conn:
            result = conn.execute(
                """
                UPDATE reactive_events
                SET status = 'completed',
                    response_json = %s,
                    last_error = NULL,
                    updated_at = NOW()
                WHERE event_id = %s AND status = 'processing'
                """,
                (Jsonb(response), event_id),
            )

            if result.rowcount != 1:
                raise RuntimeError("Could not complete the event record.")

    def fail(
        self,
        event_id: str,
        checkpoint_id: str | None = None,
        error: str | None = None,
    ) -> None:
        """Mark the event as failed.

        ``checkpoint_id`` is the LangGraph checkpoint of the session at
        failure time; it is used by :meth:`retry_failed`.
        """
        with psycopg.connect(self.uri) as conn:
            conn.execute(
                """
                UPDATE reactive_events
                SET status = 'failed',
                    failure_checkpoint_id = %s,
                    last_error = %s,
                    updated_at = NOW()
                WHERE event_id = %s AND status = 'processing'
                """,
                (checkpoint_id, (error or "")[:2000] or None, event_id),
            )

    @contextmanager
    def lock_session(self, session_id: str) -> Iterator[None]:
        # Keep a dedicated connection for the duration of the lock.
        with psycopg.connect(self.uri, autocommit=True) as conn:
            conn.execute(
                "SELECT pg_advisory_lock(hashtextextended(%s, 0))",
                (session_id,),
            )
            try:
                yield
            finally:
                conn.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                    (session_id,),
                )
