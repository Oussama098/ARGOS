import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "http://127.0.0.1:8000"

# Session déjà créée et utilisée précédemment.
EXISTING_SESSION_ID = "5c39641c-004a-4c52-b032-f2839b1b1b41"

STUDENT_ID = "U_1005897"

LEARNING_GOAL = (
    "Improve mastery of the learner's weakest concept "
    "through adaptive remediation."
)

ANSWER = (
    "The focal plane maps diffraction angles to positions "
    "on the screen."
)

TIMEOUT = 240.0


# ============================================================
# HTTP HELPERS
# ============================================================

def print_result(name, response, elapsed=None):
    print("\n" + "=" * 75)
    print(f"TEST: {name}")
    print(f"HTTP STATUS: {response.status_code}")

    if elapsed is not None:
        print(f"ELAPSED: {elapsed:.3f} seconds")

    try:
        body = response.json()
        print(json.dumps(body, indent=2, ensure_ascii=False))
    except ValueError:
        body = response.text
        print(body)

    print("=" * 75)

    return body


def request(method, path, **kwargs):
    start = time.perf_counter()

    try:
        response = httpx.request(
            method,
            f"{BASE_URL}{path}",
            timeout=TIMEOUT,
            **kwargs,
        )
        elapsed = time.perf_counter() - start
        return response, elapsed

    except httpx.HTTPError as exc:
        print(f"\nREQUEST ERROR: {method} {path}")
        print(str(exc))
        return None, time.perf_counter() - start


def get_session(session_id):
    response, elapsed = request(
        "GET",
        f"/api/v1/learning-sessions/{session_id}",
    )

    if response is None:
        return None

    return print_result(
        "GET SESSION STATE",
        response,
        elapsed,
    )


def create_session():
    response, elapsed = request(
        "POST",
        "/api/v1/learning-sessions",
        json={
            "student_id": STUDENT_ID,
            "learning_goal": LEARNING_GOAL,
            # These tests send free-text answers.
            "question_format": "open",
        },
    )

    if response is None:
        return None

    body = print_result(
        "CREATE LEARNING SESSION",
        response,
        elapsed,
    )

    if response.status_code != 201 or not isinstance(body, dict):
        print("Session creation failed.")
        return None

    session_id = body.get("session_id")

    if not session_id:
        print("No session_id returned by the API.")
        return None

    print(f"\nCreated session: {session_id}")
    return session_id


def is_awaiting_answer(session_id):
    state = get_session(session_id)

    return (
        isinstance(state, dict)
        and state.get("status") == "awaiting_answer"
    )


# ============================================================
# TEST 1 — HEALTH CHECK
# ============================================================

def test_health():
    response, elapsed = request("GET", "/health")

    if response is None:
        return

    print_result("HEALTH CHECK", response, elapsed)

    assert response.status_code == 200
    assert response.json().get("status") == "ok"


# ============================================================
# TEST 2 — CREATE A SESSION
# ============================================================

def test_create_session():
    session_id = create_session()

    if session_id:
        print(f"New session ID: {session_id}")

    return session_id


# ============================================================
# TEST 3 — READ AN EXISTING SESSION
# ============================================================

def test_get_existing_session():
    response, elapsed = request(
        "GET",
        f"/api/v1/learning-sessions/{EXISTING_SESSION_ID}",
    )

    if response is None:
        return

    print_result("GET EXISTING SESSION", response, elapsed)


# ============================================================
# TEST 4 — SESSION NOT FOUND
# ============================================================

def test_session_not_found():
    fake_session_id = str(uuid.uuid4())

    response, elapsed = request(
        "GET",
        f"/api/v1/learning-sessions/{fake_session_id}",
    )

    if response is None:
        return

    print_result("UNKNOWN SESSION", response, elapsed)

    assert response.status_code == 404


# ============================================================
# TEST 5 — INVALID CREATE REQUEST
# ============================================================

def test_invalid_create_request():
    response, elapsed = request(
        "POST",
        "/api/v1/learning-sessions",
        json={
            "student_id": "",
            "learning_goal": LEARNING_GOAL,
        },
    )

    if response is None:
        return

    print_result("INVALID CREATE REQUEST", response, elapsed)

    assert response.status_code == 422


# ============================================================
# TEST 6 — SUBMIT AN ANSWER DIRECTLY
# Uses a dedicated session because this changes graph state.
# ============================================================

def test_submit_answer_directly():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print("SKIPPED: session is not awaiting an answer.")
        return

    response, elapsed = request(
        "POST",
        f"/api/v1/learning-sessions/{session_id}/responses",
        json={"answer": ANSWER},
    )

    if response is None:
        return

    print_result("SUBMIT ANSWER DIRECTLY", response, elapsed)

    if response.status_code == 200:
        print("\nState after submitting the answer:")
        get_session(session_id)


# ============================================================
# TEST 7 — EMPTY ANSWER
# ============================================================

def test_empty_answer():
    session_id = create_session()

    if not session_id:
        return

    response, elapsed = request(
        "POST",
        f"/api/v1/learning-sessions/{session_id}/responses",
        json={"answer": "   "},
    )

    if response is None:
        return

    print_result("EMPTY ANSWER", response, elapsed)

    # Pydantic min_length=1 accepts whitespace, but the endpoint
    # strips it and then returns 422.
    assert response.status_code == 422


# ============================================================
# TEST 8 — ANSWER WHEN NOT WAITING
# ============================================================

def test_answer_when_not_waiting():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print(
            "SKIPPED: new session did not pause for an answer."
        )
        return

    # First answer advances the workflow.
    response, elapsed = request(
        "POST",
        f"/api/v1/learning-sessions/{session_id}/responses",
        json={"answer": ANSWER},
    )

    if response is None:
        return

    print_result("FIRST ANSWER", response, elapsed)

    # A second answer should be rejected if the workflow is no
    # longer waiting. If it pauses again, this is not an invalid
    # timing test, so do not send another answer.
    state = get_session(session_id)

    if isinstance(state, dict) and state.get("status") != "awaiting_answer":
        response2, elapsed2 = request(
            "POST",
            f"/api/v1/learning-sessions/{session_id}/responses",
            json={"answer": ANSWER},
        )

        if response2 is not None:
            print_result(
                "ANSWER WHEN NOT WAITING",
                response2,
                elapsed2,
            )
            assert response2.status_code == 409
    else:
        print(
            "SKIPPED: the workflow is awaiting another answer."
        )


# ============================================================
# EVENT FACTORY
# ============================================================

def make_event(session_id, event_id=None, answer=ANSWER):
    return {
        "event_id": event_id or f"evt-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session_id,
        "student_id": STUDENT_ID,
        "payload": {
            "answer": answer,
            "cycle": 0,
        },
    }


# ============================================================
# TEST 9 — REACTIVE EVENT GATEWAY
# ============================================================

def test_reactive_event():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print("SKIPPED: session is not awaiting an answer.")
        return

    event = make_event(
        session_id,
        event_id=f"evt-reactivity-{uuid.uuid4()}",
    )

    response, elapsed = request(
        "POST",
        "/api/v1/events",
        json=event,
    )

    if response is None:
        return

    print_result("REACTIVE EVENT", response, elapsed)

    if response.status_code == 200:
        print("\nSession state after event processing:")
        get_session(session_id)

    # Return the event for the idempotency test only if the
    # event succeeded. Its response can then be replayed.
    if response.status_code == 200:
        return event

    return None


# ============================================================
# TEST 10 — DUPLICATE EVENT / IDEMPOTENCY
# Reuses the exact same event ID and payload.
# ============================================================

def test_duplicate_event():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print("SKIPPED: session is not awaiting an answer.")
        return

    event = make_event(
        session_id,
        event_id=f"evt-idempotency-{uuid.uuid4()}",
    )

    first, elapsed1 = request(
        "POST",
        "/api/v1/events",
        json=event,
    )

    if first is None:
        return

    print_result("FIRST EVENT DELIVERY", first, elapsed1)

    if first.status_code != 200:
        print("SKIPPED duplicate test: first event failed.")
        return

    second, elapsed2 = request(
        "POST",
        "/api/v1/events",
        json=event,
    )

    if second is None:
        return

    print_result("REPLAY SAME EVENT", second, elapsed2)

    # Expected: cached result, not a second graph execution.
    assert second.status_code == 200
    assert second.json() == first.json()


# ============================================================
# TEST 11 — SAME EVENT ID, DIFFERENT PAYLOAD
# ============================================================

def test_duplicate_event_conflict():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print("SKIPPED: session is not awaiting an answer.")
        return

    event_id = f"evt-conflict-{uuid.uuid4()}"

    event1 = make_event(
        session_id,
        event_id=event_id,
        answer="First answer.",
    )

    first, elapsed1 = request(
        "POST",
        "/api/v1/events",
        json=event1,
    )

    if first is None:
        return

    print_result("INITIAL EVENT", first, elapsed1)

    if first.status_code != 200:
        print("SKIPPED: initial event was not successful.")
        return

    event2 = make_event(
        session_id,
        event_id=event_id,
        answer="Different answer for the same event ID.",
    )

    second, elapsed2 = request(
        "POST",
        "/api/v1/events",
        json=event2,
    )

    if second is None:
        return

    print_result("SAME ID, DIFFERENT PAYLOAD", second, elapsed2)

    assert second.status_code == 409


# ============================================================
# TEST 12 — INVALID EVENT PAYLOAD
# ============================================================

def test_invalid_event():
    session_id = EXISTING_SESSION_ID

    event = {
        "event_id": f"evt-invalid-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session_id,
        "student_id": STUDENT_ID,
        "payload": {
            "answer": "   ",
            "cycle": 0,
        },
    }

    response, elapsed = request(
        "POST",
        "/api/v1/events",
        json=event,
    )

    if response is None:
        return

    print_result("INVALID EVENT ANSWER", response, elapsed)

    # Depending on ReactiveEvent's Pydantic schema, whitespace
    # may pass schema validation and be rejected by the endpoint.
    assert response.status_code == 422


# ============================================================
# TEST 13 — EVENT FOR A NONEXISTENT SESSION
# ============================================================

def test_event_for_unknown_session():
    event = make_event(
        session_id=str(uuid.uuid4()),
        event_id=f"evt-unknown-{uuid.uuid4()}",
    )

    response, elapsed = request(
        "POST",
        "/api/v1/events",
        json=event,
    )

    if response is None:
        return

    print_result("EVENT FOR UNKNOWN SESSION", response, elapsed)

    assert response.status_code == 404


# ============================================================
# TEST 14 — CONCURRENT EVENTS
# Two distinct events target the same session simultaneously.
# This intentionally tests session locking and state safety.
# ============================================================

def test_concurrent_events():
    session_id = create_session()

    if not session_id:
        return

    if not is_awaiting_answer(session_id):
        print("SKIPPED: session is not awaiting an answer.")
        return

    events = [
        make_event(
            session_id,
            event_id=f"evt-concurrent-{uuid.uuid4()}",
            answer=ANSWER,
        ),
        make_event(
            session_id,
            event_id=f"evt-concurrent-{uuid.uuid4()}",
            answer="A different answer to test concurrency.",
        ),
    ]

    def send(event):
        start = time.perf_counter()

        try:
            response = httpx.post(
                f"{BASE_URL}/api/v1/events",
                json=event,
                timeout=TIMEOUT,
            )

            return {
                "event_id": event["event_id"],
                "status_code": response.status_code,
                "elapsed_seconds": round(
                    time.perf_counter() - start, 3
                ),
                "body": response.json(),
            }

        except Exception as exc:
            return {
                "event_id": event["event_id"],
                "error": str(exc),
            }

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(send, events))

    print("\n" + "=" * 75)
    print("TEST: CONCURRENT EVENTS")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("=" * 75)

    print("\nFinal session state:")
    get_session(session_id)


# ============================================================
# RUN ALL TESTS
# ============================================================

def main():
    print("\nADAPTIVE LEARNING API — TEST SUITE")
    print(f"Base URL: {BASE_URL}")
    print(f"Reference session: {EXISTING_SESSION_ID}")

    # Read-only tests first.
    test_health()
    test_get_existing_session()
    test_session_not_found()

    # Validation tests.
    test_invalid_create_request()
    test_invalid_event()

    # Tests that create their own sessions and advance the graph.
    test_empty_answer()
    test_submit_answer_directly()
    test_answer_when_not_waiting()

    # Event gateway tests.
    test_event_for_unknown_session()
    test_reactive_event()
    test_duplicate_event()
    test_duplicate_event_conflict()

    # Run last: this intentionally sends two events to one session.
    test_concurrent_events()

    print("\nALL TEST FUNCTIONS FINISHED.")
    print(
        "Review each HTTP status and the server logs. "
        "A finished test run does not mean every assertion passed."
    )


if __name__ == "__main__":
    main()