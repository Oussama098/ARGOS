import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx

# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "http://127.0.0.1:8000"
STUDENT_ID = "U_1005897"
ANSWER = "Because cloud droplets scatter all wavelengths equally, the cloud looks white."
TIMEOUT = 240.0

# ============================================================
# HELPERS
# ============================================================

def request(method, path, **kwargs):
    start = time.perf_counter()
    try:
        resp = httpx.request(method, f"{BASE_URL}{path}", timeout=TIMEOUT, **kwargs)
        elapsed = time.perf_counter() - start
        return resp, elapsed
    except httpx.HTTPError as exc:
        print(f"REQUEST ERROR {method} {path}: {exc}")
        return None, time.perf_counter() - start


def print_result(name, response, elapsed=None):
    print("\n" + "=" * 70)
    print(f"TEST: {name}")
    print(f"STATUS: {response.status_code}")
    if elapsed is not None:
        print(f"ELAPSED: {elapsed:.3f}s")
    try:
        body = response.json()
        print(json.dumps(body, indent=2, ensure_ascii=False))
    except ValueError:
        print(response.text)
    print("=" * 70)
    return body if isinstance(body, dict) else None


def make_event(session_id, event_id=None, answer=ANSWER, cycle=0):
    return {
        "event_id": event_id or f"evt-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session_id,
        "student_id": STUDENT_ID,
        "payload": {"answer": answer, "cycle": cycle},
    }

# ============================================================
# SESSION UTILITIES (reuse the same logic as test_apis)
# ============================================================

def create_session():
    resp, elapsed = request("POST", "/api/v1/learning-sessions", json={"student_id": STUDENT_ID, "question_format": "open"})
    if not resp:
        return None
    body = print_result("CREATE SESSION", resp, elapsed)
    if resp.status_code != 201:
        return None
    return body.get("session_id")


def get_session(session_id):
    resp, elapsed = request("GET", f"/api/v1/learning-sessions/{session_id}")
    if not resp:
        return None
    return print_result("GET SESSION", resp, elapsed)

def is_awaiting(session_id):
    state = get_session(session_id)
    return isinstance(state, dict) and state.get("status") == "awaiting_answer"

# ============================================================
# EVENT TESTS
# ============================================================

def test_reactive_event():
    session_id = create_session()
    if not session_id or not is_awaiting(session_id):
        print("SKIP reactive event test – session not ready")
        return
    event = make_event(session_id, event_id=f"evt-react-{uuid.uuid4()}")
    resp, elapsed = request("POST", "/api/v1/events", json=event)
    if not resp:
        return
    print_result("REACTIVE EVENT", resp, elapsed)
    assert resp.status_code == 200
    get_session(session_id)


def test_duplicate_event():
    session_id = create_session()
    if not session_id or not is_awaiting(session_id):
        print("SKIP duplicate event test – session not ready")
        return
    event = make_event(session_id, event_id=f"evt-dup-{uuid.uuid4()}")
    first, _ = request("POST", "/api/v1/events", json=event)
    if not first:
        return
    print_result("FIRST EVENT", first)
    assert first.status_code == 200
    second, _ = request("POST", "/api/v1/events", json=event)
    if not second:
        return
    print_result("SECOND (duplicate) EVENT", second)
    assert second.status_code == 200
    assert second.json() == first.json()


def test_duplicate_event_conflict():
    session_id = create_session()
    if not session_id or not is_awaiting(session_id):
        print("SKIP conflict test – session not ready")
        return
    eid = f"evt-conflict-{uuid.uuid4()}"
    ev1 = make_event(session_id, event_id=eid, answer="First answer")
    ev2 = make_event(session_id, event_id=eid, answer="Different answer")
    r1, _ = request("POST", "/api/v1/events", json=ev1)
    assert r1 and r1.status_code == 200
    r2, _ = request("POST", "/api/v1/events", json=ev2)
    assert r2 and r2.status_code == 409


def test_invalid_event():
    session_id = create_session()
    if not session_id:
        return
    event = {
        "event_id": f"evt-invalid-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session_id,
        "student_id": STUDENT_ID,
        "payload": {"answer": "   ", "cycle": 0},
    }
    resp, elapsed = request("POST", "/api/v1/events", json=event)
    if not resp:
        return
    print_result("INVALID EVENT", resp, elapsed)
    assert resp.status_code == 422


def test_event_for_unknown_session():
    event = make_event(session_id=str(uuid.uuid4()), event_id=f"evt-unknown-{uuid.uuid4()}")
    resp, elapsed = request("POST", "/api/v1/events", json=event)
    if not resp:
        return
    print_result("UNKNOWN SESSION EVENT", resp, elapsed)
    assert resp.status_code == 404


def test_concurrent_events():
    session_id = create_session()
    if not session_id or not is_awaiting(session_id):
        print("SKIP concurrent test – session not ready")
        return
    ev_a = make_event(session_id, event_id=f"evt-conc-{uuid.uuid4()}", answer=ANSWER)
    ev_b = make_event(session_id, event_id=f"evt-conc-{uuid.uuid4()}", answer="Different answer to test concurrency.")
    def send(ev):
        start = time.perf_counter()
        try:
            r = httpx.post(f"{BASE_URL}/api/v1/events", json=ev, timeout=TIMEOUT)
            return {"event_id": ev["event_id"], "status": r.status_code, "elapsed": round(time.perf_counter()-start,3), "body": r.json()}
        except Exception as exc:
            return {"event_id": ev["event_id"], "error": str(exc)}
    with ThreadPoolExecutor(max_workers=2) as ex:
        outcomes = list(ex.map(send, [ev_a, ev_b]))
    print("\n" + "="*70)
    print("CONCURRENT EVENTS RESULT")
    print(json.dumps(outcomes, indent=2, ensure_ascii=False))
    print("="*70)
    statuses = {o.get("status") for o in outcomes if "status" in o}
    assert 200 in statuses
    get_session(session_id)

# ============================================================
# ENTRYPOINT
# ============================================================
if __name__ == "__main__":
    test_reactive_event()
    test_duplicate_event()
    test_duplicate_event_conflict()
    test_invalid_event()
    test_event_for_unknown_session()
    test_concurrent_events()
