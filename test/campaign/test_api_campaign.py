"""T01, T07-T15 (sections 6.5.1 and 6.6): REST and reactive API.

The server must run with:
    LEARNER_STATE_STORE=memory   (Neo4j is never modified)
    LEARNING_MAX_CYCLES=2        (a session can be completed quickly, T11)

    uvicorn api.main:app --app-dir src --port 8020

Every check is recorded in test/results/api_campaign.json with the
expected and observed values.
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from common import BASE_URL, STUDENT_ID, require_memory_mode, runtime_info, save_json

TIMEOUT = 600
RECORDS: list[dict] = []
ANSWER_A = "Because the light waves interfere constructively at that point."
ANSWER_B = "I think it depends on the wavelength of the light."


def record(test_id, name, expected, observed, passed, **details):
    RECORDS.append({
        "id": test_id, "name": name, "expected": expected,
        "observed": observed, "passed": bool(passed), **details,
    })
    save_json("api_campaign.json", {"runtime": runtime_info(),
                                    "base_url": BASE_URL, "records": RECORDS})
    assert passed, f"{test_id} {name}: expected {expected}, observed {observed}"


def call(method, path, **kwargs):
    start = time.perf_counter()
    response = requests.request(method, f"{BASE_URL}{path}",
                                timeout=TIMEOUT, **kwargs)
    elapsed = time.perf_counter() - start
    return response, elapsed


def event(session_id, answer=ANSWER_A, event_id=None, student_id=STUDENT_ID,
          cycle=0):
    return {
        "event_id": event_id or f"campaign-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session_id,
        "student_id": student_id,
        "payload": {"answer": answer, "cycle": cycle},
    }


def create_session():
    response, elapsed = call("POST", "/api/v1/learning-sessions",
                             json={"student_id": STUDENT_ID,
                                   "question_format": "open"})
    assert response.status_code == 201, response.text
    return response.json(), elapsed


def get_session(session_id):
    response, _ = call("GET", f"/api/v1/learning-sessions/{session_id}")
    return response


@pytest.fixture(scope="module", autouse=True)
def memory_mode_server():
    health = require_memory_mode()
    RECORDS.append({"id": "SETUP", "name": "server health", "observed": health,
                    "passed": True})
    yield


@pytest.fixture(scope="module")
def session_1():
    return {}


# ------------------------------------------------------------------
# 6.5.1 Creation and consultation of a session
# ------------------------------------------------------------------

def test_T01_create_and_get_session(session_1):
    body, elapsed = create_session()
    session_1.update(body)

    fields_ok = all(k in body for k in (
        "session_id", "status", "cycle", "current_question", "explanation",
        "recommendations", "recommended_courses", "recommended_resources"))
    explanation_ok = (body.get("explanation") or {}).get("status") == "success"

    get = get_session(body["session_id"])
    got = get.json()
    record(
        "T01", "Création et consultation d'une session",
        "201 + awaiting_answer + champs présents ; GET 200 identique",
        {"create_status": 201, "status": body["status"], "cycle": body["cycle"],
         "question_length": len(body.get("current_question") or ""),
         "explanation_status": (body.get("explanation") or {}).get("status"),
         "recommendations": len(body.get("recommendations") or []),
         "get_status": get.status_code, "get_session_status": got.get("status")},
        body["status"] == "awaiting_answer" and fields_ok and explanation_ok
        and body["cycle"] == 0 and get.status_code == 200
        and got.get("session_id") == body["session_id"]
        and got.get("current_question") == body["current_question"],
        create_seconds=round(elapsed, 3),
    )


# ------------------------------------------------------------------
# 6.6.1 Valid event
# ------------------------------------------------------------------

def test_T07_valid_event(session_1):
    question = session_1["current_question"]
    evt = event(session_1["session_id"])
    session_1["event"] = evt

    response, elapsed = call("POST", "/api/v1/events", json=evt)
    body = response.json()
    session_1["event_response"] = body

    evaluation = body.get("evaluation") or {}
    record(
        "T07", "Traitement d'un événement valide",
        "200, cycle 0 -> 1, évaluation réussie de la question posée",
        {"status_code": response.status_code, "cycle": body.get("cycle"),
         "evaluation_status": evaluation.get("status"),
         "result": evaluation.get("result"),
         "evaluated_question_matches": body.get("evaluated_question") == question,
         "decision": evaluation.get("next_step"),
         "decision_reason": evaluation.get("decision_reason"),
         "mastery": body.get("mastery")},
        response.status_code == 200 and body.get("cycle") == 1
        and evaluation.get("status") == "success"
        and body.get("evaluated_question") == question,
        seconds=round(elapsed, 3),
        server_seconds=response.headers.get("X-Process-Time"),
    )


# ------------------------------------------------------------------
# 6.6.2 Duplicate event
# ------------------------------------------------------------------

def test_T08_duplicate_event(session_1):
    response, elapsed = call("POST", "/api/v1/events", json=session_1["event"])
    after = get_session(session_1["session_id"]).json()
    record(
        "T08", "Événement dupliqué (même identifiant, même contenu)",
        "200, corps identique au premier traitement, cycle inchangé",
        {"status_code": response.status_code,
         "identical_body": response.json() == session_1["event_response"],
         "cycle_after_replay": after.get("cycle")},
        response.status_code == 200
        and response.json() == session_1["event_response"]
        and after.get("cycle") == 1,
        seconds=round(elapsed, 3),
        server_seconds=response.headers.get("X-Process-Time"),
    )


# ------------------------------------------------------------------
# 6.6.3 Conflicting reuse of an identifier
# ------------------------------------------------------------------

def test_T09_conflicting_event_id(session_1):
    conflicting = dict(session_1["event"])
    conflicting["payload"] = {"answer": ANSWER_B, "cycle": 0}
    response, _ = call("POST", "/api/v1/events", json=conflicting)
    after = get_session(session_1["session_id"]).json()
    record(
        "T09", "Réutilisation conflictuelle d'un identifiant",
        "409, cycle inchangé",
        {"status_code": response.status_code,
         "detail": response.json().get("detail"),
         "cycle_after": after.get("cycle")},
        response.status_code == 409 and after.get("cycle") == 1,
    )


# ------------------------------------------------------------------
# 6.6.4 Unknown sessions
# ------------------------------------------------------------------

def test_T10_unknown_session():
    unknown = f"unknown-{uuid.uuid4()}"
    r_event, _ = call("POST", "/api/v1/events", json=event(unknown))
    r_get = get_session(unknown)
    r_resp, _ = call("POST", f"/api/v1/learning-sessions/{unknown}/responses",
                     json={"answer": ANSWER_A})
    record(
        "T10", "Sessions inexistantes",
        "404 (événement, consultation, réponse directe)",
        {"event": r_event.status_code, "get": r_get.status_code,
         "direct_response": r_resp.status_code},
        r_event.status_code == r_get.status_code == r_resp.status_code == 404,
    )


# ------------------------------------------------------------------
# 6.6.5 Sessions not available
# ------------------------------------------------------------------

def test_T11_session_not_available(session_1):
    # Second answer: with LEARNING_MAX_CYCLES=2 the session is completed.
    response, _ = call("POST", "/api/v1/events",
                       json=event(session_1["session_id"], answer=ANSWER_B,
                                  cycle=1))
    body = response.json()
    completed = body.get("status") == "completed"
    reason = (body.get("evaluation") or {}).get("decision_reason")

    r_direct, _ = call(
        "POST", f"/api/v1/learning-sessions/{session_1['session_id']}/responses",
        json={"answer": ANSWER_A})
    r_event, _ = call("POST", "/api/v1/events",
                      json=event(session_1["session_id"], cycle=2))
    record(
        "T11", "Sessions non disponibles (terminée)",
        "2e réponse -> completed (max_cycles_reached) ; "
        "réponse directe 410 ; événement 409",
        {"second_answer_status": response.status_code,
         "session_status": body.get("status"), "cycle": body.get("cycle"),
         "decision_reason": reason,
         "direct_response": r_direct.status_code,
         "event_on_completed": r_event.status_code},
        response.status_code == 200 and completed
        and reason == "max_cycles_reached"
        and r_direct.status_code == 410 and r_event.status_code == 409,
    )


# ------------------------------------------------------------------
# 6.6.6 Learner identity check
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def session_2():
    body, _ = create_session()
    return body


def test_T12_identity_mismatch(session_2):
    response, _ = call("POST", "/api/v1/events",
                       json=event(session_2["session_id"],
                                  student_id="U_NOT_THE_OWNER"))
    after = get_session(session_2["session_id"]).json()
    record(
        "T12", "Vérification de l'identité de l'apprenant",
        "422, session toujours en attente au cycle 0",
        {"status_code": response.status_code,
         "detail": response.json().get("detail"),
         "session_status": after.get("status"), "cycle": after.get("cycle")},
        response.status_code == 422 and after.get("status") == "awaiting_answer"
        and after.get("cycle") == 0,
    )


# ------------------------------------------------------------------
# 6.6.7 Concurrency
# ------------------------------------------------------------------

def _parallel(payloads):
    def send(payload):
        r, elapsed = call("POST", "/api/v1/events", json=payload)
        return r.status_code, r.json(), elapsed

    with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
        return list(pool.map(send, payloads))


def test_T13a_concurrent_distinct_events(session_2):
    payloads = [event(session_2["session_id"], answer=f"{ANSWER_A} ({i})")
                for i in range(5)]
    results = _parallel(payloads)
    codes = sorted(code for code, _, _ in results)
    after = get_session(session_2["session_id"]).json()
    record(
        "T13a", "5 événements distincts simultanés sur une même session",
        "exactement 1 x 200 et 4 x 409 ; cycle 0 -> 1",
        {"status_codes": codes, "cycle_after": after.get("cycle")},
        codes.count(200) == 1 and codes.count(409) == 4
        and after.get("cycle") == 1,
        seconds=[round(e, 3) for _, _, e in results],
    )


def test_T13b_concurrent_duplicates():
    body, _ = create_session()
    payload = event(body["session_id"])
    results = _parallel([payload] * 5)
    codes = sorted(code for code, _, _ in results)
    ok_bodies = [b for code, b, _ in results if code == 200]
    after = get_session(body["session_id"]).json()
    record(
        "T13b", "5 copies simultanées du même événement",
        "au moins 1 x 200, les autres 409 (en cours) ou 200 (cache) "
        "avec corps identique ; une seule évaluation (cycle 0 -> 1)",
        {"status_codes": codes, "identical_200_bodies":
         all(b == ok_bodies[0] for b in ok_bodies),
         "cycle_after": after.get("cycle")},
        codes.count(200) >= 1 and set(codes) <= {200, 409}
        and all(b == ok_bodies[0] for b in ok_bodies)
        and after.get("cycle") == 1,
        seconds=[round(e, 3) for _, _, e in results],
    )


def test_T13c_stale_event(session_2):
    # After T13a, session_2 waits for the question of cycle 1.
    before = get_session(session_2["session_id"]).json()
    stale = event(session_2["session_id"], cycle=0)
    response, _ = call("POST", "/api/v1/events", json=stale)
    after = get_session(session_2["session_id"]).json()
    record(
        "T13c", "Événement périmé (réponse à la question d'un cycle passé)",
        "409 « stale event », session inchangée",
        {"status_code": response.status_code,
         "detail": response.json().get("detail"),
         "cycle_before": before.get("cycle"), "cycle_after": after.get("cycle"),
         "status_after": after.get("status")},
        response.status_code == 409
        and "Stale event" in str(response.json().get("detail"))
        and before.get("cycle") == after.get("cycle") == 1
        and after.get("status") == "awaiting_answer",
    )


# ------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------

def test_T15_input_validation():
    extra = event("any-session")
    extra["unexpected_field"] = 1
    r_extra, _ = call("POST", "/api/v1/events", json=extra)
    blank = event("any-session", answer="   ")
    r_blank, _ = call("POST", "/api/v1/events", json=blank)
    r_type, _ = call("POST", "/api/v1/events",
                     json={**event("any-session"), "event_type": "other"})
    no_cycle = event("any-session")
    del no_cycle["payload"]["cycle"]
    r_no_cycle, _ = call("POST", "/api/v1/events", json=no_cycle)
    r_empty_student, _ = call("POST", "/api/v1/learning-sessions",
                              json={"student_id": "   "})
    r_unknown_student, _ = call("POST", "/api/v1/learning-sessions",
                                json={"student_id": f"U_UNKNOWN_{uuid.uuid4().hex[:8]}"})
    observed = {"extra_field": r_extra.status_code,
                "blank_answer": r_blank.status_code,
                "unknown_event_type": r_type.status_code,
                "missing_cycle": r_no_cycle.status_code,
                "blank_student_id": r_empty_student.status_code,
                "unknown_student": r_unknown_student.status_code}
    record(
        "T15", "Validation des entrées",
        "422 (champ inconnu, réponse vide, type inconnu, cycle absent, "
        "identifiant vide) ; 404 (apprenant sans contexte)",
        observed,
        observed == {"extra_field": 422, "blank_answer": 422,
                     "unknown_event_type": 422, "missing_cycle": 422,
                     "blank_student_id": 422, "unknown_student": 404},
    )
