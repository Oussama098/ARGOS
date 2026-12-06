
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx

BASE_URL = "http://127.0.0.1:8000"

SESSION_ID = "13413057-d266-4fa7-99bf-5c1cfa633dd0"
STUDENT_ID = "U_1005897"

ANSWER = (
    "The focal length determines the spacing of diffraction "
    "fringes: a longer focal length produces greater spacing."
)

barrier = Barrier(2)



def send_event(event_id: str):
    event = {
        "event_id": event_id,
        "event_type": "question_answered",
        "session_id": SESSION_ID,
        "student_id": STUDENT_ID,
        "payload": {
            "answer": ANSWER
        }
    }

    # Synchronise les deux threads pour lancer les requêtes
    # presque simultanément.
    barrier.wait()

    try:
        response = httpx.post(
            f"{BASE_URL}/api/v1/events",
            json=event,
            timeout=180.0
        )

        try:
            body = response.json()
        except ValueError:
            body = response.text

        return {
            "event_id": event_id,
            "http_status": response.status_code,
            "cycle": (
                body.get("cycle")
                if isinstance(body, dict)
                else None
            ),
            "status": (
                body.get("status")
                if isinstance(body, dict)
                else None
            ),
            "evaluated_question": (
                body.get("evaluated_question")
                if isinstance(body, dict)
                else None
            ),
            "body": body
        }

    except httpx.HTTPError as exc:
        return {
            "event_id": event_id,
            "error": str(exc)
        }


if __name__ == "__main__":
    event_ids = [
        "evt-concurrency-001",
        "evt-concurrency-002"
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(send_event, event_id)
            for event_id in event_ids
        ]

        results = [future.result() for future in futures]

    for result in results:
        print("\n--- RESULT ---")
        print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n--- FINAL SESSION STATE ---")

try:
    response = httpx.get(
        f"{BASE_URL}/api/v1/learning-sessions/{SESSION_ID}",
        timeout=30.0,
    )
    print("HTTP:", response.status_code)
    print(json.dumps(
        response.json(),
        indent=2,
        ensure_ascii=False,
    ))
except httpx.HTTPError as exc:
    print("Impossible de récupérer la session :", exc)