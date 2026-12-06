"""Latency benchmark of the adaptive learning API.

Measures, for N independent sessions:
  1. session creation        POST /api/v1/learning-sessions
  2. event processing        POST /api/v1/events          (full cycle)
  3. idempotent event replay POST /api/v1/events          (cached response)

For each operation it reports the median (p50), p95, mean, min and max of
both the client-side latency and the server-side processing time returned
in the X-Process-Time header. Results are written to a CSV file and the
LaTeX rows for the report table are printed.

The server must be running:
    uvicorn api.main:app --app-dir src --port 8000

Usage:
    python test/benchmark_latency.py --sessions 10 --concurrency 1
    python test/benchmark_latency.py --sessions 10 --concurrency 4

Note: this script is intentionally not named test_*.py so that pytest
does not run it (it calls the real LLM and modifies learner state).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_STUDENT = "U_1005897"
DEFAULT_ANSWER = (
    "I think the concept describes how light waves combine, "
    "but I am not completely sure of the conditions."
)
TIMEOUT = 300


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation (q in [0, 100])."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def timed_post(url: str, payload: dict) -> tuple[requests.Response, float, float]:
    start = time.perf_counter()
    response = requests.post(url, json=payload, timeout=TIMEOUT)
    client = time.perf_counter() - start
    server = float(response.headers.get("X-Process-Time", "nan"))
    return response, client, server


def run_session(base_url: str, student_id: str, answer: str) -> list[dict]:
    """Create a session, answer once by event, then replay the event."""
    rows: list[dict] = []

    response, client, server = timed_post(
        f"{base_url}/api/v1/learning-sessions",
        {"student_id": student_id, "question_format": "open"},
    )
    rows.append({"operation": "create_session", "status": response.status_code,
                 "client_s": client, "server_s": server})

    if response.status_code != 201:
        return rows

    session = response.json()
    if session.get("status") != "awaiting_answer":
        return rows

    event = {
        "event_id": f"bench-{uuid.uuid4()}",
        "event_type": "question_answered",
        "session_id": session["session_id"],
        "student_id": student_id,
        "payload": {"answer": answer, "cycle": session.get("cycle", 0)},
    }

    response, client, server = timed_post(f"{base_url}/api/v1/events", event)
    rows.append({"operation": "process_event", "status": response.status_code,
                 "client_s": client, "server_s": server})

    response, client, server = timed_post(f"{base_url}/api/v1/events", event)
    rows.append({"operation": "replay_event", "status": response.status_code,
                 "client_s": client, "server_s": server})

    return rows


def summarise(rows: list[dict]) -> list[dict]:
    summary = []
    for operation in ("create_session", "process_event", "replay_event"):
        ok = [r for r in rows if r["operation"] == operation
              and 200 <= r["status"] < 300]
        client = [r["client_s"] for r in ok]
        server = [r["server_s"] for r in ok if r["server_s"] == r["server_s"]]
        summary.append({
            "operation": operation,
            "n": len(ok),
            "errors": len([r for r in rows if r["operation"] == operation]) - len(ok),
            "p50": percentile(client, 50),
            "p95": percentile(client, 95),
            "mean": statistics.fmean(client) if client else float("nan"),
            "min": min(client) if client else float("nan"),
            "max": max(client) if client else float("nan"),
            "server_p50": percentile(server, 50),
            "server_p95": percentile(server, 95),
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--student", default=DEFAULT_STUDENT)
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--answer", default=DEFAULT_ANSWER)
    parser.add_argument("--output", default="benchmark_results.csv")
    parser.add_argument(
        "--allow-neo4j-writes", action="store_true",
        help="run even if the server persists BKT updates to Neo4j")
    args = parser.parse_args()

    health = requests.get(f"{args.base_url}/health", timeout=10)
    health.raise_for_status()
    store = health.json().get("learner_state_store")
    if store != "memory" and not args.allow_neo4j_writes:
        raise SystemExit(
            "ABORT: the server writes learner states to Neo4j "
            f"(learner_state_store={store!r}). Start it with "
            "LEARNER_STATE_STORE=memory or pass --allow-neo4j-writes.")

    print(f"Benchmark: {args.sessions} sessions, concurrency={args.concurrency}")
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(
            lambda _: run_session(args.base_url, args.student, args.answer),
            range(args.sessions),
        ))

    wall = time.perf_counter() - started
    rows = [row for session_rows in results for row in session_rows]

    output = Path(args.output)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["operation", "status", "client_s", "server_s"])
        writer.writeheader()
        writer.writerows(rows)

    summary = summarise(rows)

    print(f"\nTotal wall time: {wall:.1f} s  (raw data: {output})\n")
    header = f"{'operation':<16}{'n':>4}{'err':>5}{'p50':>9}{'p95':>9}{'mean':>9}{'max':>9}"
    print(header)
    print("-" * len(header))
    for s in summary:
        print(f"{s['operation']:<16}{s['n']:>4}{s['errors']:>5}"
              f"{s['p50']:>9.2f}{s['p95']:>9.2f}{s['mean']:>9.2f}{s['max']:>9.2f}")

    labels = {
        "create_session": "Création de session",
        "process_event": "Traitement d'un événement",
        "replay_event": "Rejeu d'un événement (cache)",
    }
    print("\nLaTeX rows (rapport, annexe F, tableau de latence):")
    for s in summary:
        print(f"{labels[s['operation']]} & {s['p50']:.2f} & {s['p95']:.2f} & {s['n']} \\\\"
              .replace(".", "{,}"))


if __name__ == "__main__":
    main()
