"""Shared helpers of the chapter 6 test campaign.

Safety rule of the campaign: Neo4j must never be modified.
  * in-process scripts force LEARNER_STATE_STORE=memory before importing
    the agents;
  * API scripts refuse to run unless GET /health reports
    learner_state_store == "memory".
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
TEST = ROOT / "test"
RESULTS = TEST / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

for path in (str(SRC), str(TEST)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Never write to Neo4j during the campaign.
os.environ["LEARNER_STATE_STORE"] = "memory"

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

BASE_URL = os.getenv("CAMPAIGN_BASE_URL", "http://127.0.0.1:8020")
STUDENT_ID = os.getenv("CAMPAIGN_STUDENT_ID", "U_1005897")


def save_json(name: str, data: Any) -> Path:
    path = RESULTS / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def require_memory_mode(base_url: str = BASE_URL) -> dict:
    """Abort if the API server could write to Neo4j."""
    import requests

    health = requests.get(f"{base_url}/health", timeout=15).json()
    if health.get("learner_state_store") != "memory":
        raise SystemExit(
            "ABORT: the API server is not running with "
            "LEARNER_STATE_STORE=memory; Neo4j could be modified."
        )
    return health


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def runtime_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": timestamp(),
    }
