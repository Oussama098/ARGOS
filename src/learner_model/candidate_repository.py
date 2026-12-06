"""Human-curation queue for suspected missing prerequisites (case 3).

Candidates are recorded with ``status='pending'``; a CANDIDATE_PREREQ
edge is only ever created in Neo4j after a human expert validates the
row (out of the code's scope — documented in the report).

No Neo4j write happens here. The store is selected with:

    PREREQ_CANDIDATE_STORE = memory | postgres   (default: memory)

A PostgreSQL store is used only when a DSN is configured
(``PREREQ_POSTGRES_DSN``, fallback ``POSTGRES_DSN``). If PostgreSQL is
unavailable the caller must not block the session: the evaluator adds
the flag ``PREREQ_SEARCH_FAILED`` instead.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List

_logger = logging.getLogger(__name__)


class InMemoryCandidatePrerequisiteStore:

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def setup(self) -> "InMemoryCandidatePrerequisiteStore":
        return self  # nothing to create

    def add(
        self,
        student_id: str,
        concept_id: str,
        candidate_id: str,
        refd: float,
        cooccurrence: int,
    ) -> Dict[str, Any]:
        row = {
            "student_id": student_id,
            "concept_id": concept_id,
            "candidate_id": candidate_id,
            "refd": float(refd),
            "cooccurrence": int(cooccurrence),
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            self.rows.append(row)

        return row

    def pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self.rows]


class PostgresCandidatePrerequisiteStore:
    """Idempotent table creation, same spirit as ``EventStore.setup``."""

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg2  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "psycopg2 is not installed; the PostgreSQL candidate "
                "store cannot be used."
            ) from exc

        self._psycopg2 = psycopg2
        self._dsn = dsn

    def _connect(self):
        return self._psycopg2.connect(self._dsn)

    def setup(self) -> "PostgresCandidatePrerequisiteStore":
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS candidate_prerequisites (
                        id SERIAL PRIMARY KEY,
                        student_id TEXT NOT NULL,
                        concept_id TEXT NOT NULL,
                        candidate_id TEXT NOT NULL,
                        refd DOUBLE PRECISION NOT NULL,
                        cooccurrence INTEGER NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                """)
        return self

    def add(
        self,
        student_id: str,
        concept_id: str,
        candidate_id: str,
        refd: float,
        cooccurrence: int,
    ) -> Dict[str, Any]:
        row = {
            "student_id": student_id,
            "concept_id": concept_id,
            "candidate_id": candidate_id,
            "refd": float(refd),
            "cooccurrence": int(cooccurrence),
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO candidate_prerequisites
                        (student_id, concept_id, candidate_id,
                         refd, cooccurrence, status)
                    VALUES (%s, %s, %s, %s, %s, 'pending')
                    """,
                    (
                        student_id,
                        concept_id,
                        candidate_id,
                        float(refd),
                        int(cooccurrence),
                    ),
                )

        return row

    def pending(self) -> List[Dict[str, Any]]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT student_id, concept_id, candidate_id, refd,
                           cooccurrence, status, created_at
                    FROM candidate_prerequisites
                    WHERE status = 'pending'
                    """
                )
                rows = cursor.fetchall()

        return [
            {
                "student_id": row[0],
                "concept_id": row[1],
                "candidate_id": row[2],
                "refd": row[3],
                "cooccurrence": row[4],
                "status": row[5],
                "created_at": row[6],
            }
            for row in rows
        ]


def build_candidate_store() -> Any:
    """Select the candidate store from the environment (default memory)."""
    choice = os.getenv("PREREQ_CANDIDATE_STORE", "memory").strip().lower()

    if choice == "postgres":
        dsn = os.getenv("PREREQ_POSTGRES_DSN") or os.getenv("POSTGRES_DSN")
        if not dsn:
            _logger.warning(
                "PREREQ_CANDIDATE_STORE=postgres but no DSN is set; "
                "falling back to the in-memory store."
            )
        else:
            try:
                return PostgresCandidatePrerequisiteStore(dsn).setup()
            except Exception as exc:
                _logger.warning(
                    "PostgreSQL candidate store unavailable (%s); "
                    "falling back to the in-memory store.", exc,
                )

    return InMemoryCandidatePrerequisiteStore().setup()
