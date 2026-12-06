"""In-memory learner-state repository.

Same interface as :class:`LearnerStateRepository`, but BKT updates are kept
in process memory instead of being written to Neo4j. It is selected with

    LEARNER_STATE_STORE=memory

and is intended for experiments and test campaigns that must not modify the
learner states stored in Neo4j. Initial mastery values are still read from
Neo4j by the GraphRAG retriever (read-only); only the writes are redirected.

The idempotency rule is identical to the Neo4j implementation: every applied
``update_key`` is recorded in ``applied_update_keys`` for a (student, concept)
pair, and a replay of a recorded key is ignored. Keys are typically per
question, e.g. ``"<session_id>:<cycle>:<concept_id>:<index>"``.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict


class InMemoryLearnerStateRepository:

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.writes = 0

    def close(self) -> None:  # interface compatibility
        pass

    def update_mastery(
        self,
        student_id: str,
        concept_id: str,
        mastery_probability: float,
        mastery_level: str,
        update_key: str | None = None,
    ) -> Dict[str, Any]:
        with self._lock:
            node = self._nodes.setdefault((student_id, concept_id), {})
            applied_keys = node.setdefault("applied_update_keys", [])
            already_applied = (
                update_key is not None
                and update_key in applied_keys
            )

            if not already_applied:
                node["mastery_probability"] = float(mastery_probability)
                node["mastery_level"] = mastery_level
                node["last_updated_at"] = datetime.now(timezone.utc).isoformat()
                self.writes += 1

            if update_key is not None and update_key not in applied_keys:
                applied_keys.append(update_key)
                node["last_update_key"] = update_key

            return {
                "student_id": student_id,
                "concept_id": concept_id,
                "mastery_probability": node["mastery_probability"],
                "mastery_level": node["mastery_level"],
                "already_applied": already_applied,
            }

    def get_mastery(self, student_id: str, concept_id: str) -> Dict[str, Any]:
        with self._lock:
            node = self._nodes.get((student_id, concept_id))
            if node is None:
                raise ValueError(
                    "LearnerState not found in memory: "
                    f"student_id={student_id}, concept_id={concept_id}"
                )
            return {
                "student_id": student_id,
                "concept_id": concept_id,
                "concept_name": None,
                "mastery_probability": node["mastery_probability"],
                "mastery_level": node["mastery_level"],
            }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Copy of all stored states (for test reports)."""
        with self._lock:
            return {
                f"{student}|{concept}": dict(node)
                for (student, concept), node in self._nodes.items()
            }
