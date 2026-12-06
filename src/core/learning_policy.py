"""Deterministic adaptive-learning policy.

This module centralises the decisions that must NOT be delegated to the LLM:

* the mastery threshold above which a concept is considered mastered;
* the maximum number of adaptive cycles in one session;
* the stopping criterion of a session (continue / end).

Values can be overridden with environment variables:

    LEARNING_MAX_CYCLES          (default: 5)
    LEARNING_MASTERY_THRESHOLD   (default: 0.80)
"""

from __future__ import annotations

from typing import Any

from core import exception_policy

DEFAULT_MAX_CYCLES = exception_policy._PARAM_SPECS[
    "LEARNING_MAX_CYCLES"
][0]
DEFAULT_MASTERY_THRESHOLD = exception_policy._PARAM_SPECS[
    "LEARNING_MASTERY_THRESHOLD"
][0]

STOP_MAX_CYCLES = "max_cycles_reached"
STOP_PRIORITY_MASTERED = "session_priority_mastered"
STOP_NO_CONCEPTS = "no_concepts_to_work_on"
CONTINUE_PRIORITY = "session_priority_in_progress"
STOP_PRIORITY_QUARANTINED = "session_priority_quarantined"
DEFAULT_QUIZ_SIZE = exception_policy._PARAM_SPECS["MCQ_QUIZ_SIZE"][0]

# Backward-compatible aliases for callers importing the previous policy names.
STOP_ALL_MASTERED = STOP_PRIORITY_MASTERED
CONTINUE_REMAINING = CONTINUE_PRIORITY
STOP_ALL_QUARANTINED = STOP_PRIORITY_QUARANTINED


def get_max_cycles() -> int:
    """Return the maximum number of adaptive cycles from the shared policy."""
    return int(exception_policy.get("LEARNING_MAX_CYCLES"))


def get_mastery_threshold() -> float:
    """Return the mastery threshold from the shared policy."""
    return float(exception_policy.get("LEARNING_MASTERY_THRESHOLD"))


def current_mastery(concept: dict[str, Any], learner_state: Any) -> float:
    """Current mastery of a concept: BKT runtime state first, then GraphRAG."""
    concept_id = concept.get("concept_id")

    if isinstance(learner_state, dict):
        runtime = learner_state.get("concepts", {})
        if isinstance(runtime, dict):
            runtime_concept = runtime.get(concept_id)
            if isinstance(runtime_concept, dict):
                mastery = runtime_concept.get("mastery")
                if mastery is not None:
                    try:
                        return float(mastery)
                    except (TypeError, ValueError):
                        pass

    try:
        return float(concept.get("mastery") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def is_mastered(mastery: float, threshold: float | None = None) -> bool:
    if threshold is None:
        threshold = get_mastery_threshold()
    return float(mastery) >= threshold


def concept_masteries(state: dict[str, Any]) -> dict[str, float]:
    """Map concept_id -> current mastery for all weak concepts of the state."""
    weak_concepts = state.get("weak_concepts") or []
    if not weak_concepts:
        graph_context = state.get("graph_context") or {}
        if isinstance(graph_context, dict):
            weak_concepts = graph_context.get("weak_concepts") or []

    learner_state = state.get("learner_state") or {}
    result: dict[str, float] = {}

    for concept in weak_concepts:
        if not isinstance(concept, dict):
            continue
        concept_id = concept.get("concept_id")
        if not concept_id:
            continue
        result[str(concept_id)] = current_mastery(concept, learner_state)

    return result


def weak_concept_list(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the weak concepts from the state or its graph context."""
    weak_concepts = state.get("weak_concepts") or []
    if not weak_concepts:
        graph_context = state.get("graph_context") or {}
        if isinstance(graph_context, dict):
            weak_concepts = graph_context.get("weak_concepts") or []
    return [
        concept for concept in weak_concepts
        if isinstance(concept, dict) and concept.get("concept_id")
    ]


def concept_label(concept: dict[str, Any]) -> str:
    """Stable learner-facing label of a concept."""
    return str(
        concept.get("concept_name")
        or concept.get("concept")
        or concept.get("concept_en")
        or concept.get("concept_id")
    )


def select_session_priority(state: dict[str, Any]) -> dict[str, Any]:
    """Choose exactly one priority concept for the whole session.

    The choice is deterministic: the lowest current mastery wins, with a
    concept-id tie-break so that a tie never produces several priorities.
    """
    concepts = weak_concept_list(state)
    if not concepts:
        return {}

    learner_state = state.get("learner_state") or {}
    candidates = []

    for concept in concepts:
        concept_id = str(concept["concept_id"])
        candidates.append({
            "concept_id": concept_id,
            "concept_name": concept_label(concept),
            "mastery": current_mastery(concept, learner_state),
        })

    candidates.sort(key=lambda item: (item["mastery"], item["concept_id"]))
    chosen = candidates[0]
    tied = sum(
        abs(item["mastery"] - chosen["mastery"]) < 1e-9
        for item in candidates
    )

    try:
        selected_cycle = int(state.get("cycle", 0))
    except (TypeError, ValueError):
        selected_cycle = 0

    return {
        "session_priority_concept_id": chosen["concept_id"],
        "session_priority_concept": chosen["concept_name"],
        "session_priority_selected_cycle": selected_cycle,
        "session_priority_mastery_at_selection": chosen["mastery"],
        "session_priority_selection_reason": (
            "lowest_mastery"
            if tied == 1
            else "lowest_mastery_deterministic_tie_break"
        ),
    }


def priority_mastery(state: dict[str, Any]) -> float | None:
    """Current mastery of the session priority concept, if identifiable."""
    priority_id = state.get("session_priority_concept_id")

    if not priority_id and not state.get("session_priority_concept"):
        selection = select_session_priority(state)
        priority_id = selection.get("session_priority_concept_id")

    if not priority_id:
        return None

    masteries = concept_masteries(state)
    if priority_id in masteries:
        return masteries[priority_id]

    learner_state = state.get("learner_state") or {}
    concepts_index = (
        learner_state.get("concepts")
        if isinstance(learner_state, dict)
        else None
    )

    if isinstance(concepts_index, dict):
        record = concepts_index.get(priority_id)
        if isinstance(record, dict) and record.get("mastery") is not None:
            try:
                return float(record["mastery"])
            except (TypeError, ValueError):
                return None

    return None


def decide_next_step(
    state: dict[str, Any],
    completed_cycles: int,
) -> tuple[str, str]:
    """Deterministic stopping criterion for a one-concept session.

    Returns (next_step, reason) where next_step is "continue" or "end".

    A session focuses on one priority concept chosen at session start.
    It ends when that concept reaches the mastery threshold, when the
    maximum cycle count is reached, or when no concept is identifiable.
    Mastery of the other weak concepts never changes the decision.
    """
    max_cycles = get_max_cycles()
    threshold = get_mastery_threshold()

    if completed_cycles >= max_cycles:
        return "end", STOP_MAX_CYCLES

    mastery = priority_mastery(state)

    if mastery is None:
        return "end", STOP_NO_CONCEPTS

    if is_mastered(mastery, threshold):
        return "end", STOP_PRIORITY_MASTERED

    return "continue", CONTINUE_PRIORITY


def get_quiz_size() -> int:
    """Number of MCQ per cycle from the shared policy (bounded 1..10)."""
    return int(exception_policy.get("MCQ_QUIZ_SIZE"))


def active_quarantine(state: dict[str, Any], cycle: int | None = None) -> list[str]:
    """Concept ids currently quarantined (stagnation), expired entries removed.

    ``state["quarantined_concepts"]`` holds entries
    ``{"concept_id": ..., "until_cycle": n}`` (or plain ids, never expiring).
    """
    if cycle is None:
        try:
            cycle = int(state.get("cycle", 0))
        except (TypeError, ValueError):
            cycle = 0
    active = []
    for entry in state.get("quarantined_concepts") or []:
        if isinstance(entry, dict):
            if cycle < int(entry.get("until_cycle", 0)):
                active.append(str(entry.get("concept_id")))
        elif entry:
            active.append(str(entry))
    return active
