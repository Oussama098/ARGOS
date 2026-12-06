"""Utility helpers for the reactive package.

Only small, stateless helpers are kept here so that they can be shared
between the FastAPI layer and the event‑handler logic without code
duplication.
"""

from typing import Any


def is_waiting_for_answer(snapshot: Any) -> bool:
    """Return ``True`` if the LangGraph snapshot is paused at an interrupt.

    The LangGraph runtime represents pending user input as a task with
    a non‑empty ``interrupts`` collection.  This helper abstracts the
    inspection logic so the same check can be used in multiple modules.
    """
    return any(getattr(task, "interrupts", ()) for task in getattr(snapshot, "tasks", ()))


def normalize_mcq_answer(answer: Any, options: Any) -> str | None:
    """Return the chosen option key ("A".."D") or None if invalid.

    Accepts "B", "b", " b ", "B)", "B." and "B. some text". ``options`` is
    the list of {"key", "text"} of the current question.
    """
    if not isinstance(answer, str) or not isinstance(options, list):
        return None
    keys = {str(o.get("key")).upper() for o in options if isinstance(o, dict)}
    text = answer.strip().upper()
    if not text:
        return None
    first = text[0]
    rest = text[1:2]
    if first in keys and (rest == "" or not rest.isalnum()):
        return first
    return None


def is_mcq_session(state: Any) -> bool:
    """True if the session asks multiple-choice questions."""
    return (
        isinstance(state, dict)
        and state.get("question_format") == "mcq"
        and bool(state.get("current_options"))
    )
