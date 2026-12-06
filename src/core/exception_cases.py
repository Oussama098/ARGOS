"""Pure decision helpers for the exceptional cases (2, 3, 4).

All functions here are side-effect free and testable without Neo4j,
PostgreSQL or an LLM. The evaluator agent combines them with the
parameters of :mod:`exception_policy`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


# ============================================================
# CASE 2: CONTEXTUAL SLIP
# ============================================================

def classify_response_time(
    per_question_ms: Optional[int],
    fast_answer_ms: int,
    slip_min_response_ms: int,
) -> str:
    """Classify the per-question response time for slip decisions.

    - None           -> "unknown"   (slip allowed)
    - <= fast        -> "impulsive" (no slip + IMPULSIVE_ANSWERING)
    - >= sincere_min -> "sincere"   (slip allowed)
    - in between     -> "neutral"   (no slip, no flag)
    """
    if per_question_ms is None:
        return "unknown"

    if per_question_ms <= fast_answer_ms:
        return "impulsive"

    if per_question_ms >= slip_min_response_ms:
        return "sincere"

    return "neutral"


def is_isolated_error(
    group_correct_ratio: Optional[float],
    recent_history: List[int],
    min_ratio: float,
) -> bool:
    """An error is isolated if the learner is otherwise doing well.

    Two sufficient conditions:
      - the correct ratio within the current quiz group is at least
        ``min_ratio`` (e.g. 4/5 = 0.75);
      - or the two observations preceding this error were both
        correct (``recent_history`` ends with [1, 1]).
    """
    if group_correct_ratio is not None and group_correct_ratio >= min_ratio:
        return True

    if len(recent_history) >= 2 and recent_history[-2:] == [1, 1]:
        return True

    return False


def slip_decision(
    mastery: float,
    response: float,
    is_correct: bool,
    mastery_min: float,
    slip_contextual: float,
    isolated_error: bool,
    time_class: str,
) -> Optional[float]:
    """Return the contextual slip to apply, or None.

    The slip is applied to an incorrect observation only when the
    cluster of conditions holds: high mastery, isolated error, not
    impulsive, and a sincere (or unknown) response time.
    """
    if is_correct:
        return None

    if time_class in ("impulsive", "neutral"):
        return None

    if mastery < mastery_min:
        return None

    if not isolated_error:
        return None

    return slip_contextual


# ============================================================
# CASE 4: WHEEL-SPINNING DETECTION
# ============================================================

def detect_wheel_spinning(
    stats: Dict[str, Any],
    mastery: float,
    max_opportunities: int,
    streak: int,
    mastery_threshold: float,
    warmup: int,
    window: int,
    min_gain: float,
    window_success: float,
) -> Optional[Dict[str, Any]]:
    """Detect wheel-spinning for one concept from its statistics.

    Canonical rule:
      opportunities >= max_opportunities AND mastery < threshold
      AND max_streak < streak.

    Early rule:
      opportunities >= warmup AND mastery < threshold
      AND gain over the last ``window`` mastery samples < min_gain
      AND success rate over the last ``window`` binary observations
      < window_success.

    Returns {"rule": "canonical"|"early", ...metrics} or None.
    """
    opportunities = int(stats.get("opportunities") or 0)
    max_streak = int(stats.get("max_streak") or 0)

    if mastery >= mastery_threshold:
        return None

    if (
        opportunities >= max_opportunities
        and max_streak < streak
    ):
        return {
            "rule": "canonical",
            "opportunities": opportunities,
            "max_streak": max_streak,
            "mastery": mastery,
        }

    if opportunities >= warmup:
        mastery_history = list(stats.get("mastery_history") or [])
        history = list(stats.get("history") or [])

        window_mastery = mastery_history[-window:]
        window_history = history[-window:]

        gain_ok = False
        if len(window_mastery) >= 2:
            gain = window_mastery[-1] - window_mastery[0]
            gain_ok = gain < min_gain
        else:
            gain_ok = True  # not enough samples: no measurable gain

        if len(window_history) >= 2:
            success_rate = sum(window_history) / len(window_history)
            success_ok = success_rate < window_success
        else:
            success_ok = True

        if gain_ok and success_ok:
            return {
                "rule": "early",
                "opportunities": opportunities,
                "max_streak": max_streak,
                "mastery": mastery,
                "window_gain": (
                    window_mastery[-1] - window_mastery[0]
                    if len(window_mastery) >= 2
                    else 0.0
                ),
                "window_success_rate": (
                    sum(window_history) / len(window_history)
                    if window_history
                    else 0.0
                ),
            }

    return None


def is_quarantined(
    quarantined: List[Any],
    concept_id: str,
    cycle: int,
) -> bool:
    """True while the concept has an active quarantine entry."""
    for entry in quarantined or []:
        if not isinstance(entry, dict):
            continue

        if entry.get("concept_id") != concept_id:
            continue

        until = entry.get("until_cycle")

        try:
            until = int(until)
        except (TypeError, ValueError):
            until = 0

        if cycle < until:
            return True

    return False


def expired_quarantines(
    quarantined: List[Any],
    cycle: int,
) -> List[Dict[str, Any]]:
    """Quarantine entries whose duration is over at ``cycle``."""
    expired = []

    for entry in quarantined or []:
        if not isinstance(entry, dict):
            continue

        until = entry.get("until_cycle")

        try:
            until = int(until)
        except (TypeError, ValueError):
            until = 0

        if cycle >= until:
            expired.append(entry)

    return expired


# ============================================================
# CASE 3: MISSING PREREQUISITE
# ============================================================

def find_backtrack_parent(
    prerequisites: List[Any],
    learner_state: Dict[str, Any],
    parent_min: float,
    parent_max: float,
) -> Optional[Dict[str, Any]]:
    """Choose the best parent concept to fall back on.

    ``prerequisites`` is the list of prerequisite names attached to the
    weak concept by GraphRAG (strings, or dicts with a name/id field).
    Mastery is looked up in learner_state["concepts"] by concept_id or
    by concept name.

    Parents with mastery >= parent_min are considered already mastered.
    Among the others, the one with the LOWEST mastery is chosen (the
    deepest gap), provided its mastery is below parent_max (if it were
    above, the wheel-spinning cause is elsewhere).

    Returns {"concept_id", "concept", "mastery"} or None.
    """
    concepts = (learner_state or {}).get("concepts") or {}

    if not isinstance(concepts, dict):
        concepts = {}

    candidates: List[Dict[str, Any]] = []

    for prerequisite in prerequisites or []:
        name = None

        if isinstance(prerequisite, str):
            name = prerequisite.strip()
        elif isinstance(prerequisite, dict):
            name = str(
                prerequisite.get("concept")
                or prerequisite.get("name")
                or ""
            ).strip()

        if not name:
            continue

        mastery = None
        concept_id = None

        for key, record in concepts.items():
            if not isinstance(record, dict):
                continue

            label = str(
                record.get("concept")
                or record.get("concept_name")
                or ""
            ).strip()

            if key == name or label.lower() == name.lower():
                mastery = record.get("mastery")
                concept_id = record.get("concept_id", key)
                break

        if mastery is None:
            # Unknown mastery: treat as not mastered, priority target.
            candidates.append({
                "concept_id": concept_id or name,
                "concept": name,
                "mastery": None,
            })
        else:
            try:
                mastery = float(mastery)
            except (TypeError, ValueError):
                mastery = None

            if mastery is None or mastery < parent_min:
                candidates.append({
                    "concept_id": concept_id or name,
                    "concept": name,
                    "mastery": mastery,
                })

    if not candidates:
        return None

    known = [c for c in candidates if c["mastery"] is not None]

    pool = known or candidates

    pool = [
        c for c in pool
        if c["mastery"] is None or c["mastery"] < parent_max
    ]

    if not pool:
        return None

    pool.sort(
        key=lambda c: (
            c["mastery"] is not None,
            c["mastery"] if c["mastery"] is not None else 0.0,
        )
    )

    return pool[0]


def should_flag_missing_prerequisite(
    quizzes_success_rates: List[float],
    prereq_all_mastered: bool,
    has_prerequisites: bool,
    wheel_triggered: bool,
    window: int,
    fail_rate: float,
) -> bool:
    """Case 3 trigger.

    Stagnation: wheel-spinning was detected, or the last ``window``
    quizzes each had a success rate below ``fail_rate``.

    Prerequisite condition: all prerequisites are already mastered
    (mastery >= PREREQ_PARENT_MIN), or there are no prerequisites at
    all AND the wheel-spinning rule fired.
    """
    prereq_ok = prereq_all_mastered or (
        not has_prerequisites and wheel_triggered
    )

    if not prereq_ok:
        return False

    if wheel_triggered:
        return True

    recent = quizzes_success_rates[-window:]

    if len(recent) < window:
        return False

    return all(rate < fail_rate for rate in recent)
