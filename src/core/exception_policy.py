import os
import logging
from typing import Any, Dict

_logger = logging.getLogger(__name__)

# Default values and bounds for exceptional case parameters (section 3.0b).
# (name) -> (default, low, high, cast); value out of bounds -> default.
_PARAM_SPECS: Dict[str, tuple] = {
    # Adaptive learning policy
    "LEARNING_MAX_CYCLES": (5, 1, 20, int),
    "LEARNING_MASTERY_THRESHOLD": (0.80, 0.5, 0.99, float),
    # Quiz
    "MCQ_QUIZ_SIZE": (5, 1, 10, int),
    "MCQ_VERIFY": (0, 0, 1, int),
    "MCQ_VERIFY_TEMPERATURE": (0.0, 0.0, 1.0, float),
    "MCQ_VERIFY_MAX_REGEN": (1, 0, 2, int),
    # Case 2: contextual slip
    "SLIP_MASTERY_MIN": (0.80, 0.5, 0.99, float),
    "SLIP_CONTEXTUAL": (0.35, 0.10, 0.49, float),
    "SLIP_MIN_CORRECT_RATIO": (0.75, 0.5, 1.0, float),
    "FAST_ANSWER_MS": (5000, 1000, 30000, int),
    "SLIP_MIN_RESPONSE_MS": (6000, 1000, 30000, int),
    # Case 3: missing prerequisite
    "PREREQ_PARENT_MIN": (0.80, 0.5, 0.99, float),
    "PREREQ_WINDOW": (2, 1, 5, int),
    "PREREQ_FAIL_RATE": (0.60, 0.3, 0.8, float),
    "PREREQ_TOP_K": (3, 1, 10, int),
    "PREREQ_CYPHER_LIMIT": (200, 50, 1000, int),
    # Case 4: wheel-spinning
    "WHEEL_MAX_OPPORTUNITIES": (10, 5, 30, int),
    "WHEEL_STREAK": (3, 2, 5, int),
    "WHEEL_MASTERY": (0.80, 0.5, 0.99, float),
    "WHEEL_WARMUP": (5, 2, 10, int),
    "WHEEL_WINDOW": (5, 3, 10, int),
    "WHEEL_MIN_GAIN": (0.02, 0.005, 0.1, float),
    "WHEEL_WINDOW_SUCCESS": (0.5, 0.2, 0.7, float),
    "BACKTRACK_PARENT_MAX": (0.95, 0.8, 0.99, float),
    "BACKTRACK_HOPS": (2, 1, 2, int),
    "QUARANTINE_CYCLES": (2, 1, 5, int),
}

# Fixed BKT constants: single source of truth shared by the policy and model.
L0 = 0.5524728645149388
T = 0.03232611464345503
G = 0.47443683621344734
S = 0.05081759797866489


def get(name: str) -> Any:
    """Read one policy parameter from the environment.

    Unknown names, unparseable values or values out of bounds fall back
    to the documented default with a warning — never an exception.
    """
    spec = _PARAM_SPECS.get(name)
    if spec is None:
        _logger.warning("Unknown exception-policy parameter: %s", name)
        return None

    default, low, high, cast = spec
    raw = os.getenv(name)

    if raw is None:
        return default

    try:
        value = cast(raw)
    except (TypeError, ValueError):
        _logger.warning(
            "Invalid value for %s: %r; using default %s.",
            name, raw, default,
        )
        return default

    if not low <= value <= high:
        _logger.warning(
            "Value %s for %s is out of bounds [%s, %s]; "
            "using default %s.",
            value, name, low, high, default,
        )
        return default

    return value


def get_slip_time_params() -> tuple[int, int]:
    """(FAST_ANSWER_MS, SLIP_MIN_RESPONSE_MS) with the coherence rule
    FAST_ANSWER_MS <= SLIP_MIN_RESPONSE_MS enforced by fallback."""
    fast = get("FAST_ANSWER_MS")
    sincere = get("SLIP_MIN_RESPONSE_MS")
    if fast > sincere:
        _logger.warning(
            "FAST_ANSWER_MS (%s) > SLIP_MIN_RESPONSE_MS (%s); "
            "using defaults.", fast, sincere,
        )
        return 5000, 6000
    return fast, sincere


def get_wheel_window_params() -> tuple[int, int]:
    """(WHEEL_WARMUP, WHEEL_WINDOW) with the coherence rules
    WHEEL_WARMUP <= WHEEL_MAX_OPPORTUNITIES and
    WHEEL_WINDOW <= WHEEL_MAX_OPPORTUNITIES enforced by fallback."""
    max_opportunities = get("WHEEL_MAX_OPPORTUNITIES")
    warmup = get("WHEEL_WARMUP")
    window = get("WHEEL_WINDOW")

    if warmup > max_opportunities:
        _logger.warning(
            "WHEEL_WARMUP (%s) > WHEEL_MAX_OPPORTUNITIES (%s); "
            "using defaults.", warmup, max_opportunities,
        )
        warmup = 5

    if window > max_opportunities:
        _logger.warning(
            "WHEEL_WINDOW (%s) > WHEEL_MAX_OPPORTUNITIES (%s); "
            "using defaults.", window, max_opportunities,
        )
        window = 5

    return warmup, window


def get_slip_contextual() -> float:
    """SLIP_CONTEXTUAL with coherence rules SLIP_CONTEXTUAL < 0.50 and
    G + SLIP_CONTEXTUAL < 1 enforced by fallback."""
    slip = get("SLIP_CONTEXTUAL")
    if slip >= 0.50 or G + slip >= 1.0:
        _logger.warning(
            "SLIP_CONTEXTUAL (%s) violates S < 0.50 or G + S < 1; "
            "using default 0.35.", slip,
        )
        return 0.35
    return slip

def load_policy() -> Dict[str, Any]:
    """Return the current policy from the single parameter registry."""
    return {name: get(name) for name in _PARAM_SPECS}

def validate_consistency() -> None:
    """Log warnings if any cross‑parameter consistency rule is violated.
    Rules (section 3.0b):
      FAST_ANSWER_MS ≤ SLIP_MIN_RESPONSE_MS
      SLIP_CONTEXTUAL < 0.50
      G + SLIP_CONTEXTUAL < 1
      WHEEL_WARMUP ≤ WHEEL_MAX_OPPORTUNITIES
      WHEEL_WINDOW ≤ WHEEL_MAX_OPPORTUNITIES
    """
    fast = get("FAST_ANSWER_MS")
    sincere = get("SLIP_MIN_RESPONSE_MS")
    slip = get("SLIP_CONTEXTUAL")
    max_opportunities = get("WHEEL_MAX_OPPORTUNITIES")
    warmup = get("WHEEL_WARMUP")
    window = get("WHEEL_WINDOW")

    if fast > sincere:
        _logger.warning(
            "FAST_ANSWER_MS (%s) > SLIP_MIN_RESPONSE_MS (%s); using defaults.",
            fast,
            sincere,
        )
    if not (slip < 0.50):
        _logger.warning(
            "SLIP_CONTEXTUAL (%s) >= 0.50; using default 0.35.", slip
        )
    if G + slip >= 1.0:
        _logger.warning(
            "G + SLIP_CONTEXTUAL (%s) >= 1; using default SLIP_CONTEXTUAL 0.35.",
            G + slip,
        )
    if warmup > max_opportunities:
        _logger.warning(
            "WHEEL_WARMUP (%s) > WHEEL_MAX_OPPORTUNITIES (%s); using defaults.",
            warmup,
            max_opportunities,
        )
    if window > max_opportunities:
        _logger.warning(
            "WHEEL_WINDOW (%s) > WHEEL_MAX_OPPORTUNITIES (%s); using defaults.",
            window,
            max_opportunities,
        )

# Load on import so other modules can simply ``from core.exception_policy import ...``
_POLICY = load_policy()
validate_consistency()
