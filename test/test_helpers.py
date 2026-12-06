
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from test_adaptive_learning_e2e import (
    normalize_id,
    get_display_title,
    validate_evaluator,
)


def test_normalize_id_from_string():
    assert normalize_id(" P_001 ") == "P_001"


def test_normalize_id_from_number():
    assert normalize_id(123) == "123"


def test_normalize_id_from_problem_dictionary():
    assert normalize_id({"problem_id": "P_001"}) == "P_001"


def test_normalize_id_returns_none_for_missing_id():
    assert normalize_id(None) is None
    assert normalize_id({}) is None
    assert normalize_id("   ") is None


def test_get_display_title_prefers_original_title():
    item = {
        "title_original": "Titre original",
        "title_en": "English title",
    }

    assert get_display_title(item) == "Titre original"


def test_get_display_title_returns_none_without_title():
    assert get_display_title({}) is None
    assert get_display_title(None) is None


def test_validate_evaluator_accepts_correct_label():
    state = {
        "evaluation": {
            "label": "correct",
        }
    }

    assert validate_evaluator(state, cycle=1) == "correct"


def test_validate_evaluator_accepts_partial_label():
    state = {
        "evaluation": {
            "label": "partially_correct",
        }
    }

    assert validate_evaluator(state, cycle=1) == "partially_correct"


def test_validate_evaluator_accepts_incorrect_label():
    state = {
        "evaluation": {
            "label": "incorrect",
        }
    }

    assert validate_evaluator(state, cycle=1) == "incorrect"


def test_validate_evaluator_rejects_unknown_label():
    import pytest

    state = {
        "evaluation": {
            "label": "maybe",
        }
    }

    with pytest.raises(AssertionError):
        validate_evaluator(state, cycle=1)


def test_validate_evaluator_rejects_missing_evaluation():
    import pytest

    with pytest.raises(AssertionError):
        validate_evaluator({}, cycle=1)
