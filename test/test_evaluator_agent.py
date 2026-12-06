
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.evaluator_agent import EvaluatorAgent


def make_state(current_concept_id, weak_concepts):
    return {
        "current_concept_id": current_concept_id,
        "weak_concepts": weak_concepts,
        "graph_context": {
            "weak_concepts": weak_concepts,
        },
    }


def test_evaluator_selects_exact_bkt_concept():
    concepts = [
        {
            "concept_id": "C_001",
            "concept": "Focal plane",
            "mastery": 0.15,
        },
        {
            "concept_id": "C_002",
            "concept": "Color",
            "mastery": 0.40,
        },
    ]

    state = make_state("C_002", concepts)

    target = EvaluatorAgent._get_bkt_target_concept(state)

    assert target is not None
    assert target["concept_id"] == "C_002"
    assert target["concept"] == "Color"


def test_evaluator_does_not_select_first_concept_by_default():
    concepts = [
        {
            "concept_id": "C_001",
            "concept": "Focal plane",
            "mastery": 0.15,
        },
        {
            "concept_id": "C_002",
            "concept": "Color",
            "mastery": 0.40,
        },
    ]

    state = make_state("C_999", concepts)

    with pytest.raises(ValueError):
        EvaluatorAgent._get_bkt_target_concept(state)


def test_evaluator_rejects_missing_current_concept_id():
    concepts = [
        {
            "concept_id": "C_001",
            "concept": "Focal plane",
            "mastery": 0.15,
        }
    ]

    state = make_state(None, concepts)

    with pytest.raises(ValueError):
        EvaluatorAgent._get_bkt_target_concept(state)


def test_evaluator_rejects_empty_current_concept_id():
    concepts = [
        {
            "concept_id": "C_001",
            "concept": "Focal plane",
            "mastery": 0.15,
        }
    ]

    state = make_state("", concepts)

    with pytest.raises(ValueError):
        EvaluatorAgent._get_bkt_target_concept(state)
