
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"

from agents.evaluator_agent import EvaluatorAgent  # noqa: E402
from learner_model.bkt_updater import BKTUpdater  # noqa: E402
from learner_model.memory_repository import InMemoryLearnerStateRepository  # noqa: E402

def test_bkt_quiz_idempotency_per_question():
    # Setup
    mock_llm = MagicMock()
    bkt_updater = BKTUpdater()
    repo = InMemoryLearnerStateRepository()
    evaluator = EvaluatorAgent(llm=mock_llm, bkt_updater=bkt_updater, learner_state_repository=repo)
    
    state = {
        "session_id": "sess_123",
        "student_id": "std_123",
        "cycle": 1,
        "weak_concepts": [
            {"concept_id": "C1", "concept": "Concept 1"}
        ],
        "current_quiz": [
            {"index": 0, "concept_id": "C1", "options": [{"key": "A", "text": "T1"}]},
            {"index": 1, "concept_id": "C1", "options": [{"key": "A", "text": "T2"}]},
        ],
        "current_answer_key": {
            "items": [
                {"index": 0, "correct_option": "A", "option_explanations": {"A": "E1"}},
                {"index": 1, "correct_option": "A", "option_explanations": {"A": "E2"}},
            ]
        },
        "learner_state": {"concepts": {"C1": {"mastery": 0.5}}},
        "concept_stats": {},
        "exception_flags": []
    }
    
    # Simulate answers: both correct
    answers = ["A", "A"]
    evaluation = evaluator._grade_mcq_quiz(state, answers)
    
    # Run BKT update
    new_state = evaluator._update_bkt_quiz(state, evaluation)
    
    # Verify learner state contains the latest mastery
    # and that two updates were applied (concept C1 mastery should have moved twice)
    # Initial 0.5 -> update(0.5, 1) -> update(result, 1)
    m1 = bkt_updater.update(0.5, 1)
    m2 = bkt_updater.update(m1, 1)
    
    assert abs(new_state["learner_state"]["concepts"]["C1"]["mastery"] - m2) < 1e-5
    
    # Test Idempotency: Re-running the same evaluation should NOT change mastery further
    final_state = evaluator._update_bkt_quiz(new_state, evaluation)
    assert final_state["learner_state"]["concepts"]["C1"]["mastery"] == new_state["learner_state"]["concepts"]["C1"]["mastery"]

if __name__ == "__main__":
    pytest.main([__file__])
