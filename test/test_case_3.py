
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

def test_case_3_trigger_missing_prerequisite():
    # Setup
    mock_llm = MagicMock()
    bkt_updater = BKTUpdater()
    repo = InMemoryLearnerStateRepository()
    
    # Mock GraphRetriever to return candidates
    mock_retriever = MagicMock()
    mock_retriever.find_prerequisite_candidates.return_value = {
        "target_count": 10,
        "candidates": [
            {"candidate_id": "C_HIDDEN", "candidate_count": 20, "shared_problems": ["P1", "P2", "P3"]}
        ]
    }
    
    evaluator = EvaluatorAgent(
        llm=mock_llm, 
        bkt_updater=bkt_updater, 
        learner_state_repository=repo, 
        graph_retriever=mock_retriever
    )
    
    # Scenario: Concept C1, Prerequisite C_PRE is mastered (1.0)
    # Learner is failing consistently (Case 3 standalone trigger)
    state = {
        "session_id": "sess_case3",
        "cycle": 5,
        "student_id": "std_1",
        "current_concept_id": "C1",
        "weak_concepts": [
            {"concept_id": "C1", "concept": "Concept 1", "prerequisites": ["C_PRE"]},
            {"concept_id": "C_PRE", "concept": "Prereq 1", "mastery": 1.0}
        ],
        "learner_state": {
            "concepts": {
                "C1": {"mastery": 0.2},
                "C_PRE": {"mastery": 1.0}
            }
        },
        "quiz_history": [0.2, 0.2, 0.2], # Consistently below PREREQ_FAIL_RATE (0.6)
        "concept_stats": {
            "C1": {"opportunities": 15, "history": [0]*15}
        },
        "exception_flags": [],
        "prerequisite_suggestions": []
    }
    
    # We simulate the end of a cycle where an evaluation occurred
    evaluation = {
        "grading": "deterministic_mcq_quiz",
        "score": 1,
        "total": 5,
        "items": [
            {"index": 0, "concept_id": "C1", "correct": False}
        ]
    }
    
    # Trigger the logic manually to check Case 3
    # In real flow, run() -> _update_bkt_quiz -> _process_exceptional_cases
    # Let's test the specific method
    updated_state = evaluator._process_exceptional_cases(state, 6)
    
    # Check if MISSING_PREREQUISITE_SUSPECTED is in flags
    flags = [f["flag"] for f in updated_state["exception_flags"]]
    assert "MISSING_PREREQUISITE_SUSPECTED" in flags
    
    # Check if candidates were found and added to suggestions
    assert len(updated_state["prerequisite_suggestions"]) > 0
    assert updated_state["prerequisite_suggestions"][0]["candidate_id"] == "C_HIDDEN"

if __name__ == "__main__":
    pytest.main([__file__])
