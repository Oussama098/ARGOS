import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"
os.environ["PREREQ_CANDIDATE_STORE"] = "memory"
os.environ["RESPONSE_TRANSLATION"] = "0"

import api.main as api_main
from core import exception_cases
from core import exception_policy
from core import learning_policy
from agents.evaluator_agent import EvaluatorAgent
from agents.planner_agent import PlannerAgent
from agents.recommender_agent import RecommenderAgent
from agents.tutor_agent import TutorAgent
from graph.learning_graph import LearningGraph
from learner_model.bkt_updater import BKTUpdater
from learner_model.memory_repository import InMemoryLearnerStateRepository
from state.learning_state import LearningState


class FailingLLM:
    def generate(self, system_prompt, user_prompt, **kwargs):
        raise RuntimeError("LLM unavailable")


class NoCallLLM:
    def generate(self, *args, **kwargs):
        raise AssertionError("The LLM must not be called here.")


class FakePrerequisiteRetriever:
    def find_prerequisite_candidates(self, concept_id, **kwargs):
        return {
            "target_count": 10,
            "candidates": [
                {
                    "candidate_id": "C_HIDDEN",
                    "candidate_count": 20,
                    "shared_problems": ["P1", "P2", "P3"],
                }
            ],
        }


class RecordingBKTUpdater(BKTUpdater):
    def __init__(self):
        super().__init__()
        self.calls = []

    def update_with_details(self, mastery_before, response):
        self.calls.append((mastery_before, response))
        return super().update_with_details(mastery_before, response)


def weak_concepts():
    return [
        {
            "concept_id": "K_A",
            "concept": "A",
            "concept_en": "A",
            "mastery": 0.20,
            "prerequisites": [],
            "problems": [
                {"problem_id": "P_A", "title": "Problem A", "content": "A"}
            ],
            "courses": [],
            "resources": [],
        },
        {
            "concept_id": "K_B",
            "concept": "B",
            "concept_en": "B",
            "mastery": 0.40,
            "prerequisites": [],
            "problems": [
                {"problem_id": "P_B", "title": "Problem B", "content": "B"}
            ],
            "courses": [],
            "resources": [],
        },
    ]


def case3_state():
    return {
        "student_id": "U_TEST",
        "session_id": "S_TEST_CASE3",
        "cycle": 5,
        "current_concept_id": "C1",
        "weak_concepts": [
            {
                "concept_id": "C1",
                "concept": "Concept 1",
                "mastery": 0.2,
                "prerequisites": ["C_PRE"],
            },
            {
                "concept_id": "C_PRE",
                "concept": "Prereq 1",
                "mastery": 1.0,
                "prerequisites": [],
            },
        ],
        "learner_state": {
            "concepts": {
                "C1": {"mastery": 0.2},
                "C_PRE": {"mastery": 1.0},
            }
        },
        "quiz_history": [0.2, 0.2, 0.2],
        "concept_stats": {
            "C1": {"opportunities": 15, "history": [0] * 15}
        },
        "exception_flags": [],
        "prerequisite_suggestions": [],
    }


def test_cas3_est_actif_quand_le_retriever_est_injecte():
    retriever = FakePrerequisiteRetriever()
    graph = LearningGraph(NoCallLLM(), graph_retriever=retriever)

    assert "graph_retriever" in inspect.signature(
        LearningGraph.__init__
    ).parameters
    assert graph.evaluator.graph_retriever is retriever

    updated = graph.evaluator._process_exceptional_cases(case3_state(), 6)
    flags = [entry["flag"] for entry in updated["exception_flags"]]

    assert "MISSING_PREREQUISITE_SUSPECTED" in flags
    assert "PREREQ_SEARCH_FAILED" not in flags
    assert updated["prerequisite_suggestions"][0]["candidate_id"] == "C_HIDDEN"


def test_api_injecte_le_retriever_dans_le_graphe_en_production():
    lifespan_source = inspect.getsource(api_main.lifespan)

    assert "GraphRAGRetriever(" in lifespan_source
    assert "graph_retriever=graph_retriever" in lifespan_source
    assert "app.state.graph_retriever" in lifespan_source


def test_env_est_ignore_et_hors_du_suivi_git():
    tracked = subprocess.run(
        ["git", "ls-files", "--", ".env", ".gitignore"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env"],
        cwd=ROOT,
    )

    assert (ROOT / ".env").is_file()
    assert ".env" not in tracked
    assert ignored.returncode == 0
    assert (ROOT / ".gitignore").is_file()


def test_learning_state_contient_langue_et_questions_precedentes():
    hints = get_type_hints(LearningState)
    create_source = inspect.getsource(api_main.create_learning_session)

    assert hints["response_language"] is str
    assert hints["previous_questions"] == list[str]
    assert '"response_language": request.response_language' in create_source
    assert '"previous_questions": []' in create_source

    tutor = TutorAgent(NoCallLLM())
    assert tutor._get_response_language({}) == "en"
    assert tutor._get_previous_questions({}) == []


def test_erreur_recommender_est_preservee_par_le_repli():
    concepts = weak_concepts()
    state = {
        "student_id": "U_TEST",
        "graph_context": {"weak_concepts": concepts},
        "plan": {
            "selected_problems": ["P_A"],
            "priority_concepts": ["K_A"],
        },
    }

    result = RecommenderAgent(FailingLLM()).run(state)

    assert result["error"] == "LLM unavailable"
    assert result["next_step"] == "ask_learner"
    assert result["recommendations"][0]["source"] == "fallback"


def test_partiellement_correct_met_a_jour_le_bkt_en_question_unique():
    concepts = weak_concepts()
    state = {
        "student_id": "U_TEST",
        "session_id": "S_TEST_SINGLE",
        "cycle": 1,
        "current_concept_id": "K_A",
        "weak_concepts": concepts,
        "graph_context": {"weak_concepts": concepts},
        "learner_state": {
            "concepts": {"K_A": {"mastery": 0.2}}
        },
    }
    updater = RecordingBKTUpdater()
    evaluator = EvaluatorAgent(
        NoCallLLM(),
        bkt_updater=updater,
        learner_state_repository=InMemoryLearnerStateRepository(),
    )

    updated = evaluator._update_bkt(
        state,
        {"result": "partially_correct"},
    )

    assert updater.calls == [(0.2, 0.5)]
    last_update = updated["learner_state"]["last_bkt_update"]
    assert last_update["result"] == "partially_correct"
    assert last_update["response"] == 0.5
    assert last_update["mastery_after"] > 0.2
    assert last_update["update_key"].startswith("S_TEST_SINGLE:1:K_A")


def test_backtrack_concept_ne_remplace_pas_la_priorite_de_session():
    concepts = weak_concepts()
    state = {
        "student_id": "U_TEST",
        "session_id": "S_TEST_PLANNER",
        "cycle": 1,
        "weak_concepts": concepts,
        "graph_context": {
            "student_id": "U_TEST",
            "weak_concepts": concepts,
        },
        "learner_state": {
            "concepts": {
                "K_A": {"mastery": 0.2},
                "K_B": {"mastery": 0.4},
            }
        },
        "current_question": "Question?",
        "evaluated_question": "Question?",
        "learner_answer": "A",
        "current_concept_id": "K_A",
        "backtrack_concept": {
            "concept_id": "K_B",
            "concept": "B",
            "mastery": 0.4,
        },
    }

    result = PlannerAgent(FailingLLM()).run(state)
    plan = result["plan"]

    assert result["session_priority_concept_id"] == "K_A"
    assert plan["primary_concept"] == "A"
    assert plan["priority_concepts"] == ["A"]
    assert plan["generated_by"] == "fallback"


def test_quarantaine_expire_a_until_cycle():
    quarantined = [
        {
            "concept_id": "K_A",
            "until_cycle": 5,
        }
    ]

    assert exception_cases.is_quarantined(quarantined, "K_A", 4) is True
    assert exception_cases.is_quarantined(quarantined, "K_A", 5) is False
    assert exception_cases.expired_quarantines(quarantined, 5) == quarantined
    assert learning_policy.active_quarantine(
        {"quarantined_concepts": quarantined},
        5,
    ) == []


def test_politique_est_lue_depuis_une_source_unique(monkeypatch):
    monkeypatch.setenv("MCQ_QUIZ_SIZE", "7")
    monkeypatch.setenv("LEARNING_MAX_CYCLES", "3")
    monkeypatch.setenv("LEARNING_MASTERY_THRESHOLD", "0.9")

    assert learning_policy.get_quiz_size() == 7
    assert exception_policy.get("MCQ_QUIZ_SIZE") == 7
    assert exception_policy.load_policy()["MCQ_QUIZ_SIZE"] == 7
    assert learning_policy.get_max_cycles() == 3
    assert learning_policy.get_mastery_threshold() == 0.9
    assert exception_policy.load_policy()["LEARNING_MAX_CYCLES"] == 3
    assert BKTUpdater().G == exception_policy.G == 0.47443683621344734
    assert BKTUpdater().T == exception_policy.T == 0.03232611464345503
    assert BKTUpdater().S == exception_policy.S == 0.05081759797866489
    assert exception_policy.L0 == 0.5524728645149388


def test_mastery_absente_utilise_l0_global():
    assert (
        EvaluatorAgent._get_current_mastery({}, "C1")
        == exception_policy.L0
    )

    state = {
        "learner_state": {
            "concepts": {"C1": {"mastery": 0.73}}
        }
    }
    assert EvaluatorAgent._get_current_mastery(state, "C1") == 0.73
