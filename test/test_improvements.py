"""Unit tests of the robustness improvements.

No external service is required (fake LLM, fake repositories):

  1. deterministic stopping criterion for the single concept priority
     selected at session start;
  2. deterministic fallback of the Planner and of the Recommender;
  3. the session priority concept stays fixed across cycles;
  5. idempotent BKT update (same session/cycle/concept applied once).
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from agents.evaluator_agent import EvaluatorAgent  # noqa: E402
from agents.planner_agent import PlannerAgent  # noqa: E402
from agents.recommender_agent import RecommenderAgent  # noqa: E402
from graph.learning_graph import LearningGraph  # noqa: E402
from core.learning_policy import (  # noqa: E402
    CONTINUE_PRIORITY,
    STOP_MAX_CYCLES,
    STOP_PRIORITY_MASTERED,
    decide_next_step,
    get_mastery_threshold,
    get_max_cycles,
    select_session_priority,
)


# ============================================================
# FAKES
# ============================================================

class FailingLLM:
    """LLM that always fails (network error, quota, ...)."""

    def generate(self, system_prompt, user_prompt, **kwargs):
        raise RuntimeError("LLM unavailable")


class TamperingPlannerLLM:
    """LLM that changes the system-determined priority (integrity violation)."""

    def generate(self, system_prompt, user_prompt, **kwargs):
        return json.dumps({
            "priority_concepts": ["B", "A"],
            "primary_concept": "B",
            "learning_objective": "x",
            "pedagogical_strategy": "y",
            "selected_problems": ["P_B"],
            "justification": "z",
        })


class EvaluatorLLM:
    """LLM evaluator returning a fixed result and a 'continue' proposal."""

    def __init__(self, result="correct", next_step="continue"):
        self.result = result
        self.next_step = next_step

    def generate(self, system_prompt, user_prompt, **kwargs):
        return json.dumps({
            "result": self.result,
            "explanation": "ok",
            "feedback": "ok",
            "evidence": {},
            "next_step": self.next_step,
        })


class FakeRepository:
    """In-memory LearnerStateRepository with the same idempotency rule."""

    def __init__(self):
        self.nodes = {}
        self.writes = 0

    def update_mastery(self, student_id, concept_id, mastery_probability,
                       mastery_level, update_key=None):
        node = self.nodes.setdefault((student_id, concept_id), {})
        already = update_key is not None and node.get("key") == update_key
        if not already:
            node["mastery"] = float(mastery_probability)
            node["level"] = mastery_level
            self.writes += 1
        if update_key is not None:
            node["key"] = update_key
        return {
            "student_id": student_id,
            "concept_id": concept_id,
            "mastery_probability": node["mastery"],
            "mastery_level": node["level"],
            "already_applied": already,
        }


# ============================================================
# FIXTURES
# ============================================================

def weak_concepts(mastery_a=0.20, mastery_b=0.30):
    return [
        {
            "concept_id": "K_A", "concept": "A", "concept_en": "A",
            "mastery": mastery_a,
            "problems": [{"problem_id": "P_A", "title": "Problem A",
                          "content": "content A"}],
            "courses": [], "resources": [],
        },
        {
            "concept_id": "K_B", "concept": "B", "concept_en": "B",
            "mastery": mastery_b,
            "problems": [{"problem_id": "P_B", "title": "Problem B",
                          "content": "content B"}],
            "courses": [], "resources": [],
        },
    ]


def evaluator_state(cycle=0, learner_state=None, mastery_a=0.20,
                    mastery_b=0.30):
    concepts = weak_concepts(mastery_a, mastery_b)
    return {
        "student_id": "U_TEST",
        "session_id": "S_TEST",
        "weak_concepts": concepts,
        "graph_context": {"student_id": "U_TEST", "weak_concepts": concepts},
        "plan": {},
        "learner_state": learner_state or {},
        "current_question": "Question?",
        "evaluated_question": "Question?",
        "learner_answer": "Answer.",
        "current_concept_id": "K_A",
        "cycle": cycle,
    }


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    monkeypatch.delenv("LEARNING_MAX_CYCLES", raising=False)
    monkeypatch.delenv("LEARNING_MASTERY_THRESHOLD", raising=False)


# ============================================================
# 1. STOPPING CRITERION
# ============================================================

def test_policy_defaults():
    assert get_max_cycles() == 5
    assert get_mastery_threshold() == pytest.approx(0.80)


def test_policy_env_override_and_invalid_values(monkeypatch):
    monkeypatch.setenv("LEARNING_MAX_CYCLES", "3")
    monkeypatch.setenv("LEARNING_MASTERY_THRESHOLD", "0.9")
    assert get_max_cycles() == 3
    assert get_mastery_threshold() == pytest.approx(0.9)

    monkeypatch.setenv("LEARNING_MAX_CYCLES", "abc")
    monkeypatch.setenv("LEARNING_MASTERY_THRESHOLD", "7")
    assert get_max_cycles() == 5
    assert get_mastery_threshold() == pytest.approx(0.80)


def test_policy_selects_exactly_one_session_priority_with_tie_break():
    state = {"weak_concepts": weak_concepts(0.25, 0.25)}
    selection = select_session_priority(state)

    assert selection["session_priority_concept_id"] == "K_A"
    assert selection["session_priority_selection_reason"] == \
        "lowest_mastery_deterministic_tie_break"


def test_policy_continue_while_priority_concept_is_not_mastered():
    state = {"weak_concepts": weak_concepts(0.2, 0.3)}
    assert decide_next_step(state, 1) == ("continue", CONTINUE_PRIORITY)


def test_policy_end_when_max_cycles_reached():
    state = {"weak_concepts": weak_concepts(0.2, 0.3)}
    assert decide_next_step(state, 5) == ("end", STOP_MAX_CYCLES)


def test_policy_end_when_priority_concept_mastered_uses_runtime_bkt_state():
    state = {
        "weak_concepts": weak_concepts(0.2, 0.3),
        "session_priority_concept_id": "K_A",
        "session_priority_concept": "A",
        "learner_state": {"concepts": {
            "K_A": {"mastery": 0.85},
            "K_B": {"mastery": 0.10},
        }},
    }
    assert decide_next_step(state, 2) == ("end", STOP_PRIORITY_MASTERED)


def test_policy_ignores_other_mastered_concepts():
    state = {
        "weak_concepts": weak_concepts(0.2, 0.3),
        "session_priority_concept_id": "K_A",
        "session_priority_concept": "A",
        "learner_state": {"concepts": {
            "K_A": {"mastery": 0.20},
            "K_B": {"mastery": 0.99},
        }},
    }
    assert decide_next_step(state, 2) == ("continue", CONTINUE_PRIORITY)


def test_evaluator_ignores_llm_continue_when_max_cycles_reached():
    agent = EvaluatorAgent(EvaluatorLLM("correct", "continue"),
                           learner_state_repository=FakeRepository())

    result = agent.run(evaluator_state(cycle=4))

    assert result["cycle"] == 5
    assert result["next_step"] == "end"
    assert result["evaluation"]["llm_next_step"] == "continue"
    assert result["evaluation"]["decision_reason"] == STOP_MAX_CYCLES


def test_evaluator_continues_even_if_llm_says_end():
    agent = EvaluatorAgent(EvaluatorLLM("incorrect", "end"),
                           learner_state_repository=FakeRepository())

    result = agent.run(evaluator_state(cycle=0))

    assert result["next_step"] == "continue"
    assert result["evaluation"]["llm_next_step"] == "end"


def test_evaluator_accepts_missing_or_invalid_llm_next_step():
    agent = EvaluatorAgent(EvaluatorLLM("correct", "maybe"),
                           learner_state_repository=FakeRepository())

    result = agent.run(evaluator_state(cycle=0))

    assert result["evaluation"]["status"] == "success"
    assert result["evaluation"]["llm_next_step"] is None
    assert result["next_step"] in {"continue", "end"}


def test_router_never_crashes_on_unexpected_value():
    graph = LearningGraph.__new__(LearningGraph)  # no agent construction

    assert graph.route_after_evaluation({"next_step": "continue"}) == \
        "sync_learner_context"
    assert graph.route_after_evaluation({"next_step": "end"}) == "end"
    assert graph.route_after_evaluation({"next_step": "ask_learner"}) == \
        "learner_interaction"
    assert graph.route_after_evaluation({"next_step": "???"}) == "end"
    assert graph.route_after_evaluation({}) == "end"


# ============================================================
# 2. FALLBACKS
# ============================================================

def planner_state(learner_state=None):
    return {
        "student_id": "U_TEST",
        "weak_concepts": weak_concepts(0.20, 0.30),
        "learner_state": learner_state or {},
    }


def test_planner_fallback_when_llm_fails():
    result = PlannerAgent(FailingLLM()).run(planner_state())
    plan = result["plan"]

    assert result["error"] is None
    assert plan["status"] == "success"
    assert plan["generated_by"] == "fallback"
    assert plan["primary_concept"] == "A"
    assert plan["priority_concepts"] == ["A"]
    assert plan["selected_problems"] == ["P_A"]
    for field in ("learning_objective", "pedagogical_strategy",
                  "justification"):
        assert isinstance(plan[field], str) and plan[field]


def test_planner_fallback_when_llm_violates_integrity():
    result = PlannerAgent(TamperingPlannerLLM()).run(planner_state())
    plan = result["plan"]

    assert plan["status"] == "success"
    assert plan["generated_by"] == "fallback"
    # The system priority is kept, not the LLM's one.
    assert plan["primary_concept"] == "A"


def test_planner_fallback_on_tie_selects_one_primary_concept():
    state = planner_state()
    state["weak_concepts"] = weak_concepts(0.25, 0.25)

    result = PlannerAgent(FailingLLM()).run(state)
    plan = result["plan"]

    assert plan["generated_by"] == "fallback"
    assert result["session_priority_concept_id"] == "K_A"
    assert plan["primary_concept"] == "A"
    assert plan["priority_concepts"] == ["A"]
    assert plan["selected_problems"] == ["P_A"]


def recommender_state():
    return {
        "student_id": "U_TEST",
        "graph_context": {"weak_concepts": weak_concepts()},
        "plan": {"selected_problems": ["P_A"], "priority_concepts": ["A"]},
    }


def test_recommender_fallback_when_llm_fails():
    result = RecommenderAgent(FailingLLM()).run(recommender_state())

    assert result["error"] == "LLM unavailable"
    assert result["next_step"] == "ask_learner"
    assert len(result["recommendations"]) == 1
    item = result["recommendations"][0]
    assert item["problem_id"] == "P_A"
    assert item["problem_title"] == "Problem A"
    assert item["source"] == "fallback"
    assert item["reason"] == RecommenderAgent.DEFAULT_REASON


def test_recommender_fallback_still_refuses_unauthorised_problems():
    state = recommender_state()
    state["plan"]["selected_problems"] = ["P_UNKNOWN"]

    result = RecommenderAgent(FailingLLM()).run(state)

    assert result["recommendations"] == []
    assert result["error"] is not None


# ============================================================
# 3. MASTERED CONCEPTS EXCLUDED
# ============================================================

def test_planner_skips_concept_mastered_during_session():
    # A was the weakest (0.20) but reached 0.85 during the session.
    learner_state = {"concepts": {"K_A": {"mastery": 0.85}}}

    plan = PlannerAgent(FailingLLM()).run(planner_state(learner_state))["plan"]

    assert plan["primary_concept"] == "B"
    assert "A" not in plan["priority_concepts"]
    assert plan["selected_problems"] == ["P_B"]


def test_planner_keeps_concepts_if_all_are_mastered():
    learner_state = {"concepts": {"K_A": {"mastery": 0.90},
                                  "K_B": {"mastery": 0.85}}}

    plan = PlannerAgent(FailingLLM()).run(planner_state(learner_state))["plan"]

    assert plan["status"] == "success"
    assert plan["primary_concept"] == "B"


def test_planner_keeps_session_priority_when_another_concept_becomes_weaker():
    state = planner_state()
    state["session_priority_concept_id"] = "K_A"
    state["session_priority_concept"] = "A"
    state["learner_state"] = {"concepts": {
        "K_B": {"mastery": 0.10},
    }}

    result = PlannerAgent(FailingLLM()).run(state)
    plan = result["plan"]

    assert result["session_priority_concept_id"] == "K_A"
    assert plan["primary_concept"] == "A"
    assert plan["priority_concepts"] == ["A"]
    assert plan["selected_problems"] == ["P_A"]


def test_planner_does_not_follow_backtrack_as_a_new_priority():
    state = planner_state()
    state["session_priority_concept_id"] = "K_A"
    state["session_priority_concept"] = "A"
    state["backtrack_concept"] = {
        "concept_id": "K_B", "concept": "B", "mastery": 0.10,
    }

    plan = PlannerAgent(FailingLLM()).run(state)["plan"]

    assert plan["primary_concept"] == "A"
    assert plan["priority_concepts"] == ["A"]
    assert plan["selected_problems"] == ["P_A"]


# ============================================================
# 5. IDEMPOTENT BKT UPDATE
# ============================================================

def test_bkt_update_is_applied_once_for_same_session_cycle_concept():
    repository = FakeRepository()
    agent = EvaluatorAgent(EvaluatorLLM("correct"),
                           learner_state_repository=repository)

    first = agent.run(evaluator_state(cycle=0))
    # Replay of the same evaluation step (e.g. crash before checkpoint).
    second = agent.run(evaluator_state(cycle=0))

    first_update = first["learner_state"]["last_bkt_update"]
    second_update = second["learner_state"]["last_bkt_update"]

    assert repository.writes == 1
    assert first_update["update_key"] == "S_TEST:0:K_A"
    assert first_update["idempotent_replay"] is False
    assert second_update["idempotent_replay"] is True
    assert second_update["mastery_after"] == pytest.approx(
        first_update["mastery_after"])


def test_bkt_update_applied_again_in_next_cycle():
    repository = FakeRepository()
    agent = EvaluatorAgent(EvaluatorLLM("correct"),
                           learner_state_repository=repository)

    first = agent.run(evaluator_state(cycle=0))
    mastery_1 = first["learner_state"]["concepts"]["K_A"]["mastery"]

    second = agent.run(evaluator_state(
        cycle=1, learner_state=first["learner_state"]))
    mastery_2 = second["learner_state"]["concepts"]["K_A"]["mastery"]

    assert repository.writes == 2
    assert mastery_2 > mastery_1


def test_bkt_update_without_session_id_has_no_key():
    repository = FakeRepository()
    agent = EvaluatorAgent(EvaluatorLLM("correct"),
                           learner_state_repository=repository)

    state = evaluator_state()
    del state["session_id"]

    agent.run(state)
    agent.run(state)

    assert repository.writes == 2
