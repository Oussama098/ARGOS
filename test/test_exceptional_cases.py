"""Exceptional cases 2, 3, 4 (Part B) — no real LLM, no Neo4j."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"
os.environ["RESPONSE_TRANSLATION"] = "0"

from core import exception_cases  # noqa: E402
from core import exception_policy  # noqa: E402
from retrieval import graphrag_refd  # noqa: E402
from agents.evaluator_agent import EvaluatorAgent  # noqa: E402
from agents.planner_agent import PlannerAgent  # noqa: E402
from agents.tutor_agent import TutorAgent  # noqa: E402
from learner_model.bkt_updater import BKTUpdater  # noqa: E402
from learner_model.candidate_repository import (  # noqa: E402
    InMemoryCandidatePrerequisiteStore,
)
from learner_model.memory_repository import (  # noqa: E402
    InMemoryLearnerStateRepository,
)

QUIZ_ANSWERS = ["B", "A", "C", "D", "A"]
QUIZ_SIZE = 5
QUIZ_OPTIONS = [{"key": k, "text": f"Option {k}"} for k in "ABCD"]
QUIZ_EXPLANATIONS = {
    "A": "Because A.", "B": "Because B.",
    "C": "Because C.", "D": "Because D.",
}


class FailingLLM:
    def generate(self, *args, **kwargs):
        raise AssertionError("The LLM must not be called here.")


class JsonLLM:
    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def generate(self, system_prompt, user_prompt, **kwargs):
        self.prompts.append(system_prompt + user_prompt)
        return json.dumps(self.payload)


def quiz_state(learner_answer, mastery=0.9, cycle=0):
    concepts = [{
        "concept_id": "K_A", "concept": "A", "concept_en": "A",
        "mastery": mastery,
        "prerequisites": [],
        "problems": [{"problem_id": "P_A", "title": "t", "content": "c"}],
    }]
    quiz = [
        {
            "index": i,
            "question": f"Question {i + 1} about the concept?",
            "concept": "A",
            "concept_id": "K_A",
            "options": [dict(o) for o in QUIZ_OPTIONS],
        }
        for i in range(QUIZ_SIZE)
    ]
    items = [
        {
            "index": i,
            "correct_option": letter,
            "option_explanations": dict(QUIZ_EXPLANATIONS),
        }
        for i, letter in enumerate(QUIZ_ANSWERS)
    ]
    return {
        "student_id": "U_TEST", "session_id": "S", "cycle": cycle,
        "weak_concepts": concepts,
        "graph_context": {"student_id": "U_TEST", "weak_concepts": concepts},
        "learner_state": {}, "plan": {},
        "current_question": quiz[0]["question"],
        "evaluated_question": quiz[0]["question"],
        "learner_answer": learner_answer,
        "current_concept_id": "K_A",
        "question_format": "mcq", "quiz_size": QUIZ_SIZE,
        "current_options": quiz[0]["options"],
        "current_quiz": quiz,
        "current_answer_key": {"items": items},
    }


def make_evaluator(graph_retriever=None):
    return EvaluatorAgent(
        FailingLLM(),
        learner_state_repository=InMemoryLearnerStateRepository(),
        graph_retriever=graph_retriever,
    )


def sequential_mastery(responses, mastery=0.9):
    updater = BKTUpdater()
    value = mastery
    for response, slip in responses:
        value = updater.update(value, response, slip=slip)
    return value


def flags_of(state, name):
    return [
        flag for flag in state.get("exception_flags") or []
        if flag.get("flag") == name
    ]


# ------------------------------------------------------------------
# Case 2: pure decision helpers
# ------------------------------------------------------------------

def test_classify_response_time_zones():
    assert exception_cases.classify_response_time(
        None, 5000, 6000
    ) == "unknown"
    assert exception_cases.classify_response_time(
        2000, 5000, 6000
    ) == "impulsive"
    assert exception_cases.classify_response_time(
        6000, 5000, 6000
    ) == "sincere"
    assert exception_cases.classify_response_time(
        5500, 5000, 6000
    ) == "neutral"


def test_isolated_error_conditions():
    assert exception_cases.is_isolated_error(0.8, [0], 0.75)
    assert exception_cases.is_isolated_error(None, [0, 1, 1], 0.75)
    assert not exception_cases.is_isolated_error(0.4, [1], 0.75)
    assert not exception_cases.is_isolated_error(0.0, [0, 0, 0], 0.75)


def test_slip_decision_matrix():
    def decide(is_correct, mastery, isolated, time_class):
        return exception_cases.slip_decision(
            mastery=mastery,
            response=0.0,
            is_correct=is_correct,
            mastery_min=0.80,
            slip_contextual=0.35,
            isolated_error=isolated,
            time_class=time_class,
        )

    assert decide(False, 0.9, True, "sincere") == 0.35
    assert decide(False, 0.9, True, "unknown") == 0.35
    assert decide(True, 0.9, True, "sincere") is None
    assert decide(False, 0.4, True, "sincere") is None
    assert decide(False, 0.9, False, "sincere") is None
    assert decide(False, 0.9, True, "impulsive") is None
    assert decide(False, 0.9, True, "neutral") is None


# ------------------------------------------------------------------
# Case 2: integration in the quiz BKT update
# ------------------------------------------------------------------

def test_case2_contextual_slip_applied_and_flagged():
    # 4/5 correct (isolated error on question 1), sincere timing.
    evaluator = make_evaluator()
    out = evaluator.run(quiz_state(
        {"answers": ["A", "A", "C", "D", "A"],
         "response_time_ms": 60000},
        mastery=0.9,
    ))

    assert out["error"] is None

    slip_flags = flags_of(out, "CONTEXTUAL_SLIP")
    assert len(slip_flags) == 1
    assert slip_flags[0]["slip"] == 0.35
    assert slip_flags[0]["concept_id"] == "K_A"

    assert not flags_of(out, "IMPULSIVE_ANSWERING")

    expected = sequential_mastery(
        [(0.0, 0.35), (1.0, None), (1.0, None),
         (1.0, None), (1.0, None)]
    )

    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == (
        pytest.approx(expected, abs=1e-9)
    )

    # No-slip chain must differ (the slip actually changed the result).
    plain = sequential_mastery(
        [(0.0, None), (1.0, None), (1.0, None),
         (1.0, None), (1.0, None)]
    )

    assert expected != pytest.approx(plain, abs=1e-9)

    steps = out["learner_state"]["last_bkt_update"]["steps"]
    assert steps[0]["slip_used"] == 0.35


def test_case2_impulsive_answer_blocks_slip():
    evaluator = make_evaluator()
    out = evaluator.run(quiz_state(
        {"answers": ["A", "A", "C", "D", "A"],
         "response_time_ms": 10000},  # 2000 ms per question
        mastery=0.9,
    ))

    impulsive = flags_of(out, "IMPULSIVE_ANSWERING")
    assert len(impulsive) == 1
    assert impulsive[0]["per_question_ms"] == 2000
    assert impulsive[0]["response_time_ms"] == 10000
    assert impulsive[0]["quiz_size"] == QUIZ_SIZE
    assert not flags_of(out, "CONTEXTUAL_SLIP")

    expected = sequential_mastery(
        [(0.0, None), (1.0, None), (1.0, None),
         (1.0, None), (1.0, None)]
    )

    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == (
        pytest.approx(expected, abs=1e-9)
    )


def test_case2_neutral_zone_no_slip_no_flag():
    evaluator = make_evaluator()
    out = evaluator.run(quiz_state(
        {"answers": ["A", "A", "C", "D", "A"],
         "response_time_ms": 27500},  # 5500 ms per question
        mastery=0.9,
    ))

    assert not flags_of(out, "IMPULSIVE_ANSWERING")
    assert not flags_of(out, "CONTEXTUAL_SLIP")

    expected = sequential_mastery(
        [(0.0, None), (1.0, None), (1.0, None),
         (1.0, None), (1.0, None)]
    )

    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == (
        pytest.approx(expected, abs=1e-9)
    )


def test_case2_low_mastery_never_slips():
    evaluator = make_evaluator()
    out = evaluator.run(quiz_state(
        {"answers": ["A", "A", "C", "D", "A"],
         "response_time_ms": 60000},
        mastery=0.4,
    ))

    assert not flags_of(out, "CONTEXTUAL_SLIP")

    expected = sequential_mastery(
        [(0.0, None), (1.0, None), (1.0, None),
         (1.0, None), (1.0, None)],
        mastery=0.4,
    )

    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == (
        pytest.approx(expected, abs=1e-9)
    )


def test_case2_slip_above_limit_rejected():
    updater = BKTUpdater()

    with pytest.raises(ValueError):
        updater.update_with_details(0.9, 0.0, slip=0.6)


def test_case2_policy_env_fallback(monkeypatch):
    monkeypatch.setenv("SLIP_CONTEXTUAL", "0.60")
    monkeypatch.setenv("SLIP_MASTERY_MIN", "5")
    monkeypatch.setenv("FAST_ANSWER_MS", "40000")

    assert exception_policy.get_slip_contextual() == 0.35
    assert exception_policy.get("SLIP_MASTERY_MIN") == 0.80
    assert exception_policy.get_slip_time_params() == (5000, 6000)


# ------------------------------------------------------------------
# Case 4: wheel-spinning detection (pure)
# ------------------------------------------------------------------

def base_stats():
    return {
        "opportunities": 0,
        "correct_streak": 0,
        "max_streak": 0,
        "history": [],
        "mastery_history": [],
        "quizzes": 0,
    }


def test_wheel_canonical_rule():
    stats = base_stats()
    stats["opportunities"] = 12
    stats["max_streak"] = 2
    stats["history"] = [1, 0] * 6
    stats["mastery_history"] = [0.3] * 12

    detection = exception_cases.detect_wheel_spinning(
        stats, 0.3,
        max_opportunities=10, streak=3, mastery_threshold=0.8,
        warmup=5, window=5, min_gain=0.02, window_success=0.5,
    )

    assert detection is not None
    assert detection["rule"] == "canonical"


def test_wheel_canonical_blocked_by_streak_or_mastery():
    stats = base_stats()
    stats["opportunities"] = 12
    # A streak of 3 successes blocks the canonical rule, but the
    # stagnating tail keeps the EARLY rule relevant (by design).
    stats["max_streak"] = 3
    stats["history"] = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    stats["mastery_history"] = [0.30] * 12

    detection = exception_cases.detect_wheel_spinning(
        stats, 0.3,
        max_opportunities=10, streak=3, mastery_threshold=0.8,
        warmup=5, window=5, min_gain=0.02, window_success=0.5,
    )

    assert detection is not None
    assert detection["rule"] == "early"

    # High mastery blocks every rule.
    assert exception_cases.detect_wheel_spinning(
        stats, 0.95,
        max_opportunities=10, streak=3, mastery_threshold=0.8,
        warmup=5, window=5, min_gain=0.02, window_success=0.5,
    ) is None


def test_wheel_early_rule():
    stats = base_stats()
    stats["opportunities"] = 6
    stats["max_streak"] = 1
    stats["history"] = [1, 0, 0, 1, 0, 0]
    stats["mastery_history"] = [0.30, 0.30, 0.31, 0.30, 0.30, 0.30]

    detection = exception_cases.detect_wheel_spinning(
        stats, 0.30,
        max_opportunities=10, streak=3, mastery_threshold=0.8,
        warmup=5, window=5, min_gain=0.02, window_success=0.5,
    )

    assert detection is not None
    assert detection["rule"] == "early"
    # last 5 observations: [0, 0, 1, 0, 0]
    assert detection["window_success_rate"] == pytest.approx(0.2)


def test_healthy_progress_never_triggers():
    stats = base_stats()
    stats["opportunities"] = 12
    stats["max_streak"] = 2
    stats["history"] = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    stats["mastery_history"] = [
        0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.79, 0.83,
    ]

    assert exception_cases.detect_wheel_spinning(
        stats, 0.83,
        max_opportunities=10, streak=3, mastery_threshold=0.8,
        warmup=5, window=5, min_gain=0.02, window_success=0.5,
    ) is None


# ------------------------------------------------------------------
# Case 4: quarantine lifecycle (integration)
# ------------------------------------------------------------------

def exception_state(stats, mastery=0.3, cycle=3, prereqs=None,
                    parent_mastery=None, quarantined=None):
    concepts = [{
        "concept_id": "K_A", "concept": "A",
        "mastery": mastery,
        "prerequisites": prereqs or [],
    }]
    learner_concepts = {
        "K_A": {"concept_id": "K_A", "concept": "A",
                "mastery": mastery},
    }

    if parent_mastery is not None:
        learner_concepts["K_B"] = {
            "concept_id": "K_B", "concept": "B",
            "mastery": parent_mastery,
        }

    return {
        "student_id": "U_TEST", "session_id": "S", "cycle": cycle,
        "weak_concepts": concepts,
        "learner_state": {"concepts": learner_concepts},
        "concept_stats": {"K_A": stats},
        "quiz_history": [0.4, 0.4],
        "quarantined_concepts": quarantined or [],
    }


def quarantined_stats():
    stats = base_stats()
    stats["opportunities"] = 12
    stats["max_streak"] = 2
    stats["history"] = [1, 0] * 6
    stats["mastery_history"] = [0.3] * 12
    return stats


def test_case4_quarantine_and_backtrack():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            quarantined_stats(),
            prereqs=["B"], parent_mastery=0.4,
        ),
        completed_cycle=4,
    )

    entries = out["quarantined_concepts"]
    assert len(entries) == 1
    assert entries[0]["concept_id"] == "K_A"
    assert entries[0]["until_cycle"] == 6  # 4 + QUARANTINE_CYCLES(2)
    assert entries[0]["rule"] == "canonical"

    assert len(flags_of(out, "QUARANTINED_STAGNATION")) == 1
    assert len(flags_of(out, "BACKTRACKED_TO_PREREQUISITE")) == 1
    assert out["backtrack_concept"]["concept"] == "B"
    assert out["remediation_mode"] is None


def test_case4_no_prerequisite_means_case3():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(quarantined_stats(), prereqs=[]),
        completed_cycle=4,
    )

    assert len(flags_of(out, "QUARANTINED_STAGNATION")) == 1
    assert len(flags_of(out, "MISSING_PREREQUISITE_SUSPECTED")) == 1
    # graph_retriever=None -> graceful fallback flag
    assert len(flags_of(out, "PREREQ_SEARCH_FAILED")) == 1
    assert len(flags_of(out, "BACKTRACKED_TO_PREREQUISITE")) == 0


def test_case4_all_prerequisites_mastered_means_case3():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            quarantined_stats(),
            prereqs=["B"], parent_mastery=0.9,
        ),
        completed_cycle=4,
    )

    assert len(flags_of(out, "QUARANTINED_STAGNATION")) == 1
    assert len(flags_of(out, "MISSING_PREREQUISITE_SUSPECTED")) == 1
    assert len(flags_of(out, "BACKTRACKED_TO_PREREQUISITE")) == 0


def test_quarantine_already_active_not_duplicated():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            quarantined_stats(),
            quarantined=[{
                "concept_id": "K_A", "until_cycle": 6,
                "rule": "canonical", "cycle": 3,
            }],
        ),
        completed_cycle=4,
    )

    assert len(out["quarantined_concepts"]) == 1


def test_quarantine_expiry_triggers_worked_example():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            quarantined_stats(),
            quarantined=[{
                "concept_id": "K_A", "until_cycle": 3,
                "rule": "canonical", "cycle": 2,
            }],
        ),
        completed_cycle=4,
    )

    assert out["quarantined_concepts"] == []
    assert out["remediation_mode"] == "worked_example"
    assert len(flags_of(out, "QUARANTINE_RELEASED")) == 1


# ------------------------------------------------------------------
# Case 3: missing prerequisite
# ------------------------------------------------------------------

def failing_stats():
    stats = base_stats()
    stats["opportunities"] = 2
    stats["max_streak"] = 1
    stats["history"] = [1, 0]
    stats["mastery_history"] = [0.45, 0.5]
    return stats


def test_case3_standalone_stagnation_flags():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            failing_stats(),
            mastery=0.5,
            prereqs=["B"], parent_mastery=0.9,
        ),
        completed_cycle=3,
    )

    # opportunities=2: no wheel-spinning detection...
    assert len(flags_of(out, "QUARANTINED_STAGNATION")) == 0
    # ...but two failing quizzes with all prerequisites mastered.
    assert len(flags_of(out, "MISSING_PREREQUISITE_SUSPECTED")) == 1
    assert len(flags_of(out, "PREREQ_SEARCH_FAILED")) == 1


def test_case3_requires_window_of_failing_quizzes():
    evaluator = make_evaluator()
    state = exception_state(
        failing_stats(),
        mastery=0.5,
        prereqs=["B"], parent_mastery=0.9,
    )
    state["quiz_history"] = [0.8]  # one good quiz: no suspicion

    out = evaluator._process_exceptional_cases(
        state, completed_cycle=2,
    )

    assert len(flags_of(out, "MISSING_PREREQUISITE_SUSPECTED")) == 0


def test_case3_not_triggered_without_prereq_condition():
    evaluator = make_evaluator()
    out = evaluator._process_exceptional_cases(
        exception_state(
            failing_stats(),
            mastery=0.5,
            prereqs=["B"], parent_mastery=0.3,
        ),
        completed_cycle=3,
    )

    # The unmastered parent B (0.3) explains the struggle: no case 3.
    assert len(flags_of(out, "MISSING_PREREQUISITE_SUSPECTED")) == 0


def test_case3_candidates_via_fake_retriever():
    class FakeRetriever:
        def find_prerequisite_candidates(self, concept_id, limit=200):
            return {
                "target_count": 3,
                "candidates": [
                    {"candidate_id": "K_X",
                     "shared_problems": ["p1", "p2"],
                     "candidate_count": 4},
                    {"candidate_id": "K_Y",
                     "shared_problems": ["p3"],
                     "candidate_count": 1},
                ],
            }

    evaluator = make_evaluator(graph_retriever=FakeRetriever())
    out = evaluator._process_exceptional_cases(
        exception_state(quarantined_stats(), prereqs=[]),
        completed_cycle=4,
    )

    suggestions = out["prerequisite_suggestions"]
    assert len(suggestions) == 1  # K_Y has a non-positive RefD

    best = suggestions[0]
    # refd(X) = 2/3 - 2/4 = 1/6 > 0; refd(Y) = 1/3 - 1/1 < 0
    assert best["candidate_id"] == "K_X"
    assert best["refd"] == pytest.approx(2 / 3 - 2 / 4, abs=1e-9)


# ------------------------------------------------------------------
# Case 3: RefD scoring (pure) and human-curation store
# ------------------------------------------------------------------

def test_refd_score_asymmetry():
    score = graphrag_refd.refd_score(
        problems_c={"p1", "p2", "p3"},
        problems_x={"p1", "p2", "p9", "p10"},
        shared_problems={"p1", "p2"},
    )

    assert score == pytest.approx(2 / 3 - 2 / 4)


def test_refd_score_from_counts():
    assert graphrag_refd.refd_score_from_counts(2, 3, 4) == (
        pytest.approx(2 / 3 - 2 / 4)
    )
    assert graphrag_refd.refd_score_from_counts(0, 0, 4) == 0.0


def test_rank_candidates_orders_by_refd():
    ranked = graphrag_refd.rank_candidates(
        "C",
        {
            "C": {"p1", "p2", "p3"},
            "X": {"p1", "p2", "p9", "p10"},
            "Y": {"p3"},
        },
        top_k=2,
    )

    # Y has a negative RefD (1/3 - 1/1 < 0): it is not a prerequisite.
    assert [c["candidate_id"] for c in ranked] == ["X"]

    ranked_all = graphrag_refd.rank_candidates(
        "C",
        {
            "C": {"p1", "p2", "p3"},
            "X": {"p1", "p2", "p9", "p10"},
            "Z": {"p1", "p3", "p11", "p12"},
        },
        top_k=2,
    )

    assert [c["candidate_id"] for c in ranked_all] == ["X", "Z"]


def test_candidate_store_memory_roundtrip():
    store = InMemoryCandidatePrerequisiteStore().setup()

    store.add(
        student_id="U_TEST", concept_id="K_A",
        candidate_id="K_X", refd=0.2, cooccurrence=5,
    )

    pending = store.pending()

    assert len(pending) == 1
    assert pending[0]["status"] == "pending"
    assert pending[0]["candidate_id"] == "K_X"
    assert pending[0]["refd"] == pytest.approx(0.2)


# ------------------------------------------------------------------
# Planner exclusion + tutor remediation
# ------------------------------------------------------------------

def test_planner_excludes_quarantined_concepts():
    concepts = [
        {"concept_id": "K_A", "concept_name": "A", "mastery": 0.2},
        {"concept_id": "K_B", "concept_name": "B", "mastery": 0.4},
    ]

    active = PlannerAgent._active_concepts(
        concepts,
        quarantined_concepts=[{
            "concept_id": "K_A", "until_cycle": 5,
        }],
    )

    assert [c["concept_id"] for c in active] == ["K_B"]


def test_planner_keeps_session_priority_even_if_quarantined():
    concepts = [
        {"concept_id": "K_A", "concept_name": "A", "mastery": 0.2},
        {"concept_id": "K_B", "concept_name": "B", "mastery": 0.4},
    ]

    active = PlannerAgent._active_concepts(
        concepts,
        quarantined_concepts=[{
            "concept_id": "K_A", "until_cycle": 5,
        }],
        session_priority_concept_id="K_A",
    )

    assert [c["concept_id"] for c in active] == ["K_A", "K_B"]


def test_planner_falls_back_when_all_quarantined():
    concepts = [
        {"concept_id": "K_A", "concept_name": "A", "mastery": 0.2},
    ]

    active = PlannerAgent._active_concepts(
        concepts,
        quarantined_concepts=[{
            "concept_id": "K_A", "until_cycle": 5,
        }],
    )

    assert [c["concept_id"] for c in active] == ["K_A"]


def tutor_payload(concept="A"):
    return {
        "concepts": [concept],
        "explanation": "A quick review of the concept.",
        "key_points": ["Key point one."],
        "questions": [
            {
                "question": f"Question {i + 1} about the concept?",
                "concept": concept,
                "options": {"A": f"Option A {i}", "B": f"Option B {i}",
                            "C": f"Option C {i}", "D": f"Option D {i}"},
                "correct_option": "A",
                "option_explanations": dict(QUIZ_EXPLANATIONS),
            }
            for i in range(QUIZ_SIZE)
        ],
    }


def tutor_state(remediation=None):
    return {
        "student_id": "U_TEST",
        "quiz_size": QUIZ_SIZE,
        "question_format": "mcq",
        "remediation_mode": remediation,
        "weak_concepts": [{
            "concept_id": "K_A", "concept": "A", "concept_en": "A",
            "mastery": 0.2,
            "problems": [{"problem_id": "P_A", "title": "t",
                          "content": "c"}],
        }],
        "plan": {
            "priority_concepts": ["A"], "primary_concept": "A",
            "selected_problems": ["P_A"], "learning_objective": "o",
            "pedagogical_strategy": "s", "justification": "j",
        },
    }


def test_tutor_worked_example_instruction():
    llm = JsonLLM(tutor_payload())
    TutorAgent(llm).run(tutor_state(remediation="worked_example"))

    assert "WORKED-EXAMPLE MODE" in llm.prompts[0]


def test_tutor_no_worked_example_by_default():
    llm = JsonLLM(tutor_payload())
    TutorAgent(llm).run(tutor_state(remediation=None))

    assert "WORKED-EXAMPLE MODE" not in llm.prompts[0]


# ------------------------------------------------------------------
# End-to-end: quiz run triggers the exceptional-case pipeline
# ------------------------------------------------------------------

def test_quiz_run_without_stats_is_unchanged():
    evaluator = make_evaluator()
    out = evaluator.run(quiz_state(
        {"answers": QUIZ_ANSWERS, "response_time_ms": 60000},
        mastery=0.9,
    ))

    assert out["error"] is None
    assert out["quarantined_concepts"] == []
    assert out["exception_flags"] == []
    assert out["quiz_history"] == [1.0]


def test_quiz_run_with_stagnating_concept_quarantines_it():
    evaluator = make_evaluator()
    state = quiz_state(
        {"answers": ["A", "A", "B", "B", "B"],
         "response_time_ms": 60000},
        mastery=0.05,
        cycle=3,
    )

    state["concept_stats"] = {
        "K_A": quarantined_stats(),
    }

    out = evaluator.run(state)

    assert len(out["quarantined_concepts"]) == 1
    assert out["quarantined_concepts"][0]["until_cycle"] == 6
    assert len(flags_of(out, "QUARANTINED_STAGNATION")) == 1
