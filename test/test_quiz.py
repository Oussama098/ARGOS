"""Quiz of N MCQ per cycle (Part A) — no real LLM, no Neo4j."""

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"
os.environ["RESPONSE_TRANSLATION"] = "0"

from agents.evaluator_agent import EvaluatorAgent  # noqa: E402
from agents.tutor_agent import TutorAgent  # noqa: E402
from learner_model.bkt_updater import BKTUpdater  # noqa: E402
from learner_model.memory_repository import InMemoryLearnerStateRepository  # noqa: E402

QUIZ_ANSWERS = ["B", "A", "C", "D", "A"]
QUIZ_SIZE = 5
QUIZ_OPTIONS = [{"key": k, "text": f"Option {k}"} for k in "ABCD"]
QUIZ_EXPLANATIONS = {
    "A": "Because A.", "B": "Because B.",
    "C": "Because C.", "D": "Because D.",
}


class JsonLLM:
    def __init__(self, payload):
        self.payload = payload
        self.prompts = []
        self.kwargs = []

    def generate(self, system_prompt, user_prompt, **kwargs):
        self.prompts.append(system_prompt + user_prompt)
        self.kwargs.append(kwargs)
        return json.dumps(self.payload)


class FailingLLM:
    def generate(self, *args, **kwargs):
        raise AssertionError("The LLM must not be called for quiz grading.")


def tutor_state(question_format="mcq", quiz_size=QUIZ_SIZE):
    return {
        "student_id": "U_TEST",
        "quiz_size": quiz_size,
        "question_format": question_format,
        "weak_concepts": [{
            "concept_id": "K_A", "concept": "A", "concept_en": "A",
            "mastery": 0.2,
            "problems": [{"problem_id": "P_A", "title": "t", "content": "c"}],
        }],
        "plan": {
            "priority_concepts": ["A"], "primary_concept": "A",
            "selected_problems": ["P_A"], "learning_objective": "o",
            "pedagogical_strategy": "s", "justification": "j",
        },
    }


def quiz_json(letters=None, concept="A"):
    letters = letters if letters is not None else QUIZ_ANSWERS
    return {
        "concepts": ["A"],
        "explanation": "A quick review of the concept.",
        "key_points": ["Key point one."],
        "questions": [
            {
                "question": f"Question {i + 1} about the concept?",
                "concept": concept,
                "options": {"A": f"Option A {i}", "B": f"Option B {i}",
                            "C": f"Option C {i}", "D": f"Option D {i}"},
                "correct_option": letter,
                "option_explanations": dict(QUIZ_EXPLANATIONS),
            }
            for i, letter in enumerate(letters)
        ],
    }


def quiz_evaluator_state(learner_answer, mastery=0.2):
    concepts = [{
        "concept_id": "K_A", "concept": "A", "concept_en": "A",
        "mastery": mastery,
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
        "student_id": "U_TEST", "session_id": "S", "cycle": 0,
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


def make_evaluator():
    return EvaluatorAgent(
        FailingLLM(),
        learner_state_repository=InMemoryLearnerStateRepository(),
    )


def expected_sequential_mastery(correct_flags, mastery=0.2):
    """BKTUpdater applied sequentially, one observation per question."""
    updater = BKTUpdater()
    value = mastery
    for flag in correct_flags:
        value = updater.update(value, 1.0 if flag else 0.0)
    return value


# ------------------------------------------------------------------
# Tutor: quiz generation
# ------------------------------------------------------------------

def test_tutor_quiz_produces_five_questions():
    llm = JsonLLM(quiz_json())
    out = TutorAgent(llm).run(tutor_state())

    assert out["error"] is None
    assert len(out["current_quiz"]) == QUIZ_SIZE

    for index, item in enumerate(out["current_quiz"]):
        assert item["index"] == index
        assert item["question"].startswith("Question")
        assert item["concept"] == "A"
        assert item["concept_id"] == "K_A"
        assert [o["key"] for o in item["options"]] == list("ABCD")

    items = out["current_answer_key"]["items"]
    assert [i["correct_option"] for i in items] == QUIZ_ANSWERS
    assert all(i["option_explanations"] for i in items)

    # Compatibility fields: first question.
    assert out["current_question"] == out["current_quiz"][0]["question"]
    assert out["current_options"] == out["current_quiz"][0]["options"]

    # The answer key is never exposed in the explanation.
    response = out["explanation"]["response"]
    serialized = json.dumps(response, ensure_ascii=False)
    assert "correct_option" not in serialized
    assert "option_explanations" not in serialized
    assert len(response["questions"]) == QUIZ_SIZE

    # All N questions are recorded as previously asked.
    assert len(out["previous_questions"]) == QUIZ_SIZE


def test_tutor_quiz_uses_larger_max_tokens():
    llm = JsonLLM(quiz_json())
    TutorAgent(llm).run(tutor_state())
    assert llm.kwargs[0].get("max_tokens") == TutorAgent.MCQ_QUIZ_MAX_TOKENS


def test_quiz_rejects_wrong_question_count():
    data = quiz_json()
    data["questions"] = data["questions"][:4]
    with pytest.raises(ValueError, match="exactly 5 questions"):
        TutorAgent(JsonLLM({}))._validate_mcq_quiz(
            data, QUIZ_SIZE, {"A"}, primary_concept="A"
        )


def test_quiz_rejects_duplicate_question():
    data = quiz_json()
    data["questions"][1]["question"] = data["questions"][0]["question"]
    with pytest.raises(ValueError, match="duplicate"):
        TutorAgent(JsonLLM({}))._validate_mcq_quiz(
            data, QUIZ_SIZE, {"A"}, primary_concept="A"
        )


def test_quiz_rejects_identical_question_to_previous():
    data = quiz_json()
    previous = {TutorAgent(JsonLLM({}))._normalize_question(
        data["questions"][2]["question"]
    )}
    with pytest.raises(ValueError, match="duplicate"):
        TutorAgent(JsonLLM({}))._validate_mcq_quiz(
            data, QUIZ_SIZE, {"A"}, primary_concept="A",
            previous_question_keys=previous,
        )


def test_quiz_rejects_same_letter_correct_options():
    data = quiz_json(letters=["A", "A", "A", "A", "A"])
    with pytest.raises(ValueError, match="same letter"):
        TutorAgent(JsonLLM({}))._validate_mcq_quiz(
            data, QUIZ_SIZE, {"A"}, primary_concept="A"
        )


def test_quiz_unknown_concept_replaced_by_primary():
    data = quiz_json(concept="Zzz_unknown")
    out = TutorAgent(JsonLLM({}))._validate_mcq_quiz(
        data, QUIZ_SIZE, {"A"}, primary_concept="A"
    )
    assert all(q["concept"] == "A" for q in out["questions"])


def test_quiz_size_1_keeps_single_question_behavior():
    payload = {
        "concepts": ["A"],
        "explanation": "Clouds scatter all visible wavelengths about equally.",
        "key_points": ["Mie scattering is weakly wavelength dependent."],
        "learning_check_question": "Why do clouds look white?",
        "options": {"A": "Rayleigh scattering", "B": "Mie scattering",
                    "C": "Absorption of blue light", "D": "Reflection by ice only"},
        "correct_option": "B",
        "option_explanations": {"A": "Rayleigh favours blue.", "B": "Correct.",
                                "C": "Clouds do not absorb blue.", "D": "Liquid drops too."},
    }
    llm = JsonLLM(payload)
    out = TutorAgent(llm).run(tutor_state(quiz_size=1))

    assert out["error"] is None
    assert "current_quiz" not in out or not out.get("current_quiz")
    assert out["current_answer_key"]["correct_option"] == "B"
    assert out["current_question"] == "Why do clouds look white?"


# ------------------------------------------------------------------
# Evaluator: quiz grading and BKT
# ------------------------------------------------------------------

def test_evaluator_quiz_full_score_updates_bkt_sequentially():
    evaluator = make_evaluator()
    answers = {"answers": list(QUIZ_ANSWERS), "response_time_ms": 12000}
    out = evaluator.run(quiz_evaluator_state(answers))

    ev = out["evaluation"]
    assert ev["status"] == "success"
    assert ev["grading"] == "deterministic_mcq_quiz"
    assert ev["result"] == "correct"
    assert ev["score"] == QUIZ_SIZE and ev["total"] == QUIZ_SIZE
    assert len(ev["items"]) == QUIZ_SIZE
    assert all(i["correct"] for i in ev["items"])

    # One binary observation per question, in order.
    steps = out["learner_state"]["last_bkt_update"]["steps"]
    assert len(steps) == QUIZ_SIZE
    assert [s["response"] for s in steps] == [1.0] * QUIZ_SIZE

    expected = expected_sequential_mastery([True] * QUIZ_SIZE)
    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == pytest.approx(
        expected, abs=1e-9
    )

    # concept_stats updated for the exceptional cases.
    stats = out["concept_stats"]["K_A"]
    assert stats["opportunities"] == QUIZ_SIZE
    assert stats["history"] == [1] * QUIZ_SIZE
    assert stats["correct_streak"] == QUIZ_SIZE
    assert stats["max_streak"] == QUIZ_SIZE
    assert stats["quizzes"] == 1

    assert out["cycle"] == 1


def test_evaluator_quiz_clears_stale_exception_flags():
    state = quiz_evaluator_state({"answers": QUIZ_ANSWERS})
    state["exception_flags"] = [{
        "flag": "IMPULSIVE_ANSWERING",
        "cycle": 0,
        "per_question_ms": 1,
    }]

    out = make_evaluator().run(state)

    assert out["exception_flags"] == []
    assert out["cycle"] == 1


def test_evaluator_quiz_exposes_mastery_after():
    out = make_evaluator().run(
        quiz_evaluator_state({"answers": QUIZ_ANSWERS})
    )

    bkt = out["learner_state"]["last_bkt_update"]
    mastery = out["learner_state"]["concepts"]["K_A"]["mastery"]

    assert bkt["mastery_after"] == pytest.approx(mastery)
    assert bkt["mastery_by_concept"]["K_A"] == pytest.approx(mastery)


def test_evaluator_quiz_partial_score():
    answers = {"answers": ["B", "A", "C", "D", "B"]}  # last one wrong
    out = make_evaluator().run(quiz_evaluator_state(answers))

    ev = out["evaluation"]
    assert ev["result"] == "partially_correct"
    assert ev["score"] == QUIZ_SIZE - 1

    flags = [1] * (QUIZ_SIZE - 1) + [0]
    # Case 2: the isolated final error occurs at rolling mastery 0.89
    # (>= 0.80) with no response time given, so the contextual slip
    # (0.35) applies to that single incorrect observation.
    updater = BKTUpdater()
    expected = 0.2
    for index, flag in enumerate(flags):
        slip = 0.35 if (not flag and index == QUIZ_SIZE - 1) else None
        expected = updater.update(
            expected, 1.0 if flag else 0.0, slip=slip
        )

    assert out["learner_state"]["concepts"]["K_A"]["mastery"] == pytest.approx(
        expected, abs=1e-9
    )

    slip_flags = [
        flag for flag in out.get("exception_flags") or []
        if flag.get("flag") == "CONTEXTUAL_SLIP"
    ]
    assert len(slip_flags) == 1

    stats = out["concept_stats"]["K_A"]
    assert stats["history"] == flags
    assert stats["correct_streak"] == 0
    assert stats["max_streak"] == QUIZ_SIZE - 1

    # The correct answer is revealed in the failed item feedback.
    last_item = ev["items"][-1]
    assert last_item["correct"] is False
    assert f"Correct answer: {QUIZ_ANSWERS[-1]}" in last_item["feedback"]


def test_evaluator_quiz_zero_score():
    answers = {"answers": ["A", "B", "D", "C", "B"]}
    out = make_evaluator().run(quiz_evaluator_state(answers))
    assert out["evaluation"]["result"] == "incorrect"
    assert out["evaluation"]["score"] == 0


def test_evaluator_quiz_accepts_compact_string():
    out = make_evaluator().run(
        quiz_evaluator_state(",".join(QUIZ_ANSWERS))
    )
    assert out["evaluation"]["score"] == QUIZ_SIZE


def test_evaluator_quiz_rejects_wrong_number_of_answers():
    out = make_evaluator().run(
        quiz_evaluator_state({"answers": ["B", "A", "C", "D"]})
    )
    assert out["evaluation"]["result"] == "unknown"
    assert "last_bkt_update" not in out["learner_state"]


def test_evaluator_quiz_rejects_invalid_letter():
    out = make_evaluator().run(
        quiz_evaluator_state({"answers": ["B", "A", "C", "D", "Z"]})
    )
    assert out["evaluation"]["result"] == "unknown"
    assert "last_bkt_update" not in out["learner_state"]


def test_evaluator_quiz_idempotent_replay():
    repository = InMemoryLearnerStateRepository()
    evaluator = EvaluatorAgent(FailingLLM(), learner_state_repository=repository)

    answers = {"answers": list(QUIZ_ANSWERS)}

    first = evaluator.run(quiz_evaluator_state(answers))
    first_mastery = first["learner_state"]["concepts"]["K_A"]["mastery"]
    first_writes = repository.writes

    # Replay the same evaluation (same session, same cycle): the graph
    # resumes from the pre-quiz checkpoint, so concept_stats is empty.
    second = evaluator.run(quiz_evaluator_state(answers))
    second_mastery = second["learner_state"]["concepts"]["K_A"]["mastery"]

    # Neo4j/memory is the source of truth: no double update.
    assert second_mastery == pytest.approx(first_mastery, abs=1e-12)
    assert repository.writes == first_writes

    # Statistics are not counted twice on a replay.
    assert second["concept_stats"].get("K_A") is None


# ------------------------------------------------------------------
# API
# ------------------------------------------------------------------

def quiz_snapshot():
    state = quiz_evaluator_state("")
    return SimpleNamespace(
        values=state,
        tasks=(SimpleNamespace(interrupts=("q",)),),
        next=("learner_interaction",),
        config={"configurable": {"checkpoint_id": "cp"}},
    )


class FakeEventStore:
    def payload_hash(self, event):
        return "hash"

    def claim(self, event_id, session_id, payload_hash):
        return None

    def lock_session(self, session_id):
        return nullcontext()

    def complete(self, event_id, response):
        pass

    def fail(self, event_id, checkpoint_id=None, error=None):
        pass


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import api.main as main

    calls = []
    snapshot = quiz_snapshot()
    main.app.state.learning_app = SimpleNamespace(
        get_state=lambda config: snapshot,
        invoke=lambda command, config: calls.append(command.resume),
    )
    main.app.state.event_store = FakeEventStore()
    test_client = TestClient(main.app)
    test_client.calls = calls
    return test_client


def test_api_returns_quiz_without_answers(client):
    body = client.get("/api/v1/learning-sessions/S").json()
    assert body["quiz_size"] == QUIZ_SIZE
    assert len(body["quiz"]) == QUIZ_SIZE
    serialized = json.dumps(body, ensure_ascii=False)
    assert "correct_option" not in serialized
    assert "option_explanations" not in serialized
    assert body["exception_flags"] == []
    assert body["quarantined_concepts"] == []


def test_api_rejects_wrong_number_of_answers_with_422(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answers": ["B", "A", "C", "D"]},
    )
    assert response.status_code == 422
    assert client.calls == []


def test_api_rejects_invalid_letter_with_422(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answers": ["B", "A", "C", "D", "Z"]},
    )
    assert response.status_code == 422
    assert client.calls == []


def test_api_rejects_answer_and_answers_together(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answer": "B", "answers": ["B", "A", "C", "D", "A"]},
    )
    assert response.status_code == 422
    assert client.calls == []


def test_api_accepts_answers_list(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answers": QUIZ_ANSWERS, "response_time_ms": 12000},
    )
    assert response.status_code == 200
    assert client.calls == [{
        "answers": QUIZ_ANSWERS,
        "response_time_ms": 12000,
    }]


def test_api_accepts_compact_comma_string(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answer": "B,A,C,D,A"},
    )
    assert response.status_code == 200
    assert client.calls == [{
        "answers": QUIZ_ANSWERS,
        "response_time_ms": None,
    }]


def test_api_accepts_compact_continuous_string(client):
    response = client.post(
        "/api/v1/learning-sessions/S/responses",
        json={"answer": "BACDA"},
    )
    assert response.status_code == 200
    assert client.calls == [{
        "answers": QUIZ_ANSWERS,
        "response_time_ms": None,
    }]


def test_event_with_answers_and_cycle_returns_200(client):
    event = {
        "event_id": "evt-quiz-1",
        "event_type": "question_answered",
        "session_id": "S",
        "student_id": "U_TEST",
        "payload": {"answers": QUIZ_ANSWERS, "cycle": 0},
    }
    response = client.post("/api/v1/events", json=event)
    assert response.status_code == 200
    assert client.calls == [{
        "answers": QUIZ_ANSWERS,
        "response_time_ms": None,
    }]


def test_event_with_answer_and_answers_is_422(client):
    event = {
        "event_id": "evt-quiz-2",
        "event_type": "question_answered",
        "session_id": "S",
        "student_id": "U_TEST",
        "payload": {"answer": "B", "answers": QUIZ_ANSWERS, "cycle": 0},
    }
    response = client.post("/api/v1/events", json=event)
    assert response.status_code == 422
    assert client.calls == []
