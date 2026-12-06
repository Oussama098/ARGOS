"""Multiple-choice question mode (no LLM, no database)."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"
os.environ["RESPONSE_TRANSLATION"] = "0"

from agents.evaluator_agent import EvaluatorAgent  # noqa: E402
from agents.tutor_agent import TutorAgent  # noqa: E402
from learner_model.memory_repository import InMemoryLearnerStateRepository  # noqa: E402
from reactive.utils import normalize_mcq_answer  # noqa: E402

OPTIONS = [{"key": k, "text": f"Option {k}"} for k in "ABCD"]

MCQ_JSON = {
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


class JsonLLM:
    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def generate(self, system_prompt, user_prompt, **kwargs):
        self.prompts.append(system_prompt + user_prompt)
        return json.dumps(self.payload)


class FailingLLM:
    def generate(self, *args, **kwargs):
        raise AssertionError("The LLM must not be called for MCQ grading.")


def tutor_state(question_format=None):
    state = {
        "student_id": "U_TEST",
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
    if question_format:
        state["question_format"] = question_format
    return state


# ------------------------------------------------------------------
# Tutor
# ------------------------------------------------------------------

def test_tutor_mcq_keeps_answer_key_server_side():
    llm = JsonLLM(MCQ_JSON)
    out = TutorAgent(llm).run(tutor_state("mcq"))

    assert out["error"] is None
    assert out["question_format"] == "mcq"
    assert [o["key"] for o in out["current_options"]] == list("ABCD")
    assert out["current_answer_key"]["correct_option"] == "B"
    response = out["explanation"]["response"]
    assert "correct_option" not in response
    assert "option_explanations" not in response
    assert response["options"] == out["current_options"]
    assert "MULTIPLE-CHOICE MODE" in llm.prompts[0]


def test_tutor_without_format_keeps_open_question_behavior():
    payload = {k: MCQ_JSON[k] for k in
               ("concepts", "explanation", "key_points", "learning_check_question")}
    llm = JsonLLM(payload)
    out = TutorAgent(llm).run(tutor_state())

    assert out["error"] is None
    assert out["question_format"] == "open"
    assert out["current_options"] == []
    assert "MULTIPLE-CHOICE MODE" not in llm.prompts[0]


@pytest.mark.parametrize("change, message", [
    ({"options": {"A": "x", "B": "y", "C": "z"}}, "labelled"),
    ({"options": {"A": "x", "B": "x", "C": "z", "D": "w"}}, "distinct"),
    ({"correct_option": "E"}, "correct_option"),
    ({"option_explanations": {"A": "a"}}, "every option"),
    ({"options": {"A": "x \\frac", "B": "y", "C": "z", "D": "w"}}, "LaTeX"),
])
def test_invalid_mcq_is_rejected(change, message):
    data = {**MCQ_JSON, **change}
    with pytest.raises(ValueError, match=message):
        TutorAgent(JsonLLM({}))._validate_mcq(json.loads(json.dumps(data)))


def test_options_given_as_list_are_accepted():
    data = {**MCQ_JSON, "options": ["w", "x", "y", "z"]}
    out = TutorAgent(JsonLLM({}))._validate_mcq(data)
    assert out["options"][2] == {"key": "C", "text": "y"}


# ------------------------------------------------------------------
# Answer normalization
# ------------------------------------------------------------------

@pytest.mark.parametrize("answer, expected", [
    ("B", "B"), ("b", "B"), (" c ", "C"), ("D)", "D"), ("A. Rayleigh", "A"),
    ("E", None), ("Because of Mie", None), ("", None), ("AB", None),
])
def test_normalize_mcq_answer(answer, expected):
    assert normalize_mcq_answer(answer, OPTIONS) == expected


# ------------------------------------------------------------------
# Evaluator
# ------------------------------------------------------------------

def evaluator_state(answer):
    concepts = tutor_state()["weak_concepts"]
    return {
        "student_id": "U_TEST", "session_id": "S", "cycle": 0,
        "weak_concepts": concepts,
        "graph_context": {"student_id": "U_TEST", "weak_concepts": concepts},
        "learner_state": {}, "plan": {},
        "current_question": "Why?", "evaluated_question": "Why?",
        "learner_answer": answer, "current_concept_id": "K_A",
        "question_format": "mcq", "current_options": OPTIONS,
        "current_answer_key": {"correct_option": "B",
                               "option_explanations": MCQ_JSON["option_explanations"]},
    }


def make_evaluator():
    return EvaluatorAgent(FailingLLM(),
                          learner_state_repository=InMemoryLearnerStateRepository())


def test_correct_choice_is_graded_without_llm():
    out = make_evaluator().run(evaluator_state("b"))
    ev = out["evaluation"]
    assert ev["result"] == "correct" and ev["grading"] == "deterministic_mcq"
    assert ev["selected_option"] == "B" and ev["correct_option"] == "B"
    assert out["learner_state"]["last_bkt_update"]["response"] == 1.0
    assert out["cycle"] == 1


def test_wrong_choice_reveals_correct_answer_in_feedback():
    out = make_evaluator().run(evaluator_state("A"))
    ev = out["evaluation"]
    assert ev["result"] == "incorrect"
    assert "Correct answer: B" in ev["feedback"]
    assert out["learner_state"]["last_bkt_update"]["response"] == 0.0


def test_invalid_choice_does_not_update_mastery():
    out = make_evaluator().run(evaluator_state("maybe"))
    assert out["evaluation"]["result"] == "unknown"
    assert "last_bkt_update" not in out["learner_state"]


# ------------------------------------------------------------------
# API
# ------------------------------------------------------------------

def mcq_snapshot():
    state = evaluator_state("")
    state["cycle"] = 0
    return SimpleNamespace(values=state, tasks=(SimpleNamespace(interrupts=("q",)),),
                           next=("learner_interaction",),
                           config={"configurable": {"checkpoint_id": "cp"}})


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import api.main as main

    calls = []
    snapshot = mcq_snapshot()
    main.app.state.learning_app = SimpleNamespace(
        get_state=lambda config: snapshot,
        invoke=lambda command, config: calls.append(command.resume),
    )
    test_client = TestClient(main.app)
    test_client.calls = calls
    return test_client


def test_api_returns_options_but_never_the_answer(client):
    body = client.get("/api/v1/learning-sessions/S").json()
    assert body["question_format"] == "mcq"
    assert [o["key"] for o in body["options"]] == list("ABCD")
    assert "correct_option" not in json.dumps(body)
    assert "Rayleigh favours blue" not in json.dumps(body)


def test_api_rejects_invalid_letter_with_422(client):
    response = client.post("/api/v1/learning-sessions/S/responses",
                           json={"answer": "Because of Mie scattering"})
    assert response.status_code == 422
    assert client.calls == []


def test_api_normalizes_valid_letter(client):
    response = client.post("/api/v1/learning-sessions/S/responses",
                           json={"answer": " b "})
    assert response.status_code == 200
    assert client.calls == ["B"]
