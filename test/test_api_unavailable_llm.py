"""Session creation when the language model is unavailable.

Observed during the test campaign (OpenRouter quota exhausted, HTTP 402):
the Planner fell back to its deterministic plan, the Tutor could not
generate a question and the session ended immediately. The API must then
answer 503, not 201.

No external service is used: the GraphRAG retriever and the translator are
replaced by fakes, the graph runs with MemorySaver, BKT writes are in memory
and the application lifespan (PostgreSQL) is not started.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["LEARNER_STATE_STORE"] = "memory"

from fastapi.testclient import TestClient  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

import api.main as main  # noqa: E402
from graph.learning_graph import LearningGraph  # noqa: E402

RAW_CONTEXT = [{
    "student_id": "U_TEST", "concept_id": "K_A", "weak_concept": "A",
    "mastery": 0.2, "prerequisites": [], "related_concepts": [],
    "courses": [], "resource_groups": [],
    "problems": [{"problem_id": "P_A", "title": "Problem A",
                  "content": "content", "type": "t", "score": 1}],
}]


class FakeRetriever:
    def __init__(self, *args, **kwargs):
        pass

    def retrieve(self, **kwargs):
        return RAW_CONTEXT

    def close(self):
        pass


class FakeTranslator:
    def translate_bilingual(self, text):
        return {"original": text, "fr": text, "en": text}

    def translate(self, text, target_lang):
        return text


class UnavailableLLM:
    def generate(self, system_prompt, user_prompt, **kwargs):
        raise RuntimeError("Error code: 402 - requires more credits")


def client_with(monkeypatch, graph):
    monkeypatch.setattr(main, "GraphRAGRetriever", FakeRetriever)
    monkeypatch.setattr(main, "TranslationService", FakeTranslator)
    main.app.state.learning_app = graph
    return TestClient(main.app)  # no "with": lifespan not started


def test_create_session_returns_503_when_llm_unavailable(monkeypatch):
    graph = LearningGraph(llm=UnavailableLLM()).build(checkpointer=MemorySaver())
    client = client_with(monkeypatch, graph)

    response = client.post("/api/v1/learning-sessions",
                           json={"student_id": "U_TEST"})

    assert response.status_code == 503
    assert "could not be started" in response.json()["detail"]
    assert "X-Process-Time" in response.headers


def test_create_session_returns_201_when_waiting_for_answer(monkeypatch):
    waiting_task = SimpleNamespace(interrupts=("question",))
    snapshot = SimpleNamespace(
        values={"student_id": "U_TEST", "cycle": 0,
                "current_question": "Why?", "explanation": {}},
        tasks=(waiting_task,), next=("learner_interaction",),
        config={"configurable": {"checkpoint_id": "cp"}},
    )
    graph = SimpleNamespace(invoke=lambda *a, **k: None,
                            get_state=lambda config: snapshot)
    client = client_with(monkeypatch, graph)

    response = client.post("/api/v1/learning-sessions",
                           json={"student_id": "U_TEST"})

    assert response.status_code == 201
    assert response.json()["status"] == "awaiting_answer"
