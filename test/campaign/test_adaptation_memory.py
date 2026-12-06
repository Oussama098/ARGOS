"""T05 (section 6.5.5): Planner adaptation across sessions, in memory.

Equivalent of test/evaluation/test_priority_shift.py and
test_continuous_bkt_adaptation_changes_learning_path.py that never writes
to Neo4j:

  * the learner's real weak concepts are read from Neo4j (read-only);
  * controlled masteries are assigned in an in-memory repository, which
    plays the role of the persisted LearnerState nodes;
  * each "session" rebuilds its context from that repository, as GraphRAG
    would do from Neo4j (threshold 0.70);
  * the real Planner (LLM through OpenRouter) and the real BKT are used.

Results are appended to test/results/adaptation_memory.json.
"""

from __future__ import annotations

import copy
import os

import pytest

from common import STUDENT_ID, runtime_info, save_json  # memory mode

from retrieval.context_builder import GraphRAGContextBuilder
from retrieval.graphrag_retriever import GraphRAGRetriever
from learner_model.bkt_updater import BKTUpdater
from learner_model.memory_repository import InMemoryLearnerStateRepository
from llm.openrouter_client import OpenRouterClient
from agents.planner_agent import PlannerAgent

RESULTS: dict = {"runtime": runtime_info(), "scenarios": {}}
GRAPHRAG_THRESHOLD = 0.70


class IdentityTranslator:
    """No translation needed for planning (keeps the test fast and offline)."""

    def translate_bilingual(self, text):
        return {"original": text, "fr": text, "en": text}

    def translate(self, text, target_lang):
        return text


@pytest.fixture(scope="module")
def base_concepts():
    retriever = GraphRAGRetriever(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    try:
        raw = retriever.retrieve(student_id=STUDENT_ID,
                                 mastery_threshold=GRAPHRAG_THRESHOLD)
    finally:
        retriever.close()

    context = GraphRAGContextBuilder(IdentityTranslator()).build(raw)
    concepts = [c for c in context["weak_concepts"] if c.get("problems")]
    if len(concepts) < 2:
        pytest.skip("At least two weak concepts with problems are required.")
    return concepts[:2]


@pytest.fixture(scope="module")
def planner():
    return PlannerAgent(OpenRouterClient())


def new_session(base, repo):
    """Context of a new session, rebuilt from the persisted masteries."""
    concepts = []
    for concept in copy.deepcopy(base):
        try:
            mastery = repo.get_mastery(STUDENT_ID, concept["concept_id"])[
                "mastery_probability"]
        except ValueError:
            mastery = concept["mastery"]
        if mastery < GRAPHRAG_THRESHOLD:
            concept["mastery"] = mastery
            concepts.append(concept)
    return {"student_id": STUDENT_ID, "weak_concepts": concepts,
            "learner_state": {}}


def answer(repo, bkt, concept_id, score):
    before = repo.get_mastery(STUDENT_ID, concept_id)["mastery_probability"]
    details = bkt.update_with_details(before, score)
    repo.update_mastery(STUDENT_ID, concept_id, details["mastery_after"],
                        details["level_after"])
    return details["mastery_after"]


def masteries(repo, a, b):
    return (repo.get_mastery(STUDENT_ID, a)["mastery_probability"],
            repo.get_mastery(STUDENT_ID, b)["mastery_probability"])


def test_priority_shift_between_sessions(base_concepts, planner):
    a, b = base_concepts
    repo, bkt = InMemoryLearnerStateRepository(), BKTUpdater()
    repo.update_mastery(STUDENT_ID, a["concept_id"], 0.20, "low")
    repo.update_mastery(STUDENT_ID, b["concept_id"], 0.30, "low")

    plan1 = planner.run(new_session(base_concepts, repo))["plan"]
    after = answer(repo, bkt, a["concept_id"], 1.0)
    plan2 = planner.run(new_session(base_concepts, repo))["plan"]

    RESULTS["scenarios"]["priority_shift"] = {
        "concept_a": a["concept_id"], "concept_b": b["concept_id"],
        "steps": [
            {"step": "session 1", "a": 0.20, "b": 0.30,
             "primary": plan1.get("primary_concept"),
             "generated_by": plan1.get("generated_by")},
            {"step": "correct answer on A", "a": after, "b": 0.30},
            {"step": "session 2", "a": after, "b": 0.30,
             "primary": plan2.get("primary_concept"),
             "generated_by": plan2.get("generated_by")},
        ],
    }
    save_json("adaptation_memory.json", RESULTS)

    assert plan1["status"] == "success"
    assert plan1["primary_concept"] == a["concept"]
    assert after > 0.30
    assert plan2["primary_concept"] == b["concept"]


def test_continuous_adaptation_four_sessions(base_concepts, planner):
    a, b = base_concepts
    repo, bkt = InMemoryLearnerStateRepository(), BKTUpdater()
    repo.update_mastery(STUDENT_ID, a["concept_id"], 0.20, "low")
    repo.update_mastery(STUDENT_ID, b["concept_id"], 0.25, "low")
    names = {a["concept_id"]: a["concept"], b["concept_id"]: b["concept"]}
    steps = []

    def session(label):
        plan = planner.run(new_session(base_concepts, repo))["plan"]
        ma, mb = masteries(repo, a["concept_id"], b["concept_id"])
        expected = names[a["concept_id"]] if ma < mb else names[b["concept_id"]]
        steps.append({"step": label, "a": ma, "b": mb,
                      "primary": plan.get("primary_concept"),
                      "expected": expected,
                      "generated_by": plan.get("generated_by")})
        return plan

    p1 = session("session 1")
    answer(repo, bkt, a["concept_id"], 1.0)
    p2 = session("session 2 (after correct on A)")
    answer(repo, bkt, b["concept_id"], 1.0)
    p3 = session("session 3 (after correct on B)")
    target = [cid for cid, n in names.items() if n == p3["primary_concept"]][0]
    answer(repo, bkt, target, 0.0)
    p4 = session("session 4 (after incorrect on primary of session 3)")

    RESULTS["scenarios"]["continuous"] = {
        "concept_a": a["concept_id"], "concept_b": b["concept_id"],
        "steps": steps,
    }
    save_json("adaptation_memory.json", RESULTS)

    for step in steps:
        assert step["primary"] == step["expected"], step
    assert p1["primary_concept"] != p2["primary_concept"]
    assert p4["status"] == "success"
