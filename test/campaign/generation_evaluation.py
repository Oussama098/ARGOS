"""T02 / T03 (sections 6.5.2 to 6.5.4): question generation and answer
evaluation on the real workflow.

For each of N sessions (same learner, real GraphRAG read in read-only mode,
real LLM through OpenRouter, BKT updates kept in memory):

  cycle 1: the Tutor question is answered by the simulated learner with the
           "weak" profile, then evaluated;
  cycle 2: the new question is answered with the "mastered" profile, then
           evaluated.

Measured:
  * question validity (non empty, <= 300 chars, no backslash, concepts in the
    GraphRAG whitelist), non repetition between cycles, Planner origin
    (llm / fallback), recommendation count and origin;
  * evaluation result per profile (confusion table), BKT response score,
    mastery before/after, deterministic decision;
  * duration of each step.

Writes test/results/generation_evaluation.json.

Usage: python test/campaign/generation_evaluation.py --sessions 5
"""

from __future__ import annotations

import argparse
import os
import time
import uuid

from common import STUDENT_ID, runtime_info, save_json  # sets memory mode

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from retrieval.context_builder import GraphRAGContextBuilder
from graph.learning_graph import LearningGraph
from retrieval.graphrag_retriever import GraphRAGRetriever
from llm.openrouter_client import OpenRouterClient
from reactive.utils import is_waiting_for_answer
from services.translation_service import TranslationService
from student_simulator import StudentSimulator

MAX_QUESTION_CHARS = 300


def build_initial_state(session_id: str) -> dict:
    """Same construction as POST /api/v1/learning-sessions."""
    retriever = GraphRAGRetriever(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    try:
        raw = retriever.retrieve(
            student_id=STUDENT_ID, mastery_threshold=0.70, problems_per_concept=3
        )
    finally:
        retriever.close()

    graph_context = GraphRAGContextBuilder(
        translator=TranslationService()
    ).build(raw)

    return {
        "student_id": STUDENT_ID,
        "session_id": session_id,
        "learner_state": {"source": "BKT"},
        "learner_answer": "",
        "weak_concepts": graph_context["weak_concepts"],
        "graph_context": graph_context,
        "learning_goal": (
            "Improve mastery of the learner's weakest concept "
            "through adaptive remediation."
        ),
        "plan": {}, "explanation": {}, "recommendations": [], "evaluation": {},
        "system_prompt": "", "user_prompt": "", "final_response": "",
        "cycle": 0, "current_concept_id": "", "current_problem_id": "",
        "current_question": "", "next_step": None, "error": None,
    }


def whitelist(state: dict) -> set[str]:
    names = set()
    for concept in state.get("weak_concepts", []):
        for key in ("concept", "concept_en", "concept_original"):
            if concept.get(key):
                names.add(str(concept[key]))
    return names


def question_checks(values: dict, previous: list[str]) -> dict:
    explanation = values.get("explanation") or {}
    response = explanation.get("response") or {}
    question = (values.get("current_question") or "").strip()
    concepts = response.get("concepts") or []
    allowed = whitelist(values)

    normalized = question.casefold().rstrip("?.! ")
    plan = values.get("plan") or {}
    recommendations = values.get("recommendations") or []

    return {
        "question": question,
        "tutor_status": explanation.get("status"),
        "non_empty": bool(question),
        "length": len(question),
        "length_ok": 0 < len(question) <= MAX_QUESTION_CHARS,
        "no_backslash": "\\" not in question
        and "\\" not in str(response.get("explanation", "")),
        "concepts": concepts,
        "concepts_in_whitelist": all(str(c) in allowed for c in concepts),
        "not_repeated": normalized not in [
            p.casefold().rstrip("?.! ") for p in previous
        ],
        "key_points": len(response.get("key_points") or []),
        "explanation_chars": len(str(response.get("explanation", ""))),
        "planner_generated_by": plan.get("generated_by"),
        "primary_concept": plan.get("primary_concept"),
        "current_concept_id": values.get("current_concept_id"),
        "recommendations": len(recommendations),
        "recommendation_sources": sorted(
            {str(r.get("source")) for r in recommendations}
        ),
        "courses": len(values.get("recommended_courses") or []),
        "resources": len(values.get("recommended_resources") or []),
    }


def evaluation_record(values: dict, profile: str, answer: str) -> dict:
    evaluation = values.get("evaluation") or {}
    bkt = (values.get("learner_state") or {}).get("last_bkt_update") or {}
    return {
        "profile": profile,
        "answer": answer,
        "result": evaluation.get("result"),
        "status": evaluation.get("status"),
        "feedback": evaluation.get("feedback"),
        "response_score": bkt.get("response"),
        "mastery_before": bkt.get("mastery_before"),
        "mastery_after": bkt.get("mastery_after"),
        "level_after": bkt.get("level_after"),
        "update_key": bkt.get("update_key"),
        "decision": evaluation.get("next_step"),
        "decision_reason": evaluation.get("decision_reason"),
        "llm_next_step": evaluation.get("llm_next_step"),
        "cycle": values.get("cycle"),
        "error": values.get("error"),
    }


def run_session(app, simulator, index: int) -> dict:
    session_id = f"campaign-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": session_id}}
    record: dict = {"session": index, "session_id": session_id,
                    "questions": [], "evaluations": [], "timings_s": {}}
    previous: list[str] = []

    t0 = time.perf_counter()
    state = build_initial_state(session_id)
    record["timings_s"]["context"] = time.perf_counter() - t0
    record["weak_concepts"] = [
        {"concept_id": c.get("concept_id"), "mastery": c.get("mastery")}
        for c in state["weak_concepts"]
    ]

    t0 = time.perf_counter()
    app.invoke(state, config=config)
    record["timings_s"]["cycle1_generation"] = time.perf_counter() - t0
    snapshot = app.get_state(config)

    for cycle, profile in ((1, "weak"), (2, "mastered")):
        values = snapshot.values
        if not is_waiting_for_answer(snapshot):
            record["stopped_before_cycle"] = cycle
            record["error"] = values.get("error")
            break

        checks = question_checks(values, previous)
        checks["cycle"] = cycle
        record["questions"].append(checks)
        previous.append(checks["question"])

        t0 = time.perf_counter()
        answer = simulator.generate_answer(checks["question"], profile)
        record["timings_s"][f"cycle{cycle}_simulator"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        app.invoke(Command(resume=answer), config=config)
        record["timings_s"][f"cycle{cycle}_evaluation_and_next"] = (
            time.perf_counter() - t0
        )
        snapshot = app.get_state(config)
        record["evaluations"].append(
            evaluation_record(snapshot.values, profile, answer)
        )

    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=5)
    args = parser.parse_args()

    llm = OpenRouterClient()
    app = LearningGraph(llm=llm).build(checkpointer=MemorySaver())
    simulator = StudentSimulator(llm)

    results = {"runtime": runtime_info(), "model": llm.model,
               "store": os.environ["LEARNER_STATE_STORE"], "sessions": []}

    for index in range(1, args.sessions + 1):
        print(f"\n######## SESSION {index}/{args.sessions} ########")
        try:
            results["sessions"].append(run_session(app, simulator, index))
        except Exception as exc:  # recorded, never hidden
            results["sessions"].append(
                {"session": index, "exception": f"{type(exc).__name__}: {exc}"}
            )
        save_json("generation_evaluation.json", results)  # incremental

    print("\nDone: test/results/generation_evaluation.json")


if __name__ == "__main__":
    main()
