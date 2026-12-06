
from pathlib import Path
import os
import sys
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

import pytest
from langgraph.types import Command

from llm.openrouter_client import OpenRouterClient
from graph.learning_graph import LearningGraph
from state.learning_state import LearningState
from student_simulator import StudentSimulator
from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder
from persistence.checkpoints_store import open_checkpointer
from services.translation_service import TranslationService


# ============================================================
# CONFIGURATION
# ============================================================

STUDENT_ID = "U_1005897"
MASTERY_THRESHOLD = 0.70
PROBLEMS_PER_CONCEPT = 3

# Translations already defined in GraphRAGContextBuilder.
EXPECTED_CONCEPT_TRANSLATIONS = {
    "焦面": {
        "fr": "Plan focal",
        "en": "Focal plane",
    },
    "色": {
        "fr": "Couleur",
        "en": "Color",
    },
    "主极大": {
        "fr": "Maximum principal",
        "en": "Principal maximum",
    },
}


# ============================================================
# POSTGRESQL CHECKPOINTER
# ============================================================

@pytest.fixture
def postgres_checkpointer():
    """Keep the PostgreSQL checkpointer open throughout the test."""
    with open_checkpointer() as checkpointer:
        yield checkpointer


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_planner(state: LearningState, cycle: int):
    assert isinstance(state.get("plan"), dict), (
        f"Cycle {cycle}: planner did not produce a valid plan."
    )

    plan = state["plan"]

    assert isinstance(plan.get("priority_concepts"), list), (
        f"Cycle {cycle}: priority_concepts is missing or invalid.\n"
        f"Plan: {plan}"
    )

    assert isinstance(plan.get("selected_problems"), list), (
        f"Cycle {cycle}: selected_problems is missing or invalid.\n"
        f"Plan: {plan}"
    )

    assert plan["priority_concepts"], (
        f"Cycle {cycle}: planner selected no priority concepts."
    )

    print(f"\n[VALIDATION] Planner cycle {cycle}: OK")
    print("Priority concepts:", plan["priority_concepts"])
    print("Selected problems:", plan["selected_problems"])


def validate_tutor(state: LearningState, cycle: int):
    explanation = state.get("explanation")

    assert isinstance(explanation, dict), (
        f"Cycle {cycle}: tutor output is missing or invalid."
    )
    assert explanation.get("status") == "success", (
        f"Cycle {cycle}: tutor failed.\nOutput: {explanation}"
    )

    response = explanation.get("response")
    assert isinstance(response, dict), (
        f"Cycle {cycle}: tutor response is missing.\n"
        f"Output: {explanation}"
    )

    assert isinstance(response.get("explanation"), str)
    assert response["explanation"].strip(), (
        f"Cycle {cycle}: tutor explanation is empty."
    )

    assert isinstance(response.get("learning_check_question"), str)
    assert response["learning_check_question"].strip(), (
        f"Cycle {cycle}: tutor question is empty."
    )

    print(f"\n[VALIDATION] Tutor cycle {cycle}: OK")


def validate_tutor_question(state: LearningState, cycle: int) -> str:
    question = state.get("current_question")

    if not question:
        explanation = state.get("explanation") or {}
        response = (
            explanation.get("response", {})
            if isinstance(explanation, dict)
            else {}
        )
        if isinstance(response, dict):
            question = response.get("learning_check_question")

    assert isinstance(question, str) and question.strip(), (
        f"Cycle {cycle}: current question is missing or empty."
    )

    print(f"\n[VALIDATION] Current question cycle {cycle}:")
    print(question)
    return question.strip()


def validate_recommendations(state: LearningState, cycle: int):
    recommendations = state.get("recommendations")

    assert isinstance(recommendations, list), (
        f"Cycle {cycle}: recommendations are missing or invalid."
    )
    assert len(recommendations) <= 2, (
        f"Cycle {cycle}: expected at most 2 recommendations, "
        f"received {len(recommendations)}."
    )

    print(f"\n[VALIDATION] Recommendations cycle {cycle}: OK")
    for recommendation in recommendations:
        print("-", recommendation)


def validate_evaluation(state: LearningState, cycle: int) -> dict:
    evaluation = state.get("evaluation")

    assert isinstance(evaluation, dict), (
        f"Cycle {cycle}: evaluation is missing or invalid."
    )

    required_fields = (
        "result",
        "explanation",
        "feedback",
        "evidence",
        "next_step",
    )
    for field in required_fields:
        assert field in evaluation, (
            f"Cycle {cycle}: evaluation field '{field}' is missing.\n"
            f"Evaluation: {evaluation}"
        )

    assert evaluation["result"] in {
        "correct",
        "incorrect",
        "partially_correct",
        "unknown",
    }, f"Cycle {cycle}: invalid result: {evaluation['result']}"

    assert isinstance(evaluation.get("evidence"), dict), (
        f"Cycle {cycle}: evaluation evidence must be a dictionary."
    )

    print(f"\n[VALIDATION] Evaluation cycle {cycle}: OK")
    print("Result:", evaluation["result"])
    print("Feedback:", evaluation["feedback"])
    return evaluation


def validate_evaluator_evidence(
    state: LearningState,
    expected_question: str,
    expected_answer: str,
    cycle: int,
):
    evaluation = state["evaluation"]
    evidence = evaluation["evidence"]

    actual_question = evidence.get("question")
    actual_answer = evidence.get("learner_answer")

    assert actual_question == expected_question, (
        f"Cycle {cycle}: evaluator used a different question.\n"
        f"Expected: {expected_question}\n"
        f"Actual:   {actual_question}"
    )

    assert actual_answer == expected_answer, (
        f"Cycle {cycle}: evaluator used a different answer.\n"
        f"Expected: {expected_answer}\n"
        f"Actual:   {actual_answer}"
    )

    print(
        f"[VALIDATION] Evaluator question/answer alignment "
        f"cycle {cycle}: OK"
    )


def validate_bkt_update(state: LearningState, cycle: int) -> dict:
    learner_state = state.get("learner_state", {})
    assert isinstance(learner_state, dict), (
        f"Cycle {cycle}: learner_state is invalid."
    )

    update = learner_state.get("last_bkt_update")
    assert isinstance(update, dict), (
        f"Cycle {cycle}: last_bkt_update is missing or invalid.\n"
        f"Learner state: {learner_state}"
    )

    required_fields = (
        "concept_id",
        "concept",
        "result",
        "response",
        "mastery_before",
        "posterior_mastery",
        "mastery_after",
        "level_before",
        "level_after",
        "neo4j_persisted",
    )

    for field in required_fields:
        assert field in update, (
            f"Cycle {cycle}: BKT update missing '{field}'.\n"
            f"Update: {update}"
        )

    assert update["response"] in (0, 1), (
        f"Cycle {cycle}: invalid BKT response: {update['response']}"
    )

    for field in (
        "mastery_before",
        "posterior_mastery",
        "mastery_after",
    ):
        value = update[field]
        assert isinstance(value, (int, float)), (
            f"Cycle {cycle}: {field} must be numeric."
        )
        assert 0.0 <= value <= 1.0, (
            f"Cycle {cycle}: {field} is outside [0, 1]: {value}"
        )

    assert update["neo4j_persisted"] is True, (
        f"Cycle {cycle}: BKT update was not persisted to Neo4j.\n"
        f"Update: {update}"
    )

    print(f"\n[VALIDATION] BKT update cycle {cycle}: OK")
    print("Concept ID:", update["concept_id"])
    print("Concept label:", update["concept"])
    print("Response:", update["response"])
    print("Mastery:", update["mastery_before"], "→", update["mastery_after"])
    print("Neo4j persisted:", update["neo4j_persisted"])

    return update


def validate_student_answer(answer: str, profile: str, cycle: int):
    assert isinstance(answer, str) and answer.strip(), (
        f"Cycle {cycle}: StudentSimulator returned an empty answer."
    )

    print(f"\n[VALIDATION] StudentSimulator cycle {cycle}: OK")
    print("Profile:", profile)
    print("Answer:", answer)


# ============================================================
# GRAPHRAG TRANSLATION VALIDATION
# ============================================================

def validate_translations(graph_context: dict):
    """
    Validate translation fields generated by GraphRAGContextBuilder.

    The original concept/problem labels and their stable IDs must be
    retained. Translated labels are additional display fields.
    """
    weak_concepts = graph_context.get("weak_concepts", [])

    assert isinstance(weak_concepts, list) and weak_concepts, (
        "GraphRAG context contains no weak concepts."
    )

    concept_ids = set()
    problem_count = 0
    translated_concept_count = 0
    translated_title_count = 0

    for concept in weak_concepts:
        concept_id = concept.get("concept_id")
        assert concept_id, f"Concept is missing concept_id: {concept}"

        assert concept_id not in concept_ids, (
            f"Duplicate concept_id in GraphRAG context: {concept_id}"
        )
        concept_ids.add(concept_id)

        original = (
            concept.get("concept_original")
            or concept.get("concept")
        )

        assert isinstance(original, str) and original.strip(), (
            f"Concept {concept_id} has no original label."
        )

        concept_fr = concept.get("concept_fr")
        concept_en = concept.get("concept_en")

        if concept_fr:
            assert isinstance(concept_fr, str) and concept_fr.strip()
        if concept_en:
            assert isinstance(concept_en, str) and concept_en.strip()

        if concept_fr or concept_en:
            translated_concept_count += 1

        expected = EXPECTED_CONCEPT_TRANSLATIONS.get(original)
        if expected:
            assert concept_fr == expected["fr"], (
                f"Unexpected French translation for {original!r}: "
                f"{concept_fr!r}; expected {expected['fr']!r}"
            )
            assert concept_en == expected["en"], (
                f"Unexpected English translation for {original!r}: "
                f"{concept_en!r}; expected {expected['en']!r}"
            )

        print("\n[TRANSLATION] Concept")
        print("ID:", concept_id)
        print("Original:", original)
        print("French:", concept_fr)
        print("English:", concept_en)

        problems = concept.get("problems", [])
        assert isinstance(problems, list), (
            f"Problems for concept {concept_id} must be a list."
        )

        for problem in problems:
            problem_count += 1

            problem_id = problem.get("problem_id")
            assert problem_id, (
                f"Problem under concept {concept_id} has no problem_id: "
                f"{problem}"
            )

            title_original = (
                problem.get("title_original")
                or problem.get("title")
            )

            # Some records may not have a title, but if one is supplied,
            # its original text must be a non-empty string.
            if title_original is not None:
                assert isinstance(title_original, str)
                assert title_original.strip(), (
                    f"Problem {problem_id} has an empty original title."
                )

            title_fr = problem.get("title_fr")
            title_en = problem.get("title_en")

            if title_fr:
                assert isinstance(title_fr, str) and title_fr.strip()
            if title_en:
                assert isinstance(title_en, str) and title_en.strip()

            if title_fr or title_en:
                translated_title_count += 1

            print("[TRANSLATION] Problem")
            print("  ID:", problem_id)
            print("  Original title:", title_original)
            print("  French title:", title_fr)
            print("  English title:", title_en)

    print("\n[VALIDATION] GraphRAG translations inspected")
    print("Concepts:", len(weak_concepts))
    print("Concepts with translation fields:", translated_concept_count)
    print("Problems inspected:", problem_count)
    print("Problems with translated titles:", translated_title_count)

    return {
        "concepts": len(weak_concepts),
        "translated_concepts": translated_concept_count,
        "problems": problem_count,
        "translated_titles": translated_title_count,
    }


def find_concept_id_by_label(
    weak_concepts: list,
    label: str,
) -> str | None:
    """Resolve a Planner label to a GraphRAG concept ID."""
    for concept in weak_concepts:
        labels = {
            concept.get("concept"),
            concept.get("concept_original"),
            concept.get("concept_fr"),
            concept.get("concept_en"),
        }
        labels.discard(None)

        if label in labels:
            return concept.get("concept_id")

    return None


# ============================================================
# MAIN E2E TEST
# ============================================================

def test_real_adaptive_learning_loop(postgres_checkpointer):
    """
    Real integration test:
      GraphRAG -> Planner -> Tutor -> Evaluator -> BKT/Neo4j
      -> replanning -> remediation -> Evaluator -> BKT/Neo4j.

    StudentSimulator is test-only and is not a production agent.
    """

    print("\n" + "=" * 80)
    print("REAL ADAPTIVE LEARNING E2E TEST")
    print("=" * 80)

    # --------------------------------------------------------
    # LLM AND TEST SIMULATOR
    # --------------------------------------------------------

    llm = OpenRouterClient()
    student_simulator = StudentSimulator(llm=llm)

    print("[TEST] LLM and test-only StudentSimulator initialized.")

    # --------------------------------------------------------
    # INITIAL GRAPHRAG RETRIEVAL
    # --------------------------------------------------------

    retriever = GraphRAGRetriever(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )

    graph_context_raw = retriever.retrieve(
        student_id=STUDENT_ID,
        mastery_threshold=MASTERY_THRESHOLD,
        problems_per_concept=PROBLEMS_PER_CONCEPT,
    )

    assert graph_context_raw, "GraphRAG returned no learner context."

    print(
        f"\n[TEST] GraphRAG retrieved {len(graph_context_raw)} records."
    )

    # --------------------------------------------------------
    # CONTEXT BUILDER AND TRANSLATION VALIDATION
    # --------------------------------------------------------

    translator = TranslationService()
    context_builder = GraphRAGContextBuilder(translator=translator)

    graph_context = context_builder.build(graph_context_raw)

    assert isinstance(graph_context, dict) and graph_context, (
        "GraphRAG context builder returned an empty/invalid context."
    )

    weak_concepts = graph_context.get("weak_concepts", [])
    assert weak_concepts, "GraphRAG context contains no weak concepts."

    translation_summary = validate_translations(graph_context)

    # Do not silently claim every title was translated. Report actual
    # coverage; if translation coverage is a hard product requirement,
    # add explicit minimum-coverage assertions for the chosen language.
    print("\nTranslation summary:", translation_summary)

    # --------------------------------------------------------
    # BUILD PRODUCTION GRAPH
    # --------------------------------------------------------

    learning_graph = LearningGraph(llm=llm)
    app = learning_graph.build(checkpointer=postgres_checkpointer)

    print(
        "\n[TEST] LearningGraph built with PostgreSQL checkpointer."
    )

    # --------------------------------------------------------
    # INITIAL STATE
    # --------------------------------------------------------

    initial_state: LearningState = {
        "student_id": STUDENT_ID,
        "learner_state": {"source": "BKT"},
        "learner_answer": "",

        "weak_concepts": weak_concepts,
        "graph_context": graph_context,

        "learning_goal": (
            "Improve mastery of the learner's weakest concept "
            "through adaptive remediation."
        ),
        "plan": {},

        "explanation": {},
        "current_question": None,
        "recommendations": [],
        "evaluation": {},

        "system_prompt": "",
        "user_prompt": "",
        "final_response": "",

        "cycle": 0,
        "current_concept_id": "",
        "current_problem_id": "",

        "next_step": None,
        "error": None,
    }

    config = {
        "configurable": {
            "thread_id": f"test-adaptive-{STUDENT_ID}-{uuid4()}"
        }
    }

    # --------------------------------------------------------
    # CYCLE 1: INITIAL ASSESSMENT
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("CYCLE 1 — INITIAL ASSESSMENT")
    print("=" * 80)

    first_result = app.invoke(initial_state, config=config)

    assert first_result is not None
    assert not first_result.get("error"), (
        f"Cycle 1 workflow failed.\n"
        f"Error: {first_result.get('error')}\n"
        f"State: {first_result}"
    )

    validate_planner(first_result, cycle=1)
    plan_1 = first_result["plan"]

    priority_concepts_1 = plan_1["priority_concepts"]
    assert priority_concepts_1

    # Resolve the Planner's displayed label to the stable GraphRAG ID.
    planner_label_1 = priority_concepts_1[0]
    concept_id_1 = (
        first_result.get("current_concept_id")
        or find_concept_id_by_label(weak_concepts, planner_label_1)
    )

    assert concept_id_1, (
        "Could not resolve the selected concept to a stable concept_id.\n"
        f"Planner label: {planner_label_1}\n"
        f"GraphRAG concepts: {weak_concepts}"
    )

    print("\nPlanner concept label:", planner_label_1)
    print("Stable concept ID:", concept_id_1)

    validate_tutor(first_result, cycle=1)
    question_1 = validate_tutor_question(first_result, cycle=1)

    assert first_result.get("current_question") == question_1, (
        "Cycle 1 Tutor question was not propagated to current_question."
    )

    validate_recommendations(first_result, cycle=1)

    # --------------------------------------------------------
    # WEAK LEARNER ANSWER
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("STUDENT SIMULATOR — WEAK PROFILE")
    print("-" * 80)

    incorrect_answer = student_simulator.generate_answer(
        question=question_1,
        profile="weak",
    )
    validate_student_answer(incorrect_answer, "weak", cycle=1)

    second_result = app.invoke(
        Command(resume=incorrect_answer),
        config=config,
    )

    assert second_result is not None
    assert not second_result.get("error"), (
        f"Cycle 1 evaluation/resume failed: {second_result.get('error')}"
    )

    evaluation_1 = validate_evaluation(second_result, cycle=1)

    validate_evaluator_evidence(
        second_result,
        expected_question=question_1,
        expected_answer=incorrect_answer,
        cycle=1,
    )

    assert evaluation_1["result"] in {
        "incorrect",
        "partially_correct",
    }, (
        "Weak simulator answer was classified as fully correct.\n"
        f"Question: {question_1}\n"
        f"Answer: {incorrect_answer}\n"
        f"Evaluation: {evaluation_1}"
    )

    bkt_update_1 = validate_bkt_update(second_result, cycle=1)

    assert bkt_update_1["response"] == 0, (
        "Weak answer did not produce BKT response=0.\n"
        f"Update: {bkt_update_1}"
    )

    mastery_before_1 = float(bkt_update_1["mastery_before"])
    mastery_after_1 = float(bkt_update_1["mastery_after"])

    assert mastery_after_1 <= mastery_before_1 + 1e-9, (
        "Mastery increased after an incorrect/partially correct answer.\n"
        f"Before: {mastery_before_1}; after: {mastery_after_1}"
    )

    print("[VALIDATION] Weak classification, BKT response and persistence: OK")

    # --------------------------------------------------------
    # CYCLE 2: REMEDIATION
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("CYCLE 2 — REMEDIATION")
    print("=" * 80)

    validate_planner(second_result, cycle=2)

    plan_2 = second_result["plan"]
    priority_concepts_2 = plan_2["priority_concepts"]

    assert priority_concepts_2, (
        "Planner did not select a concept during remediation."
    )

    # Compare stable IDs, not translated labels.
    replanned_ids = {
        find_concept_id_by_label(weak_concepts, label)
        for label in priority_concepts_2
    }
    replanned_ids.discard(None)

    assert concept_id_1 in replanned_ids or (
        second_result.get("current_concept_id") == concept_id_1
    ), (
        "The original weak concept was not preserved during remediation.\n"
        f"Original ID: {concept_id_1}\n"
        f"Replanned labels: {priority_concepts_2}\n"
        f"Resolved IDs: {replanned_ids}"
    )

    validate_tutor(second_result, cycle=2)
    question_2 = validate_tutor_question(second_result, cycle=2)

    assert second_result.get("current_question") == question_2, (
        "Cycle 2 Tutor question was not propagated to current_question."
    )

    assert question_2 != question_1, (
        "Tutor repeated the exact same question after remediation."
    )

    validate_recommendations(second_result, cycle=2)

    # --------------------------------------------------------
    # MASTERED LEARNER ANSWER
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("STUDENT SIMULATOR — MASTERED PROFILE")
    print("-" * 80)

    correct_answer = student_simulator.generate_answer(
        question=question_2,
        profile="mastered",
    )
    validate_student_answer(correct_answer, "mastered", cycle=2)

    third_result = app.invoke(
        Command(resume=correct_answer),
        config=config,
    )

    assert third_result is not None
    assert not third_result.get("error"), (
        f"Cycle 2 evaluation/resume failed: {third_result.get('error')}"
    )

    evaluation_2 = validate_evaluation(third_result, cycle=2)

    validate_evaluator_evidence(
        third_result,
        expected_question=question_2,
        expected_answer=correct_answer,
        cycle=2,
    )

    assert evaluation_2["result"] == "correct", (
        "Mastered simulator answer was not classified as correct.\n"
        f"Question: {question_2}\n"
        f"Answer: {correct_answer}\n"
        f"Evaluation: {evaluation_2}"
    )

    bkt_update_2 = validate_bkt_update(third_result, cycle=2)

    assert bkt_update_2["response"] == 1, (
        "Mastered answer did not produce BKT response=1.\n"
        f"Update: {bkt_update_2}"
    )

    mastery_before_2 = float(bkt_update_2["mastery_before"])
    mastery_after_2 = float(bkt_update_2["mastery_after"])

    assert mastery_after_2 > mastery_before_2, (
        "Mastery did not increase after the correct answer.\n"
        f"Before: {mastery_before_2}; after: {mastery_after_2}"
    )

    assert mastery_after_2 > mastery_after_1, (
        "Mastery after the correct answer was not greater than "
        "mastery after the weak answer.\n"
        f"After weak answer: {mastery_after_1}; "
        f"after correct answer: {mastery_after_2}"
    )

    print("[VALIDATION] Correct classification and BKT recovery: OK")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("ADAPTIVE LEARNING E2E TEST PASSED")
    print("=" * 80)

    print("\nStudent:", STUDENT_ID)
    print("Selected concept ID:", concept_id_1)
    print("Selected Planner label:", planner_label_1)

    print("\n--- Cycle 1 ---")
    print("Question:", question_1)
    print("Profile: weak")
    print("Answer:", incorrect_answer)
    print("Evaluation:", evaluation_1["result"])
    print("Mastery:", mastery_before_1, "->", mastery_after_1)

    print("\n--- Cycle 2 ---")
    print("Question:", question_2)
    print("Profile: mastered")
    print("Answer:", correct_answer)
    print("Evaluation:", evaluation_2["result"])
    print("Mastery:", mastery_before_2, "->", mastery_after_2)

    print("\n--- Translation coverage ---")
    print(translation_summary)

    print("\nALL ADAPTIVE LEARNING E2E CHECKS PASSED")
