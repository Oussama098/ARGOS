from pathlib import Path
import os
import sys
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT_DIR / "src"))

import pytest

from langgraph.types import Command
from persistence.checkpoints_store import open_checkpointer

from llm.openrouter_client import OpenRouterClient
from graph.learning_graph import LearningGraph
from state.learning_state import LearningState
from student_simulator import StudentSimulator
from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder


# ============================================================
# CONFIGURATION
# ============================================================

STUDENT_ID = "U_1005897"

MASTERY_THRESHOLD = 0.70

PROBLEMS_PER_CONCEPT = 3


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_planner(
    state: LearningState,
    cycle: int
):
    assert "plan" in state, (
        f"Cycle {cycle}: planner did not produce a plan."
    )

    plan = state["plan"]

    assert isinstance(plan, dict)

    assert "priority_concepts" in plan, (
        f"Cycle {cycle}: planner did not produce priority_concepts.\n"
        f"Plan: {plan}"
    )

    assert "selected_problems" in plan, (
        f"Cycle {cycle}: planner did not produce selected_problems.\n"
        f"Plan: {plan}"
    )

    assert isinstance(
        plan["priority_concepts"],
        list
    )

    assert isinstance(
        plan["selected_problems"],
        list
    )

    print(
        f"\n[VALIDATION] Planner cycle {cycle}: OK"
    )

    print(
        "Priority concepts:",
        plan["priority_concepts"]
    )

    print(
        "Selected problems:",
        plan["selected_problems"]
    )


def validate_tutor(
    state: LearningState,
    cycle: int
):
    assert "explanation" in state, (
        f"Cycle {cycle}: tutor did not produce explanation."
    )

    explanation = state["explanation"]

    assert isinstance(
        explanation,
        dict
    )

    assert explanation.get("status") == "success", (
        f"Cycle {cycle}: Tutor execution failed.\n"
        f"Tutor output: {explanation}"
    )

    response = explanation.get(
        "response"
    )

    assert isinstance(
        response,
        dict
    ), (
        f"Cycle {cycle}: Tutor response is missing or invalid.\n"
        f"Tutor output: {explanation}"
    )

    assert response.get(
        "explanation"
    ), (
        f"Cycle {cycle}: tutor explanation is empty."
    )

    assert response.get(
        "learning_check_question"
    ), (
        f"Cycle {cycle}: tutor question is missing."
    )

    print(
        f"\n[VALIDATION] Tutor cycle {cycle}: OK"
    )


def validate_tutor_question(
    state: LearningState,
    cycle: int
) -> str:

    question = state.get(
        "current_question"
    )

    if not question:

        explanation = state.get(
            "explanation",
            {}
        )

        if isinstance(
            explanation,
            dict
        ):

            response = explanation.get(
                "response",
                {}
            )

            if isinstance(
                response,
                dict
            ):
                question = response.get(
                    "learning_check_question"
                )

    assert question, (
        f"Cycle {cycle}: current question is missing."
    )

    assert isinstance(
        question,
        str
    )

    assert question.strip(), (
        f"Cycle {cycle}: current question is empty."
    )

    print(
        f"\n[VALIDATION] Current question cycle {cycle}:"
    )

    print(
        question
    )

    return question.strip()

def validate_recommendations(
    state: LearningState,
    cycle: int
):
    recommendations = state.get(
        "recommendations"
    )

    assert recommendations is not None, (
        f"Cycle {cycle}: recommendations missing."
    )

    assert isinstance(
        recommendations,
        list
    )

    assert len(
        recommendations
    ) <= 2, (
        f"Cycle {cycle}: more than 2 recommendations."
    )

    print(
        f"\n[VALIDATION] Recommendations cycle {cycle}: OK"
    )

    for recommendation in recommendations:

        print(
            "-",
            recommendation
        )


def validate_evaluation(
    state: LearningState,
    cycle: int
) -> dict:

    assert "evaluation" in state, (
        f"Cycle {cycle}: evaluation missing."
    )

    evaluation = state["evaluation"]

    assert isinstance(
        evaluation,
        dict
    )

    required_fields = [
        "result",
        "explanation",
        "feedback",
        "evidence",
        "next_step"
    ]

    for field in required_fields:

        assert field in evaluation, (
            f"Cycle {cycle}: "
            f"evaluation field '{field}' missing."
        )

    assert evaluation["result"] in (
        "correct",
        "incorrect",
        "partially_correct",
        "unknown"
    ), (
        f"Cycle {cycle}: "
        f"invalid evaluation result: "
        f"{evaluation['result']}"
    )

    print(
        f"\n[VALIDATION] Evaluation cycle {cycle}: OK"
    )

    print(
        "Result:",
        evaluation["result"]
    )

    print(
        "Feedback:",
        evaluation["feedback"]
    )

    return evaluation


def validate_evaluator_question(
    state: LearningState,
    expected_question: str,
    cycle: int
):

    evaluation = state["evaluation"]

    evidence = evaluation.get(
        "evidence",
        {}
    )

    assert isinstance(
        evidence,
        dict
    )

    question = evidence.get(
        "question"
    )

    assert question == expected_question, (
        f"\nCycle {cycle}: evaluator question mismatch.\n"
        f"Expected:\n{expected_question}\n\n"
        f"Received:\n{question}"
    )

    print(
        f"[VALIDATION] Evaluator question "
        f"cycle {cycle}: OK"
    )


def validate_evaluator_answer(
    state: LearningState,
    expected_answer: str,
    cycle: int
):

    evaluation = state["evaluation"]

    evidence = evaluation.get(
        "evidence",
        {}
    )

    assert isinstance(
        evidence,
        dict
    )

    answer = evidence.get(
        "learner_answer"
    )

    assert answer == expected_answer, (
        f"\nCycle {cycle}: evaluator answer mismatch.\n"
        f"Expected:\n{expected_answer}\n\n"
        f"Received:\n{answer}"
    )

    print(
        f"[VALIDATION] Evaluator answer "
        f"cycle {cycle}: OK"
    )


def validate_bkt_update(
    state: LearningState,
    cycle: int
):
    learner_state = state.get(
        "learner_state",
        {}
    )

    assert isinstance(
        learner_state,
        dict
    ), (
        f"Cycle {cycle}: learner_state is invalid."
    )

    bkt_update = learner_state.get(
        "last_bkt_update"
    )

    assert bkt_update is not None, (
        f"Cycle {cycle}: BKT update missing "
        "from learner_state.last_bkt_update."
    )

    assert isinstance(
        bkt_update,
        dict
    ), (
        f"Cycle {cycle}: BKT update must be a dictionary."
    )

    required_fields = [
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
    ]

    for field in required_fields:
        assert field in bkt_update, (
            f"Cycle {cycle}: BKT update missing "
            f"field '{field}'.\n"
            f"BKT update: {bkt_update}"
        )

    assert bkt_update["response"] in (
        0,
        1
    ), (
        f"Cycle {cycle}: invalid BKT response: "
        f"{bkt_update['response']}"
    )

    assert isinstance(
        bkt_update["mastery_before"],
        (int, float)
    )

    assert isinstance(
        bkt_update["posterior_mastery"],
        (int, float)
    )

    assert isinstance(
        bkt_update["mastery_after"],
        (int, float)
    )

    assert 0.0 <= bkt_update["mastery_before"] <= 1.0
    assert 0.0 <= bkt_update["posterior_mastery"] <= 1.0
    assert 0.0 <= bkt_update["mastery_after"] <= 1.0

    assert bkt_update["neo4j_persisted"] is True, (
        f"Cycle {cycle}: BKT state was not persisted to Neo4j.\n"
        f"BKT update: {bkt_update}"
    )

    print(
        f"\n[VALIDATION] BKT update cycle {cycle}: OK"
    )

    print(
        f"Concept: {bkt_update['concept']}"
    )

    print(
        f"Response: {bkt_update['response']}"
    )

    print(
        f"Mastery before: "
        f"{bkt_update['mastery_before']}"
    )

    print(
        f"Posterior mastery: "
        f"{bkt_update['posterior_mastery']}"
    )

    print(
        f"Mastery after: "
        f"{bkt_update['mastery_after']}"
    )

    print(
        f"Neo4j persisted: "
        f"{bkt_update['neo4j_persisted']}"
    )

def validate_student_answer(
    answer: str,
    profile: str,
    cycle: int
):

    assert isinstance(
        answer,
        str
    )

    assert answer.strip(), (
        f"Cycle {cycle}: "
        f"StudentSimulator returned an empty answer."
    )

    print(
        f"\n[VALIDATION] StudentSimulator "
        f"cycle {cycle}: OK"
    )

    print(
        "Profile:",
        profile
    )

    print(
        "Answer:",
        answer
    )

# ============================================================
# POSTGRESQL CHECKPOINTER FIXTURE
# ============================================================

@pytest.fixture
def postgres_checkpointer():
    """
    Keeps the PostgreSQL checkpointer open for the entire test.
    The connection is closed automatically after the test,
    even if an assertion fails.
    """
    with open_checkpointer() as checkpointer:
        yield checkpointer
        
# ============================================================
# MAIN E2E TEST
# ============================================================

def test_real_adaptive_learning_loop(postgres_checkpointer):

    """
    Real end-to-end adaptive learning test.

    Scenario:

        Initial GraphRAG retrieval
              ↓
           Planner
              ↓
            Tutor
              ↓
      StudentSimulator
         profile=weak
              ↓
          Evaluator
              ↓
            BKT ↓
              ↓
           Neo4j
              ↓
          Re-planning
              ↓
        Remediation
              ↓
            Tutor
              ↓
      StudentSimulator
       profile=mastered
              ↓
          Evaluator
              ↓
            BKT ↑
              ↓
           Neo4j

    IMPORTANT:
    StudentSimulator is used ONLY by this test.
    It is NOT part of the production LearningGraph.
    """

    print(
        "\n"
        + "=" * 80
    )

    print(
        "REAL ADAPTIVE LEARNING E2E TEST"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # LLM
    # ========================================================

    llm = OpenRouterClient()

    # ========================================================
    # TEST-ONLY STUDENT SIMULATOR
    # ========================================================

    student_simulator = StudentSimulator(
        llm=llm
    )

    print(
        "\n[TEST] StudentSimulator initialized."
    )

    # ========================================================
    # INITIAL GRAPHRAG RETRIEVAL
    # ========================================================

    print(
        "\n"
        + "=" * 80
    )

    print(
        "INITIAL GRAPHRAG RETRIEVAL"
    )

    print(
        "=" * 80
    )

    retriever = GraphRAGRetriever(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

    print(
        "\n[TEST] GraphRAG Retriever initialized."
    )

    graph_context_raw = retriever.retrieve(
        student_id=STUDENT_ID,
        mastery_threshold=MASTERY_THRESHOLD,
        problems_per_concept=PROBLEMS_PER_CONCEPT
    )

    assert graph_context_raw, (
        "GraphRAG returned no learner context."
    )

    print(
        f"\n[TEST] GraphRAG retrieved "
        f"{len(graph_context_raw)} concepts."
    )

    # ========================================================
    # GRAPHRAG CONTEXT BUILDER
    # ========================================================

    context_builder = GraphRAGContextBuilder()

    graph_context = context_builder.build(
        graph_context_raw
    )

    assert graph_context, (
        "GraphRAG context builder returned empty context."
    )

    weak_concepts = graph_context.get(
        "weak_concepts",
        []
    )

    assert weak_concepts, (
        "GraphRAG context contains no weak concepts."
    )

    print(
        f"[TEST] GraphRAG context contains "
        f"{len(weak_concepts)} weak concepts."
    )

    print(
        "\nWeak concepts:"
    )

    for concept in weak_concepts:

        print(
            "-",
            concept
        )

    # ========================================================
    # PRODUCTION LEARNING GRAPH
    # ========================================================

    learning_graph = LearningGraph(
        llm=llm
    )

    app = learning_graph.build(
        checkpointer=postgres_checkpointer
    )

    print(
        "\n[TEST] LearningGraph built successfully "
        "with PostgreSQL checkpointer."
    )
    

    print(
        "\n[TEST] LearningGraph built successfully "
        "with PostgreSQL checkpointer."
    )

    # ========================================================
    # INITIAL STATE
    # ========================================================

    initial_state: LearningState = {

        # ----------------------------------------------------
        # LEARNER
        # ----------------------------------------------------

        "student_id": STUDENT_ID,

        "learner_state": {
            "source": "BKT"
        },

        "learner_answer": "",

        # ----------------------------------------------------
        # GRAPHRAG
        # ----------------------------------------------------

        "weak_concepts": weak_concepts,

        "graph_context": graph_context,

        # ----------------------------------------------------
        # PLANNER
        # ----------------------------------------------------

        "learning_goal": (
            "Improve mastery of the learner's weakest "
            "concept through adaptive remediation."
        ),

        "plan": {},

        # ----------------------------------------------------
        # TUTOR
        # ----------------------------------------------------

        "explanation": {},

        "current_question": None,

        # ----------------------------------------------------
        # RECOMMENDER
        # ----------------------------------------------------

        "recommendations": [],

        # ----------------------------------------------------
        # EVALUATOR
        # ----------------------------------------------------

        "evaluation": {},

        # ----------------------------------------------------
        # LLM
        # ----------------------------------------------------

        "system_prompt": "",

        "user_prompt": "",

        "final_response": "",

        # ----------------------------------------------------
        # ADAPTIVE LEARNING
        # ----------------------------------------------------

        "cycle": 0,

        "current_concept_id": "",

        "current_problem_id": "",

        # ----------------------------------------------------
        # WORKFLOW
        # ----------------------------------------------------

        "next_step": None,

        "error": None,
    }

    # ========================================================
    # LANGGRAPH CONFIG
    # ========================================================

    config = {
        "configurable": {
            "thread_id": (
                f"test-adaptive-{STUDENT_ID}-{uuid4().hex}"
            )
        }
    }

    # ========================================================
    # CYCLE 1
    # ========================================================

    print(
        "\n"
        + "=" * 80
    )

    print(
        "CYCLE 1 — INITIAL ASSESSMENT"
    )

    print(
        "=" * 80
    )

    first_result = app.invoke(
        initial_state,
        config=config
    )

    assert first_result is not None

    # ========================================================
    # CHECK FOR WORKFLOW ERROR
    # ========================================================

    assert not first_result.get(
        "error"
    ), (
        "Cycle 1 workflow failed.\n"
        f"Error: {first_result.get('error')}\n"
        f"State: {first_result}"
    )

    # ========================================================
    # PLANNER
    # ========================================================

    validate_planner(
        first_result,
        cycle=1
    )

    plan_1 = first_result[
        "plan"
    ]

    priority_concepts_1 = plan_1[
        "priority_concepts"
    ]

    assert priority_concepts_1, (
        "Planner did not identify a priority concept."
    )

    concept_id_1 = (
        first_result.get(
            "current_concept_id"
        )
        or priority_concepts_1[0]
    )

    assert concept_id_1, (
        "No current concept identified."
    )

    print(
        "\nCurrent concept:",
        concept_id_1
    )

    # ========================================================
    # TUTOR
    # ========================================================

    validate_tutor(
        first_result,
        cycle=1
    )

    question_1 = validate_tutor_question(
        first_result,
        cycle=1
    )

    assert (
        first_result.get(
            "current_question"
        )
        == question_1
    ), (
        "Tutor question was not propagated "
        "through current_question."
    )

    print(
        "\n[VALIDATION] current_question propagation "
        "cycle 1: OK"
    )

    # ========================================================
    # RECOMMENDER
    # ========================================================

    validate_recommendations(
        first_result,
        cycle=1
    )

    # ========================================================
    # STUDENT SIMULATOR — WEAK
    # ========================================================

    print(
        "\n"
        + "-" * 80
    )

    print(
        "TEST-ONLY STUDENT SIMULATOR — WEAK PROFILE"
    )

    print(
        "-" * 80
    )

    incorrect_answer = (
        student_simulator.generate_answer(
            question=question_1,
            profile="weak"
        )
    )

    validate_student_answer(
        answer=incorrect_answer,
        profile="weak",
        cycle=1
    )

    # ========================================================
    # RESUME GRAPH
    # ========================================================

    print(
        "\n[TEST] Resuming graph with weak learner answer..."
    )

    second_result = app.invoke(
        Command(
            resume=incorrect_answer
        ),
        config=config
    )

    assert second_result is not None

    # ========================================================
    # EVALUATOR 1
    # ========================================================

    evaluation_1 = validate_evaluation(
        second_result,
        cycle=1
    )

    # ========================================================
    # QUESTION ALIGNMENT
    # ========================================================

    validate_evaluator_question(
        second_result,
        expected_question=question_1,
        cycle=1
    )

    # ========================================================
    # ANSWER ALIGNMENT
    # ========================================================

    validate_evaluator_answer(
        second_result,
        expected_answer=incorrect_answer,
        cycle=1
    )

    # ========================================================
    # WEAK PROFILE SHOULD NOT BE CORRECT
    # ========================================================

    assert evaluation_1[
        "result"
    ] in (
        "incorrect",
        "partially_correct"
    ), (
        "The weak StudentSimulator answer "
        "was classified as fully correct.\n"
        f"Question: {question_1}\n"
        f"Answer: {incorrect_answer}\n"
        f"Evaluation: {evaluation_1}"
    )

    print(
        "\n[VALIDATION] Weak learner classification: OK"
    )

    # ========================================================
    # BKT UPDATE 1
    # ========================================================

    validate_bkt_update(
        second_result,
        cycle=1
    )

    bkt_update_1 = second_result[
        "learner_state"
    ]["last_bkt_update"]

    mastery_before_1 = float(
        bkt_update_1[
            "mastery_before"
        ]
    )

    mastery_after_1 = float(
        bkt_update_1[
            "mastery_after"
        ]
    )

    response_1 = bkt_update_1[
        "response"
    ]

    print(
        "\nCycle 1 BKT:"
    )

    print(
        "Mastery:",
        mastery_before_1,
        "→",
        mastery_after_1
    )

    print(
        "Response:",
        response_1
    )

    assert response_1 == 0, (
        "Weak learner answer did not produce "
        "BKT response=0."
    )

    # ========================================================
    # MASTERY SHOULD NOT INCREASE
    # ========================================================

    assert mastery_after_1 <= (
        mastery_before_1 + 1e-9
    ), (
        "Mastery increased after an incorrect answer."
    )

    print(
        "\n[VALIDATION] BKT degradation cycle 1: OK"
    )

    # ========================================================
    # NEO4J PERSISTENCE
    # ========================================================

    assert bkt_update_1.get(
        "neo4j_persisted"
    ) is True, (
        "BKT update was not persisted to Neo4j.\n"
        f"BKT update: {bkt_update_1}"
    )

    print(
        "[VALIDATION] Neo4j persistence cycle 1: OK"
    )

    # ========================================================
    # CYCLE 2 — REMEDIATION
    # ========================================================

    print(
        "\n"
        + "=" * 80
    )

    print(
        "CYCLE 2 — REMEDIATION"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # REPLANNING
    # ========================================================

    validate_planner(
        second_result,
        cycle=2
    )

    plan_2 = second_result[
        "plan"
    ]

    priority_concepts_2 = plan_2[
        "priority_concepts"
    ]

    assert priority_concepts_2, (
        "Planner did not replan after the weak answer."
    )

    print(
        "\nReplanned priority concepts:",
        priority_concepts_2
    )

    assert concept_id_1 in priority_concepts_2, (
        "The weak concept disappeared from the "
        "priority concepts after an incorrect answer."
    )

    print(
        "\n[VALIDATION] Remediation concept preserved: OK"
    )

    # ========================================================
    # TUTOR 2
    # ========================================================

    validate_tutor(
        second_result,
        cycle=2
    )

    question_2 = validate_tutor_question(
        second_result,
        cycle=2
    )

    assert (
        second_result.get(
            "current_question"
        )
        == question_2
    ), (
        "Second Tutor question was not propagated "
        "through current_question."
    )

    print(
        "\n[VALIDATION] current_question propagation "
        "cycle 2: OK"
    )

    assert question_2 != question_1, (
        "Tutor generated the exact same question "
        "after remediation."
    )

    print(
        "\n[VALIDATION] New remediation question: OK"
    )

    # ========================================================
    # RECOMMENDER 2
    # ========================================================

    validate_recommendations(
        second_result,
        cycle=2
    )

    # ========================================================
    # STUDENT SIMULATOR — MASTERED
    # ========================================================

    print(
        "\n"
        + "-" * 80
    )

    print(
        "TEST-ONLY STUDENT SIMULATOR — MASTERED PROFILE"
    )

    print(
        "-" * 80
    )

    correct_answer = (
        student_simulator.generate_answer(
            question=question_2,
            profile="mastered"
        )
    )

    validate_student_answer(
        answer=correct_answer,
        profile="mastered",
        cycle=2
    )

    # ========================================================
    # RESUME GRAPH
    # ========================================================

    print(
        "\n[TEST] Resuming graph with mastered learner answer..."
    )

    third_result = app.invoke(
        Command(
            resume=correct_answer
        ),
        config=config
    )

    assert third_result is not None

    # ========================================================
    # EVALUATOR 2
    # ========================================================

    evaluation_2 = validate_evaluation(
        third_result,
        cycle=2
    )

    # ========================================================
    # QUESTION ALIGNMENT
    # ========================================================

    validate_evaluator_question(
        third_result,
        expected_question=question_2,
        cycle=2
    )

    # ========================================================
    # ANSWER ALIGNMENT
    # ========================================================

    validate_evaluator_answer(
        third_result,
        expected_answer=correct_answer,
        cycle=2
    )

    # ========================================================
    # MASTERED PROFILE MUST BE CORRECT
    # ========================================================

    assert evaluation_2[
        "result"
    ] == "correct", (
        "The mastered StudentSimulator answer "
        "was not classified as correct.\n\n"
        f"Question:\n{question_2}\n\n"
        f"Generated answer:\n{correct_answer}\n\n"
        f"Evaluator result:\n"
        f"{evaluation_2['result']}\n\n"
        f"Evaluator feedback:\n"
        f"{evaluation_2.get('feedback')}"
    )

    print(
        "\n[VALIDATION] Mastered learner classification: OK"
    )

    # ========================================================
    # BKT UPDATE 2
    # ========================================================

    validate_bkt_update(
        third_result,
        cycle=2
    )

    bkt_update_2 = third_result[
        "learner_state"
    ]["last_bkt_update"]

    mastery_before_2 = float(
        bkt_update_2[
            "mastery_before"
        ]
    )

    mastery_after_2 = float(
        bkt_update_2[
            "mastery_after"
        ]
    )

    response_2 = bkt_update_2[
        "response"
    ]

    print(
        "\nCycle 2 BKT:"
    )

    print(
        "Mastery:",
        mastery_before_2,
        "→",
        mastery_after_2
    )

    print(
        "Response:",
        response_2
    )

    assert response_2 == 1, (
        "Mastered learner answer did not produce "
        "BKT response=1."
    )

    print(
        "\n[VALIDATION] BKT improvement cycle 2: OK"
    )

    # ========================================================
    # NEO4J PERSISTENCE
    # ========================================================

    assert bkt_update_2.get(
        "neo4j_persisted"
    ) is True, (
        "Second BKT update was not persisted to Neo4j.\n"
        f"BKT update: {bkt_update_2}"
    )

    print(
        "[VALIDATION] Neo4j persistence cycle 2: OK"
    )

    # ========================================================
    # MASTERY MUST INCREASE
    # ========================================================

    assert mastery_after_2 > (
        mastery_before_2
    ), (
        "Mastery did not increase after "
        "the correct answer."
    )

    print(
        "\n[VALIDATION] BKT improvement cycle 2: OK"
    )

    # ========================================================
    # MASTERY RECOVERY
    # ========================================================

    assert mastery_after_2 > (
        mastery_after_1
    ), (
        "Mastery after the correct answer is not "
        "greater than mastery after the incorrect answer."
    )

    print(
        "[VALIDATION] Mastery recovery: OK"
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "REAL ADAPTIVE LEARNING E2E TEST PASSED"
    )

    print(
        "=" * 80
    )

    

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n"
        + "=" * 80
    )

    print(
        "ADAPTIVE LEARNING E2E SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "\nStudent:",
        STUDENT_ID
    )

    print(
        "\nConcept:",
        concept_id_1
    )

    print(
        "\n--- Cycle 1 ---"
    )

    print(
        "Question:",
        question_1
    )

    print(
        "Student profile:",
        "weak"
    )

    print(
        "Student answer:",
        incorrect_answer
    )

    print(
        "Evaluator:",
        evaluation_1["result"]
    )

    print(
        "Mastery:",
        mastery_before_1,
        "→",
        mastery_after_1
    )

    print(
        "\n--- Cycle 2 ---"
    )

    print(
        "Question:",
        question_2
    )

    print(
        "Student profile:",
        "mastered"
    )

    print(
        "Student answer:",
        correct_answer
    )

    print(
        "Evaluator:",
        evaluation_2["result"]
    )

    print(
        "Mastery:",
        mastery_before_2,
        "→",
        mastery_after_2
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "ALL ADAPTIVE LEARNING E2E CHECKS PASSED"
    )

    print(
        "=" * 80
    )

