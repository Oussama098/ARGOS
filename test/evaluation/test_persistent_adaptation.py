from pathlib import Path
import os
import sys
import json

import pytest
from dotenv import load_dotenv

# ============================================================
# PATH
# ============================================================



load_dotenv()

# ============================================================
# IMPORTS
# ============================================================
sys.path.append(
    str(
        Path(__file__).resolve().parents[2] / "src"
    )
)

from agents.evaluator_agent import EvaluatorAgent

from learner_model.learner_state_repository import (
    LearnerStateRepository
)

from llm.openrouter_client import OpenRouterClient

from agents.planner_agent import PlannerAgent

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder


# ============================================================
# CONFIGURATION
# ============================================================

STUDENT_ID = "U_1005897"

MASTERY_THRESHOLD = 0.70

PROBLEMS_PER_CONCEPT = 3


# ============================================================
# TEST-ONLY MOCK LLM
# ============================================================

class MockEvaluatorLLM:

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        return """
        {
            "result": "correct",
            "explanation": "The learner provided the expected answer.",
            "feedback": "Correct answer.",
            "evidence": "The learner demonstrated understanding of the concept.",
            "next_step": "continue"
        }
        """


# ============================================================
# NEO4J REPOSITORY
# ============================================================

def create_repository():

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([
        uri,
        username,
        password
    ]):
        pytest.skip(
            "Neo4j environment variables are not configured."
        )

    return LearnerStateRepository(
        uri=uri,
        username=username,
        password=password
    )


# ============================================================
# INITIAL GRAPHRAG RETRIEVAL
# ============================================================

def retrieve_graph_context():

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([
        uri,
        username,
        password
    ]):
        pytest.skip(
            "Neo4j environment variables are not configured."
        )

    retriever = GraphRAGRetriever(
        uri=uri,
        username=username,
        password=password
    )

    try:

        raw_context = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=MASTERY_THRESHOLD,
            problems_per_concept=PROBLEMS_PER_CONCEPT
        )

        assert raw_context, (
            "GraphRAG returned no learner context."
        )

        builder = GraphRAGContextBuilder()

        context = builder.build(
            raw_context
        )

        assert context, (
            "GraphRAG context builder returned empty context."
        )

        return context

    finally:

        retriever.close()


# ============================================================
# FIND TWO CONCEPTS FOR THE EXPERIMENT
# ============================================================

def find_candidate_concepts(
    graph_context
):

    weak_concepts = graph_context.get(
        "weak_concepts",
        []
    )

    valid = []

    for concept in weak_concepts:

        mastery = concept.get(
            "mastery"
        )

        concept_id = concept.get(
            "concept_id"
        )

        concept_name = concept.get(
            "concept"
        )

        problems = concept.get(
            "problems",
            []
        )

        if (
            concept_id
            and concept_name
            and mastery is not None
            and problems
        ):

            valid.append(
                concept
            )

    valid.sort(
        key=lambda x: float(
            x["mastery"]
        )
    )

    if len(valid) < 2:

        pytest.skip(
            "At least two weak concepts with "
            "retrieved problems are required."
        )

    return valid


# ============================================================
# BUILD EVALUATOR STATE
# ============================================================

def build_evaluator_state(
    concept,
    mastery
):

    concept_id = concept[
        "concept_id"
    ]

    concept_name = concept[
        "concept"
    ]

    problem = concept[
        "problems"
    ][0]

    question = (
        f"Explain the main condition or principle "
        f"associated with the concept {concept_name}."
    )

    learner_answer = (
        f"The learner correctly explains "
        f"the main principle of {concept_name}."
    )

    return {

        "student_id": STUDENT_ID,

        "learner_answer": learner_answer,

        "current_question": question,

        "current_concept_id": concept_id,

        "plan": {

            "priority_concepts": [
                concept_name
            ],

            "primary_concept": concept_name,

            "learning_objective": (
                f"Understand {concept_name}."
            ),

            "pedagogical_strategy": (
                "Explain and verify understanding."
            ),

            "selected_problems": [
                problem["problem_id"]
            ],

            "justification": (
                f"The learner requires practice "
                f"on {concept_name}."
            )
        },

        "graph_context": {

            "student_id": STUDENT_ID,

            "weak_concepts": [

                {

                    "concept_id": concept_id,

                    "concept": concept_name,

                    "concept_en": concept.get(
                        "concept_en",
                        concept_name
                    ),

                    "mastery": mastery,

                    "mastery_percentage": round(
                        mastery * 100,
                        2
                    ),

                    "prerequisites": concept.get(
                        "prerequisites",
                        []
                    ),

                    "related_concepts": concept.get(
                        "related_concepts",
                        []
                    ),

                    "problems": [
                        problem
                    ]
                }
            ]
        },

        "learner_state": {

            "source": "BKT",

            "concepts": {

                concept_id: {

                    "concept_id": concept_id,

                    "concept": concept_name,

                    "mastery": mastery,

                    "mastery_percentage": round(
                        mastery * 100,
                        2
                    ),

                    "level": "low"
                }
            }
        },

        "explanation": {

            "response": {

                "learning_check_question":
                    question
            }
        },

        "recommendations": [

            {

                "problem_id":
                    problem["problem_id"],

                "title":
                    problem.get("title"),

                "concept":
                    concept_name,

                "reason":
                    f"Practice {concept_name}."
            }
        ],

        "cycle": 0,

        "next_step": None,

        "error": None
    }


# ============================================================
# MAIN TEST
# ============================================================

def test_persisted_state_drives_new_session_planning():

    print()
    print("=" * 80)
    print("PERSISTED LEARNER STATE → NEW SESSION ADAPTATION TEST")
    print("=" * 80)

    # ========================================================
    # SESSION 1
    # ========================================================

    print()
    print("=" * 80)
    print("SESSION 1 — INITIAL LEARNER STATE")
    print("=" * 80)

    initial_context = retrieve_graph_context()

    candidates = find_candidate_concepts(
        initial_context
    )

    weakest = candidates[0]
    second_weakest = candidates[1]

    weakest_mastery_before = float(
        weakest["mastery"]
    )

    second_mastery = float(
        second_weakest["mastery"]
    )

    print()
    print(
        "Initial weakest concept:",
        weakest["concept"]
    )

    print(
        "Initial weakest mastery:",
        weakest_mastery_before
    )

    print(
        "Second weakest concept:",
        second_weakest["concept"]
    )

    print(
        "Second weakest mastery:",
        second_mastery
    )

    # ========================================================
    # SESSION 1 — BKT UPDATE
    # ========================================================

    repository_session_1 = create_repository()

    try:

        evaluator = EvaluatorAgent(
            llm=MockEvaluatorLLM(),
            learner_state_repository=(
                repository_session_1
            )
        )

        evaluator_state = build_evaluator_state(
            concept=weakest,
            mastery=weakest_mastery_before
        )

        result = evaluator.run(
            evaluator_state
        )

        evaluation = result.get(
            "evaluation",
            {}
        )

        assert evaluation, (
            "Session 1 evaluator returned no evaluation."
        )

        assert evaluation.get(
            "status"
        ) == "success", (
            f"Session 1 evaluator failed: {evaluation}"
        )

        assert evaluation.get(
            "result"
        ) == "correct", (
            f"Expected correct evaluation: {evaluation}"
        )

        bkt_update = result.get(
            "learner_state",
            {}
        ).get(
            "last_bkt_update"
        )

        assert bkt_update is not None, (
            "Session 1 did not produce a BKT update."
        )

        assert bkt_update.get(
            "neo4j_persisted"
        ) is True, (
            "Session 1 BKT state was not persisted."
        )

        mastery_after = float(
            bkt_update[
                "mastery_after"
            ]
        )

        assert mastery_after > (
            weakest_mastery_before
        ), (
            "Correct response did not increase mastery."
        )

        print()
        print(
            "Session 1 BKT update:"
        )

        print(
            f"  {weakest['concept']}: "
            f"{weakest_mastery_before:.6f}"
            f" → "
            f"{mastery_after:.6f}"
        )

        # ====================================================
        # VERIFY NEO4J
        # ====================================================

        persisted = (
            repository_session_1.get_mastery(
                student_id=STUDENT_ID,
                concept_id=weakest["concept_id"]
            )
        )

        assert persisted is not None

        persisted_mastery = float(
            persisted[
                "mastery_probability"
            ]
        )

        assert persisted_mastery == pytest.approx(
            mastery_after
        )

        print()
        print(
            "Neo4j persisted mastery:",
            persisted_mastery
        )

    finally:

        repository_session_1.close()

    # ========================================================
    # IMPORTANT:
    #
    # Session 1 is now completely terminated.
    #
    # No repository object is reused.
    # No evaluator state is reused.
    # No GraphRAG context is reused.
    # No Planner state is reused.
    # ========================================================

    print()
    print(
        "[SESSION 1 CLOSED]"
    )

    # ========================================================
    # SESSION 2
    # ========================================================

    print()
    print("=" * 80)
    print("SESSION 2 — NEW GRAPHRAG + NEW PLANNER")
    print("=" * 80)

    # ========================================================
    # NEW GRAPHRAG RETRIEVER
    # ========================================================

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    retriever_session_2 = GraphRAGRetriever(
        uri=uri,
        username=username,
        password=password
    )

    try:

        graph_context_raw_session_2 = (
            retriever_session_2.retrieve(
                student_id=STUDENT_ID,
                mastery_threshold=MASTERY_THRESHOLD,
                problems_per_concept=PROBLEMS_PER_CONCEPT
            )
        )

    finally:

        retriever_session_2.close()

    assert graph_context_raw_session_2, (
        "Session 2 GraphRAG returned no context."
    )

    # ========================================================
    # NEW CONTEXT BUILDER
    # ========================================================

    context_builder_session_2 = (
        GraphRAGContextBuilder()
    )

    graph_context_session_2 = (
        context_builder_session_2.build(
            graph_context_raw_session_2
        )
    )

    weak_concepts_session_2 = (
        graph_context_session_2.get(
            "weak_concepts",
            []
        )
    )

    assert weak_concepts_session_2, (
        "Session 2 GraphRAG returned no weak concepts."
    )

    print()
    print(
        "Session 2 GraphRAG learner state:"
    )

    for concept in weak_concepts_session_2:

        print(
            f"  {concept['concept']} "
            f"({concept['concept_id']})"
            f" → mastery="
            f"{concept['mastery']}"
        )

    # ========================================================
    # VERIFY PERSISTED STATE WAS RECOVERED
    # ========================================================

    recovered_target = next(
        (
            concept
            for concept
            in weak_concepts_session_2
            if concept["concept_id"]
            == weakest["concept_id"]
        ),
        None
    )

    # ========================================================
    # IMPORTANT CASE
    #
    # If the correct BKT update moved the target above
    # the GraphRAG threshold, it will no longer be returned.
    #
    # This is itself valid evidence that persistence affected
    # GraphRAG retrieval.
    # ========================================================

    if recovered_target is None:

        print()
        print(
            "Target concept is no longer in GraphRAG weak concepts."
        )

        print(
            "This means its persisted mastery crossed "
            "the retrieval threshold."
        )

        assert mastery_after >= (
            MASTERY_THRESHOLD - 1e-9
        ), (
            "Target disappeared from GraphRAG although "
            "its persisted mastery is below the threshold."
        )

        print()
        print(
            "✓ Neo4j persistence changed GraphRAG retrieval."
        )

        print(
            "✓ New Session 2 observed the persisted learner state."
        )

        pytest.skip(
            "Persistence affected GraphRAG retrieval, "
            "but target concept crossed the threshold; "
            "therefore Planner-level decision comparison "
            "cannot be performed in this run."
        )

    recovered_mastery = float(
        recovered_target["mastery"]
    )

    print()
    print(
        "Persisted target mastery recovered by GraphRAG:",
        recovered_mastery
    )

    assert recovered_mastery == pytest.approx(
        mastery_after
    ), (
        "Session 2 GraphRAG did not recover the "
        "persisted mastery value."
    )

    print()
    print(
        "✓ Session 2 GraphRAG recovered persisted BKT state."
    )

    # ========================================================
    # BUILD FRESH LEARNER STATE FOR PLANNER
    # ========================================================

    concepts_for_planner = {}

    for concept in weak_concepts_session_2:

        concepts_for_planner[
            concept["concept_id"]
        ] = {

            "concept_id":
                concept["concept_id"],

            "concept":
                concept["concept"],

            "mastery":
                float(
                    concept["mastery"]
                ),

            "mastery_percentage":
                round(
                    float(
                        concept["mastery"]
                    ) * 100,
                    2
                ),

            "level":
                "low"
        }

    planner_state = {

        "student_id":
            STUDENT_ID,

        "learner_state": {

            "source":
                "BKT",

            "concepts":
                concepts_for_planner
        },

        "weak_concepts":
            weak_concepts_session_2,

        "graph_context":
            graph_context_session_2,

        "learning_goal":
            (
                "Adapt the learning path according "
                "to the learner's persisted mastery state."
            ),

        "plan": {},

        "current_question":
            None,

        "learner_answer":
            "",

        "explanation":
            {},

        "recommendations":
            [],

        "evaluation":
            {},

        "cycle":
            0,

        "current_concept_id":
            "",

        "current_problem_id":
            "",

        "next_step":
            None,

        "error":
            None
    }

    # ========================================================
    # FRESH REAL PLANNER
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        "SESSION 2 — REAL PLANNER"
    )

    print(
        "=" * 80
    )

    llm_session_2 = OpenRouterClient()

    planner_session_2 = PlannerAgent(
        llm=llm_session_2
    )

    planner_result = planner_session_2.run(
        planner_state
    )

    assert planner_result is not None

    assert not planner_result.get(
        "error"
    ), (
        "Session 2 Planner failed.\n"
        f"Error: {planner_result.get('error')}\n"
        f"State: {planner_result}"
    )

    plan_session_2 = planner_result.get(
        "plan",
        {}
    )

    assert plan_session_2, (
        "Session 2 Planner returned no plan."
    )

    assert plan_session_2.get(
        "status"
    ) == "success", (
        f"Session 2 Planner did not succeed:\n"
        f"{plan_session_2}"
    )

    # ========================================================
    # VALIDATE ADAPTIVE DECISION
    # ========================================================

    primary_concept_session_2 = (
        plan_session_2.get(
            "primary_concept"
        )
    )

    priority_concepts_session_2 = (
        plan_session_2.get(
            "priority_concepts",
            []
        )
    )

    selected_problems_session_2 = (
        plan_session_2.get(
            "selected_problems",
            []
        )
    )

    assert priority_concepts_session_2, (
        "Session 2 Planner produced no priority concepts."
    )

    print()
    print(
        "=" * 80
    )

    print(
        "SESSION 2 ADAPTIVE DECISION"
    )

    print(
        "=" * 80
    )

    print(
        "Primary concept:",
        primary_concept_session_2
    )

    print(
        "Priority concepts:",
        priority_concepts_session_2
    )

    print(
        "Selected problems:",
        selected_problems_session_2
    )

    # ========================================================
    # COMPUTE EXPECTED PRIORITY LOCALLY
    #
    # This is independent of the LLM.
    # It reproduces the deterministic Planner rule:
    #
    # lowest BKT mastery = primary concept
    # ========================================================

    ordered_session_2 = sorted(
        weak_concepts_session_2,
        key=lambda x: float(
            x["mastery"]
        )
    )

    expected_primary = (
        ordered_session_2[0]["concept"]
    )

    expected_mastery = float(
        ordered_session_2[0]["mastery"]
    )

    print()
    print(
        "Expected primary concept from "
        "persisted BKT state:",
        expected_primary
    )

    print(
        "Expected mastery:",
        expected_mastery
    )

    # ========================================================
    # CORE ADAPTATION ASSERTION
    # ========================================================

    assert (
        primary_concept_session_2
        == expected_primary
    ), (
        "Planner did not select the concept corresponding "
        "to the lowest persisted mastery.\n\n"
        f"Expected: {expected_primary}\n"
        f"Received: {primary_concept_session_2}\n"
        f"Session 2 concepts: {weak_concepts_session_2}"
    )

    print()
    print(
        "✓ Planner decision matches persisted learner state."
    )

    # ========================================================
    # VERIFY SELECTED PROBLEM BELONGS TO PRIMARY CONCEPT
    # ========================================================

    primary_context = next(
        (
            concept
            for concept
            in weak_concepts_session_2
            if concept["concept"]
            == primary_concept_session_2
        ),
        None
    )

    assert primary_context is not None, (
        "Planner selected a concept that was not "
        "present in the retrieved GraphRAG context."
    )

    available_problem_ids = [

        problem["problem_id"]

        for problem
        in primary_context.get(
            "problems",
            []
        )

        if problem.get(
            "problem_id"
        )
    ]

    for problem_id in selected_problems_session_2:

        assert problem_id in available_problem_ids, (
            f"Planner selected problem {problem_id}, "
            f"but it was not retrieved for the primary concept."
        )

    print()
    print(
        "✓ Planner selected only GraphRAG-retrieved problems."
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 80)
    print(
        "PERSISTENT ADAPTATION TEST PASSED"
    )
    print("=" * 80)

    print()
    print(
        "SESSION 1"
    )

    print(
        f"  Target concept: "
        f"{weakest['concept']}"
    )

    print(
        f"  Mastery before: "
        f"{weakest_mastery_before:.6f}"
    )

    print(
        f"  Mastery after:  "
        f"{mastery_after:.6f}"
    )

    print()
    print(
        "SESSION 2"
    )

    print(
        f"  Recovered mastery: "
        f"{recovered_mastery:.6f}"
    )

    print(
        f"  Planner primary concept: "
        f"{primary_concept_session_2}"
    )

    print(
        f"  Expected primary concept: "
        f"{expected_primary}"
    )

    print()
    print(
        "✓ Session 1 updated BKT."
    )

    print(
        "✓ BKT state was persisted in Neo4j."
    )

    print(
        "✓ Session 1 was terminated."
    )

    print(
        "✓ Session 2 created a new GraphRAG retrieval."
    )

    print(
        "✓ Session 2 recovered the persisted learner state."
    )

    print(
        "✓ A fresh Planner consumed the recovered state."
    )

    print(
        "✓ Planner decision matched persisted mastery."
    )

    print()
    print(
        "✓ PERSISTED LEARNER STATE "
        "DRIVES ADAPTIVE PLANNING"
    )

    print("=" * 80)