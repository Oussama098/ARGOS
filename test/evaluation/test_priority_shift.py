import sys
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================================
# PROJECT IMPORTS
# ============================================================================

from agents.planner_agent import PlannerAgent
from retrieval.context_builder import GraphRAGContextBuilder
from retrieval.graphrag_retriever import GraphRAGRetriever
from learner_model.bkt_updater import BKTUpdater
from learner_model.learner_state_repository import LearnerStateRepository
from llm.openrouter_client import OpenRouterClient


# ============================================================================
# CONFIGURATION
# ============================================================================

STUDENT_ID = "U_1005897"

MASTERY_THRESHOLD = 0.70
PROBLEMS_PER_CONCEPT = 3

# Controlled values used only during this test.
INITIAL_TARGET_MASTERY = 0.20
INITIAL_SECOND_MASTERY = 0.30


# ============================================================================
# HELPERS
# ============================================================================

def build_learner_state(graph_context):
    """
    Build the learner_state consumed by the Planner from
    the fresh GraphRAG state.

    This is important because we do NOT want to reuse a stale
    learner state from a previous session.
    """

    concepts = {}

    for concept in graph_context.get("weak_concepts", []):
        concept_id = concept["concept_id"]

        concepts[concept_id] = {
            "concept_id": concept_id,
            "concept": concept["concept"],
            "mastery": float(concept["mastery"]),
            "mastery_percentage": float(
                concept.get(
                    "mastery_percentage",
                    concept["mastery"] * 100
                )
            ),
            "level": (
                "mastered"
                if concept["mastery"] >= 0.80
                else "developing"
                if concept["mastery"] >= 0.50
                else "low"
            )
        }

    return {
        "source": "BKT",
        "concepts": concepts
    }


def run_planner(
    planner,
    student_id,
    graph_context
):
    """
    Run the Planner using only the freshly retrieved
    GraphRAG learner state.
    """

    learner_state = build_learner_state(graph_context)

    state = {
        "student_id": student_id,
        "learner_state": learner_state,
        "weak_concepts": graph_context["weak_concepts"],
        "plan": {},
        "error": None
    }

    result = planner.run(state)

    assert result.get("error") is None, (
        f"Planner failed: {result.get('error')}"
    )

    plan = result.get("plan")

    assert plan is not None
    assert plan.get("status") == "success"

    return plan


def get_concept_by_name(graph_context, concept_name):
    for concept in graph_context["weak_concepts"]:
        if concept["concept"] == concept_name:
            return concept

    raise AssertionError(
        f"Concept '{concept_name}' was not found in GraphRAG context."
    )


# ============================================================================
# TEST
# ============================================================================

def test_bkt_priority_shift_changes_learning_path():

    print("\n")
    print("=" * 80)
    print("BKT PRIORITY SHIFT → LEARNING PATH ADAPTATION TEST")
    print("=" * 80)

    repository = LearnerStateRepository(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

    retriever = GraphRAGRetriever(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

    planner = PlannerAgent(
        llm=OpenRouterClient()
    )

    context_builder = GraphRAGContextBuilder()

    bkt = BKTUpdater()

    original_states = {}

    target_concept = None
    second_concept = None

    try:

        # ====================================================================
        # FIND TWO EXISTING WEAK CONCEPTS
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("STEP 1 — FIND EXISTING LEARNER CONCEPTS")
        print("=" * 80)

        initial_raw_context = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=MASTERY_THRESHOLD,
            problems_per_concept=PROBLEMS_PER_CONCEPT
        )

        if len(initial_raw_context) < 2:
            pytest.skip(
                "At least two weak concepts are required "
                "to demonstrate a priority shift."
            )

        initial_graph_context = context_builder.build(
            initial_raw_context
        )

        weak_concepts = initial_graph_context["weak_concepts"]

        if len(weak_concepts) < 2:
            pytest.skip(
                "At least two valid weak concepts are required."
            )

        # Sort by current mastery.
        weak_concepts = sorted(
            weak_concepts,
            key=lambda concept: float(concept["mastery"])
        )

        target_concept = weak_concepts[0]
        second_concept = weak_concepts[1]

        target_id = target_concept["concept_id"]
        target_name = target_concept["concept"]

        second_id = second_concept["concept_id"]
        second_name = second_concept["concept"]

        # Make sure both concepts have usable problems.
        if not target_concept.get("problems"):
            pytest.skip(
                f"Target concept '{target_name}' has no retrieved problems."
            )

        if not second_concept.get("problems"):
            pytest.skip(
                f"Second concept '{second_name}' has no retrieved problems."
            )

        print("\nSelected concepts:")
        print(
            f"  TARGET  : {target_name} "
            f"({target_id})"
        )
        print(
            f"  SECOND  : {second_name} "
            f"({second_id})"
        )

        # ====================================================================
        # SAVE ORIGINAL NEO4J STATE
        # ====================================================================

        target_original = repository.get_mastery(
            student_id=STUDENT_ID,
            concept_id=target_id
        )

        second_original = repository.get_mastery(
            student_id=STUDENT_ID,
            concept_id=second_id
        )

        original_states[target_id] = target_original
        original_states[second_id] = second_original

        print("\nOriginal Neo4j state:")
        print(
            f"  {target_name}: "
            f"{target_original['mastery_probability']}"
        )
        print(
            f"  {second_name}: "
            f"{second_original['mastery_probability']}"
        )

        # ====================================================================
        # CONTROLLED INITIAL STATE
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("STEP 2 — CREATE CONTROLLED INITIAL LEARNER STATE")
        print("=" * 80)

        target_controlled = repository.update_mastery(
            student_id=STUDENT_ID,
            concept_id=target_id,
            mastery_probability=INITIAL_TARGET_MASTERY,
            mastery_level=bkt.update_level(
                INITIAL_TARGET_MASTERY
            )
        )

        second_controlled = repository.update_mastery(
            student_id=STUDENT_ID,
            concept_id=second_id,
            mastery_probability=INITIAL_SECOND_MASTERY,
            mastery_level=bkt.update_level(
                INITIAL_SECOND_MASTERY
            )
        )

        print(
            f"\nControlled state:"
        )
        print(
            f"  {target_name}: "
            f"{target_controlled['mastery_probability']:.6f}"
        )
        print(
            f"  {second_name}: "
            f"{second_controlled['mastery_probability']:.6f}"
        )

        assert (
            target_controlled["mastery_probability"]
            < second_controlled["mastery_probability"]
        )

        # ====================================================================
        # SESSION 1 — FRESH GRAPHRAG
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("SESSION 1 — INITIAL ADAPTIVE DECISION")
        print("=" * 80)

        session_1_raw = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=MASTERY_THRESHOLD,
            problems_per_concept=PROBLEMS_PER_CONCEPT
        )

        session_1_context = context_builder.build(
            session_1_raw
        )

        target_session_1 = get_concept_by_name(
            session_1_context,
            target_name
        )

        second_session_1 = get_concept_by_name(
            session_1_context,
            second_name
        )

        print("\nSession 1 GraphRAG state:")

        print(
            f"  {target_name}: "
            f"{target_session_1['mastery']:.6f}"
        )

        print(
            f"  {second_name}: "
            f"{second_session_1['mastery']:.6f}"
        )

        plan_1 = run_planner(
            planner=planner,
            student_id=STUDENT_ID,
            graph_context=session_1_context
        )

        primary_1 = plan_1["primary_concept"]

        print("\nSession 1 Planner decision:")
        print(
            f"  Priority concepts: "
            f"{plan_1['priority_concepts']}"
        )
        print(
            f"  Primary concept: "
            f"{primary_1}"
        )

        assert primary_1 == target_name, (
            "The initially weakest concept should be selected "
            "as the primary concept."
        )

        print(
            f"\n✓ Initial primary concept = {target_name}"
        )

        # ====================================================================
        # LEARNING EVENT
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("STEP 3 — CORRECT LEARNING EVENT")
        print("=" * 80)

        mastery_before = repository.get_mastery(
            student_id=STUDENT_ID,
            concept_id=target_id
        )["mastery_probability"]

        bkt_result = bkt.update_with_details(
            mastery=mastery_before,
            response=1
        )

        mastery_after = bkt_result["mastery_after"]

        print("\nBKT update:")
        print(
            f"  Concept: {target_name}"
        )
        print(
            f"  Response: 1 (correct)"
        )
        print(
            f"  Mastery before: "
            f"{mastery_before:.6f}"
        )
        print(
            f"  Posterior mastery: "
            f"{bkt_result['posterior_mastery']:.6f}"
        )
        print(
            f"  Mastery after: "
            f"{mastery_after:.6f}"
        )
        print(
            f"  Level after: "
            f"{bkt_result['level_after']}"
        )

        assert mastery_after > mastery_before

        # Persist updated BKT state.
        persisted = repository.update_mastery(
            student_id=STUDENT_ID,
            concept_id=target_id,
            mastery_probability=mastery_after,
            mastery_level=bkt_result["level_after"]
        )

        assert (
            abs(
                persisted["mastery_probability"]
                - mastery_after
            )
            < 1e-12
        )

        print("\nNeo4j persistence:")
        print(
            f"  Persisted mastery: "
            f"{persisted['mastery_probability']:.6f}"
        )

        # The important condition for this experiment:
        # target must now be stronger than the second concept.
        assert mastery_after > INITIAL_SECOND_MASTERY, (
            "The controlled BKT update did not produce the "
            "expected priority inversion."
        )

        print(
            f"\n✓ {target_name} improved above "
            f"{second_name}"
        )

        # ====================================================================
        # SESSION 2 — NEW GRAPHRAG
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("SESSION 2 — NEW GRAPHRAG RETRIEVAL")
        print("=" * 80)

        # Explicitly create a fresh retriever session.
        retriever.close()

        retriever = GraphRAGRetriever(
            uri=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD")
        )

        session_2_raw = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=MASTERY_THRESHOLD,
            problems_per_concept=PROBLEMS_PER_CONCEPT
        )

        session_2_context = context_builder.build(
            session_2_raw
        )

        session_2_names = [
            concept["concept"]
            for concept in session_2_context["weak_concepts"]
        ]

        print("\nSession 2 GraphRAG state:")

        for concept in session_2_context["weak_concepts"]:
            print(
                f"  {concept['concept']} "
                f"({concept['concept_id']}) "
                f"→ mastery={concept['mastery']}"
            )

        # Verify persisted mastery was recovered.
        target_session_2 = get_concept_by_name(
            session_2_context,
            target_name
        )

        recovered_target_mastery = float(
            target_session_2["mastery"]
        )

        print(
            f"\nRecovered {target_name} mastery: "
            f"{recovered_target_mastery:.6f}"
        )

        assert abs(
            recovered_target_mastery - mastery_after
        ) < 1e-12

        print(
            "\n✓ Session 2 recovered the updated BKT state."
        )

        # ====================================================================
        # SESSION 2 — NEW PLANNER
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("SESSION 2 — ADAPTIVE PLANNER DECISION")
        print("=" * 80)

        plan_2 = run_planner(
            planner=planner,
            student_id=STUDENT_ID,
            graph_context=session_2_context
        )

        primary_2 = plan_2["primary_concept"]

        print("\nSession 2 Planner decision:")
        print(
            f"  Priority concepts: "
            f"{plan_2['priority_concepts']}"
        )
        print(
            f"  Primary concept: "
            f"{primary_2}"
        )
        print(
            f"  Previous primary: "
            f"{primary_1}"
        )

        # ====================================================================
        # CRITICAL PEDAGOGICAL ASSERTION
        # ====================================================================

        assert primary_2 == second_name, (
            "The Planner did not adapt after the learner improved "
            f"on '{target_name}'. "
            f"Expected new primary concept: '{second_name}', "
            f"received: '{primary_2}'."
        )

        assert primary_2 != primary_1

        print("\n")
        print("=" * 80)
        print("✓ PEDAGOGICAL PRIORITY SHIFT DETECTED")
        print("=" * 80)

        print(
            f"\nBefore learning:"
        )
        print(
            f"  {target_name} = "
            f"{INITIAL_TARGET_MASTERY:.6f}"
        )
        print(
            f"  {second_name} = "
            f"{INITIAL_SECOND_MASTERY:.6f}"
        )
        print(
            f"  → Primary = {primary_1}"
        )

        print(
            f"\nAfter one correct response:"
        )
        print(
            f"  {target_name} = "
            f"{mastery_after:.6f}"
        )
        print(
            f"  {second_name} = "
            f"{INITIAL_SECOND_MASTERY:.6f}"
        )
        print(
            f"  → Primary = {primary_2}"
        )

        print("\n")
        print("=" * 80)
        print("PERSISTED ADAPTIVE LEARNING PATH TEST PASSED")
        print("=" * 80)

        print("\n✓ BKT increased learner mastery.")
        print("✓ Updated mastery was persisted in Neo4j.")
        print("✓ A new GraphRAG session recovered the updated mastery.")
        print("✓ A new Planner consumed the recovered learner state.")
        print("✓ The weakest concept changed.")
        print("✓ The Planner selected a different primary concept.")
        print("✓ The learning path therefore changed.")
        print("\n✓ EVOLUTION OF MASTERY → CHANGE IN PEDAGOGICAL PRIORITY")
        print("=" * 80)

    finally:

        # ====================================================================
        # RESTORE ORIGINAL DATABASE STATE
        # ====================================================================

        print("\n")
        print("=" * 80)
        print("RESTORING ORIGINAL NEO4J STATE")
        print("=" * 80)

        for concept_id, original in original_states.items():

            try:

                restored = repository.update_mastery(
                    student_id=STUDENT_ID,
                    concept_id=concept_id,
                    mastery_probability=original[
                        "mastery_probability"
                    ],
                    mastery_level=original[
                        "mastery_level"
                    ]
                )

                print(
                    f"Restored {concept_id}: "
                    f"{restored['mastery_probability']}"
                )

            except Exception as restore_error:

                print(
                    f"WARNING: failed to restore "
                    f"{concept_id}: {restore_error}"
                )

        try:
            retriever.close()
        except Exception:
            pass

        try:
            repository.close()
        except Exception:
            pass

        print("=" * 80)

