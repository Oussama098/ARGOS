import sys
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

import pytest


# ============================================================================
# PROJECT PATH
# ============================================================================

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

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

MASTERY_THRESHOLD = 0.70
PROBLEMS_PER_CONCEPT = 3


# ============================================================================
# HELPERS
# ============================================================================

def get_concept_state(repository, student_id, concept_id):
    """
    Retrieve the current learner mastery directly from Neo4j.
    """
    return repository.get_mastery(
        student_id,
        concept_id,
    )


def get_graphrag_state(
    retriever,
    context_builder,
    student_id,
):
    """
    Retrieve weak learner concepts through GraphRAG and transform
    the raw GraphRAG result into the context consumed by the Planner.
    """

    raw_graph_context = retriever.retrieve(
        student_id=student_id,
        mastery_threshold=MASTERY_THRESHOLD,
        problems_per_concept=PROBLEMS_PER_CONCEPT,
    )

    return context_builder.build(
        raw_graph_context
    )


def extract_mastery(profile, concept_id):
    """
    Extract one concept's mastery from a GraphRAG profile.

    Returns None if the concept is not present in the weak profile.
    """

    for concept in profile.get(
        "weak_concepts",
        [],
    ):

        if concept.get("concept_id") == concept_id:

            return float(
                concept["mastery"]
            )

    return None


def build_learner_state(graph_context):
    """
    Convert GraphRAG learner context into the learner_state structure
    expected by PlannerAgent.run().
    """

    concepts = {}

    for concept in graph_context.get(
        "weak_concepts",
        [],
    ):

        mastery = float(
            concept.get(
                "mastery",
                0.0,
            )
        )

        if mastery >= 0.80:
            level = "mastered"

        elif mastery >= 0.50:
            level = "developing"

        else:
            level = "low"

        concepts[
            concept["concept_id"]
        ] = {
            "concept_id": concept["concept_id"],
            "concept": concept["concept"],
            "mastery": mastery,
            "mastery_percentage": round(
                mastery * 100,
                2,
            ),
            "level": level,
        }

    return {
        "source": "BKT",
        "concepts": concepts,
    }


def run_planner(
    planner,
    student_id,
    graph_context,
):
    """
    Run PlannerAgent using its actual API.

    The Planner returns concept NAMES, not concept IDs.
    """

    learner_state = build_learner_state(
        graph_context
    )

    print()
    print("=" * 70)
    print("PLANNER LEARNER STATE")
    print("=" * 70)

    print(learner_state)

    state = {
        "student_id": student_id,
        "learner_state": learner_state,
        "weak_concepts": graph_context.get(
            "weak_concepts",
            [],
        ),
        "plan": {},
        "error": None,
    }

    result = planner.run(state)

    assert result.get("error") is None, (
        f"Planner failed: {result.get('error')}"
    )

    plan = result.get("plan")

    assert plan is not None, (
        "Planner returned no plan."
    )

    assert plan.get("status") == "success", (
        f"Unexpected planner status: "
        f"{plan.get('status')}"
    )

    return plan


def print_state(title, profile):
    """
    Print the current GraphRAG learner state.
    """

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    for concept in profile.get(
        "weak_concepts",
        [],
    ):

        print(
            f"{concept.get('concept')} "
            f"({concept.get('concept_id')}) "
            f"→ mastery={concept.get('mastery'):.6f}"
        )


def print_plan(
    title,
    plan,
):
    """
    Print the Planner decision.
    """

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"Priority concepts : "
        f"{plan.get('priority_concepts')}"
    )

    print(
        f"Primary concept   : "
        f"{plan.get('primary_concept')}"
    )

    print(
        f"Selected problems : "
        f"{plan.get('selected_problems')}"
    )


# ============================================================================
# TEST
# ============================================================================

def test_continuous_bkt_adaptation_changes_learning_path():

    print()
    print("=" * 80)
    print(
        "CONTINUOUS BKT ADAPTATION "
        "→ DYNAMIC LEARNING PATH TEST"
    )
    print("=" * 80)

    repository = LearnerStateRepository(
        uri=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
    )

    retriever = GraphRAGRetriever(
        uri=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
    )

    context_builder = GraphRAGContextBuilder()

    planner = PlannerAgent(
        OpenRouterClient()
    )

    bkt = BKTUpdater()

    # ------------------------------------------------------------------------
    # STEP 1 — FIND TWO EXISTING WEAK CONCEPTS
    # ------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("STEP 1 — FIND EXISTING LEARNER CONCEPTS")
    print("=" * 80)

    initial_profile = get_graphrag_state(
        retriever,
        context_builder,
        STUDENT_ID,
    )

    weak_concepts = initial_profile.get(
        "weak_concepts",
        [],
    )

    if len(weak_concepts) < 2:

        repository.close()
        retriever.close()

        raise AssertionError(
            "At least two weak concepts with associated problems "
            "are required."
        )

    target = weak_concepts[0]
    second = weak_concepts[1]

    target_id = target["concept_id"]
    second_id = second["concept_id"]

    target_name = target["concept"]
    second_name = second["concept"]

    print()
    print(
        f"TARGET : {target_name} ({target_id})"
    )

    print(
        f"SECOND : {second_name} ({second_id})"
    )

    # ------------------------------------------------------------------------
    # STEP 2 — SAVE ORIGINAL NEO4J STATE
    # ------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("STEP 2 — SAVE ORIGINAL NEO4J STATE")
    print("=" * 80)

    original_target = get_concept_state(
        repository,
        STUDENT_ID,
        target_id,
    )

    original_second = get_concept_state(
        repository,
        STUDENT_ID,
        second_id,
    )

    print(
        f"{target_name}: "
        f"{original_target['mastery_probability']}"
    )

    print(
        f"{second_name}: "
        f"{original_second['mastery_probability']}"
    )

    # ------------------------------------------------------------------------
    # CONTROLLED INITIAL STATE
    # ------------------------------------------------------------------------

    controlled_target = 0.20
    controlled_second = 0.25

    history = []

    try:

        # ====================================================================
        # STEP 3 — CREATE CONTROLLED INITIAL STATE
        # ====================================================================

        print()
        print("=" * 80)
        print("STEP 3 — CREATE CONTROLLED INITIAL STATE")
        print("=" * 80)

        repository.update_mastery(
            STUDENT_ID,
            target_id,
            controlled_target,
            bkt.update_level(
                controlled_target
            ),
        )

        repository.update_mastery(
            STUDENT_ID,
            second_id,
            controlled_second,
            bkt.update_level(
                controlled_second
            ),
        )

        print(
            f"{target_name}: "
            f"{controlled_target:.6f}"
        )

        print(
            f"{second_name}: "
            f"{controlled_second:.6f}"
        )

        # ====================================================================
        # SESSION 1 — INITIAL DECISION
        # ====================================================================

        print()
        print("=" * 80)
        print("SESSION 1 — INITIAL PLANNER DECISION")
        print("=" * 80)

        profile_1 = get_graphrag_state(
            retriever,
            context_builder,
            STUDENT_ID,
        )

        print_state(
            "SESSION 1 GRAPHRAG STATE",
            profile_1,
        )

        plan_1 = run_planner(
            planner,
            STUDENT_ID,
            profile_1,
        )

        print_plan(
            "SESSION 1 PLANNER DECISION",
            plan_1,
        )

        primary_1 = plan_1[
            "primary_concept"
        ]

        # IMPORTANT:
        # Planner returns concept NAMES, not concept IDs.
        assert primary_1 == target_name, (
            f"Expected initial primary concept "
            f"'{target_name}', got '{primary_1}'."
        )

        history.append(
            {
                "event": "initial",
                "target_mastery": controlled_target,
                "second_mastery": controlled_second,
                "primary": primary_1,
            }
        )

        print()
        print(
            f"✓ Initial primary = "
            f"{target_name}"
        )

        # ====================================================================
        # EVENT 1 — CORRECT RESPONSE ON TARGET
        # ====================================================================

        print()
        print("=" * 80)
        print(
            f"EVENT 1 — CORRECT RESPONSE ON "
            f"{target_name}"
        )
        print("=" * 80)

        current_target = get_concept_state(
            repository,
            STUDENT_ID,
            target_id,
        )[
            "mastery_probability"
        ]

        update_1 = bkt.update_with_details(
            current_target,
            1,
        )

        mastery_1 = update_1[
            "mastery_after"
        ]

        print()
        print("BKT update:")

        print(
            f"  Concept: "
            f"{target_name}"
        )

        print(
            "  Response: 1 (correct)"
        )

        print(
            f"  Before: "
            f"{current_target:.6f}"
        )

        print(
            f"  Posterior: "
            f"{update_1['posterior_mastery']:.6f}"
        )

        print(
            f"  After: "
            f"{mastery_1:.6f}"
        )

        repository.update_mastery(
            STUDENT_ID,
            target_id,
            mastery_1,
            update_1["level_after"],
        )

        persisted_1 = get_concept_state(
            repository,
            STUDENT_ID,
            target_id,
        )[
            "mastery_probability"
        ]

        assert abs(
            persisted_1 - mastery_1
        ) < 1e-10

        print()
        print(
            f"Neo4j persisted mastery: "
            f"{persisted_1:.6f}"
        )

        # ====================================================================
        # SESSION 2 — AFTER EVENT 1
        # ====================================================================

        print()
        print("=" * 80)
        print("SESSION 2 — AFTER EVENT 1")
        print("=" * 80)

        profile_2 = get_graphrag_state(
            retriever,
            context_builder,
            STUDENT_ID,
        )

        print_state(
            "SESSION 2 GRAPHRAG STATE",
            profile_2,
        )

        recovered_1 = extract_mastery(
            profile_2,
            target_id,
        )

        assert recovered_1 is not None

        assert abs(
            recovered_1 - mastery_1
        ) < 1e-10

        print()
        print(
            f"GraphRAG recovered mastery: "
            f"{recovered_1:.6f}"
        )

        plan_2 = run_planner(
            planner,
            STUDENT_ID,
            profile_2,
        )

        print_plan(
            "SESSION 2 PLANNER DECISION",
            plan_2,
        )

        primary_2 = plan_2[
            "primary_concept"
        ]

        assert mastery_1 > controlled_second, (
            f"Expected {target_name} mastery "
            f"({mastery_1:.6f}) to exceed "
            f"{second_name} mastery "
            f"({controlled_second:.6f})."
        )

        assert primary_2 == second_name, (
            f"Expected priority to shift to "
            f"'{second_name}', got '{primary_2}'."
        )

        print()
        print(
            "✓ PRIORITY SHIFT DETECTED"
        )

        print(
            f"  Before: {target_name}"
        )

        print(
            f"  After : {second_name}"
        )

        history.append(
            {
                "event": "correct_target",
                "target_mastery": mastery_1,
                "second_mastery": controlled_second,
                "primary": primary_2,
            }
        )

        # ====================================================================
        # EVENT 2 — CORRECT RESPONSE ON SECOND
        # ====================================================================

        print()
        print("=" * 80)
        print(
            f"EVENT 2 — CORRECT RESPONSE ON "
            f"{second_name}"
        )
        print("=" * 80)

        current_second = get_concept_state(
            repository,
            STUDENT_ID,
            second_id,
        )[
            "mastery_probability"
        ]

        update_2 = bkt.update_with_details(
            current_second,
            1,
        )

        mastery_2 = update_2[
            "mastery_after"
        ]

        print()
        print("BKT update:")

        print(
            f"  Concept: "
            f"{second_name}"
        )

        print(
            "  Response: 1 (correct)"
        )

        print(
            f"  Before: "
            f"{current_second:.6f}"
        )

        print(
            f"  Posterior: "
            f"{update_2['posterior_mastery']:.6f}"
        )

        print(
            f"  After: "
            f"{mastery_2:.6f}"
        )

        repository.update_mastery(
            STUDENT_ID,
            second_id,
            mastery_2,
            update_2["level_after"],
        )

        persisted_2 = get_concept_state(
            repository,
            STUDENT_ID,
            second_id,
        )[
            "mastery_probability"
        ]

        assert abs(
            persisted_2 - mastery_2
        ) < 1e-10

        print()
        print(
            f"Neo4j persisted mastery: "
            f"{persisted_2:.6f}"
        )

        # ====================================================================
        # SESSION 3 — AFTER EVENT 2
        # ====================================================================

        print()
        print("=" * 80)
        print("SESSION 3 — AFTER EVENT 2")
        print("=" * 80)

        profile_3 = get_graphrag_state(
            retriever,
            context_builder,
            STUDENT_ID,
        )

        print_state(
            "SESSION 3 GRAPHRAG STATE",
            profile_3,
        )

        # Verify the two states directly in Neo4j.
        recovered_target_2 = get_concept_state(
            repository,
            STUDENT_ID,
            target_id,
        )[
            "mastery_probability"
        ]

        recovered_second_2 = get_concept_state(
            repository,
            STUDENT_ID,
            second_id,
        )[
            "mastery_probability"
        ]

        assert abs(
            recovered_target_2 - mastery_1
        ) < 1e-10

        assert abs(
            recovered_second_2 - mastery_2
        ) < 1e-10

        print()
        print(
            "Neo4j state after Event 2:"
        )

        print(
            f"  {target_name}: "
            f"{recovered_target_2:.6f}"
        )

        print(
            f"  {second_name}: "
            f"{recovered_second_2:.6f}"
        )

        plan_3 = run_planner(
            planner,
            STUDENT_ID,
            profile_3,
        )

        print_plan(
            "SESSION 3 PLANNER DECISION",
            plan_3,
        )

        primary_3 = plan_3[
            "primary_concept"
        ]

        expected_after_event_2 = min(
            [
                (
                    recovered_target_2,
                    target_name,
                ),
                (
                    recovered_second_2,
                    second_name,
                ),
            ],
            key=lambda x: x[0],
        )[1]

        assert primary_3 == expected_after_event_2, (
            f"Planner selected "
            f"'{primary_3}', but expected "
            f"'{expected_after_event_2}' from "
            f"the current mastery values."
        )

        print()
        print(
            "✓ PLANNER RECOMPUTED PRIORITY "
            "AFTER EVENT 2"
        )

        history.append(
            {
                "event": "correct_second",
                "target_mastery": recovered_target_2,
                "second_mastery": recovered_second_2,
                "primary": primary_3,
            }
        )

        # ====================================================================
        # EVENT 3 — INCORRECT RESPONSE ON CURRENT PRIORITY
        # ====================================================================

        print()
        print("=" * 80)
        print(
            f"EVENT 3 — INCORRECT RESPONSE ON "
            f"{primary_3}"
        )
        print("=" * 80)

        if primary_3 == target_name:

            event_concept_id = target_id
            event_concept_name = target_name

        elif primary_3 == second_name:

            event_concept_id = second_id
            event_concept_name = second_name

        else:

            raise AssertionError(
                "Planner selected an unexpected "
                f"concept: {primary_3}"
            )

        current_event_mastery = get_concept_state(
            repository,
            STUDENT_ID,
            event_concept_id,
        )[
            "mastery_probability"
        ]

        update_3 = bkt.update_with_details(
            current_event_mastery,
            0,
        )

        mastery_3 = update_3[
            "mastery_after"
        ]

        print()
        print("BKT update:")

        print(
            f"  Concept: "
            f"{event_concept_name}"
        )

        print(
            "  Response: 0 (incorrect)"
        )

        print(
            f"  Before: "
            f"{current_event_mastery:.6f}"
        )

        print(
            f"  Posterior: "
            f"{update_3['posterior_mastery']:.6f}"
        )

        print(
            f"  After: "
            f"{mastery_3:.6f}"
        )

        repository.update_mastery(
            STUDENT_ID,
            event_concept_id,
            mastery_3,
            update_3["level_after"],
        )

        persisted_3 = get_concept_state(
            repository,
            STUDENT_ID,
            event_concept_id,
        )[
            "mastery_probability"
        ]

        assert abs(
            persisted_3 - mastery_3
        ) < 1e-10

        print()
        print(
            f"Neo4j persisted mastery: "
            f"{persisted_3:.6f}"
        )

        # ====================================================================
        # SESSION 4 — AFTER EVENT 3
        # ====================================================================

        print()
        print("=" * 80)
        print("SESSION 4 — AFTER EVENT 3")
        print("=" * 80)

        profile_4 = get_graphrag_state(
            retriever,
            context_builder,
            STUDENT_ID,
        )

        print_state(
            "SESSION 4 GRAPHRAG STATE",
            profile_4,
        )

        # Retrieve final values directly from Neo4j.
        final_target = get_concept_state(
            repository,
            STUDENT_ID,
            target_id,
        )[
            "mastery_probability"
        ]

        final_second = get_concept_state(
            repository,
            STUDENT_ID,
            second_id,
        )[
            "mastery_probability"
        ]

        expected_after_event_3 = min(
            [
                (
                    final_target,
                    target_name,
                ),
                (
                    final_second,
                    second_name,
                ),
            ],
            key=lambda x: x[0],
        )[1]

        plan_4 = run_planner(
            planner,
            STUDENT_ID,
            profile_4,
        )

        print_plan(
            "SESSION 4 PLANNER DECISION",
            plan_4,
        )

        primary_4 = plan_4[
            "primary_concept"
        ]

        assert primary_4 == expected_after_event_3, (
            f"Planner selected "
            f"'{primary_4}', but expected "
            f"'{expected_after_event_3}'."
        )

        print()
        print(
            "✓ PLANNER RESPONDED TO "
            "THE INCORRECT RESPONSE"
        )

        history.append(
            {
                "event": "incorrect_current_priority",
                "target_mastery": final_target,
                "second_mastery": final_second,
                "primary": primary_4,
            }
        )

        # ====================================================================
        # FINAL SUMMARY
        # ====================================================================

        print()
        print("=" * 80)
        print("CONTINUOUS ADAPTATION SUMMARY")
        print("=" * 80)

        for item in history:

            print(
                f"{item['event']:>25} | "
                f"{target_name}="
                f"{item['target_mastery']:.6f} | "
                f"{second_name}="
                f"{item['second_mastery']:.6f} | "
                f"PRIMARY={item['primary']}"
            )

        print()
        print("=" * 80)
        print(
            "✓ CONTINUOUS ADAPTIVE "
            "LEARNING TEST PASSED"
        )
        print("=" * 80)

        print()
        print(
            "✓ BKT updated mastery after "
            "every learning event."
        )

        print(
            "✓ Every update was persisted "
            "in Neo4j."
        )

        print(
            "✓ New GraphRAG retrieval recovered "
            "the persisted learner state."
        )

        print(
            "✓ Planner recomputed pedagogical "
            "priority after each session."
        )

        print(
            "✓ Correct responses increased "
            "BKT mastery."
        )

        print(
            "✓ The incorrect response updated "
            "the learner state."
        )

        print(
            "✓ The learning path responded to "
            "the evolving learner state."
        )

        print()
        print(
            "BKT → Neo4j → GraphRAG → "
            "Planner → ADAPTIVE PATH"
        )

        print("=" * 80)

    finally:

        # ====================================================================
        # RESTORE ORIGINAL NEO4J STATE
        # ====================================================================

        print()
        print("=" * 80)
        print("RESTORING ORIGINAL NEO4J STATE")
        print("=" * 80)

        repository.update_mastery(
            STUDENT_ID,
            target_id,
            original_target[
                "mastery_probability"
            ],
            original_target[
                "mastery_level"
            ],
        )

        repository.update_mastery(
            STUDENT_ID,
            second_id,
            original_second[
                "mastery_probability"
            ],
            original_second[
                "mastery_level"
            ],
        )

        print(
            f"Restored {target_id}: "
            f"{original_target['mastery_probability']}"
        )

        print(
            f"Restored {second_id}: "
            f"{original_second['mastery_probability']}"
        )

        retriever.close()
        repository.close()

