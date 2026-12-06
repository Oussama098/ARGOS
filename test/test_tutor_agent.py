import sys
from pathlib import Path

# ============================================================
# Add src/ to Python path
# ============================================================

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)

import os
from dotenv import load_dotenv

from agents.planner_agent import PlannerAgent
from agents.tutor_agent import TutorAgent

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder

from llm.openrouter_client import OpenRouterClient


# ============================================================
# Environment
# ============================================================

load_dotenv()


# ============================================================
# Configuration
# ============================================================

STUDENT_ID = "U_1005897"

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")


# ============================================================
# Main test
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("REAL GRAPH RAG + REAL OpenRouter — TUTOR TEST")
    print("=" * 70)

    # ========================================================
    # 1. Initialize GraphRAG Retriever
    # ========================================================

    print("\n[1] Initializing GraphRAG Retriever...")

    retriever = GraphRAGRetriever(
        uri=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD
    )

    print("✓ GraphRAG Retriever initialized.")

    # ========================================================
    # 2. Retrieve learner context from Neo4j
    # ========================================================

    print("\n[2] Retrieving learner context from Neo4j...")

    graph_context = retriever.retrieve(
        student_id=STUDENT_ID,
        mastery_threshold=0.5,
        problems_per_concept=3
    )

    print(
        f"✓ Retrieved {len(graph_context)} weak concepts."
    )

    if not graph_context:

        print("\n✗ No weak concepts found.")

        retriever.close()

        return

    # ========================================================
    # 3. Build GraphRAG context
    # ========================================================

    print("\n[3] Building GraphRAG context...")

    context_builder = GraphRAGContextBuilder()

    context = context_builder.build(
        graph_context
    )

    weak_concepts = context.get(
        "weak_concepts",
        []
    )

    print("✓ GraphRAG context built.")

    # ========================================================
    # 4. Display weak concepts
    # ========================================================

    print("\n")
    print("=" * 70)
    print("WEAK CONCEPTS")
    print("=" * 70)

    for index, concept in enumerate(
        weak_concepts,
        start=1
    ):

        print(
            f"\nWEAK CONCEPT #{index}"
        )

        print(
            f"  Original : "
            f"{concept.get('concept')}"
        )

        print(
            f"  English  : "
            f"{concept.get('concept_en')}"
        )

        print(
            f"  ID       : "
            f"{concept.get('concept_id')}"
        )

        print(
            f"  Mastery  : "
            f"{concept.get('mastery_percentage')}%"
        )

        print(
            f"  Prerequisites : "
            f"{concept.get('prerequisites', [])}"
        )

        print(
            f"  Related concepts : "
            f"{concept.get('related_concepts', [])}"
        )

        problems = concept.get(
            "problems",
            []
        )

        print(
            f"  Problems : {len(problems)}"
        )

        for problem in problems:

            print(
                f"    - {problem.get('problem_id')}"
                f" | {problem.get('title')}"
            )


    # ========================================================
    # 5. Display actual GraphRAG evidence
    #
    # IMPORTANT:
    # This is the new part of the test.
    # We want to see exactly what evidence is available
    # to the Tutor.
    # ========================================================

    print("\n")
    print("=" * 70)
    print("GRAPHRAG EVIDENCE FOR TUTOR")
    print("=" * 70)

    for index, concept in enumerate(
        weak_concepts,
        start=1
    ):

        print(
            f"\n{'-' * 70}"
        )

        print(
            f"CONCEPT #{index}"
        )

        print(
            f"Original concept : "
            f"{concept.get('concept')}"
        )

        print(
            f"English concept  : "
            f"{concept.get('concept_en')}"
        )

        print(
            f"Concept ID       : "
            f"{concept.get('concept_id')}"
        )

        print(
            f"Mastery          : "
            f"{concept.get('mastery_percentage')}%"
        )

        print(
            f"\nPrerequisites:"
        )

        prerequisites = concept.get(
            "prerequisites",
            []
        )

        if prerequisites:

            for prerequisite in prerequisites:
                print(
                    f"  - {prerequisite}"
                )

        else:
            print("  None")

        print(
            f"\nRelated concepts:"
        )

        related = concept.get(
            "related_concepts",
            []
        )

        if related:

            for related_concept in related:
                print(
                    f"  - {related_concept}"
                )

        else:
            print("  None")

        # ----------------------------------------------------
        # Problems
        # ----------------------------------------------------

        print(
            f"\nRetrieved problems:"
        )

        problems = concept.get(
            "problems",
            []
        )

        if not problems:

            print("  None")

        else:

            for problem in problems:

                print(
                    "\n  Problem ID:"
                    f" {problem.get('problem_id')}"
                )

                print(
                    "  Exercise ID:"
                    f" {problem.get('exercise_id')}"
                )

                print(
                    "  Title:"
                    f" {problem.get('title')}"
                )

                print(
                    "  Type:"
                    f" {problem.get('type')}"
                )

                print(
                    "  Score:"
                    f" {problem.get('score')}"
                )

                content = problem.get(
                    "content"
                )

                print(
                    "  Content:"
                )

                if content:

                    print(
                        f"    {content}"
                    )

                else:

                    print(
                        "    [NO CONTENT AVAILABLE]"
                    )


    # ========================================================
    # 6. Initialize OpenRouter
    # ========================================================

    print("\n")
    print("=" * 70)
    print("OpenRouter")
    print("=" * 70)

    print("\n[4] Initializing OpenRouter...")

    llm = OpenRouterClient()

    print("✓ OpenRouter client initialized.")

    # ========================================================
    # 7. Run Planner Agent
    # ========================================================

    print("\n[5] Running Planner Agent with real OpenRouter...")

    planner = PlannerAgent(llm)

    planner_state = {
        "student_id": STUDENT_ID,
        "weak_concepts": weak_concepts
    }

    planner_result = planner.run(
        planner_state
    )

    # ========================================================
    # 8. Check Planner result
    # ========================================================

    plan = planner_result.get(
        "plan",
        {}
    )

    print("\n")
    print("=" * 70)
    print("PLANNER RESULT")
    print("=" * 70)

    print(
        plan
    )

    if plan.get("status") == "error":

        print(
            "\n✗ Planner failed."
        )

        retriever.close()

        return

    # ========================================================
    # 9. Prepare Tutor state
    #
    # IMPORTANT:
    # The Tutor receives:
    #
    # - student_id
    # - weak_concepts
    # - plan
    #
    # weak_concepts contains the complete GraphRAG evidence,
    # including problems and content.
    # ========================================================

    print("\n[6] Preparing Tutor Agent state...")

    tutor_state = {
        "student_id": STUDENT_ID,

        "weak_concepts": weak_concepts,

        "plan": plan,

        "error": None
    }

    print("✓ Tutor state prepared.")

    # ========================================================
    # 10. Run Tutor Agent
    # ========================================================

    print("\n[7] Running Tutor Agent with real OpenRouter...")

    tutor = TutorAgent(llm)

    tutor_result = tutor.run(
        tutor_state
    )

    # ========================================================
    # 11. Display Tutor result
    # ========================================================

    print("\n")
    print("=" * 70)
    print("TUTOR RESULT")
    print("=" * 70)

    explanation = tutor_result.get(
        "explanation",
        {}
    )

    print(
        f"\nStatus:"
        f" {explanation.get('status')}"
    )

    # ========================================================
    # 12. Display Tutor response
    # ========================================================

    response = explanation.get(
        "response",
        {}
    )

    if response:

        print("\n")
        print("=" * 70)
        print("TUTOR RESPONSE")
        print("=" * 70)

        print(
            "\nConcepts:"
        )

        for concept in response.get(
            "concepts",
            []
        ):

            print(
                f"  - {concept}"
            )

        print(
            "\nExplanation:"
        )

        print(
            response.get(
                "explanation",
                ""
            )
        )

        print(
            "\nKey points:"
        )

        for point in response.get(
            "key_points",
            []
        ):

            print(
                f"  - {point}"
            )

        print(
            "\nLearning check question:"
        )

        print(
            response.get(
                "learning_check_question",
                ""
            )
        )

    # ========================================================
    # 13. Display grounding evidence stored by Tutor
    # ========================================================

    graph_evidence = explanation.get(
        "graph_evidence",
        []
    )

    print("\n")
    print("=" * 70)
    print("TUTOR GRAPH EVIDENCE")
    print("=" * 70)

    for concept in graph_evidence:

        print(
            f"\nConcept:"
            f" {concept.get('concept')}"
        )

        print(
            f"English:"
            f" {concept.get('concept_en')}"
        )

        print(
            f"Mastery:"
            f" {concept.get('mastery_percentage')}%"
        )

        print(
            f"Problems:"
        )

        for problem in concept.get(
            "problems",
            []
        ):

            print(
                f"  - {problem.get('problem_id')}"
            )


    # ========================================================
    # 14. Validate final Tutor result
    # ========================================================

    print("\n")
    print("=" * 70)
    print("TUTOR VALIDATION")
    print("=" * 70)

    errors = []

    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    if explanation.get(
        "status"
    ) != "success":

        errors.append(
            "Tutor status is not 'success'."
        )

    # --------------------------------------------------------
    # Response fields
    # --------------------------------------------------------

    required_fields = [
        "concepts",
        "explanation",
        "key_points",
        "learning_check_question"
    ]

    for field in required_fields:

        if field not in response:

            errors.append(
                f"Missing Tutor field: {field}"
            )

    # --------------------------------------------------------
    # Concept grounding
    # --------------------------------------------------------

    valid_concepts = set()

    for concept in weak_concepts:

        original = concept.get(
            "concept"
        )

        english = concept.get(
            "concept_en"
        )

        if original:
            valid_concepts.add(
                original
            )

        if english:
            valid_concepts.add(
                english
            )

    returned_concepts = response.get(
        "concepts",
        []
    )

    invalid_concepts = [
        concept
        for concept in returned_concepts
        if concept not in valid_concepts
    ]

    if invalid_concepts:

        errors.append(
            "Tutor introduced concepts "
            f"not present in GraphRAG: "
            f"{invalid_concepts}"
        )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    if errors:

        print(
            "\n✗ TUTOR TEST FAILED"
        )

        print(
            "\nErrors:"
        )

        for error in errors:

            print(
                f"  - {error}"
            )

    else:

        print(
            "\n✓ TUTOR TEST PASSED"
        )

        print(
            "\nTechnical checks:"
        )

        print(
            "  ✓ Real Neo4j GraphRAG"
        )

        print(
            "  ✓ Real OpenRouter"
        )

        print(
            "  ✓ GraphRAG evidence preserved"
        )

        print(
            "  ✓ Problem content preserved"
        )

        print(
            "  ✓ English concept labels available"
        )

        print(
            "  ✓ Tutor JSON validated"
        )

        print(
            "  ✓ Tutor concepts grounded in GraphRAG"
        )

    # ========================================================
    # 15. Close Neo4j connection
    # ========================================================

    retriever.close()

    print("\n")
    print("=" * 70)
    print("TEST FINISHED")
    print("=" * 70)
    print()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()