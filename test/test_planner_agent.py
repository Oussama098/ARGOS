import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)
import os
import json

from dotenv import load_dotenv

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder

from agents.planner_agent import PlannerAgent
from llm.openrouter_client import OpenRouterClient


load_dotenv()


STUDENT_ID = "U_1005897"


def main():

    print("\n" + "=" * 70)
    print("REAL GRAPH RAG + REAL OpenRouter — PLANNER TEST")
    print("=" * 70)

    # ==========================================================
    # 1. NEO4J
    # ==========================================================

    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_username = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")

    retriever = GraphRAGRetriever(
        uri=neo4j_uri,
        username=neo4j_username,
        password=neo4j_password
    )

    try:

        print("\n[1] Retrieving learner context from Neo4j...")

        graph_results = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=0.5,
            problems_per_concept=3
        )

        if not graph_results:
            raise RuntimeError(
                "GraphRAG returned no weak concepts."
            )

        print(
            f"✓ Retrieved {len(graph_results)} weak concepts."
        )

        # ======================================================
        # 2. GRAPH RAG CONTEXT
        # ======================================================

        print("\n[2] Building GraphRAG context...")

        context_builder = GraphRAGContextBuilder()

        graph_context = context_builder.build(
            graph_context=graph_results
        )

        print("✓ GraphRAG context built.")

        print("\nWeak concepts:")

        for concept in graph_context["weak_concepts"]:

            print(
                f"  - {concept['concept']} "
                f"({concept['mastery_percentage']}%)"
            )

        # ======================================================
        # 3. OpenRouter
        # ======================================================

        print("\n[3] Initializing OpenRouter...")

        llm = OpenRouterClient()

        print("✓ OpenRouter client initialized.")

        # ======================================================
        # 4. PLANNER
        # ======================================================

        print("\n[4] Running Planner Agent with real OpenRouter...")

        planner = PlannerAgent(llm)

        state = {
            "student_id": STUDENT_ID,
            "learner_state": {},
            "weak_concepts": graph_context["weak_concepts"],
            "graph_context": graph_context
        }

        result = planner.run(state)

        print("\n" + "=" * 70)
        print("PLANNER RESULT")
        print("=" * 70)

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))

        # ======================================================
        # 5. BASIC VALIDATION
        # ======================================================

        plan = result.get("plan")

        if not plan:
            raise RuntimeError(
                "Planner did not return a plan."
            )

        required_fields = [
            "priority_concepts",
            "primary_concept",
            "learning_objective",
            "pedagogical_strategy",
            "selected_problems",
            "justification"
        ]

        missing = [
            field
            for field in required_fields
            if field not in plan
        ]

        if missing:
            raise RuntimeError(
                f"Planner response is missing fields: {missing}"
            )

        print("\n✓ Planner returned a valid plan.")
        print("✓ Planner used real GraphRAG context.")
        print("✓ Planner used real OpenRouter.")

        print("\n" + "=" * 70)
        print("REAL PLANNER TEST PASSED")
        print("=" * 70)

    finally:

        retriever.close()


if __name__ == "__main__":
    main()