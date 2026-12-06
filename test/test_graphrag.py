import sys
from pathlib import Path

# Add src/ to Python path
sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)
import os

from dotenv import load_dotenv

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder


load_dotenv()


STUDENT_ID = "U_1005897"


def main():

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not uri:
        raise ValueError("NEO4J_URI is not set.")

    if not username:
        raise ValueError("NEO4J_USERNAME is not set.")

    if not password:
        raise ValueError("NEO4J_PASSWORD is not set.")

    retriever = GraphRAGRetriever(
        uri=uri,
        username=username,
        password=password
    )

    try:

        print("\n" + "=" * 70)
        print("GRAPH RAG — REAL NEO4J TEST")
        print("=" * 70)

        print(f"\nStudent: {STUDENT_ID}")

        graph_results = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=0.5,
            problems_per_concept=3
        )

        print(f"\nRetrieved weak concepts: {len(graph_results)}")

        if not graph_results:
            print("\n⚠️ No weak concepts found.")
            return

        for i, item in enumerate(graph_results, start=1):

            print("\n" + "-" * 70)
            print(f"WEAK CONCEPT #{i}")
            print("-" * 70)

            print(
                "Concept:",
                item.get("weak_concept")
            )

            print(
                "Concept ID:",
                item.get("concept_id")
            )

            print(
                "Mastery:",
                item.get("mastery")
            )

            print(
                "Prerequisites:",
                item.get("prerequisites")
            )

            print(
                "Related concepts:",
                item.get("related_concepts")
            )

            print(
                "Problems:",
                len(item.get("problems", []))
            )

            for problem in item.get("problems", []):

                print(
                    f"  - {problem.get('problem_id')} | "
                    f"{problem.get('title')}"
                )

        # ------------------------------------------------------
        # CONTEXT BUILDER
        # ------------------------------------------------------

        context_builder = GraphRAGContextBuilder()

        context = context_builder.build(
            graph_context=graph_results
        )

        print("\n" + "=" * 70)
        print("GRAPH RAG CONTEXT")
        print("=" * 70)

        print("\nStudent:")
        print(context["student_id"])

        print("\nWeak concepts:")

        for concept in context["weak_concepts"]:

            print(
                f"\n- {concept['concept']} "
                f"({concept['mastery_percentage']}%)"
            )

            print(
                "  Problems:",
                len(concept["problems"])
            )

        print("\n" + "=" * 70)
        print("GRAPH RAG TEST PASSED")
        print("=" * 70)

    finally:

        retriever.close()


if __name__ == "__main__":
    main()