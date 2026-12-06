import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder
from prompt_builder import PromptBuilder


# =========================
# Neo4j configuration
# =========================

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "test1234"


# =========================
# Main pipeline
# =========================

def main():

    student_id = "U_1005897"

    # ---------------------------------
    # STEP 1 — GraphRAG Retrieval
    # ---------------------------------

    retriever = GraphRAGRetriever(
        NEO4J_URI,
        NEO4J_USERNAME,
        NEO4J_PASSWORD
    )

    try:
        graph_results = retriever.retrieve(
            student_id=student_id,
            mastery_threshold=0.5,
            problems_per_concept=3
        )

    finally:
        retriever.close()

    print("\n===== STEP 1 — GRAPH RETRIEVAL =====")
    print(f"Student: {student_id}")
    print(f"Retrieved concepts: {len(graph_results)}")

    for result in graph_results:

        mastery = result.get("mastery")

        print(
            f"- {result.get('weak_concept')} "
            f"(mastery={mastery:.4f})"
        )

    # ---------------------------------
    # STEP 2 — Context Builder
    # ---------------------------------

    context_builder = GraphRAGContextBuilder()

    context = context_builder.build(
        graph_context=graph_results
    )

    print("\n===== STEP 2 — GRAPH CONTEXT =====")
    print(context)

    # ---------------------------------
    # STEP 3 — Prompt Builder
    # ---------------------------------

    prompt_builder = PromptBuilder()

    prompt_result = prompt_builder.build(
        graph_context=context,
        user_request=(
            "Analyze this learner's weaknesses and provide "
            "a personalized learning recommendation."
        )
    )

    print("\n===== STEP 3 — FINAL PROMPT =====")
    print(prompt_result["prompt"])


# =========================
# Entry point
# =========================

if __name__ == "__main__":
    main()