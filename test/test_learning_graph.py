import json
import sys
from pathlib import Path
import os

from langgraph.types import Command
from dotenv import load_dotenv


# ============================================================
# PROJECT PATH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(
    str(ROOT_DIR / "src")
)


# ============================================================
# PROJECT IMPORTS
# ============================================================

from graph.learning_graph import LearningGraph

from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder

from llm.openrouter_client import OpenRouterClient


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

STUDENT_ID = "U_1005897"

MASTERY_THRESHOLD = 0.5

PROBLEMS_PER_CONCEPT = 3


# ============================================================
# HELPERS
# ============================================================

def print_separator(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# VALIDATE RECOMMENDER
# ============================================================

def validate_recommendations(
    state,
    cycle_number
):

    recommendations = state.get(
        "recommendations"
    )

    assert isinstance(
        recommendations,
        list
    ), (
        f"Cycle {cycle_number}: "
        "Recommender output must be a list."
    )

    assert len(recommendations) >= 1, (
        f"Cycle {cycle_number}: "
        "Recommender produced no valid recommendations."
    )

    for recommendation in recommendations:

        assert isinstance(
            recommendation,
            dict
        ), (
            f"Cycle {cycle_number}: "
            "Recommendation must be an object."
        )

        assert recommendation.get(
            "problem_id"
        ), (
            f"Cycle {cycle_number}: "
            "Recommendation has no problem_id."
        )

        assert recommendation.get(
            "problem_title"
        ), (
            f"Cycle {cycle_number}: "
            "Recommendation has no problem_title."
        )

        assert recommendation.get(
            "associated_concept"
        ), (
            f"Cycle {cycle_number}: "
            "Recommendation has no associated_concept."
        )

        assert recommendation.get(
            "reason"
        ), (
            f"Cycle {cycle_number}: "
            "Recommendation has no reason."
        )


# ============================================================
# VALIDATE TUTOR QUESTION
# ============================================================

def validate_tutor_question(
    state,
    cycle_number
):

    explanation = state.get(
        "explanation",
        {}
    )

    response = explanation.get(
        "response",
        {}
    )

    question = response.get(
        "learning_check_question"
    )

    assert question, (
        f"Cycle {cycle_number}: "
        "Tutor failed to generate "
        "a learning check question."
    )

    assert isinstance(
        question,
        str
    ), (
        f"Cycle {cycle_number}: "
        "Tutor question must be a string."
    )

    return question


# ============================================================
# VALIDATE PLANNER
# ============================================================

def validate_planner(
    state,
    cycle_number
):

    plan = state.get(
        "plan",
        {}
    )

    assert plan, (
        f"Cycle {cycle_number}: "
        "Planner returned no plan."
    )

    assert plan.get(
        "status"
    ) == "success", (
        f"Cycle {cycle_number}: "
        "Planner did not return success."
    )

    assert isinstance(
        plan.get("priority_concepts"),
        list
    ), (
        f"Cycle {cycle_number}: "
        "Planner priority_concepts must be a list."
    )

    assert isinstance(
        plan.get("selected_problems"),
        list
    ), (
        f"Cycle {cycle_number}: "
        "Planner selected_problems must be a list."
    )

    assert len(
        plan["selected_problems"]
    ) >= 1, (
        f"Cycle {cycle_number}: "
        "Planner selected no problems."
    )


# ============================================================
# VALIDATE TUTOR
# ============================================================

def validate_tutor(
    state,
    cycle_number
):

    explanation = state.get(
        "explanation",
        {}
    )

    assert explanation, (
        f"Cycle {cycle_number}: "
        "Tutor returned no explanation."
    )

    assert explanation.get(
        "status"
    ) == "success", (
        f"Cycle {cycle_number}: "
        "Tutor did not return success."
    )


# ============================================================
# VALIDATE EVALUATOR
# ============================================================

def validate_evaluator(state):

    evaluation = state.get(
        "evaluation",
        {}
    )

    print()
    print("=" * 70)
    print("EVALUATOR DEBUG")
    print("=" * 70)

    print(
        json.dumps(
            evaluation,
            ensure_ascii=False,
            indent=2,
            default=str
        )
    )

    print()
    print(
        "STATE NEXT STEP:",
        state.get("next_step")
    )

    print(
        "STATE ERROR:",
        state.get("error")
    )

    print("=" * 70)

    assert evaluation, (
        "Evaluator returned no evaluation."
    )

    assert evaluation.get(
        "status"
    ) == "success", (
        "Evaluator did not return success. "
        f"Evaluation error: "
        f"{evaluation.get('error')}"
    )

    assert evaluation.get(
        "result"
    ) in {
        "correct",
        "incorrect",
        "partially_correct",
        "unknown"
    }, (
        "Evaluator returned invalid result: "
        f"{evaluation.get('result')}"
    )

    next_step = state.get(
        "next_step"
    )

    assert next_step in {
        "continue",
        "end"
    }, (
        f"Invalid Evaluator next_step: "
        f"{next_step}"
    )

    print()
    print(
        "✓ Evaluator output validated."
    )

    return evaluation
# ============================================================
# VALIDATE BKT UPDATE
# ============================================================

def validate_bkt_update(
    state
):

    print()
    print(
        "BKT LEARNER STATE UPDATE"
    )

    print(
        "-" * 70
    )

    learner_state = state.get(
        "learner_state",
        {}
    )

    assert isinstance(
        learner_state,
        dict
    ), (
        "Learner state must be a dictionary."
    )

    # --------------------------------------------------------
    # last_bkt_update
    # --------------------------------------------------------

    last_bkt_update = learner_state.get(
        "last_bkt_update"
    )

    assert last_bkt_update is not None, (
        "Evaluator did not create a BKT update."
    )

    print(
        json.dumps(
            last_bkt_update,
            ensure_ascii=False,
            indent=2
        )
    )

    # --------------------------------------------------------
    # Required BKT fields
    # --------------------------------------------------------

    concept_id = last_bkt_update.get(
        "concept_id"
    )

    concept_name = last_bkt_update.get(
        "concept"
    )

    response = last_bkt_update.get(
        "response"
    )

    result = last_bkt_update.get(
        "result"
    )

    mastery_before = last_bkt_update.get(
        "mastery_before"
    )

    posterior_mastery = last_bkt_update.get(
        "posterior_mastery"
    )

    mastery_after = last_bkt_update.get(
        "mastery_after"
    )

    # --------------------------------------------------------
    # Validate concept
    # --------------------------------------------------------

    assert concept_id, (
        "BKT update has no concept_id."
    )

    assert concept_name, (
        "BKT update has no concept name."
    )

    # --------------------------------------------------------
    # Validate response
    # --------------------------------------------------------

    assert response in {
        0,
        1
    }, (
        f"Invalid BKT response: {response}"
    )

    # --------------------------------------------------------
    # Validate result
    # --------------------------------------------------------

    assert result in {
        "correct",
        "incorrect",
        "partially_correct"
    }, (
        f"Unexpected BKT result: {result}"
    )

    # --------------------------------------------------------
    # Validate mastery values
    # --------------------------------------------------------

    assert mastery_before is not None, (
        "BKT update has no mastery_before."
    )

    assert posterior_mastery is not None, (
        "BKT update has no posterior_mastery."
    )

    assert mastery_after is not None, (
        "BKT update has no mastery_after."
    )

    assert 0.0 <= mastery_before <= 1.0, (
        "mastery_before must be between 0 and 1."
    )

    assert 0.0 <= posterior_mastery <= 1.0, (
        "posterior_mastery must be between 0 and 1."
    )

    assert 0.0 <= mastery_after <= 1.0, (
        "mastery_after must be between 0 and 1."
    )

    # --------------------------------------------------------
    # BKT must actually modify mastery
    # --------------------------------------------------------

    assert mastery_before != mastery_after, (
        "BKT did not change learner mastery."
    )

    # --------------------------------------------------------
    # Validate direction
    # --------------------------------------------------------

    if result == "correct":

        assert response == 1, (
            "Correct evaluation must map to BKT response=1."
        )

        assert mastery_after > mastery_before, (
            "Correct answer should increase mastery."
        )

    elif result in {
        "incorrect",
        "partially_correct"
    }:

        assert response == 0, (
            "Incorrect/partial evaluation must map "
            "to BKT response=0."
        )

        assert mastery_after < mastery_before, (
            "Incorrect/partial answer should decrease "
            "mastery with the current conservative BKT mapping."
        )

    print()
    print(
        f"Concept ID         : {concept_id}"
    )

    print(
        f"Concept             : {concept_name}"
    )

    print(
        f"Evaluation result   : {result}"
    )

    print(
        f"BKT response        : {response}"
    )

    print(
        f"Mastery before      : {mastery_before:.6f}"
    )

    print(
        f"Posterior mastery   : {posterior_mastery:.6f}"
    )

    print(
        f"Mastery after       : {mastery_after:.6f}"
    )

    # --------------------------------------------------------
    # Validate learner_state["concepts"]
    # --------------------------------------------------------

    concept_states = learner_state.get(
        "concepts",
        {}
    )

    assert isinstance(
        concept_states,
        dict
    ), (
        "learner_state['concepts'] must be a dictionary."
    )

    assert concept_id in concept_states, (
        "Updated BKT concept was not stored inside "
        "learner_state['concepts']."
    )

    updated_concept = concept_states[
        concept_id
    ]

    assert updated_concept.get(
        "concept_id"
    ) == concept_id, (
        "Stored concept_id does not match BKT update."
    )

    stored_mastery = updated_concept.get(
        "mastery"
    )

    assert stored_mastery is not None, (
        "Updated concept has no mastery value."
    )

    assert abs(
        stored_mastery - mastery_after
    ) < 1e-9, (
        "Stored learner-state mastery does not match "
        "BKT mastery_after."
    )

    print()
    print(
        "✓ BKT mastery update validated."
    )

    print(
        f"✓ Learner state updated for concept: "
        f"{concept_id}"
    )

    return {
        "concept_id": concept_id,
        "concept": concept_name,
        "response": response,
        "result": result,
        "mastery_before": mastery_before,
        "posterior_mastery": posterior_mastery,
        "mastery_after": mastery_after
    }


# ============================================================
# MAIN TEST
# ============================================================

def test_real_adaptive_learning_loop():

    print_separator(
        "REAL END-TO-END TEST"
    )

    print(
        "GRAPH RAG + OpenRouter + LANGGRAPH + BKT"
    )

    retriever = None

    try:

        # ====================================================
        # 1. GRAPH RAG
        # ====================================================

        print()
        print(
            "[1] Initializing GraphRAG Retriever..."
        )

        retriever = GraphRAGRetriever(
            uri=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD")
        )

        print(
            "✓ GraphRAG Retriever initialized."
        )

        # ====================================================
        # 2. RETRIEVE LEARNER CONTEXT
        # ====================================================

        print()
        print(
            "[2] Retrieving learner context from Neo4j..."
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
            f"✓ Retrieved "
            f"{len(graph_context_raw)} weak concepts."
        )

        # ====================================================
        # 3. BUILD CONTEXT
        # ====================================================

        print()
        print(
            "[3] Building GraphRAG context..."
        )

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
            "✓ GraphRAG context built."
        )

        # ====================================================
        # 4. DISPLAY INITIAL CONTEXT
        # ====================================================

        print_separator(
            "INITIAL LEARNER CONTEXT"
        )

        print(
            f"Student: {STUDENT_ID}"
        )

        print(
            f"Weak concepts: {len(weak_concepts)}"
        )

        for index, concept in enumerate(
            weak_concepts,
            start=1
        ):

            print()
            print(
                "-" * 70
            )

            print(
                f"CONCEPT #{index}"
            )

            print(
                f"Original : "
                f"{concept.get('concept')}"
            )

            print(
                f"English  : "
                f"{concept.get('concept_en')}"
            )

            print(
                f"ID       : "
                f"{concept.get('concept_id')}"
            )

            print(
                f"Mastery  : "
                f"{concept.get('mastery_percentage')}%"
            )

            print(
                f"Problems : "
                f"{len(concept.get('problems', []))}"
            )

        # ====================================================
        # 5. OpenRouter
        # ====================================================

        print()
        print(
            "[4] Initializing OpenRouter..."
        )

        llm = OpenRouterClient()

        print(
            "✓ OpenRouter client initialized."
        )

        # ====================================================
        # 6. LANGGRAPH
        # ====================================================

        print()
        print(
            "[5] Building LangGraph..."
        )

        learning_graph = LearningGraph(
            llm
        )

        app = learning_graph.build()

        print(
            "✓ LangGraph compiled."
        )

        # ====================================================
        # INITIAL STATE
        # ====================================================

        initial_state = {

            "student_id": STUDENT_ID,

            "learner_state": {
                "source": "BKT"
            },

            "weak_concepts": weak_concepts,

            "graph_context": graph_context,

            "learner_answer": None,

            "learning_goal": (
                "Improve mastery of the weak concepts "
                "identified from the learner model."
            ),

            "error": None,

            "next_step": None
        }

        # ====================================================
        # LANGGRAPH CONFIG
        # ====================================================

        config = {
            "configurable": {
                "thread_id": (
                    f"e2e-bkt-{STUDENT_ID}"
                )
            }
        }

        # ====================================================
        # FIRST CYCLE
        # ====================================================

        print_separator(
            "FIRST LEARNING CYCLE"
        )

        print(
            "[6] Starting LangGraph..."
        )

        first_result = app.invoke(
            initial_state,
            config=config
        )

        assert first_result is not None, (
            "First LangGraph execution returned None."
        )

        # ====================================================
        # FIRST PLANNER
        # ====================================================

        validate_planner(
            first_result,
            1
        )

        print(
            "✓ First Planner execution."
        )

        # ====================================================
        # FIRST TUTOR
        # ====================================================

        validate_tutor(
            first_result,
            1
        )

        question_1 = validate_tutor_question(
            first_result,
            1
        )

        print()
        print(
            "FIRST LEARNER QUESTION"
        )

        print(
            "-" * 70
        )

        print(
            question_1
        )

        # ====================================================
        # FIRST RECOMMENDER
        # ====================================================

        validate_recommendations(
            first_result,
            1
        )

        recommendations_1 = first_result[
            "recommendations"
        ]

        print()
        print(
            f"✓ First Recommender: "
            f"{len(recommendations_1)} "
            f"valid recommendation(s)."
        )

        # ====================================================
        # FIRST LEARNER ANSWER
        # ====================================================

        simulated_answer = (
            "The measured distance between the third dark "
            "fringes gives the position of the third diffraction "
            "minimum. Using the single-slit diffraction relation, "
            "this distance can be used to determine the focal length."
        )

        print()
        print(
            "SIMULATED LEARNER ANSWER"
        )

        print(
            "-" * 70
        )

        print(
            simulated_answer
        )

        # ====================================================
        # RESUME AFTER INTERRUPT
        # ====================================================

        print()
        print(
            "[7] Resuming LangGraph with learner answer..."
        )

        second_result = app.invoke(
            Command(
                resume=simulated_answer
            ),
            config=config
        )
        print()
        print("SECOND PLANNER TARGET")
        print("-" * 70)

        plan_2 = second_result.get("plan", {})

        print(
        "Primary concept:",
        plan_2.get("primary_concept")
        )

        print(
        "Priority concepts:",
        plan_2.get("priority_concepts")
        )
        
        print(
            "Selected problems:",
            plan_2.get("selected_problems")
        )

        assert second_result is not None, (
            "LangGraph resume returned None."
        )

        # ====================================================
        # FIRST EVALUATOR + BKT
        # ====================================================
        #
        # IMPORTANT:
        #
        # second_result is the state reached after:
        #
        #   Evaluator #1
        #       ↓
        #   BKT #1
        #       ↓
        #   Sync
        #       ↓
        #   Planner #2
        #       ↓
        #   Tutor #2
        #       ↓
        #   Recommender #2
        #       ↓
        #   Learner Interaction #2
        #       ↓
        #   INTERRUPT
        #
        # Therefore we validate the evaluation and BKT data,
        # but we DO NOT validate next_step here.
        # The graph is already suspended waiting for answer #2.
        # ====================================================

        evaluation_1 = second_result.get(
            "evaluation",
            {}
        )

        assert evaluation_1, (
            "First Evaluator returned no evaluation."
        )

        assert evaluation_1.get(
            "status"
        ) == "success", (
            "First Evaluator did not return success. "
            f"Evaluation error: "
            f"{evaluation_1.get('error')}"
        )

        assert evaluation_1.get(
            "result"
        ) in {
            "correct",
            "incorrect",
            "partially_correct",
            "unknown"
        }, (
            "First Evaluator returned an invalid result: "
            f"{evaluation_1.get('result')}"
        )

        print()
        print("=" * 70)
        print("FIRST EVALUATOR VALIDATED")
        print("=" * 70)

        print(
            json.dumps(
                evaluation_1,
                ensure_ascii=False,
                indent=2,
                default=str
            )
        )

        # ====================================================
        # FIRST BKT UPDATE
        # ====================================================

        bkt_result_1 = validate_bkt_update(
            second_result
        )

        print(
            "✓ First BKT update."
        )

        # ====================================================
        # IMPORTANT:
        # second_result is now suspended at the second
        # Learner Interaction.
        # ====================================================

        print()
        print(
            "✓ First Evaluator executed."
        )

        print(
            "✓ First BKT update executed."
        )

        print(
            "✓ Adaptive routing continued to cycle 2."
        )

        print(
            "✓ Graph is suspended at second learner interaction."
        )

        # ====================================================
        # SECOND ADAPTIVE CYCLE
        # ====================================================

        print_separator(
            "SECOND ADAPTIVE LEARNING CYCLE"
        )

        # ----------------------------------------------------
        # SECOND PLANNER
        # ----------------------------------------------------

        validate_planner(
            second_result,
            2
        )

        print(
            "✓ Second Planner execution."
        )

        # ----------------------------------------------------
        # SECOND TUTOR
        # ----------------------------------------------------

        validate_tutor(
            second_result,
            2
        )

        question_2 = validate_tutor_question(
            second_result,
            2
        )

        print()
        print(
            "SECOND LEARNER QUESTION"
        )

        print(
            "-" * 70
        )

        print(
            question_2
        )

        assert question_2 != question_1, (
            "Second Tutor question is identical "
            "to the first question."
        )

        # ----------------------------------------------------
        # SECOND RECOMMENDER
        # ----------------------------------------------------

        validate_recommendations(
            second_result,
            2
        )

        recommendations_2 = second_result[
            "recommendations"
        ]

        print()
        print(
            f"✓ Second Recommender: "
            f"{len(recommendations_2)} "
            f"valid recommendation(s)."
        )

        # ====================================================
        # SECOND LEARNER ANSWER
        # ====================================================

        simulated_answer_2 = (
            "A principal maximum occurs when the optical "
            "path difference between adjacent slits is an "
            "integer multiple of the wavelength."
        )

        print()
        print(
            "SECOND SIMULATED LEARNER ANSWER"
        )

        print(
            "-" * 70
        )

        print(
            simulated_answer_2
        )

        # ====================================================
        # RESUME SECOND INTERRUPT
        # ====================================================

        print()
        print(
            "[8] Resuming LangGraph with second learner answer..."
        )

        third_result = app.invoke(
            Command(
                resume=simulated_answer_2
            ),
            config=config
        )

        assert third_result is not None, (
            "Second LangGraph resume returned None."
        )

        # ====================================================
        # SECOND EVALUATOR
        # ====================================================

        evaluation_2 = third_result.get(
            "evaluation",
            {}
        )

        print()
        print("=" * 70)
        print("SECOND EVALUATOR VALIDATED")
        print("=" * 70)

        print(
            json.dumps(
                evaluation_2,
                ensure_ascii=False,
                indent=2,
                default=str
            )
        )

        assert evaluation_2, (
            "Second Evaluator returned no evaluation."
        )

        assert evaluation_2.get(
            "status"
        ) == "success", (
            "Second Evaluator did not return success. "
            f"Evaluation error: "
            f"{evaluation_2.get('error')}"
        )

        assert evaluation_2.get(
            "result"
        ) in {
            "correct",
            "incorrect",
            "partially_correct",
            "unknown"
        }, (
            "Second Evaluator returned an invalid result: "
            f"{evaluation_2.get('result')}"
        )

        print("✓ Second Evaluator executed.")
        

        # ====================================================
        # SECOND BKT UPDATE
        # ====================================================

        bkt_result_2 = validate_bkt_update(
            third_result
        )

        print(
            "✓ Second BKT update."
        )

        # ====================================================
        # BKT STATE CONTINUITY
        # ====================================================

        assert (
            bkt_result_2["mastery_before"]
            == bkt_result_1["mastery_after"]
        ), (
            "Second BKT update did not start "
            "from the mastery produced by the first BKT update."
        )

        assert (
            bkt_result_2["mastery_after"]
            != bkt_result_1["mastery_after"]
        ), (
            "Second BKT update did not change mastery."
        )

        # ====================================================
        # FINAL LEARNER STATE
        # ====================================================

        final_learner_state = third_result.get(
            "learner_state",
            {}
        )

        final_bkt_update = final_learner_state.get(
            "last_bkt_update"
        )

        assert final_bkt_update is not None, (
            "Final learner state contains no BKT update."
        )

        assert (
            final_bkt_update.get("mastery_after")
            == bkt_result_2["mastery_after"]
        ), (
            "Final learner state mastery does not match "
            "the second BKT update."
        )

        # ====================================================
        # FINAL ROUTING
        # ====================================================

        next_step_2 = third_result.get(
            "next_step"
        )

        assert next_step_2 in {
            "continue",
            "end",
            "ask_learner"
        }, (
            f"Invalid second Evaluator next_step: "
            f"{next_step_2}"
        )

        print()
        print(
            "✓ Final routing decision:",
            next_step_2
        )

        # ====================================================
        # VERIFY FINAL BKT STATE
        # ====================================================

        print()
        print(
            "VERIFYING FINAL BKT STATE"
        )

        print(
            "-" * 70
        )

        final_learner_state = third_result.get(
            "learner_state",
            {}
        )

        final_bkt_update = final_learner_state.get(
            "last_bkt_update"
        )

        assert final_bkt_update is not None, (
            "Final learner state contains no BKT update."
        )

        final_mastery = final_bkt_update.get(
            "mastery_after"
        )

        assert final_mastery == bkt_result_2[
            "mastery_after"
        ], (
            "Final learner-state mastery does not match "
            "the second BKT update."
        )

        print(
            "✓ Final BKT state validated."
        )

        print(
            f"✓ Final mastery: {final_mastery:.6f}"
        )

        print(
            f"✓ BKT state preserved."
        )

        print(
            f"✓ Current mastery: "
            f"{final_mastery:.6f}"
        )

        # ====================================================
        # FINAL E2E RESULT
        # ====================================================

        print_separator(
            "FINAL E2E TEST RESULT"
        )

        print(
            "✓ REAL Neo4j GraphRAG"
        )

        print(
            "✓ REAL OpenRouter"
        )

        print(
            "✓ Planner Agent — cycle 1"
        )

        print(
            "✓ Tutor Agent — cycle 1"
        )

        print(
            "✓ Recommender Agent — cycle 1"
        )

        print(
            "✓ Learner Interaction — cycle 1"
        )

        print(
            "✓ Evaluator Agent — cycle 1"
        )

        print(
            "✓ BKT mastery update — cycle 1"
        )

        print(
            "✓ learner_state updated — cycle 1"
        )

        print(
            "✓ Evaluator → Sync Learner Context"
        )

        print(
            "✓ Adaptive routing"
        )

        print(
            "✓ Planner Agent — cycle 2"
        )

        print(
            "✓ Tutor Agent — cycle 2"
        )

        print(
            "✓ Recommender Agent — cycle 2"
        )

        print(
            "✓ Learner Interaction — cycle 2"
        )

        print(
            "✓ Evaluator Agent — cycle 2"
        )

        print(
            "✓ BKT mastery update — cycle 2"
        )

        print(
            "✓ BKT state preserved across adaptive routing"
        )

        print()
        print(
            "✓ END-TO-END ADAPTIVE LOOP + BKT PASSED"
        )

        print(
            "=" * 70
        )

    finally:

        # ====================================================
        # CLOSE NEO4J
        # ====================================================

        if retriever is not None:

            retriever.close()

            print()
            print(
                "✓ Neo4j connection closed."
            )