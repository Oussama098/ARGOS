import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# ADD SRC TO PYTHON PATH
# ============================================================

sys.path.append(
    str(
        Path(__file__).resolve().parent.parent / "src"
    )
)

from agents.evaluator_agent import EvaluatorAgent
from learner_model.learner_state_repository import (
    LearnerStateRepository
)


# ============================================================
# TEST-ONLY MOCK LLM
# ============================================================

class MockLLM:

    def __init__(self, response: str):
        self.response = response

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        return self.response


# ============================================================
# CONSTANTS
# ============================================================

STUDENT_ID = "U_1005897"

CONCEPT_ID = "K_主极大_物理学"

CONCEPT_NAME = "主极大"

CONCEPT_EN = "Principal maximum"

QUESTION = (
    "What condition must be satisfied for a principal "
    "maximum to appear in a diffraction grating pattern?"
)

LEARNER_ANSWER = (
    "A principal maximum occurs when the optical path "
    "difference between adjacent slits is an integer "
    "multiple of the wavelength."
)


# ============================================================
# NEO4J REPOSITORY FACTORY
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
# BASE LEARNING STATE
# ============================================================

def build_learning_state(
    mastery: float
):

    return {

        "student_id": STUDENT_ID,

        "learner_answer": LEARNER_ANSWER,

        "current_question": QUESTION,

        "current_concept_id": CONCEPT_ID,

        "plan": {

            "priority_concepts": [
                CONCEPT_NAME
            ],

            "primary_concept": CONCEPT_NAME,

            "learning_objective": (
                "Understand the condition for "
                "principal maxima."
            ),

            "pedagogical_strategy": (
                "Explain and verify understanding."
            ),

            "selected_problems": [
                "Pm_1039145"
            ],

            "justification": (
                "The learner requires practice "
                "on principal maxima."
            )
        },

        "graph_context": {

            "student_id": STUDENT_ID,

            "weak_concepts": [

                {

                    "concept_id": CONCEPT_ID,

                    "concept": CONCEPT_NAME,

                    "concept_en": CONCEPT_EN,

                    "mastery": mastery,

                    "mastery_percentage": (
                        round(mastery * 100, 2)
                    ),

                    "prerequisites": [],

                    "related_concepts": [],

                    "problems": [

                        {

                            "problem_id": "Pm_1039145",

                            "title": (
                                "Diffraction problem"
                            ),

                            "content": (
                                "Explain the condition "
                                "for a principal maximum."
                            )
                        }
                    ]
                }
            ]
        },

        "learner_state": {

            "source": "BKT",

            "concepts": {

                CONCEPT_ID: {

                    "concept_id": CONCEPT_ID,

                    "concept": CONCEPT_NAME,

                    "mastery": mastery,

                    "mastery_percentage": (
                        round(mastery * 100, 2)
                    ),

                    "level": "low"
                }
            }
        },

        "explanation": {

            "response": {

                "learning_check_question": QUESTION
            }
        },

        "recommendations": [

            {

                "problem_id": "Pm_1039145",

                "title": "Diffraction problem",

                "concept": CONCEPT_NAME,

                "reason": (
                    "Practice identifying the "
                    "condition for principal maxima."
                )
            }
        ],

        "cycle": 0,

        "next_step": None,

        "error": None
    }


# ============================================================
# TEST
# ============================================================

def test_learner_state_persists_across_independent_sessions():

    print()
    print("=" * 70)
    print("LEARNER STATE PERSISTENCE TEST")
    print("=" * 70)

    # ========================================================
    # SESSION 1 — READ INITIAL STATE
    # ========================================================

    repository_session_1 = create_repository()

    try:

        print()
        print("[SESSION 1]")
        print("-" * 70)

        original = (
            repository_session_1.get_mastery(
                student_id=STUDENT_ID,
                concept_id=CONCEPT_ID
            )
        )

        assert original is not None, (
            "Initial learner state was not found in Neo4j."
        )

        mastery_before = (
            original["mastery_probability"]
        )

        print(
            "Initial mastery:",
            mastery_before
        )

        # ====================================================
        # RUN EVALUATOR
        # ====================================================

        llm = MockLLM(
            """
            {
                "result": "correct",
                "explanation": "The learner correctly identified the condition for a principal maximum.",
                "feedback": "Good answer. The condition is correctly identified.",
                "evidence": "The learner states that the optical path difference must be an integer multiple of the wavelength.",
                "next_step": "end"
            }
            """
        )

        evaluator = EvaluatorAgent(
            llm=llm,
            learner_state_repository=(
                repository_session_1
            )
        )

        state_session_1 = build_learning_state(
            mastery=mastery_before
        )

        result_session_1 = evaluator.run(
            state_session_1
        )

        # ====================================================
        # VALIDATE EVALUATION
        # ====================================================

        evaluation = result_session_1.get(
            "evaluation",
            {}
        )

        assert evaluation, (
            "Evaluator returned no evaluation."
        )

        assert (
            evaluation.get("status")
            == "success"
        ), (
            f"Evaluator failed: {evaluation}"
        )

        assert (
            evaluation.get("result")
            == "correct"
        ), (
            f"Unexpected evaluation result: "
            f"{evaluation.get('result')}"
        )

        # ====================================================
        # VALIDATE BKT UPDATE
        # ====================================================

        learner_state = (
            result_session_1.get(
                "learner_state",
                {}
            )
        )

        last_bkt_update = (
            learner_state.get(
                "last_bkt_update"
            )
        )

        assert last_bkt_update is not None, (
            "BKT update was not generated."
        )

        assert (
            last_bkt_update["response"]
            == 1
        )

        assert (
            last_bkt_update["neo4j_persisted"]
            is True
        )

        mastery_after = (
            last_bkt_update[
                "mastery_after"
            ]
        )

        print()
        print(
            "BKT mastery before:",
            mastery_before
        )

        print(
            "BKT mastery after:",
            mastery_after
        )

        assert mastery_after > mastery_before, (
            "Correct answer did not improve mastery."
        )

        # ====================================================
        # VERIFY PERSISTENCE DURING SESSION 1
        # ====================================================

        persisted_session_1 = (
            repository_session_1.get_mastery(
                student_id=STUDENT_ID,
                concept_id=CONCEPT_ID
            )
        )

        assert persisted_session_1 is not None

        assert (
            persisted_session_1[
                "mastery_probability"
            ]
            == pytest.approx(
                mastery_after
            )
        )

        print()
        print(
            "Neo4j mastery after Session 1:",
            persisted_session_1[
                "mastery_probability"
            ]
        )

    finally:

        repository_session_1.close()

    # ========================================================
    # SESSION 2
    #
    # IMPORTANT:
    #
    # A completely NEW repository instance is created.
    #
    # We do NOT reuse:
    #
    # - repository_session_1
    # - learner_state
    # - result_session_1
    # - LangGraph state
    # - MemorySaver
    #
    # The only source of continuity is Neo4j.
    # ========================================================

    print()
    print("=" * 70)
    print("[SESSION 2]")
    print("-" * 70)

    repository_session_2 = create_repository()

    try:

        persisted_session_2 = (
            repository_session_2.get_mastery(
                student_id=STUDENT_ID,
                concept_id=CONCEPT_ID
            )
        )

        assert persisted_session_2 is not None, (
            "Learner state could not be recovered "
            "from Neo4j in Session 2."
        )

        mastery_recovered = (
            persisted_session_2[
                "mastery_probability"
            ]
        )

        print(
            "Mastery recovered from Neo4j:",
            mastery_recovered
        )

        # ====================================================
        # CORE PERSISTENCE ASSERTION
        # ====================================================

        assert (
            mastery_recovered
            == pytest.approx(
                mastery_after
            )
        ), (
            "Neo4j did not preserve the learner mastery "
            "across independent sessions."
        )

        # ====================================================
        # VERIFY LEARNER ID
        # ====================================================

        assert (
            persisted_session_2["student_id"]
            == STUDENT_ID
        )

        # ====================================================
        # VERIFY CONCEPT ID
        # ====================================================

        assert (
            persisted_session_2["concept_id"]
            == CONCEPT_ID
        )

        print()
        print("=" * 70)
        print("PERSISTENCE TEST PASSED")
        print("=" * 70)

        print()
        print(
            "Session 1:"
        )

        print(
            f"  mastery before = "
            f"{mastery_before:.6f}"
        )

        print(
            f"  mastery after  = "
            f"{mastery_after:.6f}"
        )

        print()
        print(
            "Session 2:"
        )

        print(
            f"  mastery recovered = "
            f"{mastery_recovered:.6f}"
        )

        print()
        print(
            "✓ BKT updated the learner state."
        )

        print(
            "✓ BKT state was persisted in Neo4j."
        )

        print(
            "✓ First repository instance was closed."
        )

        print(
            "✓ A new repository instance was created."
        )

        print(
            "✓ Learner mastery was recovered from Neo4j."
        )

        print(
            "✓ No LangGraph memory was used for continuity."
        )

        print()
        print(
            "✓ LONGITUDINAL LEARNER STATE "
            "PERSISTENCE VALIDATED"
        )

        print("=" * 70)

    finally:

        repository_session_2.close()