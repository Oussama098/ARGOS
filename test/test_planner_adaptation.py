# test/test_planner_adaptation.py

import sys
import json
import re
from pathlib import Path

# ============================================================
# ADD SRC TO PYTHON PATH
# ============================================================

sys.path.append(
    str(
        Path(__file__).resolve().parent.parent / "src"
    )
)

import pytest

from agents.planner_agent import PlannerAgent


# ============================================================
# MOCK LLM
# ============================================================

class MockLLM:
    """
    Deterministic LLM used only for testing Planner adaptation.

    The mock does NOT return a fixed plan.

    It extracts the learner mastery values from the Planner
    prompt and generates a plan consistent with those values.

    This allows us to test:

        learner state A
            ↓
        planner decision A

        learner state B
            ↓
        planner decision B
    """

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        mastery = self._extract_mastery(
            user_prompt
        )

        if not mastery:
            raise ValueError(
                "MockLLM could not extract learner mastery "
                "values from the Planner prompt."
            )

        # ----------------------------------------------------
        # Determine weakest concept
        # ----------------------------------------------------

        weakest_concept_id = min(
            mastery,
            key=mastery.get
        )

        concept_mapping = {
            "K_FOCAL": {
                "concept": "焦面",
                "problem": "P_FOCAL_1"
            },
            "K_COLOR": {
                "concept": "色",
                "problem": "P_COLOR_1"
            },
            "K_SPECTRUM": {
                "concept": "谱",
                "problem": "P_SPECTRUM_1"
            }
        }

        selected = concept_mapping[
            weakest_concept_id
        ]

        # ----------------------------------------------------
        # Priority order
        # ----------------------------------------------------

        priority_ids = sorted(
            mastery,
            key=mastery.get
        )

        priority_concepts = [
            concept_mapping[
                concept_id
            ]["concept"]
            for concept_id in priority_ids
        ]

        # ----------------------------------------------------
        # Build deterministic Planner response
        # ----------------------------------------------------

        response = {
            "priority_concepts": priority_concepts,

            "primary_concept": selected[
                "concept"
            ],

            "learning_objective": (
                "Improve mastery of the weakest "
                "learner concept."
            ),

            "pedagogical_strategy": (
                "Use targeted learning activities "
                "based on the current learner state."
            ),

            "selected_problems": [
                selected["problem"]
            ],

            "justification": (
                "The selected concept has the lowest "
                "mastery probability and therefore "
                "requires the highest priority."
            )
        }

        return json.dumps(
            response,
            ensure_ascii=False
        )

    # ========================================================
    # EXTRACT MASTERY VALUES
    # ========================================================

    @staticmethod
    def _extract_mastery(
        user_prompt: str
    ) -> dict[str, float]:

        mastery = {}

        # ----------------------------------------------------
        # Expected representations in Planner prompt:
        #
        # K_FOCAL : 0.20
        # K_COLOR : 0.55
        # K_SPECTRUM : 0.65
        #
        # We support several separators to make the mock
        # robust to small prompt formatting changes.
        # ----------------------------------------------------

        pattern = re.compile(
            r"(K_FOCAL|K_COLOR|K_SPECTRUM)"
            r"\s*(?:[:=]|mastery\s*[:=])\s*"
            r"(0(?:\.\d+)?|1(?:\.0+)?)",
            re.IGNORECASE
        )

        matches = pattern.findall(
            user_prompt
        )

        for concept_id, value in matches:
            mastery[
                concept_id.upper()
            ] = float(value)

        # ----------------------------------------------------
        # Fallback:
        #
        # If Planner serializes the learner state as JSON,
        # detect:
        #
        # "concept_id": "K_FOCAL",
        # "mastery": 0.2
        # ----------------------------------------------------

        if len(mastery) < 3:

            json_pattern = re.compile(
                r'"concept_id"\s*:\s*"'
                r'(K_FOCAL|K_COLOR|K_SPECTRUM)'
                r'".{0,300}?'
                r'"mastery"\s*:\s*'
                r'(0(?:\.\d+)?|1(?:\.0+)?)',
                re.IGNORECASE |
                re.DOTALL
            )

            json_matches = json_pattern.findall(
                user_prompt
            )

            for concept_id, value in json_matches:
                mastery[
                    concept_id.upper()
                ] = float(value)

        return mastery


# ============================================================
# BUILD TEST LEARNER STATE
# ============================================================

def build_state(
    focal_mastery: float,
    color_mastery: float,
    spectrum_mastery: float
):
    """
    Build a controlled learner state.

    This represents the learner model produced by BKT.

    State A:
        focal    = 0.20
        color    = 0.55
        spectrum = 0.65

    State B:
        focal    = 0.75
        color    = 0.55
        spectrum = 0.65
    """

    weak_concepts = [
        {
            "concept_id": "K_FOCAL",
            "concept": "焦面",
            "concept_en": "Focal plane",
            "mastery": focal_mastery,
            "mastery_percentage": (
                focal_mastery * 100
            ),
            "prerequisites": [],
            "related_concepts": [],
            "problems": [
                {
                    "problem_id": "P_FOCAL_1",
                    "title": "Focal plane problem",
                    "content": (
                        "Explain the role of the "
                        "focal plane in diffraction."
                    )
                }
            ]
        },

        {
            "concept_id": "K_COLOR",
            "concept": "色",
            "concept_en": "Color",
            "mastery": color_mastery,
            "mastery_percentage": (
                color_mastery * 100
            ),
            "prerequisites": [],
            "related_concepts": [],
            "problems": [
                {
                    "problem_id": "P_COLOR_1",
                    "title": "Color problem",
                    "content": (
                        "Explain the concept of color "
                        "in the optical context."
                    )
                }
            ]
        },

        {
            "concept_id": "K_SPECTRUM",
            "concept": "谱",
            "concept_en": "Spectrum",
            "mastery": spectrum_mastery,
            "mastery_percentage": (
                spectrum_mastery * 100
            ),
            "prerequisites": [],
            "related_concepts": [],
            "problems": [
                {
                    "problem_id": "P_SPECTRUM_1",
                    "title": "Spectrum problem",
                    "content": (
                        "Explain the concept of "
                        "optical spectrum."
                    )
                }
            ]
        }
    ]

    return {
        "student_id": "TEST_STUDENT",

        "learner_state": {
            "source": "BKT",

            "concepts": {
                "K_FOCAL": {
                    "mastery": focal_mastery
                },

                "K_COLOR": {
                    "mastery": color_mastery
                },

                "K_SPECTRUM": {
                    "mastery": spectrum_mastery
                }
            }
        },

        "weak_concepts": weak_concepts,

        "graph_context": {
            "student_id": "TEST_STUDENT",
            "weak_concepts": weak_concepts
        },

        "learning_goal": (
            "Improve mastery of weak learner concepts."
        ),

        "learner_answer": None,

        "error": None,

        "next_step": None
    }


# ============================================================
# VALIDATE PLANNER OUTPUT
# ============================================================

def validate_plan(
    state,
    expected_primary_concept: str,
    expected_problem_id: str
):
    """
    Validate Planner output.

    Checks:

    1. Planner succeeded.
    2. Required fields exist.
    3. Primary concept is correct.
    4. Selected problem corresponds to the primary concept.
    """

    plan = state.get(
        "plan",
        {}
    )

    assert plan, (
        "Planner returned an empty plan."
    )

    assert plan.get(
        "status"
    ) == "success", (
        f"Planner failed: {plan}"
    )

    required_fields = [
        "priority_concepts",
        "primary_concept",
        "learning_objective",
        "pedagogical_strategy",
        "selected_problems",
        "justification"
    ]

    for field in required_fields:

        assert field in plan, (
            f"Planner output is missing "
            f"required field: {field}"
        )

    assert plan[
        "primary_concept"
    ] == expected_primary_concept, (

        "Planner selected the wrong primary concept.\n"
        f"Expected: {expected_primary_concept}\n"
        f"Received: {plan['primary_concept']}"
    )

    assert expected_problem_id in (
        plan[
            "selected_problems"
        ]
    ), (

        "Planner selected the wrong problem.\n"
        f"Expected problem: {expected_problem_id}\n"
        f"Received: {plan['selected_problems']}"
    )

    return plan


# ============================================================
# TEST — PLANNER ADAPTATION
# ============================================================

def test_planner_adapts_to_changed_learner_state():

    planner = PlannerAgent(
        llm=MockLLM()
    )

    # ========================================================
    # STATE A
    # ========================================================
    #
    # Focal plane is clearly the weakest concept.
    #
    # Focal plane = 0.20
    # Color       = 0.55
    # Spectrum    = 0.65
    #
    # Expected:
    #
    #     Planner → 焦面
    #
    # ========================================================

    state_a = build_state(
        focal_mastery=0.20,
        color_mastery=0.55,
        spectrum_mastery=0.65
    )

    print()
    print("=" * 70)
    print("PLANNER ADAPTATION TEST — STATE A")
    print("=" * 70)

    print(
        json.dumps(
            state_a["learner_state"],
            ensure_ascii=False,
            indent=2
        )
    )

    result_a = planner.run(
        state_a
    )

    plan_a = validate_plan(
        result_a,
        expected_primary_concept="焦面",
        expected_problem_id="P_FOCAL_1"
    )

    primary_a = plan_a[
        "primary_concept"
    ]

    problems_a = plan_a[
        "selected_problems"
    ]

    print()
    print(
        "Planner primary concept:",
        primary_a
    )

    print(
        "Selected problems:",
        problems_a
    )

    # ========================================================
    # STATE B
    # ========================================================
    #
    # The learner has improved substantially on focal plane.
    #
    # Focal plane = 0.75
    # Color       = 0.55
    # Spectrum    = 0.65
    #
    # Therefore Color becomes the weakest concept.
    #
    # Expected:
    #
    #     Planner → 色
    #
    # ========================================================

    state_b = build_state(
        focal_mastery=0.75,
        color_mastery=0.55,
        spectrum_mastery=0.65
    )

    print()
    print("=" * 70)
    print("PLANNER ADAPTATION TEST — STATE B")
    print("=" * 70)

    print(
        json.dumps(
            state_b["learner_state"],
            ensure_ascii=False,
            indent=2
        )
    )

    result_b = planner.run(
        state_b
    )

    plan_b = validate_plan(
        result_b,
        expected_primary_concept="色",
        expected_problem_id="P_COLOR_1"
    )

    primary_b = plan_b[
        "primary_concept"
    ]

    problems_b = plan_b[
        "selected_problems"
    ]

    print()
    print(
        "Planner primary concept:",
        primary_b
    )

    print(
        "Selected problems:",
        problems_b
    )

    # ========================================================
    # ADAPTATION ASSERTIONS
    # ========================================================

    assert primary_a != primary_b, (
        "Planner did not adapt its primary concept "
        "when the learner state changed."
    )

    assert primary_a == "焦面"

    assert primary_b == "色"

    assert problems_a != problems_b, (
        "Planner did not change the selected problem "
        "after the learner state changed."
    )

    assert problems_a == [
        "P_FOCAL_1"
    ]

    assert problems_b == [
        "P_COLOR_1"
    ]

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 70)
    print("PLANNER ADAPTATION TEST PASSED")
    print("=" * 70)

    print()
    print(
        "State A:"
    )

    print(
        f"  焦面 = 0.20"
    )

    print(
        f"  色   = 0.55"
    )

    print(
        f"  谱   = 0.65"
    )

    print(
        f"  → Planner selected: {primary_a}"
    )

    print()

    print(
        "State B:"
    )

    print(
        f"  焦面 = 0.75"
    )

    print(
        f"  色   = 0.55"
    )

    print(
        f"  谱   = 0.65"
    )

    print(
        f"  → Planner selected: {primary_b}"
    )

    print()
    print(
        "The Planner adapted the learning path "
        "to the changed learner state."
    )

    print("=" * 70)