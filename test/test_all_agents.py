import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)
import json

from state.learning_state import LearningState

from agents.planner_agent import PlannerAgent
from agents.tutor_agent import TutorAgent
from agents.recommender_agent import RecommenderAgent
from agents.evaluator_agent import EvaluatorAgent
from test_utils import FakeLLM

# ============================================================
# TEST DATA
# ============================================================

weak_concepts = [
    {
        "concept_id": "K_主极大_物理学",
        "concept_name": "主极大",
        "mastery": 0.2315,
        "mastery_percentage": 23.15,
        "prerequisites": [],
        "related_concepts": [],
        "problems": [
            {
                "problem_id": "Pm_1039145",
                "title": "WEEK10--本周作业"
            },
            {
                "problem_id": "Pm_1061348",
                "title": "WEEK10--本周作业"
            },
            {
                "problem_id": "Pm_3466805",
                "title": "作业 光的衍射"
            }
        ]
    },
    {
        "concept_id": "K_焦面_物理学",
        "concept_name": "焦面",
        "mastery": 0.2315,
        "mastery_percentage": 23.15,
        "prerequisites": [],
        "related_concepts": [],
        "problems": [
            {
                "problem_id": "Pm_3466799",
                "title": "作业 光的衍射"
            }
        ]
    },
    {
        "concept_id": "K_色_物理学",
        "concept_name": "色",
        "mastery": 0.2315,
        "mastery_percentage": 23.15,
        "prerequisites": [],
        "related_concepts": [],
        "problems": [
            {
                "problem_id": "Pm_3466782",
                "title": "作业 光的干涉"
            },
            {
                "problem_id": "Pm_488616",
                "title": "第3章 波动光学"
            }
        ]
    }
]


# ============================================================
# INITIAL LEARNING STATE
# ============================================================

initial_state: LearningState = {

    "student_id": "U_1005897",

    "learner_state": {},

    "weak_concepts": weak_concepts,

    "graph_context": {},

    "learning_goal": (
        "Improve mastery of the identified weak concepts."
    ),

    # --------------------------------------------------------
    # NEW
    # --------------------------------------------------------

    "learner_answer": (
        "I would like to examine 主极大 first."
    ),

    "error": None
}


# ============================================================
# INITIALIZATION
# ============================================================

llm = FakeLLM()

planner = PlannerAgent(llm)
tutor = TutorAgent(llm)
recommender = RecommenderAgent(llm)
evaluator = EvaluatorAgent(llm)


# ============================================================
# MULTI-AGENT TEST
# ============================================================

print("\n")
print("#" * 70)
print("# MULTI-AGENT TEST")
print("#" * 70)


# ============================================================
# 1. PLANNER
# ============================================================

print("\n")
print("=" * 70)
print("1. TESTING PLANNER AGENT")
print("=" * 70)

state = planner.run(initial_state)

print("\nPlanner result:")
print(state.get("plan"))

print("\nError:")
print(state.get("error"))


# ============================================================
# 2. TUTOR
# ============================================================

print("\n")
print("=" * 70)
print("2. TESTING TUTOR AGENT")
print("=" * 70)

state = tutor.run(state)

print("\nTutor result:")
print(state.get("explanation"))

print("\nError:")
print(state.get("error"))


# ============================================================
# 3. RECOMMENDER
# ============================================================

print("\n")
print("=" * 70)
print("3. TESTING RECOMMENDER AGENT")
print("=" * 70)

state = recommender.run(state)

print("\nRecommender result:")
print(state.get("recommendations"))

print("\nError:")
print(state.get("error"))


# ============================================================
# 4. EVALUATOR
# ============================================================

print("\n")
print("=" * 70)
print("4. TESTING EVALUATOR AGENT")
print("=" * 70)

state = evaluator.run(state)

print("\nEvaluator result:")
print(state.get("evaluation"))

print("\nError:")
print(state.get("error"))


# ============================================================
# FINAL STATE
# ============================================================

print("\n")
print("#" * 70)
print("# FINAL STATE")
print("#" * 70)

print("\nStudent:")
print(state.get("student_id"))

print("\nLearner answer:")
print(state.get("learner_answer"))

print("\nPlan:")
print(state.get("plan"))

print("\nExplanation:")
print(state.get("explanation"))

print("\nRecommendations:")
print(state.get("recommendations"))

print("\nEvaluation:")
print(state.get("evaluation"))

print("\nError:")
print(state.get("error"))


# ============================================================
# BASIC VALIDATION
# ============================================================

print("\n")
print("#" * 70)
print("# VALIDATION")
print("#" * 70)

errors = []

if state.get("error") is not None:
    errors.append(
        f"Global error: {state.get('error')}"
    )

if not state.get("plan"):
    errors.append("Planner did not produce a plan.")

if not state.get("explanation"):
    errors.append("Tutor did not produce an explanation.")

if not isinstance(state.get("recommendations"), list):
    errors.append(
        "Recommender output is not a list."
    )

if not state.get("evaluation"):
    errors.append(
        "Evaluator did not produce an evaluation."
    )

evaluation = state.get("evaluation", {})

if evaluation.get("status") != "success":
    errors.append(
        "Evaluator did not reach success status."
    )

if errors:

    print("\n❌ TEST FAILED")

    for error in errors:
        print(f"- {error}")

else:

    print("\n✅ ALL AGENTS TEST PASSED")

print("\n")
print("#" * 70)
print("# END OF TEST")
print("#" * 70)