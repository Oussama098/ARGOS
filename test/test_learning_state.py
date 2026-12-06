import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)

from state.learning_state import LearningState


def main():

    state: LearningState = {
        "student_id": "U_1005897",

        "learner_state": {
            "mastery": {
                "主极大": 0.2315,
                "焦面": 0.2315,
                "色": 0.2315
            }
        },

        "weak_concepts": [
            {
                "concept": "主极大",
                "mastery": 0.2315
            },
            {
                "concept": "焦面",
                "mastery": 0.2315
            },
            {
                "concept": "色",
                "mastery": 0.2315
            }
        ]
    }

    print("=" * 60)
    print("LEARNING STATE TEST")
    print("=" * 60)

    print(f"Student: {state['student_id']}")

    print("\nWeak concepts:")

    for concept in state["weak_concepts"]:
        print(
            f"- {concept['concept']} "
            f"({concept['mastery'] * 100:.2f}%)"
        )

    print("\nLearningState OK")


if __name__ == "__main__":
    main()