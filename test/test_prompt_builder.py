import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)

from prompt_builder import PromptBuilder


def test_prompt_builder():

    graph_context = {
        "student_id": "U_1005897",
        "weak_concepts": [
            {
                "concept_id": "K_主极大_物理学",
                "concept": "主极大",
                "mastery": 0.231542,
                "mastery_percentage": 23.15,
                "prerequisites": [],
                "related_concepts": [],
                "problems": [
                    {
                        "problem_id": "Pm_3466805",
                        "exercise_id": "Ex_4719315",
                        "title": "作业 光的衍射",
                        "type": "单选题",
                        "score": 1.0,
                        "content": "在光栅光谱中..."
                    }
                ]
            }
        ]
    }

    builder = PromptBuilder()

    result = builder.build(
        graph_context,
        user_request=(
            "Help the learner understand the weak concept "
            "and recommend the next learning activity."
        )
    )

    assert "U_1005897" in result["prompt"]
    assert "主极大" in result["prompt"]
    assert "23.15%" in result["prompt"]
    assert "Pm_3466805" in result["prompt"]

    print("\n===== GENERATED PROMPT =====\n")
    print(result["prompt"])


if __name__ == "__main__":
    test_prompt_builder()