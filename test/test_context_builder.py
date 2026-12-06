
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT_DIR / "src"))

from retrieval.context_builder import GraphRAGContextBuilder


class FakeTranslator:
    def translate_bilingual(self, text):
        return {
            "original": text,
            "fr": f"FR: {text}",
            "en": f"EN: {text}",
        }

    # Same interface as TranslationService.translate (used for course fields).
    def translate(self, text, target_lang):
        if text is None:
            return None
        return f"{target_lang.upper()}: {text}"


def test_context_builder_preserves_ids_and_translates():
    builder = GraphRAGContextBuilder(FakeTranslator())

    data = [{
        "student_id": "U_1005897",
        "concept_id": "K_TEST",
        "weak_concept": "Test concept",
        "mastery": 0.2,
        "problems": [{
            "problem_id": "P_123",
            "exercise_id": "E_123",
            "title": "Exercise title",
            "content": "Exercise content",
            "type": "practice",
            "score": 10,
        }],
        "courses": [{
            "course_id": "C_123",
            "title": "Course title",
            "field": "Computer Science",
            "description": "Course description",
        }],
        "resource_groups": [{
            "course_id": "C_123",
            "course_title": "Course title",
            "resources": [{
                "resource_id": "R_123",
                "resource_title": "Video title",
                "resource_type": "video",
            }],
        }],
    }]

    result = builder.build(data)
    concept = result["weak_concepts"][0]

    assert result["student_id"] == "U_1005897"
    assert concept["concept_id"] == "K_TEST"

    problem = concept["problems"][0]
    assert problem["problem_id"] == "P_123"
    assert problem["title"] == "Exercise title"
    assert problem["title_fr"] == "FR: Exercise title"
    assert problem["title_en"] == "EN: Exercise title"
    assert problem["content"] == "Exercise content"

    course = concept["courses"][0]
    assert course["course_id"] == "C_123"
    assert course["title_fr"] == "FR: Course title"

    resource = concept["resources"][0]
    assert resource["resource_id"] == "R_123"
    assert resource["course_id"] == "C_123"
    assert resource["title_fr"] == "FR: Video title"

    print("Context Builder integration test passed.")
    print("Result:", result)


if __name__ == "__main__":
    test_context_builder_preserves_ids_and_translates()
