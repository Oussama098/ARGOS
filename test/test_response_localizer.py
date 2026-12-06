"""Bilingual normalization of API responses (no DeepL call)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from services.response_localizer import ResponseLocalizer  # noqa: E402


class FakeTranslator:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __call__(self, text, lang):
        self.calls.append((text, lang))
        if self.fail:
            raise RuntimeError("DeepL down")
        return f"[{lang}] {text}"


RESPONSE = {
    "session_id": "s-1",
    "student_id": "U_10127974",
    "explanation": {
        "graph_evidence": [{
            "concept_id": "K_血浆胶体渗透压_临床医学",
            "concept": "血浆胶体渗透压",
            "concept_en": "Plasma Colloid Osmotic Pressure",
            "mastery": 0.2315,
            "problems": [{"problem_id": "Pm_7817658",
                          "title": "9.慢性肾脏病--第九章测试",
                          "type": "单选题", "score": None}],
        }],
        "plan_used": {
            "priority_concepts": ["血浆胶体渗透压"],
            "primary_concept": "血浆胶体渗透压",
            "learning_objective": "解释血浆胶体渗透压的生理意义",
            "selected_problems": ["Pm_7817658"],
            "generated_by": "llm",
        },
    },
    "current_question": "Why does the face swell?",
}


def localize(translator=None):
    translator = translator or FakeTranslator()
    return ResponseLocalizer(translator).localize(RESPONSE), translator


def test_chinese_text_gets_fr_and_en_siblings():
    out, _ = localize()
    concept = out["explanation"]["graph_evidence"][0]
    problem = concept["problems"][0]
    plan = out["explanation"]["plan_used"]

    assert concept["concept"] == "血浆胶体渗透压"            # original kept
    assert concept["concept_fr"] == "Pression oncotique plasmatique"   # verified term
    assert problem["title_fr"].startswith("[fr]") and problem["title_en"].startswith("[en]")
    assert problem["type_en"] == "Single-choice question"             # verified term
    assert plan["learning_objective_fr"].startswith("[fr]")
    assert plan["primary_concept_en"] == "Plasma colloid osmotic pressure"
    assert plan["priority_concepts_fr"] == ["Pression oncotique plasmatique"]


def test_identifiers_and_existing_translations_are_untouched():
    out, translator = localize()
    concept = out["explanation"]["graph_evidence"][0]

    assert "concept_id_fr" not in concept
    assert concept["concept_en"] == "Plasma Colloid Osmotic Pressure"
    assert "student_id_fr" not in out
    assert "selected_problems_fr" not in out["explanation"]["plan_used"]
    assert "current_question_fr" not in out          # no Chinese, no copy
    assert all(not t.startswith("K_") for t, _ in translator.calls)


def test_each_text_is_translated_once_per_language():
    _, translator = localize()
    assert len(translator.calls) == len(set(translator.calls))


def test_verified_terms_override_machine_translation():
    translator = FakeTranslator()
    out = ResponseLocalizer(translator).localize({"concept": "谱"})
    assert out == {"concept": "谱", "concept_fr": "Spectre", "concept_en": "Spectrum"}
    assert translator.calls == []


def test_translation_failure_keeps_the_response_valid():
    localizer = ResponseLocalizer(FakeTranslator(fail=True))
    out = localizer.localize({"concept": "慢性肾脏病"})
    assert out["concept"] == out["concept_fr"] == "慢性肾脏病"
    assert localizer.failures == 2
