
from typing import Any, Dict, List, Optional

from services.translation_service import TranslationService


class GraphRAGContextBuilder:

    CONCEPT_TRANSLATIONS = {
        "主极大": {
            "fr": "Maximum principal",
            "en": "Principal maximum",
        },
        "焦面": {
            "fr": "Plan focal",
            "en": "Focal plane",
        },
        "色": {
            "fr": "Couleur",
            "en": "Color",
        },
        # DeepL renders 谱 as "Partition / Score"; in physics it is a spectrum.
        "谱": {
            "fr": "Spectre",
            "en": "Spectrum",
        },
    }

    def __init__(self, translator: TranslationService | None = None):
        if translator is None:
            # Simple identity translator for tests that don't require real LLM calls.
            class _IdentityTranslator:
                def translate(self, text, target):
                    return text
                def translate_bilingual(self, text):
                    return {"original": text, "fr": text, "en": text}
            translator = _IdentityTranslator()
        self.translator = translator
        self.translator = translator

    # ============================================================
    # TRANSLATION HELPERS
    # ============================================================

    def _translate_text(
        self,
        text: Optional[str],
    ) -> Dict[str, Optional[str]]:
        """Return original, French and English versions."""
        if text is None:
            return {
                "original": None,
                "fr": None,
                "en": None,
            }

        if not isinstance(text, str):
            text = str(text)

        if not text.strip():
            return {
                "original": text,
                "fr": text,
                "en": text,
            }

        result = self.translator.translate_bilingual(text)

        return {
            "original": result.get("original", text),
            "fr": result.get("fr"),
            "en": result.get("en"),
        }

    def _translate_concept(
        self,
        concept_name: Optional[str],
    ) -> Dict[str, Optional[str]]:
        """Use verified concept translations when available."""
        if not concept_name:
            return {
                "concept_original": concept_name,
                "concept_fr": None,
                "concept_en": None,
            }

        known = self.CONCEPT_TRANSLATIONS.get(concept_name)

        if known:
            return {
                "concept_original": concept_name,
                "concept_fr": known["fr"],
                "concept_en": known["en"],
            }

        translated = self._translate_text(concept_name)

        return {
            "concept_original": translated["original"],
            "concept_fr": translated["fr"],
            "concept_en": translated["en"],
        }

    def _translate_fields(
        self,
        item: Dict[str, Any],
        field_mapping: Dict[str, str],
    ) -> Dict[str, Optional[str]]:
        """
        Translate mapped fields.

        field_mapping example:
            {
                "title": "title",
                "description": "description"
            }

        Creates title_original/title_fr/title_en, etc.
        """
        result = {}

        for output_name, source_name in field_mapping.items():
            translated = self._translate_text(
                item.get(source_name)
            )

            result[f"{output_name}_original"] = translated["original"]
            result[f"{output_name}_fr"] = translated["fr"]
            result[f"{output_name}_en"] = translated["en"]

        return result

    # ============================================================
    # BUILD PROBLEMS
    # ============================================================

        
    def _build_problems(
        self,
        problems: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:

        result = []

        for problem in problems or []:
            translated_fields = self._translate_fields(
                problem,
                {
                    "title": "title",
                    "content": "content",
                },
            )

            # Preserve the original source title and content.
            original_title = (
                problem.get("title")
                or translated_fields.get("title_original")
            )

            original_content = (
                problem.get("content")
                or translated_fields.get("content_original")
            )

            result.append({
                # Original identifiers and metadata
                "problem_id": problem.get("problem_id"),
                "exercise_id": problem.get("exercise_id"),
                "type": problem.get("type"),
                "score": problem.get("score"),

                # Preserve the source fields for downstream compatibility
                "title": original_title,
                "content": original_content,

                # Preserve original and translated text
                **translated_fields,
            })

        return result

    # ============================================================
    # BUILD COURSES
    # ============================================================

    def _build_courses(
        self,
        courses: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:

        result = []
        seen_ids = set()

        for course in courses or []:
            course_id = course.get("course_id")

            if course_id and course_id in seen_ids:
                continue

            if course_id:
                seen_ids.add(course_id)

            result.append({
                "course_id": course_id,
                "field_original": course.get("field"),

                **self._translate_fields(
                    course,
                    {
                        "title": "title",
                        "description": "description",
                    },
                ),

                "field_fr": self.translator.translate(
                    course.get("field"), "fr"
                ),
                "field_en": self.translator.translate(
                    course.get("field"), "en"
                ),
            })

        return result

    # ============================================================
    # BUILD RESOURCES
    # ============================================================

    def _build_resources(
        self,
        resource_groups: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:

        resources = []
        seen_ids = set()

        for group in resource_groups or []:
            course_id = group.get("course_id")
            course_title = group.get("course_title")

            for resource in group.get("resources") or []:
                resource_id = resource.get("resource_id")

                if resource_id and resource_id in seen_ids:
                    continue

                if resource_id:
                    seen_ids.add(resource_id)

                # Use a string title if available.
                # Some source fields may be lists or other types.
                title = (
                    resource.get("title")
                    or resource.get("resource_title")
                    or resource.get("titles")
                )

                if not isinstance(title, str):
                    title = str(title) if title is not None else None

                resource_to_translate = {
                    **resource,
                    "title": title,
                    "description": resource.get("description"),
                    "context": resource.get("context"),
                    "course_title": course_title,
                }

                resources.append({
                    # Keep source identifiers and metadata unchanged.
                    "resource_id": resource_id,
                    "resource_type": resource.get("resource_type"),
                    "chapter": resource.get("chapter"),
                    "section_title_original": resource.get(
                        "section_title"
                    ),
                    "course_id": course_id,
                    "location": resource.get("location"),

                    **self._translate_fields(
                        resource_to_translate,
                        {
                            "title": "title",
                            "description": "description",
                            "context": "context",
                            "course_title": "course_title",
                            "section_title": "section_title",
                        },
                    ),
                })

        return resources

    # ============================================================
    # MAIN BUILDER
    # ============================================================

    def build(
        self,
        graph_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        if not graph_context:
            return {
                "student_id": None,
                "weak_concepts": [],
            }

        student_id = graph_context[0].get("student_id")
        weak_concepts = []

        for item in graph_context:
            concept_name = item.get("weak_concept")
            mastery = item.get("mastery")

            try:
                mastery_percentage = (
                    round(float(mastery) * 100, 2)
                    if mastery is not None
                    else None
                )
            except (TypeError, ValueError):
                mastery_percentage = None

            concept = {
                "concept_id": item.get("concept_id"),
                "concept": concept_name,
                "mastery": mastery,
                "mastery_percentage": mastery_percentage,
                "prerequisites": item.get("prerequisites") or [],
                "related_concepts": item.get("related_concepts") or [],

                "problems": self._build_problems(
                    item.get("problems") or []
                ),

                "courses": self._build_courses(
                    item.get("courses") or []
                ),

                "resources": self._build_resources(
                    item.get("resource_groups") or []
                ),
            }

            concept.update(
                self._translate_concept(concept_name)
            )

            weak_concepts.append(concept)

        return {
            "student_id": student_id,
            "weak_concepts": weak_concepts,
        }
