
from state.learning_state import LearningState

import json
import re
from typing import Any


class TutorAgent:
    """Generate a concise, GraphRAG-grounded learning explanation."""

    # ============================================================
    # CONFIGURATION
    # ============================================================

    MAX_EXPLANATION_CHARS = 1800
    MAX_KEY_POINTS = 5
    MAX_KEY_POINT_CHARS = 220
    MAX_QUESTION_CHARS = 300

    MAX_PROBLEM_CONTENT_CHARS = 700
    MAX_PROBLEMS_IN_PROMPT = 5
    MAX_PREVIOUS_QUESTIONS_IN_PROMPT = 10

    MAX_RETRIES = 1

    # Multiple-choice (MCQ) mode
    MCQ_KEYS = ("A", "B", "C", "D")
    MAX_OPTION_CHARS = 200
    MAX_OPTION_EXPLANATION_CHARS = 300
    SUPPORTED_LANGUAGES = {"fr", "en", "zh"}

    # Quiz mode (N MCQ per cycle)
    MCQ_QUIZ_MAX_TOKENS = 4500
    MIN_QUIZ_SIZE = 1
    MAX_QUIZ_SIZE = 10

    def __init__(self, llm):
        self.llm = llm

    # ============================================================
    # LANGUAGE
    # ============================================================

    def _get_response_language(
        self,
        state: LearningState
    ) -> str:
        language = state.get("response_language", "en")

        if not isinstance(language, str):
            return "en"

        language = language.strip().lower()

        if language not in self.SUPPORTED_LANGUAGES:
            return "en"

        return language

    # ============================================================
    # QUESTION NORMALIZATION
    # ============================================================

    def _normalize_question(self, question: str) -> str:
        """
        Normalize superficial differences so that changes in
        capitalization, whitespace, or final punctuation do not
        bypass the duplicate-question check.
        """
        question = question.strip().casefold()
        question = re.sub(r"\s+", " ", question)
        question = re.sub(r"[?.!！。？]+$", "", question)
        return question.strip()

    def _get_previous_questions(
        self,
        state: LearningState
    ) -> list[str]:
        previous = state.get("previous_questions", [])

        if not isinstance(previous, list):
            return []

        return [
            question.strip()
            for question in previous
            if isinstance(question, str) and question.strip()
        ]

    # ============================================================
    # JSON PARSER
    # ============================================================

    def _parse_json_response(
        self,
        response: str
    ) -> dict[str, Any]:

        if not isinstance(response, str) or not response.strip():
            raise ValueError(
                "Tutor Agent received an empty or non-string LLM response."
            )

        cleaned = response.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

        try:
            parsed = json.loads(cleaned)

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Tutor response is not a JSON object."
                )

            return parsed

        except json.JSONDecodeError:
            pass

        # Fallback: extract a JSON object from surrounding text.
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "No JSON object could be extracted from Tutor response."
            )

        try:
            parsed = json.loads(cleaned[start:end + 1])

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Extracted Tutor response is not a JSON object."
                )

            return parsed

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Tutor returned invalid JSON: {exc}"
            ) from exc

    # ============================================================
    # NORMALIZE LEGACY / MARKDOWN RESPONSE
    # ============================================================

    def _normalize_tutor_response(
        self,
        explanation_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Supports the expected JSON format and a limited legacy
        format where key points and the question are embedded in
        the explanation text.
        """
        if not isinstance(explanation_data, dict):
            raise ValueError("Tutor response must be a JSON object.")

        explanation = explanation_data.get("explanation")

        if not isinstance(explanation, str):
            return explanation_data

        has_key_points = isinstance(
            explanation_data.get("key_points"), list
        )
        has_question = isinstance(
            explanation_data.get("learning_check_question"), str
        )

        if has_key_points and has_question:
            return explanation_data

        text = explanation.strip()

        question_pattern = re.compile(
            r"""
            (?:\*\*\s*)?
            learning\s+check\s+question
            (?:\s*\*\*)?
            \s*:\s*
            (.+?)
            (?=
                \n\s*(?:\*\*\s*)?key\s+points(?:\s*\*\*)?\s*:
                |
                $
            )
            """,
            flags=re.IGNORECASE | re.DOTALL | re.VERBOSE
        )

        question_match = question_pattern.search(text)

        if question_match and not has_question:
            question = question_match.group(1).strip()
            question = question.strip('"').strip("'").strip()

            explanation_data["learning_check_question"] = question

            text = (
                text[:question_match.start()]
                + text[question_match.end():]
            ).strip()

        key_points_pattern = re.compile(
            r"""
            (?:\*\*\s*)?
            key\s+points
            (?:\s*\*\*)?
            \s*:\s*
            (.+?)
            (?=
                \n\s*(?:\*\*\s*)?learning\s+check\s+question
                (?:\s*\*\*)?\s*:
                |
                $
            )
            """,
            flags=re.IGNORECASE | re.DOTALL | re.VERBOSE
        )

        key_points_match = key_points_pattern.search(text)

        if key_points_match and not has_key_points:
            key_points_text = key_points_match.group(1).strip()
            key_points = []

            for line in key_points_text.splitlines():
                line = re.sub(r"^\s*[-*•]\s*", "", line).strip()

                if line:
                    key_points.append(line)

            explanation_data["key_points"] = key_points

            text = (
                text[:key_points_match.start()]
                + text[key_points_match.end():]
            ).strip()

        # Fallback for a question at the end of the explanation.
        if not isinstance(
            explanation_data.get("learning_check_question"), str
        ):
            fallback_pattern = re.compile(
                r"""
                (?:\*\*\s*)?
                learning\s+check\s+question
                (?:\s*\*\*)?
                \s*:\s*
                (.+)$
                """,
                flags=re.IGNORECASE | re.DOTALL | re.VERBOSE
            )

            fallback_match = fallback_pattern.search(text)

            if fallback_match:
                question = fallback_match.group(1).strip()
                question = question.strip('"').strip("'").strip()

                explanation_data["learning_check_question"] = question
                text = text[:fallback_match.start()].strip()

        explanation_data["explanation"] = text
        return explanation_data

    # ============================================================
    # BUILD COMPACT GRAPHRAG CONTEXT
    # ============================================================

    def _build_compact_context(
        self,
        weak_concepts: list[dict[str, Any]],
        selected_problem_ids: list[str]
    ) -> list[dict[str, Any]]:

        selected_problem_ids = set(selected_problem_ids or [])
        compact_concepts = []

        for concept in weak_concepts:
            concept_name = concept.get("concept")

            if not concept_name:
                continue

            problems = []

            for problem in concept.get("problems", []):
                if not isinstance(problem, dict):
                    continue

                problem_id = problem.get("problem_id")

                if not problem_id:
                    continue

                # If the Planner selected specific problems,
                # only pass those problems to the model.
                if (
                    selected_problem_ids
                    and problem_id not in selected_problem_ids
                ):
                    continue

                content = str(problem.get("content") or "").strip()

                if len(content) > self.MAX_PROBLEM_CONTENT_CHARS:
                    content = (
                        content[:self.MAX_PROBLEM_CONTENT_CHARS] + "..."
                    )

                problems.append({
                    "problem_id": problem_id,
                    "title": problem.get("title"),
                    "type": problem.get("type"),
                    "content": content
                })

                if len(problems) >= self.MAX_PROBLEMS_IN_PROMPT:
                    break

            compact_concepts.append({
                "concept_id": concept.get("concept_id"),
                "concept": concept_name,
                "concept_en": concept.get("concept_en", concept_name),
                "mastery": concept.get("mastery"),
                "mastery_percentage": concept.get("mastery_percentage"),
                "prerequisites": concept.get("prerequisites", []),
                "related_concepts": concept.get("related_concepts", []),
                "problems": problems
            })

        return compact_concepts

    # ============================================================
    # BUILD PROMPTS
    # ============================================================

    def _build_system_prompt(
        self,
        response_language: str = "en"
    ) -> str:

        language_names = {
            "fr": "French",
            "en": "English",
            "zh": "Chinese"
        }
        language_name = language_names.get(response_language, "English")

        return f"""
You are the Tutor Agent in an adaptive learning system.

RESPONSE LANGUAGE:
The required language is {language_name} (code: {response_language}).

The explanation, every key point, and the learning-check question
MUST all be written in {language_name}.

Do not mix languages. Preserve canonical concept names only when
necessary to identify concepts unambiguously. Explain them in the
requested language.

ROLE AND GROUNDING:

Your job is to provide a short pedagogical explanation grounded
in the current Planner decision and GraphRAG evidence.

The Planner determines the learning priority. Do not create,
replace, or reorder that priority.

If primary_concept is null, explain the selected priority concepts
collectively without inventing a primary concept.

GraphRAG evidence is the main source of truth. Minimal general
scientific knowledge may be used only when necessary to explain
the retrieved concepts.

Never invent:
- problem IDs
- numerical values or measurements
- resources
- learner mastery values
- unsupported scientific claims

Retrieved problems are examples or learning activities.
Do not solve them, calculate answers, reproduce full statements,
or list every retrieved problem.

Use problem IDs only when useful for grounding.

The Tutor explains and asks exactly ONE conceptual learning-check
question. The Tutor does NOT evaluate the learner's answer.

Do not use LaTeX or backslashes.

OUTPUT LIMITS:
- Explanation: maximum {self.MAX_EXPLANATION_CHARS} characters
- Key points: at most {self.MAX_KEY_POINTS}
- Each key point: maximum {self.MAX_KEY_POINT_CHARS} characters
- Learning-check question: maximum {self.MAX_QUESTION_CHARS} characters
- Keep the explanation concise, ideally no more than 150 words.
- The question must be conceptual, not computational.

Return ONLY a valid JSON object, with no Markdown, code fences,
or additional fields, using exactly this structure:

{{
  "concepts": [],
  "explanation": "",
  "key_points": [],
  "learning_check_question": ""
}}
"""

    def _build_user_prompt(
        self,
        student_id: str,
        plan: dict[str, Any],
        compact_context: list[dict[str, Any]],
        response_language: str,
        previous_questions: list[str],
        validation_error: str | None = None
    ) -> str:

        plan_json = json.dumps(
            plan,
            ensure_ascii=False,
            separators=(",", ":")
        )

        context_json = json.dumps(
            compact_context,
            ensure_ascii=False,
            separators=(",", ":")
        )

        previous_questions = previous_questions[
            -self.MAX_PREVIOUS_QUESTIONS_IN_PROMPT:
        ]

        previous_questions_json = json.dumps(
            previous_questions,
            ensure_ascii=False,
            separators=(",", ":")
        )

        retry_instruction = ""

        if validation_error:
            retry_instruction = f"""
PREVIOUS ATTEMPT VALIDATION ERROR:
{validation_error}

Correct this error in the new response. Do not repeat the same
invalid output.
"""

        return f"""
Learner ID:
{student_id}

REQUIRED RESPONSE LANGUAGE:
{response_language}

PLANNER DECISION:
{plan_json}

GRAPHRAG EVIDENCE:
{context_json}

PREVIOUSLY ASKED QUESTIONS:
{previous_questions_json}

TASK:

Produce a concise teaching explanation for this learning cycle.

Follow the Planner's priority exactly. Do not independently select
a different concept or problem.

If primary_concept is null, explain the priority concepts
collectively.

Use GraphRAG evidence as grounding. Minimal general scientific
knowledge is permitted only when required for clarity.

Do not solve problems, calculate answers, or reproduce full
problem statements. Mention at most two problem IDs if useful.

Generate exactly:
- one concise explanation
- at most {self.MAX_KEY_POINTS} key points
- exactly one conceptual learning-check question

The explanation, all key points, and the question must use the
required response language.

The learning-check question must be answerable from the explanation.
It must be meaningfully different from every previously asked
question. Do not merely change capitalization or punctuation.

The concepts field must contain only concept names found in the
provided GraphRAG evidence. Prefer their canonical original names.

Do not include backslashes or LaTeX.

{retry_instruction}

Return only JSON with this exact structure:

{{
  "concepts": [],
  "explanation": "",
  "key_points": [],
  "learning_check_question": ""
}}
"""

    # ============================================================
    # VALIDATE OUTPUT
    # ============================================================

    def _validate_output(
        self,
        explanation_data: dict[str, Any],
        valid_concepts: set[str]
    ) -> dict[str, Any]:

        if not isinstance(explanation_data, dict):
            raise ValueError("Tutor response must be a JSON object.")

        required_fields = {
            "concepts",
            "explanation",
            "key_points",
            "learning_check_question"
        }

        missing_fields = required_fields - explanation_data.keys()

        if missing_fields:
            raise ValueError(
                "Tutor response is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

        # Concepts
        concepts = explanation_data["concepts"]

        if not isinstance(concepts, list):
            raise ValueError("'concepts' must be a list.")

        if any(not isinstance(item, str) for item in concepts):
            raise ValueError("Every concept must be a string.")

        invalid_concepts = [
            concept for concept in concepts
            if concept not in valid_concepts
        ]

        if invalid_concepts:
            raise ValueError(
                "Tutor introduced unsupported concepts: "
                + str(invalid_concepts)
            )

        # Explanation
        explanation = explanation_data["explanation"]

        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("Tutor explanation is empty or invalid.")

        explanation = explanation.strip()

        if len(explanation) > self.MAX_EXPLANATION_CHARS:
            raise ValueError("Tutor explanation is too long.")

        # Key points
        key_points = explanation_data["key_points"]

        if not isinstance(key_points, list):
            raise ValueError("'key_points' must be a list.")

        if len(key_points) > self.MAX_KEY_POINTS:
            raise ValueError(
                f"Tutor returned more than {self.MAX_KEY_POINTS} key points."
            )

        normalized_key_points = []

        for point in key_points:
            if not isinstance(point, str) or not point.strip():
                raise ValueError("Every key point must be a non-empty string.")

            point = point.strip()

            if len(point) > self.MAX_KEY_POINT_CHARS:
                raise ValueError(
                    "Tutor key point exceeds "
                    f"{self.MAX_KEY_POINT_CHARS} characters."
                )

            normalized_key_points.append(point)

        # Learning-check question
        question = explanation_data["learning_check_question"]

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Learning-check question is empty or invalid.")

        question = question.strip()

        if len(question) > self.MAX_QUESTION_CHARS:
            raise ValueError("Learning-check question is too long.")

        # Prohibit backslashes in generated learner-facing text.
        text_fields = [explanation, question, *normalized_key_points]

        if any("\\" in text for text in text_fields):
            raise ValueError(
                "Tutor response contains LaTeX/backslash notation."
            )

        # Normalize values without changing the concept identifiers.
        explanation_data["explanation"] = explanation
        explanation_data["key_points"] = normalized_key_points
        explanation_data["learning_check_question"] = question

        return explanation_data

    # ============================================================
    # MULTIPLE-CHOICE MODE
    # ============================================================

    @staticmethod
    def _get_question_format(state: LearningState) -> str:
        """'mcq' or 'open'. Absent means 'open' (behavior of the agent
        before the MCQ mode); the API sets 'mcq' by default."""
        value = str(state.get("question_format") or "open").strip().lower()
        return "mcq" if value == "mcq" else "open"

    @staticmethod
    def _get_quiz_size(state: LearningState) -> int:
        """Number of MCQ questions per cycle (1..10).

        Absent means 1: the exact single-question behavior that predates
        the quiz mode (existing tests build states without quiz_size).
        """
        try:
            size = int(state.get("quiz_size") or 1)
        except (TypeError, ValueError):
            size = 1
        return max(TutorAgent.MIN_QUIZ_SIZE, min(TutorAgent.MAX_QUIZ_SIZE, size))

    def _mcq_instructions(self) -> str:
        keys = ", ".join(self.MCQ_KEYS)
        return f"""

MULTIPLE-CHOICE MODE (overrides the output structure above):
The learning-check question must be a multiple-choice question with
exactly {len(self.MCQ_KEYS)} options labelled {keys}.
- Exactly ONE option is correct; the others are plausible distractors
  based on common misconceptions about the concept.
- Options must be distinct, short (maximum {self.MAX_OPTION_CHARS}
  characters each), and must not contain the letters "A)", "B)"...
- Do not reveal the answer in the question or in the explanation.
- For every option, give a short explanation (maximum
  {self.MAX_OPTION_EXPLANATION_CHARS} characters) of why it is correct
  or incorrect.
- Use the required response language for options and explanations.

Return ONLY a valid JSON object with exactly this structure:

{{
  "concepts": [],
  "explanation": "",
  "key_points": [],
  "learning_check_question": "",
  "options": {{"A": "", "B": "", "C": "", "D": ""}},
  "correct_option": "A",
  "option_explanations": {{"A": "", "B": "", "C": "", "D": ""}}
}}
"""

    def _validate_mcq(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize the multiple-choice fields."""
        keys = list(self.MCQ_KEYS)

        options = data.get("options")
        if isinstance(options, list):
            if len(options) != len(keys):
                raise ValueError(f"MCQ must have exactly {len(keys)} options.")
            options = dict(zip(keys, options))
        if not isinstance(options, dict) or sorted(options) != keys:
            raise ValueError(f"MCQ options must be labelled {', '.join(keys)}.")

        normalized = []
        for key in keys:
            text = options[key]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"MCQ option {key} is empty or invalid.")
            text = text.strip()
            if len(text) > self.MAX_OPTION_CHARS:
                raise ValueError(f"MCQ option {key} is too long.")
            normalized.append({"key": key, "text": text})

        if len({self._normalize_question(o["text"]) for o in normalized}) != len(keys):
            raise ValueError("MCQ options must be distinct.")

        correct = str(data.get("correct_option", "")).strip().upper()
        if correct not in keys:
            raise ValueError("correct_option must be one of " + ", ".join(keys))

        explanations = data.get("option_explanations")
        if not isinstance(explanations, dict) or sorted(explanations) != keys:
            raise ValueError("option_explanations must cover every option.")
        clean_explanations = {}
        for key in keys:
            text = explanations[key]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Explanation of option {key} is empty.")
            text = text.strip()
            if len(text) > self.MAX_OPTION_EXPLANATION_CHARS:
                raise ValueError(f"Explanation of option {key} is too long.")
            clean_explanations[key] = text

        texts = [o["text"] for o in normalized] + list(clean_explanations.values())
        if any("\\" in text for text in texts):
            raise ValueError("MCQ contains LaTeX/backslash notation.")

        data["options"] = normalized
        data["correct_option"] = correct
        data["option_explanations"] = clean_explanations
        return data

    def _mcq_quiz_instructions(self, n: int) -> str:
        """Prompt addendum asking the LLM for a quiz of n MCQ questions."""
        keys = ", ".join(self.MCQ_KEYS)
        return f"""

MULTIPLE-CHOICE QUIZ MODE (overrides the output structure above):
Generate exactly {n} multiple-choice questions about the priority
concept selected by the Planner. Each question is a JSON object with
exactly this structure:

{{"question": "", "concept": "<concept name from the GraphRAG evidence>",
  "options": {{"A": "", "B": "", "C": "", "D": ""}},
  "correct_option": "A",
  "option_explanations": {{"A": "", "B": "", "C": "", "D": ""}}}}

Return ONLY a valid JSON object with exactly this structure:

{{
  "concepts": [],
  "explanation": "",
  "key_points": [],
  "questions": [ ... exactly {n} question objects ... ]
}}

QUIZ RULES:
- The {n} questions must be conceptually different from one another
  (no reformulation of the same question).
- Exactly ONE option is correct per question; the others are plausible
  distractors based on common misconceptions about the concept.
- Options must be distinct, short (maximum {self.MAX_OPTION_CHARS}
  characters each), and must not contain the letters "A)", "B)"...
- Spread the correct answers across different letters; do not put
  them all on the same letter.
- For every option, give a short explanation (maximum
  {self.MAX_OPTION_EXPLANATION_CHARS} characters) of why it is correct
  or incorrect.
- Do not reveal the correct answers in the question or the explanation.
- Each question must be conceptual (not computational), maximum
  {self.MAX_QUESTION_CHARS} characters.
- Use the required response language for every field.
- No LaTeX and no backslashes anywhere.
"""

    def _worked_example_instructions(self) -> str:
        """Prompt addendum for remediation by worked examples."""
        return """

WORKED-EXAMPLE MODE (remediation after repeated difficulties):
- Start with ONE fully worked example: state a concrete problem and
  solve it step by step, explaining the reasoning at each step.
- Keep the worked example short, self-contained, and free of jargon.
- End with a brief summary of the strategy used.
- Do not ask the learner to solve anything before the worked example
  is complete.
"""

    def _validate_mcq_quiz(
        self,
        data: dict[str, Any],
        n: int,
        valid_concepts: set[str],
        primary_concept: str | None = None,
        previous_question_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        """Validate a quiz of n MCQ questions produced by the LLM.

        - exactly n questions, each passing the single-MCQ validation;
        - every question concept is whitelisted (fallback: primary concept);
        - questions are distinct and different from previous questions;
        - correct answers must not all share the same letter.
        """
        if not isinstance(data, dict):
            raise ValueError("Tutor response must be a JSON object.")

        questions = data.get("questions")

        if not isinstance(questions, list):
            raise ValueError("Quiz response must contain a 'questions' list.")

        if len(questions) != n:
            raise ValueError(
                f"Quiz must contain exactly {n} questions "
                f"(received {len(questions)})."
            )

        explanation = data.get("explanation")

        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("Tutor explanation is empty or invalid.")

        explanation = explanation.strip()

        if len(explanation) > self.MAX_EXPLANATION_CHARS:
            raise ValueError("Tutor explanation is too long.")

        if "\\" in explanation:
            raise ValueError(
                "Tutor response contains LaTeX/backslash notation."
            )

        key_points = data.get("key_points", [])

        if not isinstance(key_points, list):
            raise ValueError("'key_points' must be a list.")

        cleaned_key_points = []

        for point in key_points:
            if not isinstance(point, str) or not point.strip():
                raise ValueError(
                    "Every key point must be a non-empty string."
                )

            point = point.strip()

            if len(point) > self.MAX_KEY_POINT_CHARS:
                raise ValueError(
                    "Tutor key point exceeds "
                    f"{self.MAX_KEY_POINT_CHARS} characters."
                )

            cleaned_key_points.append(point)

        # Fallback concept when the LLM invents a concept name:
        # the Planner primary concept, then the first valid concept.
        fallback_concept = None

        if primary_concept in valid_concepts:
            fallback_concept = primary_concept

        if fallback_concept is None and valid_concepts:
            fallback_concept = sorted(valid_concepts)[0]

        validated_questions = []
        seen_keys = set(previous_question_keys or set())
        correct_letters = []

        for index, question in enumerate(questions):
            if not isinstance(question, dict):
                raise ValueError(
                    f"Question {index} must be a JSON object."
                )

            text = question.get("question")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Question {index} is empty or invalid."
                )

            text = text.strip()

            if len(text) > self.MAX_QUESTION_CHARS:
                raise ValueError(f"Question {index} is too long.")

            if "\\" in text:
                raise ValueError(
                    "Quiz question contains LaTeX/backslash notation."
                )

            concept = question.get("concept")

            if not isinstance(concept, str) or concept not in valid_concepts:
                concept = fallback_concept

            if concept is None:
                raise ValueError(
                    "Quiz concept could not be resolved to a "
                    "GraphRAG concept."
                )

            mcq_data = self._validate_mcq({
                "options": question.get("options"),
                "correct_option": question.get("correct_option"),
                "option_explanations": question.get("option_explanations"),
            })

            question_key = self._normalize_question(text)

            if question_key in seen_keys:
                raise ValueError(
                    "Quiz contains a duplicate or a previously asked "
                    "question."
                )

            seen_keys.add(question_key)
            correct_letters.append(mcq_data["correct_option"])

            validated_questions.append({
                "question": text,
                "concept": concept,
                "options": mcq_data["options"],
                "correct_option": mcq_data["correct_option"],
                "option_explanations": mcq_data["option_explanations"],
            })

        if n > 1 and len(set(correct_letters)) == 1:
            raise ValueError(
                "All quiz correct options share the same letter."
            )

        data["explanation"] = explanation
        data["key_points"] = cleaned_key_points
        data["questions"] = validated_questions
        return data

    # ============================================================
    # LLM CALL
    # ============================================================

    def _generate_tutor_response(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs: Any
    ) -> str:

        return self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            **kwargs
        )

    # ============================================================
    # RUN
    # ============================================================

    def run(self, state: LearningState) -> LearningState:
        student_id = state.get("student_id", "")
        weak_concepts = state.get("weak_concepts", [])
        plan = state.get("plan", {})
        response_language = self._get_response_language(state)
        previous_questions = self._get_previous_questions(state)

        # --------------------------------------------------------
        # Basic validation
        # --------------------------------------------------------

        if not weak_concepts:
            return {
                **state,
                "explanation": {
                    "status": "insufficient_data",
                    "message": "No learner weaknesses are available."
                },
                "error": None
            }

        if not plan:
            return {
                **state,
                "explanation": {
                    "status": "insufficient_data",
                    "message": "No learning plan is available."
                },
                "error": None
            }

        required_plan_fields = [
            "priority_concepts",
            "primary_concept",
            "learning_objective",
            "pedagogical_strategy",
            "selected_problems",
            "justification"
        ]

        missing_plan_fields = [
            field for field in required_plan_fields
            if field not in plan
        ]

        if missing_plan_fields:
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "Learning plan is incomplete.",
                    "missing_fields": missing_plan_fields
                },
                "error": "TutorAgent received an incomplete plan."
            }

        # --------------------------------------------------------
        # Build retrieved context
        # --------------------------------------------------------

        retrieved_concepts = []

        for concept in weak_concepts:
            if not isinstance(concept, dict):
                continue

            concept_name = concept.get("concept")

            if not concept_name:
                continue

            problems = []

            for problem in concept.get("problems", []):
                if not isinstance(problem, dict):
                    continue

                problems.append({
                    "problem_id": problem.get("problem_id"),
                    "exercise_id": problem.get("exercise_id"),
                    "title": problem.get("title"),
                    "type": problem.get("type"),
                    "score": problem.get("score"),
                    "content": problem.get("content")
                })

            retrieved_concepts.append({
                "concept_id": concept.get("concept_id"),
                "concept": concept_name,
                "concept_en": concept.get("concept_en", concept_name),
                "mastery": concept.get("mastery"),
                "mastery_percentage": concept.get("mastery_percentage"),
                "prerequisites": concept.get("prerequisites", []),
                "related_concepts": concept.get("related_concepts", []),
                "problems": problems
            })

        if not retrieved_concepts:
            return {
                **state,
                "explanation": {
                    "status": "insufficient_data",
                    "message": "GraphRAG context contains no valid concepts."
                },
                "error": None
            }

        # --------------------------------------------------------
        # Concept names and canonical IDs
        # --------------------------------------------------------

        valid_original_concepts = {
            item["concept"] for item in retrieved_concepts
        }

        valid_english_concepts = {
            item["concept_en"] for item in retrieved_concepts
            if isinstance(item.get("concept_en"), str)
        }

        # Accept both labels for compatibility with the current Planner.
        valid_concepts = (
            valid_original_concepts | valid_english_concepts
        )

        priority_concepts = plan.get("priority_concepts")

        if not isinstance(priority_concepts, list):
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "priority_concepts must be a list."
                },
                "error": "Invalid Planner priority."
            }

        invalid_priority = [
            item for item in priority_concepts
            if item not in valid_concepts
        ]

        if invalid_priority:
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "Planner selected unsupported concepts.",
                    "invalid_concepts": invalid_priority
                },
                "error": "TutorAgent detected unsupported concepts."
            }

        primary_concept = plan.get("primary_concept")

        if (
            primary_concept is not None
            and primary_concept not in valid_concepts
        ):
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "Planner selected an unsupported primary concept.",
                    "invalid_primary_concept": primary_concept
                },
                "error": "TutorAgent detected unsupported primary concept."
            }

        # --------------------------------------------------------
        # Validate selected problems
        # --------------------------------------------------------

        retrieved_problem_ids = {
            problem.get("problem_id")
            for concept in retrieved_concepts
            for problem in concept.get("problems", [])
            if problem.get("problem_id")
        }

        selected_problems = plan.get("selected_problems")

        if not isinstance(selected_problems, list):
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "selected_problems must be a list."
                },
                "error": "Invalid Planner problems."
            }

        invalid_problem_ids = [
            problem_id for problem_id in selected_problems
            if problem_id not in retrieved_problem_ids
        ]

        if invalid_problem_ids:
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": "Planner selected unsupported problem IDs.",
                    "invalid_problem_ids": invalid_problem_ids
                },
                "error": "TutorAgent detected unsupported problem IDs."
            }

        # --------------------------------------------------------
        # Resolve current BKT target from the current Planner plan
        # --------------------------------------------------------

        concepts_by_name = {}

        for concept in retrieved_concepts:
            concept_id = concept.get("concept_id")

            if not concept_id:
                continue

            for name in (
                concept.get("concept"),
                concept.get("concept_en"),
                concept_id
            ):
                if isinstance(name, str) and name:
                    concepts_by_name[name] = concept_id

        current_concept_id = None

        if primary_concept is not None:
            current_concept_id = concepts_by_name.get(primary_concept)

            if current_concept_id is None:
                return {
                    **state,
                    "explanation": {
                        "status": "invalid_plan",
                        "message": (
                            "Primary concept could not be resolved "
                            "to a GraphRAG concept ID."
                        )
                    },
                    "error": "TutorAgent could not resolve primary_concept."
                }

        else:
            for priority in priority_concepts:
                current_concept_id = concepts_by_name.get(priority)

                if current_concept_id is not None:
                    break

        if current_concept_id is None:
            return {
                **state,
                "explanation": {
                    "status": "invalid_plan",
                    "message": (
                        "No Planner-selected concept could be resolved "
                        "for BKT tracking."
                    )
                },
                "error": "TutorAgent could not determine the current BKT target."
            }

        print("\nTUTOR CURRENT CYCLE BKT TARGET:", current_concept_id)

        # --------------------------------------------------------
        # Compact GraphRAG context
        # --------------------------------------------------------

        compact_context = self._build_compact_context(
            retrieved_concepts,
            selected_problems
        )

        # --------------------------------------------------------
        # Prompts
        # --------------------------------------------------------

        system_prompt = self._build_system_prompt(response_language)

        question_format = self._get_question_format(state)
        quiz_size = self._get_quiz_size(state)

        if question_format == "mcq":
            if quiz_size > 1:
                system_prompt += self._mcq_quiz_instructions(quiz_size)
            else:
                system_prompt += self._mcq_instructions()

        # Remédiation "worked example" (sortie de quarantaine, cas 4)
        if state.get("remediation_mode") == "worked_example":
            system_prompt += self._worked_example_instructions()

        # --------------------------------------------------------
        # Generate, parse, validate, reject duplicate questions
        # --------------------------------------------------------

        explanation_data = None
        last_error = None
        raw_response = None
        validation_error = None

        previous_question_keys = {
            self._normalize_question(question)
            for question in previous_questions
        }

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                user_prompt = self._build_user_prompt(
                    student_id=student_id,
                    plan=plan,
                    compact_context=compact_context,
                    response_language=response_language,
                    previous_questions=previous_questions,
                    validation_error=validation_error
                )

                llm_kwargs: dict[str, Any] = {}

                if question_format == "mcq":
                    if quiz_size > 1:
                        user_prompt += self._mcq_quiz_instructions(quiz_size)
                        # A quiz of 5 questions exceeds 2000 tokens.
                        llm_kwargs["max_tokens"] = self.MCQ_QUIZ_MAX_TOKENS
                    else:
                        user_prompt += self._mcq_instructions()

                response = self._generate_tutor_response(
                    system_prompt,
                    user_prompt,
                    **llm_kwargs
                )

                raw_response = response

                print("\n" + "=" * 70)
                print(
                    "RAW LLM TUTOR RESPONSE"
                    if attempt == 0
                    else "RAW LLM TUTOR RESPONSE (RETRY)"
                )
                print("=" * 70)
                print(response)
                print("=" * 70)

                candidate = self._parse_json_response(response)
                candidate = self._normalize_tutor_response(candidate)

                if question_format == "mcq" and quiz_size > 1:
                    candidate = self._validate_mcq_quiz(
                        candidate,
                        quiz_size,
                        valid_concepts,
                        primary_concept=primary_concept,
                        previous_question_keys=previous_question_keys,
                    )
                else:
                    candidate = self._validate_output(
                        candidate,
                        valid_concepts
                    )

                    if question_format == "mcq":
                        candidate = self._validate_mcq(candidate)

                    candidate_question = candidate["learning_check_question"]
                    candidate_key = self._normalize_question(candidate_question)

                    if candidate_key in previous_question_keys:
                        raise ValueError(
                            "Tutor generated a previously asked question."
                        )

                explanation_data = candidate
                break

            except Exception as exc:
                last_error = exc
                validation_error = str(exc)

                print("Tutor attempt failed:", validation_error)

                if attempt < self.MAX_RETRIES:
                    print("Retrying Tutor Agent with corrective feedback...")

        # --------------------------------------------------------
        # Failure
        # --------------------------------------------------------

        if explanation_data is None:
            return {
                **state,
                "explanation": {
                    "status": "error",
                    "message": "Tutor response could not be parsed or validated.",
                    "raw_response": raw_response,
                    "error_detail": str(last_error) if last_error else None
                },
                "error": (
                    "TutorAgent failed after "
                    f"{self.MAX_RETRIES + 1} attempts: {last_error}"
                )
            }

        # --------------------------------------------------------
        # Success
        # --------------------------------------------------------

        if question_format == "mcq" and quiz_size > 1:
            # ----------------------------------------------------
            # QUIZ MODE: N questions per cycle.
            # ----------------------------------------------------
            quiz: list[dict[str, Any]] = []
            answer_items: list[dict[str, Any]] = []
            display_questions: list[dict[str, Any]] = []

            for index, question in enumerate(explanation_data["questions"]):
                concept_id = concepts_by_name.get(
                    question["concept"], current_concept_id
                )

                quiz.append({
                    "index": index,
                    "question": question["question"],
                    "concept": question["concept"],
                    "concept_id": concept_id,
                    "options": question["options"],
                })

                answer_items.append({
                    "index": index,
                    "correct_option": question["correct_option"],
                    "option_explanations": question["option_explanations"],
                })

                display_questions.append({
                    "index": index,
                    "question": question["question"],
                    "concept": question["concept"],
                    "options": question["options"],
                })

            updated_previous_questions = [
                *previous_questions,
                *[q["question"] for q in quiz],
            ]

            print("\nTUTOR VALIDATED OUTPUT (quiz of "
                  f"{quiz_size} questions)")

            return {
                **state,
                "question_format": "mcq",
                "quiz_size": quiz_size,
                "current_quiz": quiz,
                "current_answer_key": {"items": answer_items},
                "current_question": quiz[0]["question"],
                "current_options": quiz[0]["options"],
                "response_language": response_language,
                "explanation": {
                    "status": "success",
                    "student_id": student_id,
                    "response": {
                        "concepts": explanation_data.get("concepts", []),
                        "explanation": explanation_data["explanation"],
                        "key_points": explanation_data["key_points"],
                        "questions": display_questions,
                    },
                    "graph_evidence": retrieved_concepts,
                    "plan_used": plan
                },
                "previous_questions": updated_previous_questions,
                "current_concept_id": current_concept_id,
                "error": None
            }

        current_question = explanation_data["learning_check_question"]

        updated_previous_questions = [
            *previous_questions,
            current_question
        ]

        print("\nTUTOR VALIDATED OUTPUT")
        print("=" * 70)
        print(json.dumps(
            explanation_data,
            ensure_ascii=False,
            indent=2
        ))
        print("=" * 70)

        # --------------------------------------------------------
        # MCQ: the answer key stays in the server-side state only.
        # The explanation (returned to the client) keeps the options
        # but never the correct option or the per-option feedback.
        # --------------------------------------------------------

        mcq_state: dict[str, Any] = {
            "question_format": question_format,
            "current_options": [],
            "current_answer_key": {},
        }

        if question_format == "mcq":
            mcq_state["current_options"] = explanation_data["options"]
            mcq_state["current_answer_key"] = {
                "correct_option": explanation_data.pop("correct_option"),
                "option_explanations": explanation_data.pop(
                    "option_explanations"
                ),
            }

        return {
            **state,
            **mcq_state,
            "response_language": response_language,
            "explanation": {
                "status": "success",
                "student_id": student_id,
                "response": explanation_data,
                "graph_evidence": retrieved_concepts,
                "plan_used": plan
            },
            "current_question": current_question,
            "previous_questions": updated_previous_questions,
            "current_concept_id": current_concept_id,
            "error": None
        }
