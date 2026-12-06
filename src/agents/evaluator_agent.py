import json
import os
import re
from typing import Any, Dict

from learner_model.bkt_updater import BKTUpdater
from learner_model.learner_state_repository import LearnerStateRepository
from learner_model.memory_repository import InMemoryLearnerStateRepository
from core.learning_policy import (
    decide_next_step,
    get_mastery_threshold,
    get_max_cycles,
)
from core import exception_policy
from core import exception_cases
from reactive.utils import is_mcq_session, normalize_mcq_answer
from state.learning_state import LearningState


class EvaluatorAgent:

    def __init__(
        self,
        llm,
        bkt_updater: BKTUpdater | None = None,
        learner_state_repository: LearnerStateRepository | None = None,
        graph_retriever=None
    ):
        self.llm = llm
        self.bkt_updater = bkt_updater or BKTUpdater()

        # --------------------------------------------------------
        # Optional read-only GraphRAG access (case 3 candidates).
        # --------------------------------------------------------

        self.graph_retriever = graph_retriever
        self._candidate_store = None

        # --------------------------------------------------------
        # Neo4j learner-state persistence
        # --------------------------------------------------------

        self.learner_state_repository = (
            learner_state_repository
        )

        # --------------------------------------------------------
        # Experiment mode: keep BKT updates in memory, never write
        # to Neo4j (LEARNER_STATE_STORE=memory).
        # --------------------------------------------------------

        if (
            self.learner_state_repository is None
            and os.getenv("LEARNER_STATE_STORE", "neo4j").strip().lower()
            == "memory"
        ):
            self.learner_state_repository = (
                InMemoryLearnerStateRepository()
            )
            print(
                "[EVALUATOR] LEARNER_STATE_STORE=memory: "
                "BKT updates are kept in memory (Neo4j is not modified)."
            )

        if self.learner_state_repository is None:

            neo4j_uri = os.getenv("NEO4J_URI")
            neo4j_username = os.getenv("NEO4J_USERNAME")
            neo4j_password = os.getenv("NEO4J_PASSWORD")

            if (
                neo4j_uri
                and neo4j_username
                and neo4j_password
            ):
                self.learner_state_repository = (
                    LearnerStateRepository(
                        uri=neo4j_uri,
                        username=neo4j_username,
                        password=neo4j_password
                    )
                )

    # ============================================================
    # RESPONSE CLEANING
    # ============================================================

    @staticmethod
    def _clean_response(response: Any) -> str:

        if response is None:
            return ""

        if isinstance(response, dict):
            return json.dumps(
                response,
                ensure_ascii=False
            )

        text = str(response).strip()

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"\s*```$",
            "",
            text
        )

        return text.strip()

    # ============================================================
    # JSON EXTRACTION
    # ============================================================

    @staticmethod
    def _extract_json_object(
        text: str
    ) -> str | None:

        if not text:
            return None

        start = text.find("{")

        if start == -1:
            return None

        depth = 0
        in_string = False
        escaped = False

        for index in range(
            start,
            len(text)
        ):

            char = text[index]

            if escaped:
                escaped = False
                continue

            if char == "\\":
                escaped = True
                continue

            if char == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if char == "{":
                depth += 1

            elif char == "}":
                depth -= 1

                if depth == 0:
                    return text[
                        start:index + 1
                    ]

        return None

    # ============================================================
    # INVALID JSON BACKSLASH REPAIR
    # ============================================================

    @staticmethod
    def _repair_invalid_backslashes(
        json_text: str
    ) -> str:

        return re.sub(
            r'\\(?!["\\/bfnrtu])',
            r"\\\\",
            json_text
        )

    # ============================================================
    # JSON PARSER
    # ============================================================

    def _parse_json_response(
        self,
        response: Any
    ) -> Dict[str, Any]:

        cleaned = self._clean_response(
            response
        )

        if not cleaned:
            raise ValueError(
                "Evaluator returned an empty response."
            )

        try:

            parsed = json.loads(
                cleaned
            )

            if not isinstance(
                parsed,
                dict
            ):
                raise ValueError(
                    "Evaluator response must be a JSON object."
                )

            return parsed

        except json.JSONDecodeError:
            pass

        extracted = (
            self._extract_json_object(
                cleaned
            )
        )

        if extracted is None:
            raise ValueError(
                "No valid JSON object found "
                "in evaluator response."
            )

        try:

            parsed = json.loads(
                extracted
            )

            if not isinstance(
                parsed,
                dict
            ):
                raise ValueError(
                    "Evaluator response must be a JSON object."
                )

            return parsed

        except json.JSONDecodeError:
            pass

        repaired = (
            self._repair_invalid_backslashes(
                extracted
            )
        )

        try:

            parsed = json.loads(
                repaired
            )

            if not isinstance(
                parsed,
                dict
            ):
                raise ValueError(
                    "Evaluator response must be a JSON object."
                )

            return parsed

        except json.JSONDecodeError as exc:

            raise ValueError(
                f"Invalid JSON returned by evaluator: {exc}"
            ) from exc

    # ============================================================
    # NEXT STEP NORMALIZATION
    # ============================================================

    @staticmethod
    def _normalize_next_step(
        next_step: Any,
        allow_ask_learner: bool = False
    ) -> str:

        if next_step is None:
            return "end"

        value = str(
            next_step
        ).strip().lower()

        if value == "continue":
            return "continue"

        if value == "end":
            return "end"

        if (
            allow_ask_learner
            and value == "ask_learner"
        ):
            return "ask_learner"

        raise ValueError(
            "Invalid Evaluator next_step. "
            "Expected 'continue' or 'end'."
        )

    # ============================================================
    # EVALUATION VALIDATION
    # ============================================================

    def _validate_evaluation(
        self,
        evaluation: Dict[str, Any]
    ) -> Dict[str, Any]:

        if not isinstance(
            evaluation,
            dict
        ):
            raise ValueError(
                "Evaluator output must be a dictionary."
            )

        # next_step is no longer required: the session stopping
        # decision is taken by the deterministic learning policy.
        required_fields = [
            "result",
            "explanation",
            "feedback",
            "evidence"
        ]

        missing_fields = [
            field
            for field in required_fields
            if field not in evaluation
        ]

        if missing_fields:
            raise ValueError(
                "Evaluator output is missing required fields: "
                + ", ".join(missing_fields)
            )

        # --------------------------------------------------------
        # Result
        # --------------------------------------------------------

        result = str(
            evaluation.get(
                "result",
                ""
            )
        ).strip().lower()

        allowed_results = {
            "correct",
            "incorrect",
            "partially_correct",
            "unknown"
        }

        if result not in allowed_results:
            result = "unknown"

        evaluation["result"] = result

        # --------------------------------------------------------
        # Text fields
        # --------------------------------------------------------

        evaluation["explanation"] = str(
            evaluation.get(
                "explanation",
                ""
            )
        ).strip()

        evaluation["feedback"] = str(
            evaluation.get(
                "feedback",
                ""
            )
        ).strip()

        # --------------------------------------------------------
        # Evidence
        #
        # IMPORTANT:
        # Evidence must remain a dictionary.
        # --------------------------------------------------------

        evidence = evaluation.get(
            "evidence",
            {}
        )

        if not isinstance(
            evidence,
            dict
        ):
            evidence = {}

        evaluation["evidence"] = evidence

        # --------------------------------------------------------
        # Next step
        # --------------------------------------------------------

        # The LLM proposal is advisory only; an invalid value
        # must not invalidate the whole evaluation.
        try:
            evaluation["next_step"] = self._normalize_next_step(
                evaluation.get("next_step")
            )
        except ValueError:
            evaluation["next_step"] = None

        return evaluation

    # ============================================================
    # CURRENT QUESTION
    # ============================================================

    
    # ============================================================
    # QUESTION ASSOCIATED WITH THE LEARNER ANSWER
    # ============================================================

    @staticmethod
    def _get_current_question(
        state: LearningState
    ) -> str:

        # 1. Prefer the exact question captured by
        #    learner_interaction before interrupt/resume.
        evaluated_question = state.get(
            "evaluated_question"
        )

        if evaluated_question:
            return str(
                evaluated_question
            ).strip()

        # 2. Fallback to current_question for
        #    backward compatibility.
        current_question = state.get(
            "current_question"
        )

        if current_question:
            return str(
                current_question
            ).strip()

        # 3. Fallback to the current Tutor response.
        explanation = state.get(
            "explanation",
            {}
        )

        if not isinstance(explanation, dict):
            return ""

        response = explanation.get(
            "response",
            {}
        )

        if isinstance(response, dict):
            question = response.get(
                "learning_check_question"
            )

            if question:
                return str(
                    question
                ).strip()

        # 4. Fallback to the older Tutor structure.
        question = explanation.get(
            "learning_check_question"
        )

        if question:
            return str(
                question
            ).strip()

        return ""

    # ============================================================
    # WEAK CONCEPT EXTRACTION
    # ============================================================

    @staticmethod
    def _get_weak_concepts(
        state: LearningState
    ) -> list[dict[str, Any]]:

        # --------------------------------------------------------
        # 1. Direct LearningState field
        # --------------------------------------------------------

        weak_concepts = state.get(
            "weak_concepts",
            []
        )

        if isinstance(
            weak_concepts,
            list
        ):
            valid = [
                concept
                for concept in weak_concepts
                if isinstance(
                    concept,
                    dict
                )
            ]

            if valid:
                return valid

        # --------------------------------------------------------
        # 2. GraphRAG context
        # --------------------------------------------------------

        graph_context = state.get(
            "graph_context",
            {}
        )

        if isinstance(
            graph_context,
            dict
        ):

            weak_concepts = graph_context.get(
                "weak_concepts",
                []
            )

            if isinstance(
                weak_concepts,
                list
            ):

                return [
                    concept
                    for concept in weak_concepts
                    if isinstance(
                        concept,
                        dict
                    )
                ]

        return []

    # ============================================================
    # BKT TARGET CONCEPT
    # ============================================================

    @classmethod
    def _get_bkt_target_concept(
        cls,
        state: LearningState
    ) -> Dict[str, Any] | None:

        weak_concepts = cls._get_weak_concepts(state)

        current_concept_id = state.get(
            "current_concept_id"
        )

        # TutorAgent must explicitly select the target
        # for the current adaptive cycle.
        if not current_concept_id:
            raise ValueError(
                "Missing current_concept_id for the current "
                "adaptive cycle. BKT update is unsafe."
            )

        for concept in weak_concepts:
            if concept.get("concept_id") == current_concept_id:
                return concept

        # Do not silently update another concept.
        raise ValueError(
            "The current BKT target was not found in the "
            f"available GraphRAG concepts: {current_concept_id}"
        )

    # ============================================================
    # CURRENT MASTERY
    # ============================================================

    @classmethod
    def _get_current_mastery(
        cls,
        state: LearningState,
        concept_id: str
    ) -> float:

        learner_state = state.get(
            "learner_state",
            {}
        )

        if isinstance(
            learner_state,
            dict
        ):

            concepts = learner_state.get(
                "concepts",
                {}
            )

            if isinstance(
                concepts,
                dict
            ):

                runtime_concept = (
                    concepts.get(
                        concept_id
                    )
                )

                if isinstance(
                    runtime_concept,
                    dict
                ):

                    mastery = (
                        runtime_concept.get(
                            "mastery"
                        )
                    )

                    if mastery is not None:

                        try:
                            return float(
                                mastery
                            )

                        except (
                            TypeError,
                            ValueError
                        ):
                            pass

        weak_concepts = cls._get_weak_concepts(
            state
        )

        for concept in weak_concepts:

            if concept.get(
                "concept_id"
            ) != concept_id:
                continue

            mastery = concept.get(
                "mastery"
            )

            if mastery is not None:

                try:
                    return float(
                        mastery
                    )

                except (
                    TypeError,
                    ValueError
                ):
                    pass

        return exception_policy.L0

    # ============================================================
    # STUDENT ID
    # ============================================================

    @staticmethod
    def _get_student_id(
        state: LearningState
    ) -> str | None:

        student_id = state.get(
            "student_id"
        )

        if student_id:
            return str(
                student_id
            )

        learner_state = state.get(
            "learner_state",
            {}
        )

        if isinstance(
            learner_state,
            dict
        ):

            student_id = learner_state.get(
                "student_id"
            )

            if student_id:
                return str(
                    student_id
                )

        graph_context = state.get(
            "graph_context",
            {}
        )

        if isinstance(
            graph_context,
            dict
        ):

            student_id = graph_context.get(
                "student_id"
            )

            if student_id:
                return str(
                    student_id
                )

        return None

    # ============================================================
    # PERSIST BKT UPDATE
    # ============================================================

    def _persist_bkt_update(
        self,
        state: LearningState,
        concept_id: str,
        mastery_after: float,
        level_after: str,
        update_key: str | None = None
    ) -> Dict[str, Any]:

        if self.learner_state_repository is None:

            raise RuntimeError(
                "LearnerStateRepository is not configured. "
                "Cannot persist BKT update to Neo4j."
            )

        student_id = (
            self._get_student_id(
                state
            )
        )

        if not student_id:

            raise ValueError(
                "Cannot persist BKT update: "
                "student_id not found in LearningState."
            )

        persisted = (
            self.learner_state_repository.update_mastery(
                student_id=student_id,
                concept_id=concept_id,
                mastery_probability=mastery_after,
                mastery_level=level_after,
                update_key=update_key
            )
        )

        print(
            "\n================ NEO4J PERSISTENCE ================"
        )

        print(
            "STUDENT ID:",
            persisted["student_id"]
        )

        print(
            "CONCEPT ID:",
            persisted["concept_id"]
        )

        print(
            "MASTERY PERSISTED:",
            persisted["mastery_probability"]
        )

        print(
            "LEVEL PERSISTED:",
            persisted["mastery_level"]
        )

        print(
            "====================================================\n"
        )

        return persisted

    # ============================================================
    # IDEMPOTENCY KEY OF A BKT UPDATE
    # ============================================================

    @staticmethod
    def _build_update_key(
        state: LearningState,
        concept_id: str
    ) -> str | None:
        """
        One BKT update per (session, cycle, concept).

        Returns None when the session identifier is unknown
        (for example in unit tests that build the state by hand);
        the update is then persisted without idempotency check.
        """

        session_id = state.get("session_id")

        if not session_id:
            return None

        try:
            cycle = int(state.get("cycle", 0))
        except (TypeError, ValueError):
            cycle = 0

        return f"{session_id}:{cycle}:{concept_id}"

    # ============================================================
    # BKT UPDATE
    # ============================================================

    def _update_bkt(
        self,
        state: LearningState,
        evaluation: Dict[str, Any]
    ) -> LearningState:

        target_concept = (
            self._get_bkt_target_concept(
                state
            )
        )

        if not target_concept:

            print(
                "BKT UPDATE SKIPPED: "
                "No target concept found."
            )

            return {
                **state
            }

        concept_id = target_concept.get(
            "concept_id"
        )

        concept_name = target_concept.get(
            "concept"
        )

        if not concept_id:

            print(
                "BKT UPDATE SKIPPED: "
                "Target concept has no concept_id."
            )

            return {
                **state
            }

        mastery_before = (
            self._get_current_mastery(
                state,
                concept_id
            )
        )

        
        result = str(
            evaluation.get("result", "unknown")
        ).strip().lower()

        response_scores = {
            "correct": 1.0,
            "partially_correct": 0.5,
            "incorrect": 0.0,
        }

        if result not in response_scores:
            print(
                "BKT UPDATE SKIPPED: "
                f"Unknown evaluation result: {result}"
            )

            return {
                **state,
                "current_concept_id": concept_id
            }

        response = response_scores[result]


        bkt_details = (
            self.bkt_updater.update_with_details(
                mastery_before,
                response
            )
        )

        mastery_after = bkt_details[
            "mastery_after"
        ]

        level_after = bkt_details[
            "level_after"
        ]

        # --------------------------------------------------------
        # Runtime learner state
        # --------------------------------------------------------

        learner_state = state.get(
            "learner_state",
            {}
        )

        if not isinstance(
            learner_state,
            dict
        ):
            learner_state = {}

        learner_state = {
            **learner_state
        }

        concepts = learner_state.get(
            "concepts",
            {}
        )

        if not isinstance(
            concepts,
            dict
        ):
            concepts = {}

        concepts = {
            **concepts
        }

        concepts[concept_id] = {
            "concept_id": concept_id,
            "concept": concept_name,
            "mastery": mastery_after,
            "mastery_percentage": round(
                mastery_after * 100,
                2
            ),
            "level": level_after
        }

        learner_state["concepts"] = concepts

        # --------------------------------------------------------
        # Last BKT update
        # --------------------------------------------------------

        learner_state[
            "last_bkt_update"
        ] = {
            "concept_id": concept_id,
            "concept": concept_name,
            "result": result,
            "response": response,
            "mastery_before": mastery_before,
            "posterior_mastery": bkt_details[
                "posterior_mastery"
            ],
            "mastery_after": mastery_after,
            "level_before": bkt_details[
                "level_before"
            ],
            "level_after": bkt_details[
                "level_after"
            ]
        }

        # --------------------------------------------------------
        # Neo4j persistence
        # --------------------------------------------------------

        update_key = self._build_update_key(
            state,
            concept_id
        )

        persisted_state = (
            self._persist_bkt_update(
                state=state,
                concept_id=concept_id,
                mastery_after=mastery_after,
                level_after=level_after,
                update_key=update_key
            )
        )

        already_applied = bool(
            persisted_state.get("already_applied", False)
        )

        if already_applied:

            # ----------------------------------------------------
            # Replay of an evaluation already persisted:
            # Neo4j is the source of truth, the update is not
            # applied twice and the runtime state is aligned
            # on the stored value.
            # ----------------------------------------------------

            print(
                "BKT UPDATE ALREADY APPLIED "
                f"(update_key={update_key}): "
                "using the persisted mastery."
            )

            mastery_after = float(
                persisted_state["mastery_probability"]
            )
            level_after = (
                persisted_state.get("mastery_level")
                or level_after
            )

            concepts[concept_id] = {
                **concepts[concept_id],
                "mastery": mastery_after,
                "mastery_percentage": round(mastery_after * 100, 2),
                "level": level_after
            }

            learner_state["last_bkt_update"]["mastery_after"] = (
                mastery_after
            )
            learner_state["last_bkt_update"]["level_after"] = (
                level_after
            )

        learner_state[
            "last_bkt_update"
        ][
            "update_key"
        ] = update_key

        learner_state[
            "last_bkt_update"
        ][
            "idempotent_replay"
        ] = already_applied

        learner_state[
            "last_bkt_update"
        ][
            "neo4j_persisted"
        ] = True

        learner_state[
            "last_bkt_update"
        ][
            "neo4j_mastery"
        ] = persisted_state[
            "mastery_probability"
        ]

        print(
            "\n================ BKT UPDATE ================"
        )

        print(
            "CONCEPT:",
            concept_name
        )

        print(
            "CONCEPT ID:",
            concept_id
        )

        print(
            "RESPONSE:",
            response
        )

        print(
            "MASTERY BEFORE:",
            mastery_before
        )

        print(
            "POSTERIOR MASTERY:",
            bkt_details[
                "posterior_mastery"
            ]
        )

        print(
            "MASTERY AFTER:",
            mastery_after
        )

        print(
            "LEVEL:",
            level_after
        )

        print(
            "NEO4J PERSISTED:",
            True
        )

        print(
            "============================================\n"
        )

        return {
            **state,
            "learner_state": learner_state,
            "current_concept_id": concept_id
        }

    # ============================================================
    # PROMPT BUILDER
    # ============================================================

    def _build_system_prompt(
        self
    ) -> str:

        return """
You are the Evaluation Agent in an adaptive learning system.

Your role is to evaluate the learner's answer to the CURRENT
learning-check question generated by the Tutor Agent.

You must:

1. Evaluate only the learner's current answer.
2. Compare it directly with the current question.
3. Use the provided learning context as supporting information.
4. Never invent evidence.
5. Never evaluate a previous question.
6. Never use information from an older adaptive cycle.
7. Return ONLY valid JSON.
8. Do not use Markdown.
9. Do not use code fences.

Allowed result values:

- correct
- incorrect
- partially_correct
- unknown

Allowed next_step values:

- continue
- end

The learner interaction itself is handled by the workflow.
Therefore, NEVER return "ask_learner" when a learner answer
is available.

The JSON must contain exactly these fields:

{
  "result": "...",
  "explanation": "...",
  "feedback": "...",
  "evidence": {},
  "next_step": "..."
}

The "evidence" field must be a JSON object.

The evidence must refer specifically to the
learner's CURRENT answer and the CURRENT question.

If the answer is irrelevant, off-topic, or does not answer the
question, classify it as "incorrect".

If the answer contains some correct reasoning but is incomplete
or contains an important error, classify it as
"partially_correct".

If the answer correctly addresses the question, classify it
as "correct".

If there is insufficient information to evaluate the answer,
use "unknown".
""".strip()

    # ============================================================
    # USER PROMPT
    # ============================================================

    def _build_user_prompt(
        self,
        state: LearningState,
        question: str,
        learner_answer: str
    ) -> str:

        plan = state.get(
            "plan",
            {}
        )

        graph_context = state.get(
            "graph_context",
            {}
        )

        current_concept_id = state.get(
            "current_concept_id"
        )

        cycle = state.get(
            "cycle",
            0
        )

        context = {
            "cycle": cycle,
            "current_concept_id": current_concept_id,
            "plan": plan,
            "graph_context": graph_context
        }

        return f"""
CURRENT ADAPTIVE CYCLE:
{cycle}

CURRENT CONCEPT ID:
{current_concept_id}

CURRENT QUESTION:
{question}

LEARNER ANSWER:
{learner_answer}

LEARNING CONTEXT:
{json.dumps(
    context,
    ensure_ascii=False,
    indent=2
)}

Evaluate ONLY the learner answer to the CURRENT question.

Return ONLY valid JSON with this exact structure:

{{
  "result": "correct | incorrect | partially_correct | unknown",
  "explanation": "Brief explanation of the evaluation.",
  "feedback": "Constructive feedback for the learner.",
  "evidence": {{
    "question": "{question}",
    "learner_answer": "{learner_answer}"
  }},
  "next_step": "continue | end"
}}
""".strip()

    # ============================================================
    # FORCE CURRENT EVIDENCE
    # ============================================================

    @staticmethod
    def _force_current_evidence(
        evaluation: Dict[str, Any],
        question: str,
        learner_answer: str
    ) -> Dict[str, Any]:

        # --------------------------------------------------------
        # Never trust the LLM evidence.
        # Always replace it with the actual workflow state.
        # --------------------------------------------------------

        evaluation["evidence"] = {
            "question": question,
            "learner_answer": learner_answer
        }

        return evaluation

    # ============================================================
    # MULTIPLE-CHOICE GRADING (deterministic)
    # ============================================================

    @staticmethod
    def _grade_mcq(
        state: LearningState,
        question: str,
        learner_answer: str
    ) -> Dict[str, Any]:

        options = state.get("current_options") or []
        key = state.get("current_answer_key") or {}
        correct = key.get("correct_option")
        explanations = key.get("option_explanations") or {}
        selected = normalize_mcq_answer(learner_answer, options)

        evidence = {
            "question": question,
            "learner_answer": learner_answer,
            "options": options,
        }

        if selected is None:
            # Invalid choice (normally rejected by the API with 422):
            # no BKT update.
            return {
                "status": "success",
                "grading": "deterministic_mcq",
                "result": "unknown",
                "selected_option": None,
                "correct_option": correct,
                "explanation": "The answer is not one of the proposed options.",
                "feedback": "",
                "evidence": evidence,
                "next_step": None,
            }

        is_correct = selected == correct
        feedback = explanations.get(selected, "")
        if not is_correct and explanations.get(correct):
            feedback = (feedback + " " if feedback else "") + (
                f"Correct answer: {correct}. {explanations[correct]}"
            )

        return {
            "status": "success",
            "grading": "deterministic_mcq",
            "result": "correct" if is_correct else "incorrect",
            "selected_option": selected,
            "correct_option": correct,
            "explanation": (
                f"Selected option {selected}; correct option {correct}."
            ),
            "feedback": feedback,
            "evidence": evidence,
            "next_step": None,
        }

    # ============================================================
    # QUIZ MODE (N MCQ per cycle)
    # ============================================================

    @staticmethod
    def _split_quiz_answers(
        learner_answer: Any,
        quiz_size: int
    ) -> tuple[list[str] | None, int | None]:
        """Normalize the quiz answer payload.

        Accepts:
          - a dict {"answers": ["B", ...], "response_time_ms": 12000};
          - a compact string "BACDA" or "B,A,C,D,A".

        Returns (answers, response_time_ms) or (None, None) if invalid.
        """
        if isinstance(learner_answer, dict):
            answers = learner_answer.get("answers")
            response_time_ms = learner_answer.get("response_time_ms")

            if not isinstance(answers, list):
                return None, None

            try:
                response_time_ms = (
                    int(response_time_ms)
                    if response_time_ms is not None
                    else None
                )
            except (TypeError, ValueError):
                response_time_ms = None

            return [str(a) for a in answers], response_time_ms

        if isinstance(learner_answer, str):
            text = learner_answer.strip()

            if not text:
                return None, None

            if "," in text:
                parts = [
                    p.strip().upper()
                    for p in text.split(",")
                    if p.strip()
                ]
            elif len(text) == quiz_size and quiz_size > 1:
                parts = [char.strip().upper() for char in text]
            else:
                parts = [text.strip().upper()]

            return parts, None

        return None, None

    @staticmethod
    def _grade_mcq_quiz(
        state: LearningState,
        answers: list[str]
    ) -> Dict[str, Any]:
        """Deterministic grading of a whole quiz (no LLM call)."""
        quiz = state.get("current_quiz") or []
        key = state.get("current_answer_key") or {}
        answer_items = key.get("items") or []

        graded_items = []
        score = 0
        valid = True

        for index, question in enumerate(quiz):
            answer_item = (
                answer_items[index]
                if index < len(answer_items)
                else {}
            )

            correct = answer_item.get("correct_option")
            explanations = answer_item.get("option_explanations") or {}
            options = question.get("options") or []
            selected = normalize_mcq_answer(answers[index], options)

            if selected is None:
                valid = False
                break

            is_correct = selected == correct

            feedback = explanations.get(selected, "")

            if not is_correct and explanations.get(correct):
                feedback = (feedback + " " if feedback else "") + (
                    f"Correct answer: {correct}. {explanations[correct]}"
                )

            if is_correct:
                score += 1

            graded_items.append({
                "index": index,
                "concept_id": question.get("concept_id"),
                "selected_option": selected,
                "correct_option": correct,
                "correct": is_correct,
                "feedback": feedback,
            })

        total = len(quiz)

        if not valid:
            # Defensive: the API normally rejects invalid letters (422).
            return {
                "status": "success",
                "grading": "deterministic_mcq_quiz",
                "result": "unknown",
                "score": 0,
                "total": total,
                "items": [],
                "explanation": (
                    "One of the answers is not among the proposed options."
                ),
                "feedback": "",
                "evidence": {"answers": answers},
                "next_step": None,
            }

        if score == total:
            result = "correct"
        elif score == 0:
            result = "incorrect"
        else:
            result = "partially_correct"

        return {
            "status": "success",
            "grading": "deterministic_mcq_quiz",
            "result": result,
            "score": score,
            "total": total,
            "items": graded_items,
            "explanation": f"Quiz score: {score}/{total}.",
            "feedback": "",
            "evidence": {
                "answers": answers,
                "questions": [
                    q.get("question") for q in quiz
                ],
            },
            "next_step": None,
        }

    def _update_bkt_quiz(
        self,
        state: LearningState,
        evaluation: Dict[str, Any]
    ) -> LearningState:
        """One binary BKT observation per question, grouped by concept.

        The final mastery of each concept is written once (idempotent
        per {session_id}:{cycle}:{concept_id}).
        """
        items = evaluation.get("items") or []

        if not items:
            return state

        learner_state = state.get("learner_state") or {}

        if not isinstance(learner_state, dict):
            learner_state = {}

        learner_state = {**learner_state}

        concepts = learner_state.get("concepts") or {}

        if not isinstance(concepts, dict):
            concepts = {}

        concepts = {**concepts}

        concept_stats = state.get("concept_stats") or {}

        if not isinstance(concept_stats, dict):
            concept_stats = {}

        concept_stats = {**concept_stats}

        session_id = state.get("session_id")

        try:
            cycle = int(state.get("cycle", 0))
        except (TypeError, ValueError):
            cycle = 0

        weak_concepts = self._get_weak_concepts(state)
        concept_names = {
            c.get("concept_id"): c.get("concept")
            for c in weak_concepts
            if isinstance(c, dict)
        }

        # Group the items by concept, preserving the quiz order.
        by_concept: dict[str, list[dict]] = {}
        concept_order: list[str] = []

        for item in items:
            concept_id = item.get("concept_id")

            if not concept_id:
                continue

            if concept_id not in by_concept:
                by_concept[concept_id] = []
                concept_order.append(concept_id)

            by_concept[concept_id].append(item)

        # --------------------------------------------------------
        # Case 2 (contextual slip): classify the response time.
        # The payload carries the total quiz time; the per-question
        # proxy is total / number of questions.
        # --------------------------------------------------------

        exception_flags = list(state.get("exception_flags") or [])

        if not isinstance(exception_flags, list):
            exception_flags = []

        completed_cycle = cycle + 1

        response_time_ms = evaluation.get("response_time_ms")

        per_question_ms: int | None = None

        if response_time_ms is not None and items:
            try:
                per_question_ms = int(
                    int(response_time_ms) / len(items)
                )
            except (TypeError, ValueError):
                per_question_ms = None

        fast_ms, sincere_ms = (
            exception_policy.get_slip_time_params()
        )

        time_class = exception_cases.classify_response_time(
            per_question_ms, fast_ms, sincere_ms
        )

        if time_class == "impulsive":
            exception_flags.append({
                "flag": "IMPULSIVE_ANSWERING",
                "cycle": completed_cycle,
                "per_question_ms": per_question_ms,
                "response_time_ms": response_time_ms,
                "quiz_size": len(items),
            })

        slip_contextual = exception_policy.get_slip_contextual()
        slip_mastery_min = exception_policy.get("SLIP_MASTERY_MIN")
        slip_min_ratio = exception_policy.get("SLIP_MIN_CORRECT_RATIO")

        steps = []
        concept_summaries = {}

        for concept_id in concept_order:
            concept_items = by_concept[concept_id]
            mastery_before = self._get_current_mastery(
                state, concept_id
            )

            mastery = mastery_before
            concept_steps = []
            concept_already_applied = False

            # Case 2: context of the concept BEFORE this quiz.
            pre_history = list(
                (concept_stats.get(concept_id) or {}).get("history")
                or []
            )

            group_correct = sum(
                1 for it in concept_items if it.get("correct")
            )
            group_ratio = (
                group_correct / len(concept_items)
                if concept_items
                else None
            )

            for position, item in enumerate(concept_items):
                is_correct = bool(item.get("correct"))
                response = 1.0 if is_correct else 0.0

                # Case 2: slip eligibility for incorrect observations.
                slip = None

                if not is_correct:
                    recent_history = pre_history + [
                        1 if it.get("correct") else 0
                        for it in concept_items[:position]
                    ]

                    isolated = exception_cases.is_isolated_error(
                        group_ratio,
                        recent_history,
                        slip_min_ratio,
                    )

                    slip = exception_cases.slip_decision(
                        mastery=mastery,
                        response=response,
                        is_correct=False,
                        mastery_min=slip_mastery_min,
                        slip_contextual=slip_contextual,
                        isolated_error=isolated,
                        time_class=time_class,
                    )

                details = self.bkt_updater.update_with_details(
                    mastery, response, slip=slip
                )

                if slip is not None:
                    exception_flags.append({
                        "flag": "CONTEXTUAL_SLIP",
                        "cycle": completed_cycle,
                        "concept_id": concept_id,
                        "question_index": item.get("index"),
                        "slip": slip,
                    })

                mastery = details["mastery_after"]

                concept_steps.append({
                    "index": item.get("index"),
                    "response": response,
                    "mastery_after": mastery,
                    "slip": slip,
                })

                steps.append({
                    "concept_id": concept_id,
                    "index": item.get("index"),
                    "response": response,
                    "mastery_after": mastery,
                    "slip_used": slip if slip is not None else None,
                })

                # Persist each observation idempotently (one key per question)
                update_key = None
                if session_id:
                    update_key = f"{session_id}:{cycle}:{concept_id}:{item.get('index')}"

                persisted = self._persist_bkt_update(
                    state=state,
                    concept_id=concept_id,
                    mastery_after=mastery,
                    level_after=self.bkt_updater.update_level(mastery),
                    update_key=update_key,
                )

                if persisted.get("already_applied", False):
                    concept_already_applied = True
                    # Replay: align on the stored value, do not advance BKT twice.
                    mastery = float(persisted["mastery_probability"])
                    # Also correct the step values that were computed speculatively.
                    concept_steps[-1]["mastery_after"] = mastery
                    steps[-1]["mastery_after"] = mastery

            level_after = self.bkt_updater.update_level(mastery)

            concepts[concept_id] = {
                "concept_id": concept_id,
                "concept": concept_names.get(concept_id),
                "mastery": mastery,
                "mastery_percentage": round(mastery * 100, 2),
                "level": level_after,
            }

            concept_summaries[concept_id] = {
                "concept_id": concept_id,
                "mastery_before": mastery_before,
                "mastery_after": mastery,
                "steps": concept_steps,
            }

            # Per-concept statistics (exceptional cases 2 and 4).
            if not concept_already_applied:
                stats = concept_stats.get(concept_id) or {}

                if not isinstance(stats, dict):
                    stats = {}

                stats = {**stats}

                history = list(stats.get("history") or [])
                opportunities = int(stats.get("opportunities") or 0)
                correct_streak = int(stats.get("correct_streak") or 0)
                max_streak = int(stats.get("max_streak") or 0)

                for item in concept_items:
                    value = 1 if item.get("correct") else 0
                    history.append(value)
                    opportunities += 1

                    if value:
                        correct_streak += 1
                        max_streak = max(max_streak, correct_streak)
                    else:
                        correct_streak = 0

                quizzes = int(stats.get("quizzes") or 0) + 1
                mastery_history = list(
                    stats.get("mastery_history") or []
                )
                mastery_history.append(mastery)

                concept_stats[concept_id] = {
                    "opportunities": opportunities,
                    "correct_streak": correct_streak,
                    "max_streak": max_streak,
                    "history": history,
                    "mastery_history": mastery_history,
                    "quizzes": quizzes,
                }

        learner_state["concepts"] = concepts

        mastery_target = state.get("current_concept_id")

        if mastery_target not in concepts and concept_order:
            mastery_target = concept_order[0]

        mastery_after = (
            concepts.get(mastery_target, {}).get("mastery")
            if mastery_target
            else None
        )

        learner_state["last_bkt_update"] = {
            "grading": "deterministic_mcq_quiz",
            "mastery_after": mastery_after,
            "mastery_by_concept": {
                concept_id: summary["mastery_after"]
                for concept_id, summary in concept_summaries.items()
            },
            "steps": steps,
            "concepts": concept_summaries,
        }

        return {
            **state,
            "learner_state": learner_state,
            "concept_stats": concept_stats,
            "exception_flags": exception_flags,
        }

    # ============================================================
    # EXCEPTIONAL CASES 3 AND 4
    # ============================================================

    @property
    def candidate_store(self):
        """Lazy human-curation store for case 3 candidates."""
        if self._candidate_store is None:
            try:
                from learner_model.candidate_repository import (
                    build_candidate_store,
                )

                self._candidate_store = build_candidate_store()

            except Exception as exc:
                print(
                    "[EVALUATOR] Candidate store unavailable: "
                    f"{exc}"
                )

                self._candidate_store = False

        return self._candidate_store or None

    def _concept_prerequisites(
        self,
        state: LearningState,
        concept_id: str
    ) -> list[str]:
        """Prerequisite names of a weak concept (from GraphRAG)."""
        for concept in self._get_weak_concepts(state):
            if not isinstance(concept, dict):
                continue

            entry_id = (
                concept.get("concept_id")
                or concept.get("weak_concept")
                or concept.get("concept")
            )

            if entry_id != concept_id:
                continue

            prerequisites = concept.get("prerequisites") or []

            names = []

            for prerequisite in prerequisites:
                if isinstance(prerequisite, str):
                    name = prerequisite.strip()

                elif isinstance(prerequisite, dict):
                    name = str(
                        prerequisite.get("concept")
                        or prerequisite.get("name")
                        or ""
                    ).strip()

                else:
                    name = ""

                if name:
                    names.append(name)

            return names

        return []

    def _find_prerequisite_candidates(
        self,
        state: LearningState,
        exception_flags: list,
        concept_id: str
    ) -> list[dict[str, Any]]:
        """Case 3: RefD candidates + human-curation queue.

        Never blocks the session: any failure produces the flag
        PREREQ_SEARCH_FAILED instead of an exception.
        """
        if self.graph_retriever is None:
            exception_flags.append({
                "flag": "PREREQ_SEARCH_FAILED",
                "cycle": state.get("cycle"),
                "concept_id": concept_id,
                "reason": "graph_unavailable",
            })

            return []

        try:
            from retrieval import graphrag_refd

            data = self.graph_retriever.find_prerequisite_candidates(
                concept_id,
                limit=exception_policy.get("PREREQ_CYPHER_LIMIT"),
            )

            target_count = int(data.get("target_count") or 0)
            raw_candidates = data.get("candidates") or []

            scored = []

            for candidate in raw_candidates:
                if not isinstance(candidate, dict):
                    continue

                candidate_count = int(
                    candidate.get("candidate_count") or 0
                )
                shared = candidate.get("shared_problems") or []

                refd = graphrag_refd.refd_score_from_counts(
                    len(shared), target_count, candidate_count
                )

                if refd <= 0:
                    continue

                scored.append({
                    "candidate_id": candidate.get("candidate_id"),
                    "refd": refd,
                    "cooccurrence": len(shared),
                })

            scored.sort(
                key=lambda item: (
                    -item["refd"],
                    -item["cooccurrence"],
                )
            )

            top_k = exception_policy.get("PREREQ_TOP_K")
            suggestions = scored[: max(1, top_k)]

            store = self.candidate_store

            if store is not None:
                for suggestion in suggestions:
                    store.add(
                        student_id=state.get("student_id", ""),
                        concept_id=concept_id,
                        candidate_id=suggestion["candidate_id"],
                        refd=suggestion["refd"],
                        cooccurrence=suggestion["cooccurrence"],
                    )

            return suggestions

        except Exception as exc:
            print(
                "[EVALUATOR] Prerequisite candidate search failed: "
                f"{exc}"
            )

            exception_flags.append({
                "flag": "PREREQ_SEARCH_FAILED",
                "cycle": state.get("cycle"),
                "concept_id": concept_id,
                "reason": str(exc),
            })

            return []

    def _process_exceptional_cases(
        self,
        state: LearningState,
        completed_cycle: int
    ) -> LearningState:
        """Case 4 (wheel-spinning quarantine + backtracking) and
        case 3 (missing prerequisite suspicion). Purely deterministic;
        graph failures never block the session."""
        concept_stats = state.get("concept_stats") or {}

        if not isinstance(concept_stats, dict):
            concept_stats = {}

        if not concept_stats:
            return state

        learner_state = state.get("learner_state") or {}

        if not isinstance(learner_state, dict):
            learner_state = {}

        concepts_index = learner_state.get("concepts") or {}

        if not isinstance(concepts_index, dict):
            concepts_index = {}

        exception_flags = list(state.get("exception_flags") or [])

        if not isinstance(exception_flags, list):
            exception_flags = []

        quarantined = list(state.get("quarantined_concepts") or [])

        if not isinstance(quarantined, list):
            quarantined = []

        remediation = state.get("remediation_mode")
        updated_state = state

        max_opportunities = exception_policy.get(
            "WHEEL_MAX_OPPORTUNITIES"
        )
        streak = exception_policy.get("WHEEL_STREAK")
        wheel_mastery = exception_policy.get("WHEEL_MASTERY")
        warmup, window = exception_policy.get_wheel_window_params()
        min_gain = exception_policy.get("WHEEL_MIN_GAIN")
        window_success = exception_policy.get("WHEEL_WINDOW_SUCCESS")

        # --------------------------------------------------------
        # 1. Quarantine expiry -> worked-example remediation
        # --------------------------------------------------------

        expired = exception_cases.expired_quarantines(
            quarantined, completed_cycle
        )

        if expired:
            expired_ids = {
                entry.get("concept_id")
                for entry in expired
                if isinstance(entry, dict)
            }

            released_ids = set(expired_ids)

            quarantined = [
                entry
                for entry in quarantined
                if not (
                    isinstance(entry, dict)
                    and entry.get("concept_id") in expired_ids
                )
            ]

            remediation = "worked_example"

            for concept_id in expired_ids:
                exception_flags.append({
                    "flag": "QUARANTINE_RELEASED",
                    "cycle": completed_cycle,
                    "concept_id": concept_id,
                    "remediation": "worked_example",
                })

        else:
            released_ids = set()

        # --------------------------------------------------------
        # 2. Wheel-spinning detection per concept
        # --------------------------------------------------------

        quiz_history = list(state.get("quiz_history") or [])
        fail_rate = exception_policy.get("PREREQ_FAIL_RATE")
        prereq_window = exception_policy.get("PREREQ_WINDOW")
        parent_min = exception_policy.get("PREREQ_PARENT_MIN")
        parent_max = exception_policy.get("BACKTRACK_PARENT_MAX")

        for concept_id, stats in concept_stats.items():

            if not isinstance(stats, dict):
                continue

            record = concepts_index.get(concept_id)

            if not isinstance(record, dict):
                continue

            try:
                mastery = float(record.get("mastery"))
            except (TypeError, ValueError):
                continue

            if exception_cases.is_quarantined(
                quarantined, concept_id, completed_cycle
            ):
                continue

            # Just released from quarantine: the worked-example
            # remediation gets a chance before any re-quarantine.
            if concept_id in released_ids:
                continue

            detection = exception_cases.detect_wheel_spinning(
                stats,
                mastery,
                max_opportunities=max_opportunities,
                streak=streak,
                mastery_threshold=wheel_mastery,
                warmup=warmup,
                window=window,
                min_gain=min_gain,
                window_success=window_success,
            )

            prerequisites = self._concept_prerequisites(
                state, concept_id
            )
            has_prerequisites = bool(prerequisites)

            if detection:
                quarantined.append({
                    "concept_id": concept_id,
                    "until_cycle": (
                        completed_cycle
                        + exception_policy.get("QUARANTINE_CYCLES")
                    ),
                    "rule": detection.get("rule"),
                    "cycle": completed_cycle,
                })

                exception_flags.append({
                    "flag": "QUARANTINED_STAGNATION",
                    "cycle": completed_cycle,
                    "concept_id": concept_id,
                    "rule": detection.get("rule"),
                    "mastery": mastery,
                })

                # Case 4 action: fall back on an unmastered prerequisite.
                parent = exception_cases.find_backtrack_parent(
                    prerequisites,
                    learner_state,
                    parent_min=parent_min,
                    parent_max=parent_max,
                )

                if parent:
                    exception_flags.append({
                        "flag": "BACKTRACKED_TO_PREREQUISITE",
                        "cycle": completed_cycle,
                        "concept_id": concept_id,
                        "parent": parent.get("concept"),
                        "parent_mastery": parent.get("mastery"),
                    })

                    updated_state = {
                        **updated_state,
                        "backtrack_concept": parent,
                    }

                else:
                    # All prerequisites are already mastered (or the
                    # concept has none): suspect a missing prerequisite.
                    exception_flags.append({
                        "flag": "MISSING_PREREQUISITE_SUSPECTED",
                        "cycle": completed_cycle,
                        "concept_id": concept_id,
                        "has_prerequisites": has_prerequisites,
                    })

                    suggestions = self._find_prerequisite_candidates(
                        updated_state,
                        exception_flags,
                        concept_id,
                    )

                    if suggestions:
                        current_suggestions = list(
                            updated_state.get(
                                "prerequisite_suggestions"
                            )
                            or []
                        )

                        updated_state = {
                            **updated_state,
                            "prerequisite_suggestions": (
                                current_suggestions + suggestions
                            ),
                        }

            elif not exception_cases.is_quarantined(
                quarantined, concept_id, completed_cycle
            ):
                # ----------------------------------------------------
                # Case 3 standalone: no wheel-spinning, but repeated
                # failing quizzes while every prerequisite is mastered.
                # ----------------------------------------------------

                parent = None

                if has_prerequisites:
                    parent = exception_cases.find_backtrack_parent(
                        prerequisites,
                        learner_state,
                        parent_min=parent_min,
                        parent_max=parent_max,
                    )

                prereq_all_mastered = has_prerequisites and (
                    parent is None
                )

                triggered = (
                    exception_cases.should_flag_missing_prerequisite(
                        quizzes_success_rates=quiz_history,
                        prereq_all_mastered=prereq_all_mastered,
                        has_prerequisites=has_prerequisites,
                        wheel_triggered=False,
                        window=prereq_window,
                        fail_rate=fail_rate,
                    )
                )

                if triggered:
                    already_flagged = any(
                        isinstance(flag_entry, dict)
                        and flag_entry.get("flag")
                        == "MISSING_PREREQUISITE_SUSPECTED"
                        and flag_entry.get("concept_id") == concept_id
                        and flag_entry.get("cycle") == completed_cycle
                        for flag_entry in exception_flags
                    )

                    if not already_flagged:
                        exception_flags.append({
                            "flag": "MISSING_PREREQUISITE_SUSPECTED",
                            "cycle": completed_cycle,
                            "concept_id": concept_id,
                            "has_prerequisites": has_prerequisites,
                            "rule": "consecutive_failing_quizzes",
                        })

                        suggestions = (
                            self._find_prerequisite_candidates(
                                updated_state,
                                exception_flags,
                                concept_id,
                            )
                        )

                        if suggestions:
                            current_suggestions = list(
                                updated_state.get(
                                    "prerequisite_suggestions"
                                )
                                or []
                            )

                            updated_state = {
                                **updated_state,
                                "prerequisite_suggestions": (
                                    current_suggestions
                                    + suggestions
                                ),
                            }

        return {
            **updated_state,
            "exception_flags": exception_flags,
            "quarantined_concepts": quarantined,
            "remediation_mode": remediation,
        }

    def _finalize_cycle(
        self,
        state: LearningState,
        evaluation: Dict[str, Any]
    ) -> LearningState:
        """Cycle increment + deterministic stopping decision."""
        current_cycle = state.get("cycle", 0)

        try:
            current_cycle = int(current_cycle)
        except (TypeError, ValueError):
            current_cycle = 0

        completed_cycle = current_cycle + 1

        updated_state = {
            **state,
            "cycle": completed_cycle
        }

        # Quiz success rate history (case 3 rolling window).
        if (
            evaluation.get("grading") in ("deterministic_mcq", "deterministic_mcq_quiz")
            and int(evaluation.get("total") or 1) > 0
        ):
            quiz_history = list(state.get("quiz_history") or [])

            if not isinstance(quiz_history, list):
                quiz_history = []

            quiz_history.append(
                int(evaluation.get("score") or 0)
                / int(evaluation.get("total"))
            )

            updated_state = {
                **updated_state,
                "quiz_history": quiz_history,
            }

        next_step, stop_reason = decide_next_step(
            updated_state,
            completed_cycle
        )

        evaluation = {
            **evaluation,
            "llm_next_step": None,
            "next_step": next_step,
            "decision_reason": stop_reason,
            "max_cycles": get_max_cycles(),
            "mastery_threshold": get_mastery_threshold()
        }

        return {
            **updated_state,
            "evaluation": evaluation,
            "next_step": next_step,
            "error": None
        }

    # ============================================================
    # WAITING FOR LEARNER ANSWER
    # ============================================================

    @staticmethod
    def _waiting_for_answer_state(
        state: LearningState
    ) -> LearningState:

        return {
            **state,
            "evaluation": {
                "status": "waiting_for_answer",
                "result": "unknown",
                "explanation": "",
                "feedback": "",
                "evidence": {},
                "next_step": "ask_learner"
            },
            "next_step": "ask_learner",
            "error": None
        }

    # ============================================================
    # MAIN RUN
    # ============================================================

    def run(
        self,
        state: LearningState
    ) -> LearningState:

        print(
            "\n"
            "============================================================"
        )

        print(
            "EVALUATOR AGENT"
        )

        print(
            "========================================================"
        )

        state = {**state, "exception_flags": []}

        # ========================================================
        # CURRENT QUESTION
        # ========================================================

        question = self._get_current_question(
            state
        )

        if not question:

            print(
                "EVALUATOR ERROR: "
                "No current learning-check question found."
            )

            return {
                **state,
                "evaluation": {
                    "status": "error",
                    "result": "unknown",
                    "explanation": (
                        "No current learning-check question "
                        "was available."
                    ),
                    "feedback": "",
                    "evidence": {},
                    "next_step": "end"
                },
                "next_step": "end",
                "error": (
                    "No current learning-check question "
                    "was available."
                )
            }

        # ========================================================
        # LEARNER ANSWER
        # ========================================================

        learner_answer = state.get(
            "learner_answer"
        )

        # --------------------------------------------------------
        # No answer yet:
        # this is a waiting state, NOT an evaluator error.
        # --------------------------------------------------------

        if learner_answer is None:

            print(
                "EVALUATOR WAITING: "
                "No learner answer received yet."
            )

            return (
                self._waiting_for_answer_state(
                    state
                )
            )

        learner_answer = str(
            learner_answer
        ).strip()

        if not learner_answer:

            print(
                "EVALUATOR WAITING: "
                "Learner answer is empty."
            )

            return (
                self._waiting_for_answer_state(
                    state
                )
            )

        # ========================================================
        # QUIZ MODE: N MCQ per cycle, deterministic grading,
        # one binary BKT observation per question, no LLM call.
        # ========================================================

        quiz = state.get("current_quiz") or []

        if is_mcq_session(state) and len(quiz) > 1:

            answers, response_time_ms = self._split_quiz_answers(
                state.get("learner_answer"),
                len(quiz),
            )

            invalid_payload = (
                not answers
                or len(answers) != len(quiz)
                or any(
                    normalize_mcq_answer(
                        answer, quiz[i].get("options") or []
                    ) is None
                    for i, answer in enumerate(answers)
                )
            )

            if invalid_payload:
                print(
                    "EVALUATOR ERROR: invalid quiz answers payload."
                )

                return {
                    **state,
                    "evaluation": {
                        "status": "error",
                        "result": "unknown",
                        "explanation": (
                            "The quiz answers payload is invalid."
                        ),
                        "feedback": "",
                        "evidence": {},
                        "next_step": "end"
                    },
                    "next_step": "end",
                    "error": "Invalid quiz answers payload."
                }

            evaluation = self._grade_mcq_quiz(state, answers)

            if response_time_ms is not None:
                evaluation["response_time_ms"] = response_time_ms

            print(
                "\nEVALUATION RESULT (quiz):"
            )

            print(
                json.dumps(
                    evaluation,
                    ensure_ascii=False,
                    indent=2
                )
            )

            try:
                updated_state = self._update_bkt_quiz(
                    state,
                    evaluation
                )

            except Exception as exc:

                print(
                    "\nBKT/Neo4j persistence error (quiz):"
                )

                print(
                    exc
                )

                return {
                    **state,
                    "evaluation": evaluation,
                    "next_step": "end",
                    "error": (
                        f"BKT/Neo4j persistence failed: {exc}"
                    )
                }

            # Exceptional cases 3 and 4 (quarantine, backtracking,
            # missing prerequisite). Failures must not block the
            # cycle: _process_exceptional_cases catches graph errors
            # internally.
            try:
                updated_state = self._process_exceptional_cases(
                    updated_state,
                    int(updated_state.get("cycle", 0)) + 1
                )

            except Exception as exc:

                print(
                    "\nExceptional-case processing error:"
                )

                print(
                    exc
                )

            return self._finalize_cycle(
                updated_state,
                evaluation
            )

        # ========================================================
        # PROMPTS
        # ========================================================

        system_prompt = (
            self._build_system_prompt()
        )

        user_prompt = (
            self._build_user_prompt(
                state,
                question,
                learner_answer
            )
        )

        # ========================================================
        # LLM EVALUATION
        # ========================================================

        evaluation = None
        last_error = None

        max_attempts = 2

        # --------------------------------------------------------
        # Multiple-choice question: deterministic grading against the
        # answer key produced by the Tutor. No LLM call.
        # --------------------------------------------------------

        if is_mcq_session(state) and state.get("current_answer_key"):
            evaluation = self._grade_mcq(state, question, learner_answer)
            max_attempts = 0          # skip the LLM evaluation loop

        for attempt in range(
            1,
            max_attempts + 1
        ):

            try:

                print(
                    f"\nEvaluator LLM attempt "
                    f"{attempt}/{max_attempts}"
                )

                raw_response = self.llm.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt
                )

                print(
                    "\nRAW EVALUATOR RESPONSE:"
                )

                print(
                    raw_response
                )

                parsed = (
                    self._parse_json_response(
                        raw_response
                    )
                )

                evaluation = (
                    self._validate_evaluation(
                        parsed
                    )
                )

                evaluation = (
                    self._force_current_evidence(
                        evaluation,
                        question,
                        learner_answer
                    )
                )

                evaluation["status"] = "success"

                break

            except Exception as exc:

                last_error = exc

                print(
                    "\nEvaluator parsing/validation error:"
                )

                print(
                    exc
                )

                if attempt < max_attempts:

                    user_prompt = f"""
Your previous response was invalid.

Return ONLY valid JSON.

Do not use Markdown.
Do not use code fences.

The required structure is:

{{
  "result": "correct | incorrect | partially_correct | unknown",
  "explanation": "Brief explanation.",
  "feedback": "Constructive learner feedback.",
  "evidence": {{
    "question": "{question}",
    "learner_answer": "{learner_answer}"
  }},
  "next_step": "continue | end"
}}

CURRENT QUESTION:
{question}

CURRENT LEARNER ANSWER:
{learner_answer}
""".strip()

        # ========================================================
        # LLM FAILURE
        # ========================================================

        if evaluation is None:

            print(
                "\nEVALUATOR FAILED."
            )

            return {
                **state,
                "evaluation": {
                    "status": "error",
                    "result": "unknown",
                    "explanation": (
                        "Evaluator failed to produce "
                        "a valid evaluation."
                    ),
                    "feedback": "",
                    "evidence": {},
                    "next_step": "end",
                    "error": str(last_error)
                },
                "next_step": "end",
                "error": (
                    f"Evaluator failed: {last_error}"
                )
            }

        # ========================================================
        # EVALUATION RESULT
        # ========================================================

        print(
            "\nEVALUATION RESULT:"
        )

        print(
            json.dumps(
                evaluation,
                ensure_ascii=False,
                indent=2
            )
        )

        # ========================================================
        # BKT UPDATE
        # ========================================================

        try:
            updated_state = (
                self._update_bkt(
                    state,
                    evaluation
                )
            )

            # Process exceptional cases (Case 3 & 4) for single-answer mode.
            updated_state = self._process_exceptional_cases(
                updated_state,
                int(updated_state.get("cycle", 0)) + 1
            )
        except Exception as exc:
            print(
                "\nBKT/Neo4j persistence error:"
            )

            print(
                exc
            )

            return {
                **state,
                "evaluation": evaluation,
                "next_step": "end",
                "error": (
                    f"BKT/Neo4j persistence failed: {exc}"
                )
            }

        # ========================================================
        # ADAPTIVE CYCLE UPDATE
        # ========================================================

        current_cycle = state.get(
            "cycle",
            0
        )

        try:

            current_cycle = int(
                current_cycle
            )

        except (
            TypeError,
            ValueError
        ):

            current_cycle = 0

        completed_cycle = (
            current_cycle + 1
        )

        updated_state = {
            **updated_state,
            "cycle": completed_cycle
        }

        # ========================================================
        # NEXT STEP (deterministic stopping criterion)
        #
        # The LLM proposal is kept for traceability only.
        # The decision is taken by the learning policy:
        # maximum number of cycles and mastery threshold.
        # ========================================================

        # None means: missing or invalid proposal from the LLM.
        llm_next_step = evaluation.get("next_step")

        if llm_next_step is not None:
            try:
                llm_next_step = self._normalize_next_step(
                    llm_next_step
                )
            except ValueError:
                llm_next_step = None

        next_step, stop_reason = decide_next_step(
            updated_state,
            completed_cycle
        )

        evaluation = {
            **evaluation,
            "llm_next_step": llm_next_step,
            "next_step": next_step,
            "decision_reason": stop_reason,
            "max_cycles": get_max_cycles(),
            "mastery_threshold": get_mastery_threshold()
        }

        updated_state = {
            **updated_state,
            "evaluation": evaluation,
            "next_step": next_step,
            "error": None
        }

        # ========================================================
        # FINAL DEBUG
        # ========================================================

        print(
            "\n"
            "============================================================"
        )

        print(
            "EVALUATOR COMPLETED"
        )

        print(
            "============================================================"
        )

        print(
            "EVALUATION:",
            evaluation.get(
                "result"
            )
        )

        print(
            "NEXT STEP:",
            next_step
        )

        print(
            "COMPLETED ADAPTIVE CYCLE:",
            updated_state.get(
                "cycle"
            )
        )

        print(
            "CURRENT CONCEPT ID:",
            updated_state.get(
                "current_concept_id"
            )
        )

        print(
            "NEO4J PERSISTENCE:",
            updated_state.get(
                "learner_state",
                {}
            ).get(
                "last_bkt_update",
                {}
            ).get(
                "neo4j_persisted",
                False
            )
        )

        print(
            "============================================================\n"
        )

        return updated_state