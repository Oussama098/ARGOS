import json
import re


class FakeLLM:

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        print("\n")
        print("=" * 70)
        print("FAKE LLM CALLED")
        print("=" * 70)

        print("\nSystem prompt:")
        print(system_prompt)

        print("\nUser prompt:")
        print(user_prompt)

        # ========================================================
        # PLANNER
        # ========================================================

        if "Planner Agent" in system_prompt:

            return json.dumps(
                {
                    "priority_concepts": [
                        "主极大",
                        "焦面",
                        "色"
                    ],

                    "primary_concept": None,

                    "learning_objective": (
                        "Address the learner's weaknesses "
                        "across the tied concepts: "
                        "主极大, 焦面, 色."
                    ),

                    "pedagogical_strategy": (
                        "multi_concept_diagnostic_then_targeted_practice"
                    ),

                    "selected_problems": [
                        "Pm_1039145",
                        "Pm_1061348",
                        "Pm_3466805",
                        "Pm_3466799",
                        "Pm_3466782",
                        "Pm_488616"
                    ],

                    "justification": (
                        "All three concepts have the same "
                        "mastery (23.15%), and the retrieved "
                        "context provides no evidence that "
                        "distinguishes one concept as a "
                        "higher priority."
                    )
                },
                ensure_ascii=False
            )

        # ========================================================
        # TUTOR
        # ========================================================

        if "Tutor Agent" in system_prompt:

            return json.dumps(
                {
                    "concepts": [
                        "主极大",
                        "焦面",
                        "色"
                    ],

                    "explanation": (
                        "The learner currently shows the "
                        "same mastery level across the "
                        "three retrieved weak concepts. "
                        "The initial tutoring step therefore "
                        "addresses these concepts without "
                        "assigning a primary priority."
                    ),

                    "key_points": [
                        (
                            "主极大, 焦面 and 色 are all "
                            "identified as weak concepts."
                        ),
                        "Their current mastery is equal.",
                        (
                            "No retrieved evidence establishes "
                            "one of them as the primary concept."
                        )
                    ],

                    "learning_check_question": (
                        "Which concept would you like to "
                        "examine first among 主极大, 焦面 and 色?"
                    )
                },
                ensure_ascii=False
            )

        # ========================================================
        # RECOMMENDER
        # ========================================================

        if "Recommender Agent" in system_prompt:

            return json.dumps(
                {
                    "recommendations": [
                        {
                            "problem_id": "Pm_3466805",
                            "problem_title": "作业 光的衍射",
                            "associated_concept": "主极大",
                            "reason": (
                                "This retrieved problem is "
                                "associated with one of the "
                                "learner's weak concepts."
                            )
                        },
                        {
                            "problem_id": "Pm_3466799",
                            "problem_title": "作业 光的衍射",
                            "associated_concept": "焦面",
                            "reason": (
                                "This retrieved problem is "
                                "associated with another tied "
                                "weak concept."
                            )
                        },
                        {
                            "problem_id": "Pm_3466782",
                            "problem_title": "作业 光的干涉",
                            "associated_concept": "色",
                            "reason": (
                                "This retrieved problem is "
                                "associated with another tied "
                                "weak concept."
                            )
                        }
                    ]
                },
                ensure_ascii=False
            )

        # ========================================================
        # EVALUATOR
        # ========================================================

        if "Evaluator Agent" in system_prompt:

            learner_answer = (
                self._extract_learner_answer(
                    user_prompt
                )
            )

            available_concepts = [
                "主极大",
                "焦面",
                "色"
            ]

            # ----------------------------------------------------
            # No answer
            # ----------------------------------------------------

            if (
                learner_answer is None
                or not learner_answer.strip()
            ):

                return json.dumps(
                    {
                        "result": "waiting_for_answer",

                        "explanation": (
                            "No learner answer is available yet."
                        ),

                        "feedback": (
                            "A learner answer is required "
                            "before conceptual evaluation "
                            "can be performed."
                        ),

                        "evidence": {
                            "learner_answer": None,
                            "available_concepts": (
                                available_concepts
                            )
                        },

                        "next_step": "ask_learner"
                    },
                    ensure_ascii=False
                )

            # ----------------------------------------------------
            # Detect concept
            # ----------------------------------------------------

            selected_concept = None

            for concept in available_concepts:

                if concept in learner_answer:

                    selected_concept = concept
                    break

            # ----------------------------------------------------
            # Very short answer
            # ----------------------------------------------------

            if len(
                learner_answer.strip()
            ) <= 20:

                return json.dumps(
                    {
                        "result": "partially_evaluable",

                        "explanation": (
                            f"The learner selected "
                            f"{selected_concept}, but the "
                            "response does not provide enough "
                            "conceptual evidence to evaluate "
                            "mastery."
                        ),

                        "feedback": (
                            f"The learner selected "
                            f"{selected_concept}. A conceptual "
                            "question about this concept is "
                            "required for a meaningful mastery "
                            "evaluation."
                        ),

                        "evidence": {
                            "learner_answer": learner_answer,
                            "available_concepts": (
                                available_concepts
                            ),
                            "selected_concept": (
                                selected_concept
                            )
                        },

                        "next_step": "ask_learner"
                    },
                    ensure_ascii=False
                )

            # ----------------------------------------------------
            # Substantive answer
            # ----------------------------------------------------

            return json.dumps(
                {
                    "result": "evaluable",

                    "explanation": (
                        "A substantive learner answer was "
                        "provided for evaluation."
                    ),

                    "feedback": (
                        "The learner provided a substantive "
                        "response. The answer can now be "
                        "evaluated against the available "
                        "educational evidence."
                    ),

                    "evidence": {
                        "learner_answer": learner_answer,
                        "available_concepts": (
                            available_concepts
                        ),
                        "selected_concept": (
                            selected_concept
                        )
                    },

                    "next_step": "continue"
                },
                ensure_ascii=False
            )

        # ========================================================
        # UNKNOWN AGENT
        # ========================================================

        return json.dumps(
            {
                "error": "Unknown agent"
            },
            ensure_ascii=False
        )

    # ============================================================
    # EXTRACT LEARNER ANSWER
    # ============================================================

    def _extract_learner_answer(
        self,
        user_prompt: str
    ) -> str | None:

        pattern = (
            r"Learner answer:\s*"
            r"(.*?)(?:\n\nTasks:|\Z)"
        )

        match = re.search(
            pattern,
            user_prompt,
            flags=re.DOTALL
        )

        if not match:
            return None

        answer = match.group(1).strip()

        if not answer:
            return None

        return answer