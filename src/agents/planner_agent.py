from state.learning_state import LearningState
from core.learning_policy import (
    get_mastery_threshold,
    is_mastered,
    select_session_priority,
)

import json
import re
from typing import Any


class PlannerAgent:

    def __init__(self, llm):
        self.llm = llm

    # ============================================================
    # JSON PARSER
    # ============================================================

    def _parse_json_response(
        self,
        response: str
    ) -> dict[str, Any]:

        if not response:
            raise ValueError(
                "Planner Agent received an empty LLM response."
            )

        cleaned = response.strip()

        # Remove markdown code fences
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        )

        cleaned = cleaned.strip()

        # First attempt: complete JSON
        try:

            parsed = json.loads(cleaned)

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Planner response is not a JSON object."
                )

            return parsed

        except json.JSONDecodeError:
            pass

        # Second attempt: extract JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:

            raise ValueError(
                "No JSON object could be extracted "
                "from Planner response."
            )

        candidate = cleaned[start:end + 1]

        try:

            parsed = json.loads(candidate)

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Extracted Planner response is not "
                    "a JSON object."
                )

            return parsed

        except json.JSONDecodeError as e:

            raise ValueError(
                f"Planner returned invalid JSON: {str(e)}"
            )

    # ============================================================
    # GET CURRENT MASTERY
    # ============================================================

    def _get_current_mastery(
        self,
        concept: dict[str, Any],
        learner_state: dict[str, Any]
    ) -> float:

        concept_id = concept.get("concept_id")

        # --------------------------------------------------------
        # BKT state has priority
        # --------------------------------------------------------

        bkt_concepts = learner_state.get(
            "concepts",
            {}
        )

        if concept_id in bkt_concepts:

            mastery = bkt_concepts[
                concept_id
            ].get("mastery")

            if mastery is not None:
                return float(mastery)

        # --------------------------------------------------------
        # Fallback to GraphRAG mastery
        # --------------------------------------------------------

        mastery = concept.get("mastery")

        if mastery is not None:
            return float(mastery)

        return 0.0

    # ============================================================
    # BUILD CURRENT CONCEPT CONTEXT
    # ============================================================

    def _build_concepts(
        self,
        weak_concepts: list[dict[str, Any]],
        learner_state: dict[str, Any]
    ) -> list[dict[str, Any]]:

        concepts = []

        for concept in weak_concepts:

            concept_id = concept.get(
                "concept_id"
            )

            concept_name = concept.get(
                "concept"
            )

            if not concept_id or not concept_name:
                continue

            current_mastery = (
                self._get_current_mastery(
                    concept,
                    learner_state
                )
            )

            problems = []

            for problem in concept.get(
                "problems",
                []
            ):

                problem_id = problem.get(
                    "problem_id"
                )

                if not problem_id:
                    continue

                problems.append({

                    "problem_id": problem_id,

                    "exercise_id": problem.get(
                        "exercise_id"
                    ),

                    "title": problem.get(
                        "title"
                    ),

                    "type": problem.get(
                        "type"
                    ),

                    "score": problem.get(
                        "score"
                    ),

                    "content": problem.get(
                        "content"
                    )
                })

            concepts.append({

                "concept_id": concept_id,

                "concept_name": concept_name,

                "concept_en": concept.get(
                    "concept_en",
                    concept_name
                ),

                # IMPORTANT:
                # This is now the CURRENT BKT mastery
                "mastery": current_mastery,

                "mastery_percentage": round(
                    current_mastery * 100,
                    2
                ),

                "prerequisites": concept.get(
                    "prerequisites",
                    []
                ),

                "related_concepts": concept.get(
                    "related_concepts",
                    []
                ),

                "problems": problems
            })

        return concepts

    # ============================================================
    # SESSION PRIORITY
    # ============================================================

    @staticmethod
    def _ensure_session_priority(
        state: LearningState
    ) -> LearningState:
        """Initialize the fixed session concept once, then preserve it."""
        if (
            state.get("session_priority_concept_id")
            and state.get("session_priority_concept")
        ):
            return state

        return {**state, **select_session_priority(state)}

    # ============================================================
    # DETERMINE PRIORITY
    # ============================================================

    def _determine_priority(
        self,
        concepts: list[dict[str, Any]],
        backtrack_concept: dict[str, Any] | None = None,
        session_priority: dict[str, Any] | None = None,
    ) -> tuple[list[str], str | None, bool]:

        if not concepts:
            return [], None, False

        if session_priority:
            priority_id = session_priority.get(
                "session_priority_concept_id"
            )
            priority_name = session_priority.get(
                "session_priority_concept"
            )

            target = next(
                (
                    concept
                    for concept in concepts
                    if (
                        priority_id
                        and concept.get("concept_id") == priority_id
                    )
                    or (
                        priority_name
                        and concept.get("concept_name") == priority_name
                    )
                ),
                None,
            )

            if target is not None:
                name = target["concept_name"]
                return [name], name, False

        ordered = sorted(
            concepts,
            key=lambda x: x["mastery"]
        )

        if isinstance(backtrack_concept, dict):
            backtrack_id = backtrack_concept.get("concept_id")
            backtrack_name = backtrack_concept.get("concept")
            target = next(
                (
                    concept
                    for concept in ordered
                    if (
                        backtrack_id
                        and concept.get("concept_id") == backtrack_id
                    )
                    or (
                        backtrack_name
                        and concept.get("concept_name") == backtrack_name
                    )
                ),
                None,
            )

            if target is not None:
                reordered = [target] + [
                    concept for concept in ordered if concept is not target
                ]
                return (
                    [concept["concept_name"] for concept in reordered],
                    target["concept_name"],
                    False,
                )

        minimum_mastery = ordered[0]["mastery"]

        tied = [
            concept
            for concept in ordered
            if abs(
                concept["mastery"]
                - minimum_mastery
            ) < 1e-9
        ]

        if len(tied) > 1:
            return (
                [
                    concept["concept_name"]
                    for concept in ordered
                ],
                None,
                True
            )

        primary = ordered[0]["concept_name"]

        return (
            [
                concept["concept_name"]
                for concept in ordered
            ],
            primary,
            False
        )

    # ============================================================
    # SELECT PROBLEMS
    # ============================================================

    def _select_problems(
        self,
        concepts: list[dict[str, Any]],
        priority_concepts: list[str],
        primary_concept: str | None,
        max_problems_per_concept: int = 1
    ) -> list[str]:

        selected = []

        # --------------------------------------------------------
        # If one concept is clearly primary:
        # select problems only from that concept first.
        # --------------------------------------------------------

        if primary_concept:

            target_concepts = [
                concept
                for concept in concepts
                if concept["concept_name"]
                == primary_concept
            ]

        # --------------------------------------------------------
        # If concepts are tied:
        # select one problem per tied concept.
        # --------------------------------------------------------

        else:

            target_concepts = [
                concept
                for concept in concepts
                if concept["concept_name"]
                in priority_concepts
            ]

        for concept in target_concepts:

            problems = concept.get(
                "problems",
                []
            )

            for problem in problems[
                :max_problems_per_concept
            ]:

                problem_id = problem.get(
                    "problem_id"
                )

                if (
                    problem_id
                    and problem_id not in selected
                ):

                    selected.append(
                        problem_id
                    )

        return selected

    # ============================================================
    # EXCLUDE CONCEPTS ALREADY MASTERED
    # ============================================================

    @staticmethod
    def _active_concepts(
        concepts: list[dict[str, Any]],
        quarantined_concepts: list[Any] | None = None,
        session_priority_concept_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Keep the fixed session priority concept first, then the other
        concepts that are still below the mastery threshold.

        The priority concept stays present even if quarantined: case 4
        switches to worked-example remediation instead of changing the
        concept targeted by the session. Other mastered or quarantined
        concepts are excluded as before.
        """

        threshold = get_mastery_threshold()

        priority_concepts = [
            concept
            for concept in concepts
            if (
                session_priority_concept_id
                and concept["concept_id"] == session_priority_concept_id
            )
        ]

        quarantined_ids = {
            entry.get("concept_id")
            for entry in (quarantined_concepts or [])
            if isinstance(entry, dict) and entry.get("concept_id")
        }

        def with_priority(active: list[dict[str, Any]]) -> list[dict[str, Any]]:
            priority_ids = {
                concept["concept_id"] for concept in priority_concepts
            }
            return priority_concepts + [
                concept
                for concept in active
                if concept["concept_id"] not in priority_ids
            ]

        if not quarantined_ids:
            active = [
                concept
                for concept in concepts
                if not is_mastered(concept["mastery"], threshold)
            ]

            return with_priority(active or concepts)

        not_quarantined = [
            concept
            for concept in concepts
            if concept["concept_id"] not in quarantined_ids
        ]

        if not not_quarantined:
            # Everything is quarantined: never return an empty list.
            not_quarantined = concepts

        active = [
            concept
            for concept in not_quarantined
            if not is_mastered(concept["mastery"], threshold)
        ]

        return with_priority(active or not_quarantined)

    # ============================================================
    # DETERMINISTIC FALLBACK PLAN
    # ============================================================

    def _build_fallback_plan(
        self,
        state: LearningState,
        reason: str | None
    ) -> dict[str, Any] | None:
        """
        Build a complete plan without the LLM.

        The priority and the selected problems are computed exactly
        as in the nominal path; only the three text fields are
        produced from templates. Used when the LLM fails, returns
        invalid JSON or violates the integrity constraints.
        """

        concepts = self._build_concepts(
            state.get("weak_concepts", []) or [],
            state.get("learner_state", {}) or {}
        )

        concepts = self._active_concepts(
            concepts,
            quarantined_concepts=state.get(
                "quarantined_concepts"
            ),
            session_priority_concept_id=state.get(
                "session_priority_concept_id"
            ),
        )

        if not concepts:
            return None

        (
            priority_concepts,
            primary_concept,
            concepts_tied
        ) = self._determine_priority(
            concepts,
            session_priority={
                "session_priority_concept_id": state.get(
                    "session_priority_concept_id"
                ),
                "session_priority_concept": state.get(
                    "session_priority_concept"
                ),
            },
        )

        selected_problems = self._select_problems(
            concepts=concepts,
            priority_concepts=priority_concepts,
            primary_concept=primary_concept,
            max_problems_per_concept=1
        )

        by_name = {c["concept_name"]: c for c in concepts}

        if primary_concept:
            target = by_name[primary_concept]
            target_label = target.get("concept_en") or primary_concept
            learning_objective = (
                f"Improve mastery of '{target_label}' "
                f"(current mastery {target['mastery_percentage']}%)."
            )
            backtrack = state.get("backtrack_concept")
            is_backtrack = isinstance(backtrack, dict) and (
                backtrack.get("concept") == primary_concept
                or backtrack.get("concept_id") == target["concept_id"]
            )
            if is_backtrack:
                justification = (
                    f"'{target_label}' remains the single priority concept "
                    "fixed for this session; prerequisite remediation is "
                    "provided without changing the target."
                )
            else:
                justification = (
                    f"'{target_label}' is the single priority concept fixed "
                    "for this session after the initial lowest-mastery "
                    "selection."
                )
        else:
            tied_labels = [
                by_name[name].get("concept_en") or name
                for name in priority_concepts
                if abs(
                    by_name[name]["mastery"]
                    - by_name[priority_concepts[0]]["mastery"]
                ) < 1e-9
            ]
            learning_objective = (
                "Improve mastery of the tied weakest concepts: "
                + ", ".join(f"'{label}'" for label in tied_labels)
                + "."
            )
            justification = (
                "Several concepts share the lowest estimated mastery; "
                "they are addressed together."
            )

        return {
            "status": "success",
            "generated_by": "fallback",
            "fallback_reason": reason,
            "student_id": state.get("student_id", ""),
            "priority_concepts": priority_concepts,
            "primary_concept": primary_concept,
            "session_priority_concept_id": state.get(
                "session_priority_concept_id"
            ),
            "learning_objective": learning_objective,
            "pedagogical_strategy": (
                "Short explanation of the key idea, followed by one "
                "conceptual check question and a targeted exercise."
            ),
            "selected_problems": selected_problems,
            "justification": justification
        }

    # ============================================================
    # RUN (with deterministic fallback)
    # ============================================================

    def run(
        self,
        state: LearningState
    ) -> LearningState:

        state = self._ensure_session_priority(state)
        result = self._run_with_llm(state)

        plan = result.get("plan")

        if isinstance(plan, dict) and plan.get("status") == "error":

            reason = result.get("error") or plan.get("message")

            print(
                "PLANNER FALLBACK: LLM plan rejected "
                f"({reason}). Using deterministic plan."
            )

            fallback_plan = self._build_fallback_plan(
                state,
                reason
            )

            if fallback_plan is not None:
                return {
                    **result,
                    "plan": fallback_plan,
                    "error": None
                }

        if isinstance(plan, dict) and plan.get("status") == "success":
            plan.setdefault("generated_by", "llm")

        return result

    # ============================================================
    # RUN WITH LLM (nominal path)
    # ============================================================

    def _run_with_llm(
        self,
        state: LearningState
    ) -> LearningState:

        student_id = state.get(
            "student_id",
            ""
        )

        weak_concepts = state.get(
            "weak_concepts",
            []
        )

        learner_state = state.get(
            "learner_state",
            {}
        )

        # ========================================================
        # 1. BASIC VALIDATION
        # ========================================================

        if not weak_concepts:

            return {
                **state,

                "plan": {
                    "status": "insufficient_data",
                    "message": (
                        "No weak concepts were retrieved."
                    )
                },

                "error": None
            }

        # ========================================================
        # 2. BUILD CURRENT CONCEPT STATE
        # ========================================================

        concepts = self._build_concepts(
            weak_concepts,
            learner_state
        )

        # The session priority concept is kept for every cycle. Other
        # mastered or quarantined concepts are not candidates.
        concepts = self._active_concepts(
            concepts,
            quarantined_concepts=state.get(
                "quarantined_concepts"
            ),
            session_priority_concept_id=state.get(
                "session_priority_concept_id"
            ),
        )

        print()
        print("=" * 70)
        print("PLANNER LEARNER STATE")
        print("=" * 70)

        print(
            json.dumps(
                learner_state,
                ensure_ascii=False,
                indent=2
            )
        )

        print("=" * 70)
        print()
        print("=" * 70)
        print("PLANNER CONCEPTS BEFORE PRIORITY")
        print("=" * 70)

        for concept in concepts:
            print(
                f"concept={concept['concept_name']} | "
                f"id={concept['concept_id']} | "
                f"mastery={concept['mastery']}"
            )

        print("=" * 70)

        if not concepts:

            return {
                **state,

                "plan": {
                    "status": "insufficient_data",
                    "message": (
                        "No valid concepts were found."
                    )
                },

                "error": None
            }

        # ========================================================
        # 3. REUSE THE SESSION PRIORITY CONCEPT
        #
        # IMPORTANT:
        # The concept is selected once at session start. Neither the
        # LLM nor a later mastery change can replace it mid-session.
        # ========================================================

        (
            priority_concepts,
            primary_concept,
            concepts_tied
        ) = self._determine_priority(
            concepts,
            session_priority={
                "session_priority_concept_id": state.get(
                    "session_priority_concept_id"
                ),
                "session_priority_concept": state.get(
                    "session_priority_concept"
                ),
            },
        )

        # ========================================================
        # 4. SELECT LIMITED PROBLEMS
        # ========================================================
        print("\n===== PLANNER PROBLEM SELECTION DEBUG =====")

        for concept in concepts:
            print(
                f"concept={concept['concept_name']} | "
                f"concept_id={concept['concept_id']} | "
                f"mastery={concept['mastery']} | "
                f"problems_count={len(concept['problems'])} | "
                f"problem_ids={[p.get('problem_id') for p in concept['problems']]}"
            )

        print("priority_concepts =", priority_concepts)
        print("primary_concept =", primary_concept)
        print("concepts_tied =", concepts_tied)

        print("===========================================\n")
        selected_problems = (
            self._select_problems(
                concepts=concepts,
                priority_concepts=priority_concepts,
                primary_concept=primary_concept,
                max_problems_per_concept=1
            )
        )
        print("PLANNER SELECTED PROBLEMS =", selected_problems)

        # ========================================================
        # 5. BUILD LLM CONTEXT
        # ========================================================

        concepts_json = json.dumps(
            concepts,
            ensure_ascii=False,
            indent=2
        )

        priority_json = json.dumps(
            priority_concepts,
            ensure_ascii=False
        )

        backtrack_json = json.dumps(
            state.get("backtrack_concept"),
            ensure_ascii=False,
        )

        selected_problems_json = json.dumps(
            selected_problems,
            ensure_ascii=False
        )

        primary_value = (
            "null"
            if primary_concept is None
            else json.dumps(
                primary_concept,
                ensure_ascii=False
            )
        )

        # ========================================================
        # 6. SYSTEM PROMPT
        # ========================================================

        system_prompt = """
You are the Planner Agent of a multi-agent educational system.

Your role is to transform the learner context into a concise
learning plan.

IMPORTANT:

The concept priority has already been determined by the system.

Do NOT change:

- priority_concepts
- primary_concept
- selected_problems

These values are provided by the system and must be preserved.

You are responsible only for generating:

- learning_objective
- pedagogical_strategy
- justification

RULES:

1. Use only information provided in the prompt.

2. Do not invent concepts.

3. Do not invent problems.

4. Do not invent resources.

5. Do not invent mastery values.

6. Do not explain the concepts.

7. Do not answer learner questions.

8. Preserve the provided priority.

9. Preserve the provided primary concept.

10. Preserve the provided selected problem IDs.

11. The session targets exactly one concept. Do not introduce
    another priority concept.

12. Return ONLY valid JSON.

13. Do not use Markdown.

14. Do not use code fences.

15. Do not add any text before or after the JSON.
"""

        # ========================================================
        # 7. USER PROMPT
        # ========================================================

        user_prompt = f"""
Create a learning plan for learner:

{student_id}

CURRENT LEARNER CONCEPT STATE:

{concepts_json}

SYSTEM-DETERMINED PRIORITY:

{priority_json}

SYSTEM-DETERMINED PRIMARY CONCEPT:

{primary_value}

SYSTEM-DETERMINED BACKTRACK TARGET:

{backtrack_json}

SYSTEM-DETERMINED SELECTED PROBLEMS:

{selected_problems_json}

Return exactly:

{{
  "priority_concepts": {priority_json},
  "primary_concept": {primary_value},
  "learning_objective": "objective",
  "pedagogical_strategy": "strategy",
  "selected_problems": {selected_problems_json},
  "justification": "justification"
}}

IMPORTANT:

Do not modify priority_concepts.

Do not modify primary_concept.

Do not modify selected_problems.

The backtrack target is remediation metadata only: it does not
replace the single concept priority of this session.

Return ONLY JSON.
"""

        # ========================================================
        # 8. CALL LLM
        # ========================================================

        try:

            response = self.llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt
            )

            print("\n")
            print("=" * 70)
            print("RAW PLANNER RESPONSE")
            print("=" * 70)
            print(response)
            print("=" * 70)

        except Exception as e:

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": str(e)
                },

                "error": (
                    f"PlannerAgent LLM error: {str(e)}"
                )
            }

        # ========================================================
        # 9. PARSE JSON
        # ========================================================

        try:

            print()
            print("=" * 70)
            print("PLANNER RESPONSE REPR")
            print("=" * 70)
            print(repr(response))
            print("=" * 70)

            plan_data = (
                self._parse_json_response(
                    response
                )
            )

            print()
            print("=" * 70)
            print("PLANNER PARSED DATA")
            print("=" * 70)
            print(
                json.dumps(
                    plan_data,
                    ensure_ascii=False,
                    indent=2
                )
            )
            print("=" * 70)

        except Exception as e:

            return {
                **state,
                "plan": {
                    "status": "error",
                    "message": str(e),
                    "raw_response": response
                },
                "error": (
                    f"PlannerAgent JSON parsing error: {str(e)}"
                )
            }

        # ========================================================
        # 10. REQUIRED FIELDS
        # ========================================================

        print()
        print("=" * 70)
        print("PLANNER REQUIRED FIELD CHECK")
        print("=" * 70)

        required_fields = [
            "priority_concepts",
            "primary_concept",
            "learning_objective",
            "pedagogical_strategy",
            "selected_problems",
            "justification"
        ]

        for field in required_fields:
            print(
                f"{field}: "
                f"{'PRESENT' if field in plan_data else 'MISSING'}"
            )

        print("=" * 70)

        missing_fields = [
            field
            for field in required_fields
            if field not in plan_data
        ]

        if missing_fields:

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "Planner JSON is missing "
                        "required fields."
                    ),
                    "missing_fields": missing_fields,
                    "raw_response": response
                },

                "error": (
                    "PlannerAgent returned "
                    "an incomplete plan."
                )
            }

        # ========================================================
        # 11. TYPE VALIDATION
        # ========================================================

        if not isinstance(
            plan_data["priority_concepts"],
            list
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "priority_concepts must be a list."
                    )
                },

                "error": (
                    "Invalid priority_concepts type."
                )
            }

        if not isinstance(
            plan_data["selected_problems"],
            list
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "selected_problems must be a list."
                    )
                },

                "error": (
                    "Invalid selected_problems type."
                )
            }

        # ========================================================
        # 12. CRITICAL CONSISTENCY VALIDATION
        #
        # The LLM is NOT allowed to change system decisions.
        # ========================================================

        if (
            plan_data["priority_concepts"]
            != priority_concepts
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "LLM modified the system-determined "
                        "priority concepts."
                    ),
                    "expected": priority_concepts,
                    "received": (
                        plan_data["priority_concepts"]
                    )
                },

                "error": (
                    "PlannerAgent priority integrity violation."
                )
            }

        if (
            plan_data["primary_concept"]
            != primary_concept
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "LLM modified the system-determined "
                        "primary concept."
                    ),
                    "expected": primary_concept,
                    "received": (
                        plan_data["primary_concept"]
                    )
                },

                "error": (
                    "PlannerAgent primary concept integrity violation."
                )
            }

        if (
            plan_data["selected_problems"]
            != selected_problems
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "LLM modified the system-determined "
                        "selected problems."
                    ),
                    "expected": selected_problems,
                    "received": (
                        plan_data["selected_problems"]
                    )
                },

                "error": (
                    "PlannerAgent problem selection integrity violation."
                )
            }

        # ========================================================
        # 13. FINAL VALIDATION
        # ========================================================

        if not isinstance(
            plan_data["learning_objective"],
            str
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "learning_objective must be a string."
                    )
                },

                "error": (
                    "Invalid learning_objective type."
                )
            }

        if not isinstance(
            plan_data["pedagogical_strategy"],
            str
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "pedagogical_strategy must be a string."
                    )
                },

                "error": (
                    "Invalid pedagogical_strategy type."
                )
            }

        if not isinstance(
            plan_data["justification"],
            str
        ):

            return {
                **state,

                "plan": {
                    "status": "error",
                    "message": (
                        "justification must be a string."
                    )
                },

                "error": (
                    "Invalid justification type."
                )
            }

        # ========================================================
        # 14. SUCCESS
        # ========================================================

        final_plan = {

            "status": "success",

            "student_id": student_id,

            "priority_concepts":
                priority_concepts,

            "primary_concept":
                primary_concept,

            "session_priority_concept_id":
                state.get("session_priority_concept_id"),

            "learning_objective":
                plan_data[
                    "learning_objective"
                ],

            "pedagogical_strategy":
                plan_data[
                    "pedagogical_strategy"
                ],

            "selected_problems":
                selected_problems,

            "justification":
                plan_data[
                    "justification"
                ]
        }

        print("\n")
        print("=" * 70)
        print("PLANNER VALIDATED OUTPUT")
        print("=" * 70)
        print(
            json.dumps(
                final_plan,
                ensure_ascii=False,
                indent=2
            )
        )
        print("=" * 70)

        return {
            **state,

            "plan": final_plan,

            "error": None
        }

