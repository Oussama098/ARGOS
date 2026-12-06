import json
import re
from typing import Any

from llm.base import LLMClient


class StudentSimulator:
    """
    Simulated learner used exclusively for integration tests.

    This component is NOT part of the production learning architecture.
    It generates synthetic learner answers with controlled profiles.
    """

    PROFILES = {
        "weak": (
            "You have a very weak understanding of the concept. "
            "Your answer MUST contain a specific and genuine conceptual "
            "misconception directly related to the question. "
            "The misconception MUST make the answer scientifically incorrect. "
            "Do NOT give the correct explanation, even partially. "
            "Do NOT state the correct scientific principle. "
            "Do NOT give a correct explanation before or after the misconception. "
            "Do NOT mix a correct explanation with an incorrect explanation. "
            "Do NOT hedge between correct and incorrect interpretations. "
            "Choose ONE plausible but incorrect interpretation and remain "
            "consistent with it. "
            "The final answer must clearly represent a weak student's "
            "misunderstanding of the concept. "
            "Keep the answer short and natural."
        ),

        "developing": (
            "You have a partial understanding of the concept. "
            "Your answer should contain some correct reasoning, "
            "but should miss an important element or contain a "
            "minor conceptual misunderstanding. "
            "The answer should normally be classified as partially correct."
        ),

        "mastered": (
            "You have a strong understanding of the concept. "
            "Answer the question correctly and directly using your "
            "own words. Include the essential reasoning needed to "
            "demonstrate understanding, but do not use advanced "
            "formalism or unnecessary mathematical notation."
        ),
    }

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def _build_system_prompt(
        self,
        profile: str
    ) -> str:

        if profile not in self.PROFILES:
            raise ValueError(
                f"Unknown student profile: {profile}. "
                f"Expected one of: {list(self.PROFILES)}"
            )

        return """
You are a simulated student used only for an educational
system integration test.

You must behave like a real student answering a teacher's
question.

You are NOT the evaluator.
You are NOT the tutor.
You do NOT know the expected answer.
You do NOT have access to the internal system state.

Your response must represent what the student would naturally
write as an answer.

GENERAL RULES:

- Do not mention that you are an AI.
- Do not mention this test.
- Do not mention the evaluator.
- Do not mention the learning system.
- Do not mention the student profile in the answer.
- Do not reproduce a reference answer.
- Do not deliberately optimize the answer for the evaluator.
- Answer only the question.
- Use natural student language.
- Keep the answer reasonably concise.

WEAK PROFILE:

For the weak profile, the answer must represent a genuine
conceptual misunderstanding.

Follow these rules strictly:

1. Identify what concept the question is testing.

2. Intentionally misunderstand that concept.

3. Choose ONE specific and plausible misconception.

4. Make the final answer scientifically incorrect.

5. The misconception must directly concern the question.

6. Do NOT simply make the correct answer shorter.

7. Do NOT omit one detail from an otherwise correct explanation.

8. Do NOT paraphrase the correct explanation.

9. Do NOT state the correct scientific principle.

10. Do NOT give a correct explanation followed by an incorrect
    statement.

11. Do NOT give an incorrect statement followed by the correct
    explanation.

12. Do NOT mention both correct and incorrect interpretations.

13. Do NOT hedge with expressions such as:
    "maybe", "perhaps", "it could be", "I think it is because..."

14. Commit to ONE incorrect interpretation.

15. The final answer must be something that a teacher would
    normally judge as incorrect.

IMPORTANT:

A weak answer is NOT simply an incomplete answer.

A weak answer must contain an actual misconception.

For example:

Bad weak answer:
"The lens focuses the light at the focal plane."

This is basically correct and MUST NOT be produced.

Also bad:
"The lens focuses the light at the focal plane, but I don't
know exactly why."

This is still based on the correct explanation and MUST NOT
be produced.

Good weak behavior:
The student misunderstands what the focal plane does and gives
a plausible but scientifically incorrect explanation.

The answer must remain consistent with the chosen misconception.

DEVELOPING PROFILE:

For the developing profile, provide an answer that contains
some correct understanding but has an important missing element
or a minor conceptual misunderstanding.

MASTERED PROFILE:

For the mastered profile, provide a correct and concise answer
using natural student language.

FORMATTING RULES:

- Do not use LaTeX.
- Do not use mathematical markup.
- Do not use backslash characters.
- Do not write formulas using LaTeX.
- Express mathematical ideas using plain text only.
- Return valid JSON only.
- The JSON object must contain exactly one field named "answer".
- The value of "answer" must be a non-empty string.

Return JSON only:

{
  "answer": "..."
}
""".strip()

    def _build_user_prompt(
        self,
        question: str,
        profile: str
    ) -> str:

        profile_behavior = self.PROFILES[profile]

        return f"""
STUDENT PROFILE:
{profile}

STUDENT BEHAVIOR:
{profile_behavior}

QUESTION:
{question}

Generate the student's answer according to the selected profile.

IMPORTANT FOR THIS ANSWER:

If the profile is "weak":
- The answer MUST be scientifically incorrect.
- The answer MUST contain a genuine conceptual misconception.
- The misconception MUST be related directly to the question.
- Do NOT provide the correct explanation.
- Do NOT include the correct principle.
- Do NOT combine correct and incorrect explanations.
- Keep the answer short and plausible as a student's misunderstanding.

If the profile is "developing":
- Give a partially correct answer with an important missing
  element or a minor conceptual misunderstanding.

If the profile is "mastered":
- Give a correct and concise answer.

Return JSON only:

{{
  "answer": "..."
}}
""".strip()

    @staticmethod
    def _clean_response(
        response: str
    ) -> str:

        text = response.strip()

        # Remove markdown code fences if the model adds them.
        if text.startswith("```"):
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

    @staticmethod
    def _parse_response(
        response: str
    ) -> dict[str, Any]:

        cleaned = StudentSimulator._clean_response(
            response
        )

        try:
            data = json.loads(cleaned)

        except json.JSONDecodeError as exc:
            raise ValueError(
                "StudentSimulator returned invalid JSON.\n"
                f"Raw response:\n{response}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                "StudentSimulator response must be a JSON object."
            )

        # The simulator must return exactly the expected field.
        if set(data.keys()) != {"answer"}:
            raise ValueError(
                "StudentSimulator response must contain exactly "
                "one field named 'answer'.\n"
                f"Received fields: {list(data.keys())}"
            )

        answer = data.get("answer")

        if not isinstance(answer, str):
            raise ValueError(
                "StudentSimulator response must contain "
                "a string field named 'answer'."
            )

        answer = answer.strip()

        if not answer:
            raise ValueError(
                "StudentSimulator returned an empty answer."
            )

        data["answer"] = answer

        return data

    def generate_answer(
        self,
        question: str,
        profile: str
    ) -> str:

        if not question or not question.strip():
            raise ValueError(
                "StudentSimulator requires a non-empty question."
            )

        if profile not in self.PROFILES:
            raise ValueError(
                f"Unknown student profile: {profile}. "
                f"Expected one of: {list(self.PROFILES)}"
            )

        system_prompt = self._build_system_prompt(
            profile
        )

        user_prompt = self._build_user_prompt(
            question=question,
            profile=profile
        )

        raw_response = self.llm.generate(
            system_prompt,
            user_prompt
        )

        parsed = self._parse_response(
            raw_response
        )

        return parsed["answer"]