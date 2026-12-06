
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator


class QuestionAnsweredPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Single answer (1-question MCQ or open mode). Mutually exclusive
    # with `answers` (quiz mode: N answers in one payload).
    answer: Optional[str] = Field(
        default=None, min_length=1, max_length=10000
    )

    answers: Optional[list[str]] = Field(default=None, max_length=10)

    # Optional total response time in milliseconds (exceptional case 2:
    # contextual slip / impulsive answering).
    response_time_ms: Optional[int] = Field(default=None, ge=0)

    # Cycle of the question being answered, as returned by the API
    # ("cycle" field of the session). An event whose cycle no longer
    # matches the session is stale and rejected (409): an answer can never
    # be applied to a question it was not written for.
    cycle: int = Field(ge=0)

    @field_validator("answers")
    @classmethod
    def _validate_answers(cls, value: Optional[list[str]]):
        if value is None:
            return value
        if not 1 <= len(value) <= 10:
            raise ValueError(
                "answers must contain between 1 and 10 items."
            )
        for item in value:
            if (
                not isinstance(item, str)
                or not item.strip()
                or len(item) > 10
            ):
                raise ValueError(
                    "Each answer must be a non-empty string of at "
                    "most 10 characters."
                )
        return value

    @model_validator(mode="after")
    def _validate_exclusive_answer(self):
        has_answer = self.answer is not None
        has_answers = self.answers is not None

        if has_answer == has_answers:
            raise ValueError(
                "Provide exactly one of 'answer' or 'answers'."
            )

        return self


class ReactiveEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=128)
    event_type: Literal["question_answered"]
    session_id: str = Field(min_length=1, max_length=100)
    student_id: str | None = Field(default=None, max_length=100)
    payload: QuestionAnsweredPayload
