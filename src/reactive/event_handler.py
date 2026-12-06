
from typing import Any

from langgraph.types import Command


class SessionNotFoundError(Exception):
    pass


class SessionNotWaitingError(Exception):
    pass


class InvalidSessionEventError(Exception):
    pass


class StaleEventError(Exception):
    """The event answers a question of a previous cycle."""


from reactive.utils import (
    is_mcq_session,
    is_waiting_for_answer,
    normalize_mcq_answer,
)


def handle_question_answered(
    graph: Any,
    session_id: str,
    student_id: str | None,
    answer: str | None,
    cycle: int,
    answers: list[str] | None = None,
    response_time_ms: int | None = None,
) -> Any:
    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise SessionNotFoundError(session_id)

    # Prevent an event for one learner from being
    # applied to another learner's session.
    actual_student_id = snapshot.values.get("student_id")

    if (
        student_id is not None
        and student_id != actual_student_id
    ):
        raise InvalidSessionEventError(
            "student_id does not match the session."
        )

    if not is_waiting_for_answer(snapshot):
        raise SessionNotWaitingError(
            "The session is not waiting for an answer."
        )

    # The answer must target the question currently asked. Without this
    # check, several distinct events sent at the same time would be
    # applied one after the other to successive questions.
    try:
        current_cycle = int(snapshot.values.get("cycle", 0))
    except (TypeError, ValueError):
        current_cycle = 0

    if cycle != current_cycle:
        raise StaleEventError(
            "Stale event: it answers the question of cycle "
            f"{cycle}, but the session is at cycle {current_cycle}."
        )

    state_values = snapshot.values
    quiz = state_values.get("current_quiz") or []

    # ------------------------------------------------------------
    # Quiz mode: one event carries the N answers of the quiz.
    # ------------------------------------------------------------
    if is_mcq_session(state_values) and len(quiz) > 1:

        if not answers and answer:
            # Compact string form: "BACDA" or "B,A,C,D,A".
            text = answer.strip()

            if "," in text:
                answers = [
                    part.strip().upper()
                    for part in text.split(",")
                    if part.strip()
                ]
            elif len(text) == len(quiz):
                answers = list(text.upper())
            else:
                answers = [text]

        if not answers or len(answers) != len(quiz):
            raise InvalidSessionEventError(
                f"This session expects {len(quiz)} answers."
            )

        normalized_answers = []

        for index, item in enumerate(answers):
            options = quiz[index].get("options") or []
            selected = normalize_mcq_answer(item, options)

            if selected is None:
                keys = ", ".join(
                    o["key"] for o in options if isinstance(o, dict)
                )
                raise InvalidSessionEventError(
                    f"Answer {index + 1} must be one of the "
                    f"options: {keys}."
                )

            normalized_answers.append(selected)

        graph.invoke(
            Command(resume={
                "answers": normalized_answers,
                "response_time_ms": response_time_ms,
            }),
            config=config,
        )

        return graph.get_state(config)

    # ------------------------------------------------------------
    # Single-answer mode (1-question MCQ or open question).
    # ------------------------------------------------------------
    if not answer:
        raise InvalidSessionEventError(
            "An answer is required."
        )

    # Multiple-choice question: the answer must be one of the option keys.
    if is_mcq_session(state_values):
        options = state_values["current_options"]
        selected = normalize_mcq_answer(answer, options)
        if selected is None:
            keys = ", ".join(o["key"] for o in options)
            raise InvalidSessionEventError(
                f"The answer must be one of the options: {keys}."
            )
        answer = selected

    graph.invoke(
        Command(resume=answer),
        config=config,
    )

    return graph.get_state(config)
