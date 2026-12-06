
from typing import Any

from reactive.schemas import ReactiveEvent
from reactive.event_handler import handle_question_answered


def dispatch_event(
    graph: Any,
    event: ReactiveEvent,
) -> Any:
    if event.event_type == "question_answered":
        answer = event.payload.answer

        return handle_question_answered(
            graph=graph,
            session_id=event.session_id,
            student_id=event.student_id,
            answer=answer.strip() if answer else None,
            cycle=event.payload.cycle,
            answers=event.payload.answers,
            response_time_ms=event.payload.response_time_ms,
        )

    # Defensive fallback if more event types are added later.
    raise ValueError(
        f"Unsupported event type: {event.event_type}"
    )
