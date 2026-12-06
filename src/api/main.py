
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from typing import Any, Literal

# Ensure UTF-8 console output on Windows (avoids UnicodeEncodeError in agent prints).
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    _reconf = getattr(_stream, "reconfigure", None)
    if callable(_reconf):
        try:
            _reconf(encoding="utf-8", errors="replace")
        except Exception:
            pass

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from langgraph.types import Command




# Allow Python to import modules located directly in src/
SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from reactive.event_store import (
    DuplicateEventConflict,
    EventAlreadyProcessing,
    EventAlreadyFailed,
)
from reactive.event_store import EventStore
from services.translation_service import TranslationService
from services.response_localizer import localize_response

load_dotenv()

from persistence.checkpoints_store import open_checkpointer
from graph.learning_graph import LearningGraph
from llm.fallback_client import build_llm_client
from core.learning_policy import select_session_priority
from state.learning_state import LearningState
from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder
from reactive.schemas import ReactiveEvent
from reactive.event_router import dispatch_event

from reactive.event_handler import (
    SessionNotFoundError,
    SessionNotWaitingError,
    InvalidSessionEventError,
    StaleEventError,
)


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class CreateSessionRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=100)
    learning_goal: str = Field(
        default=(
            "Improve mastery of the learner's weakest "
            "concept through adaptive remediation."
        ),
        min_length=1,
        max_length=1000,
    )
    # "mcq": multiple-choice questions (answer = option letter A-D).
    # "open": free-text questions graded by the LLM.
    question_format: Literal["mcq", "open"] = "mcq"
    response_language: Literal["fr", "en", "zh"] = "en"
    # Number of MCQ questions per cycle (default 5, bounds 1‑10).
    quiz_size: int = Field(default=5, ge=1, le=10)



class SubmitAnswerRequest(BaseModel):
    # Either a single answer (for MCQ/Open) or a list of answers (for quiz of N questions).
    answer: str | None = Field(default=None, min_length=1, max_length=10000)
    answers: list[str] | None = None
    response_time_ms: int | None = None
    # Validation: exactly one of `answer` or `answers` must be provided. This is enforced in the endpoint.


# ============================================================
# GRAPH STATE HELPERS
# ============================================================

def get_question(state: dict[str, Any]) -> str | None:
    """Return the current question, including the tutor fallback."""

    question = state.get("current_question")

    if question and str(question).strip():
        return str(question).strip()

    explanation = state.get("explanation", {})

    if isinstance(explanation, dict):
        response = explanation.get("response", {})

        if isinstance(response, dict):
            question = response.get("learning_check_question")

            if question and str(question).strip():
                return str(question).strip()

    return None


from reactive.utils import (
    is_mcq_session,
    is_waiting_for_answer,
    normalize_mcq_answer,
)




def build_session_response(
    session_id: str,
    snapshot: Any,
) -> dict[str, Any]:
    state = snapshot.values or {}

    waiting = is_waiting_for_answer(snapshot)

    if waiting:
        status = "awaiting_answer"
    elif not snapshot.next:
        status = "completed"
    else:
        status = "in_progress"

    learner_state = state.get("learner_state", {})
    bkt_update = (
        learner_state.get("last_bkt_update", {})
        if isinstance(learner_state, dict)
        else {}
    )

    evaluation = state.get("evaluation", {})
    if not isinstance(evaluation, dict):
        evaluation = {}

    evidence = evaluation.get("evidence", {})
    if not isinstance(evidence, dict):
        evidence = {}

    evaluated_question = evidence.get("question")
    state_question = get_question(state)
    next_question = state_question if waiting else None

    response = {
        "session_id": session_id,
        "student_id": state.get("student_id"),
        "status": status,
        "cycle": state.get("cycle", 0),

        "question_format": state.get("question_format", "open"),
        "current_question": next_question,
        # Options of the pending MCQ question (never the correct answer).
        "options": (
            state.get("current_options") or []
        ) if waiting and state.get("question_format") == "mcq" else [],
        # Quiz mode: all N pending questions + options, never the
        # correct options or the per-option explanations.
        "quiz": (
            state.get("current_quiz") or []
        ) if waiting else [],
        "quiz_size": state.get("quiz_size"),
        "session_priority_concept_id": state.get(
            "session_priority_concept_id"
        ),
        "session_priority_concept": state.get(
            "session_priority_concept"
        ),
        "evaluated_question": evaluated_question,
        "next_question": next_question,

        "explanation": state.get("explanation", {}),

        "recommendations": state.get("recommendations") or [],
        "recommended_courses": state.get("recommended_courses") or [],
        "recommended_resources": state.get("recommended_resources") or [],

        "evaluation": evaluation,
        "mastery": bkt_update.get("mastery_after"),
        # Traceability of the exceptional-case management.
        "exception_flags": state.get("exception_flags") or [],
        "quarantined_concepts": state.get("quarantined_concepts") or [],
        "remediation_mode": state.get("remediation_mode"),
        "prerequisite_suggestions": (
            state.get("prerequisite_suggestions") or []
        ),
        "error": state.get("error"),
        "next_step": state.get("next_step")
    }

    # Every session endpoint (create, get, responses, events) goes through
    # this function: Chinese text fields get *_fr and *_en siblings.
    return localize_response(response)



# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    with open_checkpointer() as checkpointer:
        # OpenRouter is the default provider (LLM_PROVIDERS).
        llm = build_llm_client()

        graph_retriever = GraphRAGRetriever(
            uri=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD"),
        )
        app.state.graph_retriever = graph_retriever

        app.state.learning_app = LearningGraph(
            llm=llm,
            graph_retriever=graph_retriever,
        ).build(checkpointer=checkpointer)

        app.state.llm = llm

        event_store = EventStore()
        event_store.setup()
        app.state.event_store = event_store

        print(f"[API] LLM providers: {llm.status()['order']}")
        print("[API] LearningGraph initialized.")
        print("[API] GraphRAG retriever initialized for case 3.")
        print("[API] PostgreSQL checkpointer initialized.")
        print("[API] Reactive event store initialized.")

        yield

        close_method = getattr(graph_retriever, "close", None)
        if callable(close_method):
            close_method()

    print("[API] PostgreSQL checkpointer closed.")

app = FastAPI(
    title="Adaptive Learning API",
    description=(
        "REST API for an adaptive learning engine "
        "powered by LangGraph, GraphRAG and BKT."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# LATENCY MEASUREMENT
# ============================================================

latency_logger = logging.getLogger("api.latency")


@app.middleware("http")
async def measure_latency(request: Request, call_next):
    """Measure the server-side processing time of every request.

    The duration is returned in the ``X-Process-Time`` header (seconds)
    and logged, so that p50/p95 latencies can be computed by clients
    and by the benchmark script (test/benchmark_latency.py).
    """
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    response.headers["X-Process-Time"] = f"{elapsed:.4f}"

    latency_logger.info(
        "[LATENCY] %s %s status=%s duration=%.4fs",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )

    return response


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "adaptive-learning-api",
        # "neo4j" (production) or "memory" (experiments: Neo4j read-only)
        "learner_state_store": os.getenv(
            "LEARNER_STATE_STORE", "neo4j"
        ).strip().lower(),
        # Provider order, availability (cooldown) and last provider used.
        "llm": (
            app.state.llm.status()
            if hasattr(getattr(app.state, "llm", None), "status")
            else None
        ),
    }


# ============================================================
# CREATE A LEARNING SESSION
# ============================================================

@app.post(
    "/api/v1/learning-sessions",
    status_code=201,
)
def create_learning_session(
    request: CreateSessionRequest,
):
    student_id = request.student_id.strip()

    if not student_id:
        raise HTTPException(
            status_code=422,
            detail="student_id must not be empty.",
        )

    # --------------------------------------------------------
    # Retrieve learner context from Neo4j through GraphRAG
    # --------------------------------------------------------

    retriever = getattr(app.state, "graph_retriever", None)
    owns_retriever = retriever is None

    if owns_retriever:
        retriever = GraphRAGRetriever(
            uri=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD"),
        )

    try:
        graph_context_raw = retriever.retrieve(
            student_id=student_id,
            mastery_threshold=0.70,
            problems_per_concept=3,
        )
    finally:
        if owns_retriever:
            close_method = getattr(retriever, "close", None)
            if callable(close_method):
                close_method()

    if not graph_context_raw:
        raise HTTPException(
            status_code=404,
            detail=(
                "No learner context was found for this student. "
                "Verify the student ID and Neo4j data."
            ),
        )

    translator = TranslationService()

    graph_context = GraphRAGContextBuilder(
    translator=translator
    ).build(graph_context_raw)

    if not graph_context:
        raise HTTPException(
            status_code=422,
            detail="GraphRAG returned an empty learning context.",
        )

    weak_concepts = graph_context.get(
        "weak_concepts",
        [],
    )

    if not weak_concepts:
        raise HTTPException(
            status_code=422,
            detail="No weak concepts were found for this learner.",
        )

    # --------------------------------------------------------
    # Build the initial state using the existing schema
    # --------------------------------------------------------

    # The session ID is also the LangGraph thread_id.
    session_id = str(uuid4())

    session_priority = select_session_priority({
        "weak_concepts": weak_concepts,
        "graph_context": graph_context,
        "learner_state": {"source": "BKT"},
        "cycle": 0,
    })

    initial_state: LearningState = {
        "student_id": student_id,
        "session_id": session_id,
        "learner_state": {"source": "BKT"},
        "learner_answer": "",

        "weak_concepts": weak_concepts,
        "graph_context": graph_context,
        **session_priority,

        "learning_goal": request.learning_goal,
        "question_format": request.question_format,
        "response_language": request.response_language,
        "previous_questions": [],
        "quiz_size": request.quiz_size,
        "current_options": [],
        "current_quiz": [],
        "current_answer_key": {},
        "concept_stats": {},
        "quarantined_concepts": [],
        "exception_flags": [],
        "remediation_mode": None,
        "prerequisite_suggestions": [],
        "plan": {},
        "explanation": {},
        "recommendations": [],
        "evaluation": {},

        "system_prompt": "",
        "user_prompt": "",
        "final_response": "",

        "cycle": 0,
        "current_concept_id": "",
        "current_problem_id": "",
        "current_question": "",

        "next_step": None,
        "error": None,
    }

    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    # --------------------------------------------------------
    # Run the graph until it pauses at its first interrupt
    # --------------------------------------------------------

    try:

        app.state.learning_app.invoke(
            initial_state,
            config=config,
        )

        snapshot = app.state.learning_app.get_state(config)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to start the learning session.",
        ) from exc

    if not is_waiting_for_answer(snapshot):
        state_error = (snapshot.values or {}).get("error")
        raise HTTPException(
            status_code=503,
            detail=(
                "The learning session could not be started: no question "
                "could be generated. The language model may be "
                "temporarily unavailable; retry later."
                + (f" Cause: {state_error}" if state_error else "")
            ),
        )

    return build_session_response(
        session_id=session_id,
        snapshot=snapshot,
    )

# ============================================================
# SUBMIT AN ANSWER AND RESUME THE GRAPH
# ============================================================

@app.post(
    "/api/v1/learning-sessions/{session_id}/responses",
)
def submit_answer(
    session_id: str,
    request: SubmitAnswerRequest,
):
    # Resolve answer(s) from request (single answer or list).
    if request.answer is not None and request.answers is not None:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'answer' or 'answers', not both.",
        )
    if request.answer is None and request.answers is None:
        raise HTTPException(
            status_code=422,
            detail="Either 'answer' or 'answers' must be provided.",
        )

    if request.answer is not None:
        answer = request.answer.strip()
        if not answer:
            raise HTTPException(
                status_code=422,
                detail="The answer must not be empty.",
            )
        answers_list: list[str] = [answer]
    else:
        answers_list = []
        for item in request.answers or []:
            text = str(item).strip()
            if not text:
                raise HTTPException(
                    status_code=422,
                    detail="Answers list contains an empty answer.",
                )
            answers_list.append(text)
        if not answers_list:
            raise HTTPException(
                status_code=422,
                detail="Answers list must contain at least one answer.",
            )

    # Optional total response time in milliseconds (exceptional case 2).
    response_time_ms = request.response_time_ms

    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    graph = app.state.learning_app

    # Ensure that this session exists and is waiting for an answer.
    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail="Learning session not found.",
        )

    if not is_waiting_for_answer(snapshot):
        if not getattr(snapshot, "next", None):
            raise HTTPException(status_code=410, detail="Learning session has already completed.")
        raise HTTPException(status_code=409, detail="This session is not currently waiting for an answer.")

    state_values = snapshot.values or {}
    quiz = state_values.get("current_quiz") or []

    if is_mcq_session(state_values) and len(quiz) > 1:
        # ----------------------------------------------------
        # QUIZ MODE: N answers, one per question.
        # A compact string form is also accepted ("BACDA" or
        # "B,A,C,D,A") when its length matches the quiz.
        # ----------------------------------------------------
        if len(answers_list) == 1:
            compact = answers_list[0]
            if "," in compact:
                answers_list = [
                    part.strip().upper()
                    for part in compact.split(",")
                    if part.strip()
                ]
            elif len(compact) == len(quiz):
                answers_list = list(compact.upper())

        if len(answers_list) != len(quiz):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"This session expects {len(quiz)} answers "
                    f"(received {len(answers_list)})."
                ),
            )

        normalized_answers = []

        for index, item in enumerate(answers_list):
            options = quiz[index].get("options") or []
            selected = normalize_mcq_answer(item, options)

            if selected is None:
                keys = ", ".join(
                    o["key"] for o in options if isinstance(o, dict)
                )
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Answer {index + 1} must be one of the "
                        f"options: {keys}."
                    ),
                )

            normalized_answers.append(selected)

        resume_value: Any = {
            "answers": normalized_answers,
            "response_time_ms": response_time_ms,
        }
    else:
        # Single-answer mode (existing behavior).
        answer = answers_list[0]

        if is_mcq_session(state_values):
            selected = normalize_mcq_answer(answer, state_values["current_options"])
            if selected is None:
                keys = [o["key"] for o in state_values["current_options"]]
                raise HTTPException(
                    status_code=422,
                    detail=f"The answer must be one of the options: {', '.join(keys)}.",
                )
            answer = selected

        resume_value = answer

    try:
        graph.invoke(
            Command(resume=resume_value),
            config=config,
        )

        updated_snapshot = graph.get_state(config)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to process the learner's answer.",
        ) from exc

    return build_session_response(
        session_id=session_id,
        snapshot=updated_snapshot,
    )


# ============================================================
# GET THE CURRENT SESSION STATE
# ============================================================

@app.get(
    "/api/v1/learning-sessions/{session_id}",
)
def get_learning_session(session_id: str):
    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    snapshot = app.state.learning_app.get_state(config)

    if not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail="Learning session not found.",
        )
    
    return build_session_response(
        session_id=session_id,
        snapshot=snapshot,
    )


# ============================================================
@app.delete("/api/v1/learning-sessions/{session_id}")
def cancel_learning_session(session_id: str):
    config = {"configurable": {"thread_id": session_id}}
    # Attempt to delete persisted graph state; ignore if unsupported.
    try:
        app.state.learning_app.checkpointer.delete(config)  # type: ignore[attr-defined]
    except Exception:
        pass
    return {"session_id": session_id, "status": "cancelled"}

# REACTIVE EVENT GATEWAY
# ============================================================


class EventNotRetryableError(Exception):
    """A failed event cannot be safely processed again."""


def current_checkpoint_id(graph: Any, session_id: str) -> str | None:
    """Return the id of the latest LangGraph checkpoint of a session."""
    try:
        snapshot = graph.get_state(
            {"configurable": {"thread_id": session_id}}
        )
    except Exception:
        return None

    config = getattr(snapshot, "config", None) or {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    checkpoint_id = configurable.get("checkpoint_id")

    return str(checkpoint_id) if checkpoint_id else None


@app.post("/api/v1/events")
def receive_event(event: ReactiveEvent):
    graph = app.state.learning_app
    store = app.state.event_store

    answer = (event.payload.answer or "").strip()
    if not answer and not event.payload.answers:
        raise HTTPException(
            status_code=422,
            detail="The answer must not be empty.",
        )

    payload_hash = store.payload_hash(event)
    
    import logging

    logger = logging.getLogger(__name__)

    # Claim the event before invoking the graph.
    logger.info(
        "[EVENT] Claim started: event_id=%s session_id=%s",
        event.event_id,
        event.session_id,
    )

    try:
        cached_response = store.claim(
            event_id=event.event_id,
            session_id=event.session_id,
            payload_hash=payload_hash,
        )

        logger.info(
            "[EVENT] Claim succeeded: event_id=%s cached=%s",
            event.event_id,
            cached_response is not None,
        )

    except DuplicateEventConflict as exc:
        logger.warning("[EVENT] Duplicate conflict: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    except EventAlreadyProcessing as exc:
        logger.warning(
            "[EVENT] Already processing: event_id=%s",
            event.event_id,
        )
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    except EventAlreadyFailed:
        # Reconciliation: the event may be processed again, but only
        # if the session has not moved since the failure. The check is
        # done under the session lock (see below).
        logger.warning(
            "[EVENT] Previously failed, reconciliation requested: "
            "event_id=%s",
            event.event_id,
        )
        cached_response = None
        retry_failed_event = True

    else:
        retry_failed_event = False

    if cached_response is not None:
        logger.info("[EVENT] Returning cached response: %s", event.event_id)
        return cached_response

    try:
        logger.info(
            "[EVENT] Waiting for session lock: session_id=%s event_id=%s",
            event.session_id,
            event.event_id,
        )

        with store.lock_session(event.session_id):
            logger.info(
                "[EVENT] Session lock acquired: event_id=%s",
                event.event_id,
            )

            if retry_failed_event:
                checkpoint_id = current_checkpoint_id(
                    graph, event.session_id
                )

                if not store.retry_failed(event.event_id, checkpoint_id):
                    raise EventNotRetryableError(
                        "This event failed previously and cannot be "
                        "retried: the session has changed since the "
                        "failure or the maximum number of attempts "
                        "was reached."
                    )

                logger.info(
                    "[EVENT] Failed event reclaimed for retry: "
                    "event_id=%s",
                    event.event_id,
                )

            try:
                snapshot = dispatch_event(
                    graph=graph,
                    event=event,
                )

                response = build_session_response(
                    session_id=event.session_id,
                    snapshot=snapshot,
                )

                store.complete(event.event_id, response)

            except Exception as exc:
                # Record the failure while the session is still locked,
                # together with the checkpoint of the session: a later
                # retry is allowed only if this checkpoint is unchanged.
                store.fail(
                    event.event_id,
                    checkpoint_id=current_checkpoint_id(
                        graph, event.session_id
                    ),
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise

            logger.info(
                "[EVENT] Event completed: event_id=%s",
                event.event_id,
            )

            return response

    except EventNotRetryableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Learning session not found.",
        ) from exc

    except (SessionNotWaitingError, StaleEventError) as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except InvalidSessionEventError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "[EVENT] Processing failed: event_id=%s",
            event.event_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to process the event.",
        ) from exc

