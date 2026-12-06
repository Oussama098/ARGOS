import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(
    str(ROOT_DIR / "src")
)

from typing import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START
from langgraph.types import Command, interrupt

from persistence.checkpoints_store import open_checkpointer


class LearningCheckpointState(TypedDict, total=False):
    question: str
    answer: str


def ask_learner(state: LearningCheckpointState) -> LearningCheckpointState:
    answer = interrupt({
        "type": "learner_question",
        "question": state["question"],
    })

    return {
        **state,
        "answer": answer,
    }


def build_test_graph(checkpointer):
    graph = StateGraph(LearningCheckpointState)

    graph.add_node("ask_learner", ask_learner)
    graph.add_edge(START, "ask_learner")

    return graph.compile(checkpointer=checkpointer)


def test_postgres_checkpoint_survives_reconnection():
    # A unique thread avoids collisions with previous test runs.
    thread_id = f"postgres-persistence-{uuid4()}"
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    # --------------------------------------------------------
    # Phase 1: Start the workflow and pause at interrupt().
    # --------------------------------------------------------

    with open_checkpointer() as checkpointer:
        app = build_test_graph(checkpointer)

        app.invoke(
            {
                "question": "What is the purpose of BKT?",
            },
            config=config,
        )

        snapshot = app.get_state(config)

        assert snapshot.next, (
            "The workflow should be paused at the learner question."
        )

        assert snapshot.tasks, (
            "No pending task was found in the checkpoint."
        )

    # The checkpointer context is now closed.

    # --------------------------------------------------------
    # Phase 2: Reopen the database connection and resume.
    # --------------------------------------------------------

    with open_checkpointer() as checkpointer:
        app = build_test_graph(checkpointer)

        snapshot = app.get_state(config)

        assert snapshot.next, (
            "The pending workflow was not recovered from PostgreSQL."
        )

        result = app.invoke(
            Command(resume="Bayesian Knowledge Tracing"),
            config=config,
        )

        assert result["answer"] == "Bayesian Knowledge Tracing"

        final_snapshot = app.get_state(config)

        assert not final_snapshot.next, (
            "The workflow should be completed after the answer."
        )