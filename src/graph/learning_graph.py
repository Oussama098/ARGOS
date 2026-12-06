
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from state.learning_state import LearningState

from agents.planner_agent import PlannerAgent
from agents.tutor_agent import TutorAgent
from agents.recommender_agent import RecommenderAgent
from agents.evaluator_agent import EvaluatorAgent

from learner_model.learner_context_sync import LearnerContextSync


class LearningGraph:
    def __init__(self, llm, graph_retriever=None):
        self.planner = PlannerAgent(llm)
        self.tutor = TutorAgent(llm)
        self.recommender = RecommenderAgent(llm)
        self.evaluator = EvaluatorAgent(
            llm,
            graph_retriever=graph_retriever,
        )

        self.context_sync = LearnerContextSync()

    # ==========================================================
    # BUILD GRAPH
    # ==========================================================

    def build(self, checkpointer=None):

        graph = StateGraph(LearningState)

        # ======================================================
        # NODES
        # ======================================================

        graph.add_node(
            "planner",
            self.planner.run
        )

        graph.add_node(
            "tutor",
            self.tutor.run
        )

        graph.add_node(
            "recommender",
            self.recommender.run
        )

        graph.add_node(
            "learner_interaction",
            self.learner_interaction
        )

        graph.add_node(
            "evaluator",
            self.evaluator.run
        )

        graph.add_node(
            "sync_learner_context",
            self.sync_learner_context
        )

        # ======================================================
        # INITIAL WORKFLOW
        # ======================================================

        graph.add_edge(
            START,
            "planner"
        )

        graph.add_edge(
            "planner",
            "tutor"
        )

        graph.add_edge(
            "tutor",
            "recommender"
        )

        graph.add_edge(
            "recommender",
            "learner_interaction"
        )

        graph.add_edge(
            "learner_interaction",
            "evaluator"
        )

        # ======================================================
        # ADAPTIVE ROUTING
        # ======================================================

        graph.add_conditional_edges(
            "evaluator",
            self.route_after_evaluation,
            {
                "sync_learner_context": "sync_learner_context",
                "learner_interaction": "learner_interaction",
                "end": END
            }
        )

        # ======================================================
        # CONTEXT SYNCHRONIZATION → PLANNER
        # ======================================================

        graph.add_edge(
            "sync_learner_context",
            "planner"
        )

        # ======================================================
        # CHECKPOINT
        # ======================================================

        # Use the supplied checkpointer when available.
        # Otherwise, keep MemorySaver for existing tests.
        if checkpointer is None:
            checkpointer = MemorySaver()

        return graph.compile(
            checkpointer=checkpointer
        )

    # ==========================================================
    # LEARNER INTERACTION
    # ==========================================================

    def learner_interaction(
        self,
        state: LearningState
    ) -> LearningState:

        # ======================================================
        # CURRENT QUESTION
        # ======================================================

        question = state.get(
            "current_question"
        )

        if not question:

            explanation = state.get(
                "explanation",
                {}
            )

            tutor_response = explanation.get(
                "response",
                {}
            )

            question = tutor_response.get(
                "learning_check_question"
            )

            # Fallback for older Tutor structure
            if not question:

                question = explanation.get(
                    "learning_check_question"
                )

        # ======================================================
        # QUESTION VALIDATION
        # ======================================================

        if not question:

            print("\n" + "=" * 70)
            print("LEARNER INTERACTION ERROR")
            print("=" * 70)

            print(
                "No learning check question was found "
                "in the Tutor output."
            )

            print("\nLearningState:")
            print(state)

            print("=" * 70)

            return {
                **state,
                "error": (
                    "Learner interaction could not find "
                    "the learning check question generated "
                    "by the Tutor Agent."
                ),
                "next_step": "end"
            }

        # ======================================================
        # DISPLAY QUESTION
        # ======================================================

        print("\n" + "-" * 70)
        print("LEARNER INTERACTION")
        print("-" * 70)

        print("Current question:")
        print(question)

        print("-" * 70)

        # ======================================================
        # PAUSE GRAPH
        # ======================================================

        interrupt_payload = {
            "type": "learner_question",
            "question": question,
            "question_format": state.get("question_format", "open"),
            "options": state.get("current_options") or []
        }

        # Quiz mode: expose all N questions (without the answer key).
        quiz = state.get("current_quiz") or []
        if quiz:
            interrupt_payload["quiz"] = quiz

        learner_answer = interrupt(interrupt_payload)

        # ======================================================
        # DISPLAY ANSWER
        # ======================================================

        print(
            "Learner answer received:"
        )

        print(
            learner_answer
        )
        print("Question being evaluated:")
        print(question)
        print("Learner answer:")
        print(learner_answer)

        return {
            **state,
            "evaluated_question": question,
            "learner_answer": learner_answer,
            "next_step": None,
            "error": None
        }

    # ==========================================================
    # SYNCHRONIZE LEARNER CONTEXT
    # ==========================================================

    def sync_learner_context(
        self,
        state: LearningState
    ) -> LearningState:

        learner_state = state.get(
            "learner_state",
            {}
        )

        graph_context = state.get(
            "graph_context",
            {}
        )

        updated_graph_context = (
            self.context_sync.sync(
                learner_state,
                graph_context
            )
        )

        print()
        print("=" * 70)
        print("LEARNER CONTEXT SYNCHRONIZATION")
        print("=" * 70)

        concepts = learner_state.get(
            "concepts",
            {}
        )

        if not concepts:

            print(
                "No runtime learner concepts "
                "available for synchronization."
            )

        else:

            for concept_id, concept_state in concepts.items():

                print(
                    f"{concept_id}: "
                    f"{concept_state.get('mastery')}"
                )

        # ======================================================
        # SHOW UPDATED GRAPH CONTEXT
        # ======================================================

        updated_concepts = (
            updated_graph_context.get(
                "weak_concepts",
                []
            )
        )

        print()
        print(
            "Updated GraphRAG context:"
        )

        for concept in updated_concepts:

            if not isinstance(
                concept,
                dict
            ):
                continue

            print(
                f"{concept.get('concept_id')}: "
                f"{concept.get('mastery')}"
            )

        print("=" * 70)

        return {
            **state,
            "graph_context": updated_graph_context,
            "weak_concepts": updated_graph_context.get(
                "weak_concepts",
                state.get("weak_concepts", [])
            ),
            "next_step": None
        }

    # ==========================================================
    # ROUTER AFTER EVALUATION
    # ==========================================================

    def route_after_evaluation(
        self,
        state: LearningState
    ):

        next_step = state.get(
            "next_step"
        )

        cycle = state.get(
            "cycle",
            0
        )

        try:
            cycle = int(cycle)

        except (TypeError, ValueError):
            cycle = 0

        print("\n" + "=" * 70)
        print("LANGGRAPH ROUTER")
        print("=" * 70)

        print(
            "next_step from state:"
        )

        print(
            next_step
        )

        print(
            "Completed adaptive cycles:"
        )

        print(
            cycle
        )

        # ======================================================
        # CONTINUE
        # ======================================================

        if next_step == "continue":

            print(
                "Routing decision:"
            )

            print(
                "Evaluator → Sync Learner Context"
            )

            print(
                "Starting another adaptive learning cycle..."
            )

            return "sync_learner_context"

        # ======================================================
        # END
        # ======================================================

        if next_step == "end":

            print(
                "Routing decision:"
            )

            print(
                "Evaluator → END"
            )

            return "end"

        # ======================================================
        # NO USABLE ANSWER YET: ASK THE LEARNER AGAIN
        # ======================================================

        if next_step == "ask_learner":

            print(
                "Routing decision: Evaluator → Learner interaction"
            )

            return "learner_interaction"

        # ======================================================
        # INVALID ROUTING VALUE: END SAFELY
        #
        # An unexpected value must not crash the workflow.
        # The session is closed and the anomaly is logged.
        # ======================================================

        print(
            "Routing decision: Evaluator → END "
            f"(unexpected next_step={next_step!r})"
        )

        return "end"