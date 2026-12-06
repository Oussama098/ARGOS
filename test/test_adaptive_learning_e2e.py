
from pathlib import Path
import os
import sys
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

import pytest
from langgraph.types import Command

from llm.openrouter_client import OpenRouterClient
from graph.learning_graph import LearningGraph
from state.learning_state import LearningState
from student_simulator import StudentSimulator
from retrieval.graphrag_retriever import GraphRAGRetriever
from retrieval.context_builder import GraphRAGContextBuilder
from services.translation_service import TranslationService
from persistence.checkpoints_store import open_checkpointer


STUDENT_ID = "U_1005897"

MASTERY_THRESHOLD = 0.70
PROBLEMS_PER_CONCEPT = 3

MAX_RECOMMENDATIONS = 3
MAX_COURSE_RECOMMENDATIONS = 2
MAX_RESOURCE_RECOMMENDATIONS = 3

ALLOWED_EVALUATION_LABELS = {
    "correct",
    "partially_correct",
    "incorrect",
}


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def postgres_checkpointer():
    """Open one PostgreSQL checkpointer for this test module."""
    with open_checkpointer() as checkpointer:
        yield checkpointer


# ============================================================
# STATE HELPERS
# ============================================================

def get_priority_concepts(state: LearningState) -> list:
    return (state.get("plan") or {}).get("priority_concepts", [])


def get_mastery_probability(state: LearningState):
    """Get the most recent BKT mastery value exposed by the state."""
    learner_state = state.get("learner_state") or {}

    last_update = learner_state.get("last_bkt_update") or {}
    value = last_update.get("mastery_after")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    concepts = learner_state.get("concepts") or {}

    if isinstance(concepts, dict):
        for concept_state in concepts.values():
            if not isinstance(concept_state, dict):
                continue

            for key in ("mastery", "mastery_probability", "p_mastery"):
                value = concept_state.get(key)

                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ):
                    return float(value)

    for key in ("mastery_probability", "mastery", "p_mastery"):
        value = learner_state.get(key)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)

    return None


def get_context_mastery(
    weak_concepts: list,
    concept_id: str,
) -> float | None:
    """Retrieve initial mastery for the specified GraphRAG concept."""
    for concept in weak_concepts:
        if not isinstance(concept, dict):
            continue

        if str(concept.get("concept_id")) != str(concept_id):
            continue

        value = concept.get(
            "mastery",
            concept.get("mastery_probability"),
        )

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)

    return None


def get_problem_id(problem: dict):
    return (
        problem.get("problem_id")
        or problem.get("id")
        or problem.get("problemId")
    )


def normalize_id(value) -> str | None:
    """Normalize an ID from a string, number, or dictionary."""
    if isinstance(value, dict):
        value = get_problem_id(value)

    if value is None:
        return None

    normalized = str(value).strip()
    return normalized or None


def get_display_title(item):
    if not isinstance(item, dict):
        return None

    for key in (
        "title_original",
        "title_fr",
        "title_en",
        "title",
        "problem_title",
        "resource_title",
        "course_title",
        "name",
    ):
        value = item.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def get_current_concept_id(
    state: LearningState,
    cycle: int,
) -> str:
    """Require the Tutor to expose the actual concept ID for this interaction."""
    concept_id = state.get("current_concept_id")

    assert isinstance(concept_id, str) and concept_id.strip(), (
        f"Cycle {cycle}: Tutor did not expose a valid current_concept_id. "
        "BKT tracking cannot be verified."
    )

    return concept_id.strip()


# ============================================================
# PLANNER VALIDATION
# ============================================================

def validate_planner(state: LearningState, cycle: int) -> None:
    plan = state.get("plan")

    assert isinstance(plan, dict), (
        f"Cycle {cycle}: plan must be a dictionary; received {plan!r}."
    )

    priority_concepts = plan.get("priority_concepts", [])
    selected_problems = plan.get("selected_problems", [])

    assert isinstance(priority_concepts, list), (
        f"Cycle {cycle}: priority_concepts must be a list."
    )

    assert priority_concepts, (
        f"Cycle {cycle}: Planner selected no priority concepts."
    )

    assert isinstance(selected_problems, list), (
        f"Cycle {cycle}: selected_problems must be a list."
    )

    selected_ids = [
        normalized_id
        for item in selected_problems
        if (normalized_id := normalize_id(item)) is not None
    ]

    assert selected_ids, (
        f"Cycle {cycle}: Planner selected no valid problem IDs. "
        f"selected_problems={selected_problems!r}"
    )

    assert len(selected_ids) == len(set(selected_ids)), (
        f"Cycle {cycle}: Planner returned duplicate problem IDs: "
        f"{selected_ids!r}"
    )

    print(f"\n[Cycle {cycle}] PLANNER")
    print("Priority concepts:", priority_concepts)
    print("Selected problem IDs:", selected_ids)


# ============================================================
# TUTOR VALIDATION
# ============================================================

def validate_tutor(state: LearningState, cycle: int) -> None:
    explanation = state.get("explanation")
    current_question = state.get("current_question")

    assert isinstance(explanation, (str, dict)), (
        f"Cycle {cycle}: Tutor explanation is missing or invalid."
    )

    if isinstance(explanation, str):
        assert explanation.strip(), (
            f"Cycle {cycle}: Tutor explanation is empty."
        )
    else:
        assert explanation, (
            f"Cycle {cycle}: Tutor explanation dictionary is empty."
        )

    assert isinstance(current_question, str), (
        f"Cycle {cycle}: current_question must be a string; "
        f"received {current_question!r}."
    )

    assert current_question.strip(), (
        f"Cycle {cycle}: Tutor question is empty."
    )

    concept_id = get_current_concept_id(state, cycle)

    print(f"\n[Cycle {cycle}] TUTOR")
    print("Current concept ID:", concept_id)
    print("Question:", current_question)


# ============================================================
# EXERCISE RECOMMENDATIONS
# ============================================================

def validate_recommendations(
    state: LearningState,
    cycle: int,
) -> None:
    recommendations = state.get("recommendations")

    assert isinstance(recommendations, list), (
        f"Cycle {cycle}: recommendations must be a list; "
        f"received {recommendations!r}."
    )

    assert len(recommendations) <= MAX_RECOMMENDATIONS, (
        f"Cycle {cycle}: expected at most {MAX_RECOMMENDATIONS} "
        f"exercise recommendations; received {len(recommendations)}."
    )

    plan = state.get("plan") or {}
    selected_problems = plan.get("selected_problems", [])

    selected_ids = {
        normalized_id
        for item in selected_problems
        if (normalized_id := normalize_id(item)) is not None
    }

    assert selected_ids, (
        f"Cycle {cycle}: cannot validate recommendations because "
        "the Planner has no valid selected problem IDs."
    )

    print(f"\n[Cycle {cycle}] EXERCISE RECOMMENDATIONS")

    recommended_ids = set()

    for recommendation in recommendations:
        assert isinstance(recommendation, dict), (
            f"Cycle {cycle}: recommendation must be a dictionary; "
            f"received {recommendation!r}."
        )

        problem_id = normalize_id(recommendation)

        assert problem_id, (
            f"Cycle {cycle}: recommendation has no problem ID: "
            f"{recommendation!r}"
        )

        assert problem_id in selected_ids, (
            f"Cycle {cycle}: recommended problem {problem_id!r} "
            f"was not selected by the Planner. "
            f"Selected IDs: {sorted(selected_ids)}"
        )

        assert problem_id not in recommended_ids, (
            f"Cycle {cycle}: duplicate exercise recommendation "
            f"for problem {problem_id!r}."
        )

        recommended_ids.add(problem_id)

        title = get_display_title(recommendation)
        print(f"- {problem_id}: {title or '(title not provided)'}")


# ============================================================
# COURSE AND RESOURCE RECOMMENDATIONS
# ============================================================

def validate_recommended_courses_and_resources(
    state: LearningState,
    cycle: int,
) -> None:
    courses = state.get("recommended_courses")
    resources = state.get("recommended_resources")

    assert isinstance(courses, list), (
        f"Cycle {cycle}: recommended_courses must be a list. "
        "Check LearningState and RecommenderAgent."
    )

    assert isinstance(resources, list), (
        f"Cycle {cycle}: recommended_resources must be a list. "
        "Check LearningState and RecommenderAgent."
    )

    assert len(courses) <= MAX_COURSE_RECOMMENDATIONS, (
        f"Cycle {cycle}: expected at most "
        f"{MAX_COURSE_RECOMMENDATIONS} courses; received {len(courses)}."
    )

    assert len(resources) <= MAX_RESOURCE_RECOMMENDATIONS, (
        f"Cycle {cycle}: expected at most "
        f"{MAX_RESOURCE_RECOMMENDATIONS} resources; "
        f"received {len(resources)}."
    )

    print(f"\n[Cycle {cycle}] COURSE RECOMMENDATIONS")

    for course in courses:
        assert isinstance(course, dict), (
            f"Invalid course recommendation: {course!r}"
        )

        course_id = course.get("course_id")
        title = get_display_title(course)

        assert course_id, (
            f"Course recommendation has no course_id: {course!r}"
        )

        assert title, (
            f"Course recommendation has no usable title: {course!r}"
        )

        print(f"- {course_id}: {title}")

    print(f"\n[Cycle {cycle}] RESOURCE RECOMMENDATIONS")

    for resource in resources:
        assert isinstance(resource, dict), (
            f"Invalid resource recommendation: {resource!r}"
        )

        resource_id = resource.get("resource_id")
        title = get_display_title(resource)

        assert resource_id, (
            f"Resource recommendation has no resource_id: {resource!r}"
        )

        assert title, (
            f"Resource recommendation has no usable title: {resource!r}"
        )

        print(f"- {resource_id}: {title}")


# ============================================================
# EVALUATOR VALIDATION
# ============================================================

def validate_evaluator(
    state: LearningState,
    cycle: int,
) -> str:
    evaluation = state.get("evaluation")

    assert isinstance(evaluation, dict), (
        f"Cycle {cycle}: evaluation must be a dictionary; "
        f"received {evaluation!r}."
    )

    label = (
        evaluation.get("label")
        or evaluation.get("result")
        or evaluation.get("status")
    )

    assert isinstance(label, str) and label.strip(), (
        f"Cycle {cycle}: evaluation has no valid result label: "
        f"{evaluation!r}"
    )

    label = label.strip().lower()

    assert label in ALLOWED_EVALUATION_LABELS, (
        f"Cycle {cycle}: unexpected evaluation label {label!r}. "
        f"Expected one of {sorted(ALLOWED_EVALUATION_LABELS)}."
    )

    print(f"\n[Cycle {cycle}] EVALUATOR")
    print("Evaluation:", label)

    return label


# ============================================================
# BKT VALIDATION
# ============================================================

def validate_bkt_and_persistence(
    state: LearningState,
    cycle: int,
) -> float:
    """
    Validate the exposed BKT update and any explicit persistence status.

    The exact persistence flag location depends on the implementation.
    This function checks the flag when the workflow exposes it.
    """
    learner_state = state.get("learner_state")

    assert isinstance(learner_state, dict), (
        f"Cycle {cycle}: learner_state must be a dictionary; "
        f"received {learner_state!r}."
    )

    print(f"\n[Cycle {cycle}] LEARNER STATE")
    print("Keys:", list(learner_state.keys()))

    last_update = learner_state.get("last_bkt_update")

    assert isinstance(last_update, dict), (
        f"Cycle {cycle}: last_bkt_update is missing. "
        "Cannot verify that the BKT update was exposed."
    )

    mastery = last_update.get("mastery_after")

    assert isinstance(mastery, (int, float)) and not isinstance(
        mastery, bool
    ), (
        f"Cycle {cycle}: last_bkt_update.mastery_after is missing "
        f"or invalid: {mastery!r}."
    )

    mastery = float(mastery)

    assert 0.0 <= mastery <= 1.0, (
        f"Cycle {cycle}: mastery_after must be between 0 and 1; "
        f"received {mastery}."
    )

    # Do not assume the persistence flag lives inside learner_state.
    if "neo4j_persisted" in learner_state:
        assert learner_state["neo4j_persisted"] is True, (
            f"Cycle {cycle}: Neo4j persistence failed."
        )

    if "neo4j_persisted" in state:
        assert state["neo4j_persisted"] is True, (
            f"Cycle {cycle}: Neo4j persistence failed."
        )

    print("Mastery after update:", mastery)

    if "neo4j_persisted" in learner_state:
        print("Neo4j persistence:", learner_state["neo4j_persisted"])
    elif "neo4j_persisted" in state:
        print("Neo4j persistence:", state["neo4j_persisted"])
    else:
        print(
            "Neo4j persistence flag is not exposed in the returned state. "
            "BKT values alone do not prove database persistence."
        )

    return mastery


# ============================================================
# STUDENT SIMULATOR
# ============================================================

def get_resume_value(
    simulator,
    profile: str,
    question: str,
):
    """
    Find a supported StudentSimulator answer method.

    Prefer replacing this compatibility helper with the exact method
    defined in src/student_simulator.py once its signature is confirmed.
    """
    method_names = (
        "answer_question",
        "generate_answer",
        "answer",
        "respond",
    )

    last_type_error = None

    for method_name in method_names:
        method = getattr(simulator, method_name, None)

        if not callable(method):
            continue

        call_variants = (
            lambda: method(profile=profile, question=question),
            lambda: method(question=question, profile=profile),
            lambda: method(question, profile),
        )

        for call in call_variants:
            try:
                return call()
            except TypeError as exc:
                last_type_error = exc

    message = (
        "No compatible answer method found in StudentSimulator. "
        "Check src/student_simulator.py and update get_resume_value() "
        "to match the actual method name and signature."
    )

    if last_type_error:
        message += f" Last TypeError: {last_type_error}"

    raise AttributeError(message)


def normalize_answer(answer) -> str:
    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    if isinstance(answer, dict):
        for key in (
            "answer",
            "learner_answer",
            "response",
            "content",
        ):
            value = answer.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

    raise TypeError(
        "StudentSimulator returned an unsupported answer: "
        f"{answer!r}"
    )


# ============================================================
# GRAPH RESULT VALIDATION
# ============================================================

def assert_no_graph_error(state: dict, stage: str) -> None:
    assert isinstance(state, dict), (
        f"{stage}: graph did not return a state dictionary."
    )

    error = state.get("error")

    if error:
        pytest.fail(f"Graph returned an error during {stage}: {error}")


# ============================================================
# END-TO-END TEST
# ============================================================

def test_real_adaptive_learning_loop(postgres_checkpointer):
    """
    Validate the adaptive-learning workflow end to end.

    GraphRAG -> Planner -> Tutor -> Recommender
             -> Learner interaction -> Evaluator -> BKT/persistence.

    This test validates software execution, not scientific learning gains.
    """
    llm = OpenRouterClient()
    simulator = StudentSimulator(llm=llm)

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    assert uri and username and password, (
        "Missing Neo4j configuration. Check NEO4J_URI, "
        "NEO4J_USERNAME and NEO4J_PASSWORD."
    )

    retriever = GraphRAGRetriever(
        uri=uri,
        username=username,
        password=password,
    )

    try:
        # ----------------------------------------------------
        # 1. Retrieve GraphRAG context
        # ----------------------------------------------------
        graph_context_raw = retriever.retrieve(
            student_id=STUDENT_ID,
            mastery_threshold=MASTERY_THRESHOLD,
            problems_per_concept=PROBLEMS_PER_CONCEPT,
            courses_per_concept=MAX_COURSE_RECOMMENDATIONS,
            resources_per_course=MAX_RESOURCE_RECOMMENDATIONS,
        )

        assert graph_context_raw, (
            f"No GraphRAG results found for student {STUDENT_ID}. "
            "Check Neo4j learner states and the mastery threshold."
        )

        # ----------------------------------------------------
        # 2. Translate and build context
        # ----------------------------------------------------
        translation_service = TranslationService()

        context_builder = GraphRAGContextBuilder(
            translator=translation_service
        )

        graph_context = context_builder.build(graph_context_raw)

        assert isinstance(graph_context, dict), (
            "GraphRAGContextBuilder must return a dictionary."
        )

        weak_concepts = graph_context.get("weak_concepts", [])

        assert isinstance(weak_concepts, list) and weak_concepts, (
            "GraphRAG context contains no weak concepts."
        )

        print("\n========== GRAPHRAG RAW TITLES ==========")

        for context in graph_context_raw:
            print("Concept:", context.get("weak_concept"))

            for problem in context.get("problems") or []:
                print({
                    "problem_id": problem.get("problem_id"),
                    "title": problem.get("title"),
                    "exercise_id": problem.get("exercise_id"),
                })

        print("\n========== GRAPHRAG BUILT TITLES ==========")

        for concept in weak_concepts:
            print("Concept:", concept.get("concept"))
            print("Concept ID:", concept.get("concept_id"))

            for problem in concept.get("problems") or []:
                print({
                    "problem_id": problem.get("problem_id"),
                    "title": problem.get("title"),
                    "title_original": problem.get("title_original"),
                    "problem_title": problem.get("problem_title"),
                    "exercise_id": problem.get("exercise_id"),
                })

        print("\n========== GRAPHRAG CONTEXT ==========")
        print("Student:", graph_context.get("student_id"))
        print("Weak concepts:", len(weak_concepts))

        for index, concept in enumerate(weak_concepts, start=1):
            if not isinstance(concept, dict):
                print(f"Concept {index}: unexpected value {concept!r}")
                continue

            problem_ids = [
                normalized_id
                for problem in (concept.get("problems") or [])
                if isinstance(problem, dict)
                and (normalized_id := normalize_id(problem)) is not None
            ]

            print(
                f"Concept {index}: "
                f"id={concept.get('concept_id')!r}, "
                f"name={concept.get('concept')!r}, "
                f"problem_ids={problem_ids}"
            )

        # ----------------------------------------------------
        # 3. Compile graph
        # ----------------------------------------------------
        thread_id = f"e2e-{uuid4()}"

        config = {
            "configurable": {
                "thread_id": thread_id,
            }
        }

        learning_graph = LearningGraph(llm=llm)
        app = learning_graph.build(checkpointer=postgres_checkpointer)

        initial_state: LearningState = {
            "student_id": STUDENT_ID,
            "learner_state": {},
            "learner_answer": "",
            "weak_concepts": weak_concepts,
            "graph_context": graph_context,
            "learning_goal": "Improve mastery of the weakest concept",
            "recommendations": [],
            "recommended_courses": [],
            "recommended_resources": [],
            "cycle": 1,
            "error": None,
        }

        # ----------------------------------------------------
        # 4. First invocation: first interaction
        # ----------------------------------------------------
        print("\n========== INITIAL INVOCATION ==========")

        first_result = app.invoke(initial_state, config=config)

        assert_no_graph_error(first_result, "initial invocation")

        validate_planner(first_result, cycle=1)
        validate_tutor(first_result, cycle=1)
        validate_recommendations(first_result, cycle=1)
        validate_recommended_courses_and_resources(first_result, cycle=1)

        first_question = first_result["current_question"]
        first_concept_id = get_current_concept_id(first_result, cycle=1)

        first_mastery = get_context_mastery(
            weak_concepts,
            first_concept_id,
        )

        if first_mastery is not None:
            assert 0.0 <= first_mastery <= 1.0, (
                f"Initial mastery for {first_concept_id!r} "
                f"is outside [0, 1]: {first_mastery}"
            )

        print("Cycle 1 target concept:", first_concept_id)
        print("Initial mastery for target:", first_mastery)

        # ----------------------------------------------------
        # 5. Resume with weak-profile answer
        # ----------------------------------------------------
        weak_answer = normalize_answer(
            get_resume_value(
                simulator,
                profile="weak",
                question=first_question,
            )
        )

        print("\n========== CYCLE 1: WEAK ANSWER ==========")
        print("Learner answer:", weak_answer)

        second_result = app.invoke(
            Command(resume=weak_answer),
            config=config,
        )

        assert_no_graph_error(second_result, "resume after weak answer")

        first_evaluation = validate_evaluator(second_result, cycle=1)
        first_updated_mastery = validate_bkt_and_persistence(
            second_result,
            cycle=1,
        )

        # Note: second_result may already contain the next Tutor interaction.
        # Its current_concept_id can therefore refer to cycle 2, not cycle 1.
        # The BKT update for cycle 1 is validated above independently.

        # ----------------------------------------------------
        # 6. Validate the second interaction
        # ----------------------------------------------------
        second_question = second_result.get("current_question")

        if not isinstance(second_question, str) or not second_question.strip():
            pytest.fail(
                "The graph did not expose a second question after the "
                "first answer. Inspect graph routing and context synchronization."
            )

        validate_planner(second_result, cycle=2)
        validate_tutor(second_result, cycle=2)
        validate_recommendations(second_result, cycle=2)
        validate_recommended_courses_and_resources(second_result, cycle=2)

        second_concept_id = get_current_concept_id(second_result, cycle=2)

        second_initial_mastery = get_context_mastery(
            second_result.get("weak_concepts", weak_concepts),
            second_concept_id,
        )

        print("Cycle 2 target concept:", second_concept_id)
        print("Cycle 2 target mastery:", second_initial_mastery)

        # ----------------------------------------------------
        # 7. Resume with mastered-profile answer
        # ----------------------------------------------------
        mastered_answer = normalize_answer(
            get_resume_value(
                simulator,
                profile="mastered",
                question=second_question,
            )
        )

        print("\n========== CYCLE 2: MASTERED ANSWER ==========")
        print("Learner answer:", mastered_answer)

        third_result = app.invoke(
            Command(resume=mastered_answer),
            config=config,
        )

        assert_no_graph_error(
            third_result,
            "resume after mastered-profile answer",
        )

        second_evaluation = validate_evaluator(third_result, cycle=2)
        second_updated_mastery = validate_bkt_and_persistence(
            third_result,
            cycle=2,
        )

        # ----------------------------------------------------
        # 8. Summary
        # ----------------------------------------------------
        print("\n========== E2E SUMMARY ==========")
        print("Student ID:", STUDENT_ID)
        print("Cycle 1 target concept:", first_concept_id)
        print("Cycle 2 target concept:", second_concept_id)
        print("Cycle 1 evaluation:", first_evaluation)
        print("Cycle 2 evaluation:", second_evaluation)
        print("Initial mastery, cycle 1 target:", first_mastery)
        print("BKT mastery after cycle 1:", first_updated_mastery)
        print("Initial mastery, cycle 2 target:", second_initial_mastery)
        print("BKT mastery after cycle 2:", second_updated_mastery)

        if first_mastery is not None:
            print(
                "Cycle 1 mastery delta:",
                round(first_updated_mastery - first_mastery, 6),
            )

        if second_initial_mastery is not None:
            print(
                "Cycle 2 mastery delta:",
                round(second_updated_mastery - second_initial_mastery, 6),
            )

        print(
            "\nE2E workflow completed. This validates software execution "
            "and the assertions above, not a scientific claim about "
            "learning gains."
        )

    finally:
        close_method = getattr(retriever, "close", None)
        if callable(close_method):
            close_method()
