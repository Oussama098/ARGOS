
from typing import TypedDict, Any, Optional


class LearningState(TypedDict, total=False):

    # ============================================================
    # LEARNER INFORMATION
    # ============================================================

    student_id: str

    # Learning session identifier (also the LangGraph thread_id).
    # Used as part of the idempotency key of BKT updates.
    session_id: str

    learner_state: dict[str, Any]

    learner_answer: str

    # ============================================================
    # GRAPHRAG INFORMATION
    # ============================================================

    weak_concepts: list[dict[str, Any]]

    graph_context: dict[str, Any]

    # ============================================================
    # PLANNER
    # ============================================================

    learning_goal: str

    plan: dict[str, Any]

    # ============================================================
    # TUTOR
    # ============================================================

    explanation: dict[str, Any]

    # ============================================================
    # RECOMMENDER
    # ============================================================

    recommendations: list[dict[str, Any]]
    recommended_courses: list[dict[str, Any]]
    recommended_resources: list[dict[str, Any]]

    # ============================================================
    # EVALUATOR
    # ============================================================

    evaluation: dict[str, Any]

    # ============================================================
    # LLM
    # ============================================================

    system_prompt: str

    user_prompt: str

    final_response: str

   
    # ============================================================
    # ADAPTIVE LEARNING
    # ============================================================

    # Number of completed learning cycles
    cycle: int

    # Concept explicitly targeted by the current Tutor question.
    # Must be refreshed for each new learning cycle.
    current_concept_id: str

    # Single concept selected once at session start and kept for every
    # cycle of the session. Other weak concepts may be recommended, but
    # they never become the priority of this session.
    session_priority_concept_id: str
    session_priority_concept: str
    session_priority_selected_cycle: int
    session_priority_mastery_at_selection: float
    session_priority_selection_reason: str

    # Problem currently selected for the learner
    current_problem_id: str

    # Question currently asked by the Tutor
    current_question: str

    # Exact question associated with the submitted learner answer
    evaluated_question: str

    # Question format: "mcq" (multiple choice) or "open"
    question_format: str

    # Language requested for learner-facing text ("fr", "en", "zh").
    response_language: str

    # Normalized questions already asked in the current session.
    previous_questions: list[str]

    # MCQ options of the current question: [{"key": "A", "text": ...}]
    current_options: list[dict[str, Any]]

    # MCQ answer key (server side only, never returned by the API):
    # {"correct_option": "B", "option_explanations": {"A": ..., ...}}
    current_answer_key: dict[str, Any]

    # ============================================================
    # WORKFLOW CONTROL
    # ============================================================
    next_step: Optional[str]
    error: str | None
    # ============================================================
    # QUIZ / EXCEPTION STATE
    # ============================================================
    quiz_size: int
    current_quiz: list[dict[str, Any]]
    concept_stats: dict[str, Any]
    quarantined_concepts: list[Any]
    exception_flags: list[dict[str, Any]]
    remediation_mode: str | None
    prerequisite_suggestions: list[dict[str, Any]]

    # Global success rate of each completed quiz (rolling window use)
    quiz_history: list[float]

    # Parent concept chosen for backtracking (case 4 fallback)
    backtrack_concept: dict[str, Any]

    next_step: Optional[str]

    error: str | None
