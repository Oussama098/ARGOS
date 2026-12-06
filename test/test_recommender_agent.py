
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT_DIR / "src"))
from agents.recommender_agent import RecommenderAgent


class FakeLLM:
    def generate(self, system_prompt, user_prompt):
        return {
            "recommendations": [
                {
                    "problem_id": "P_123",
                    "problem_title": "Exercise title",
                    "associated_concept": "Test concept",
                    "reason": "Practise the weak concept.",
                }
            ]
        }


def test_recommender_returns_exercises_courses_and_resources():
    agent = RecommenderAgent(llm=FakeLLM())

    state = {
        "graph_context": {
            "weak_concepts": [
                {
                    "concept_id": "K_TEST",
                    "concept": "Test concept",
                    "concept_fr": "Concept de test",
                    "concept_en": "Test concept",
                    "problems": [
                        {
                            "problem_id": "P_123",
                            "exercise_id": "E_123",
                            "title": "Exercise title",
                            "content": "Exercise content",
                        }
                    ],
                    "courses": [
                        {
                            "course_id": "C_123",
                            "title": "Course title",
                            "title_fr": "Titre du cours",
                            "title_en": "Course title",
                        }
                    ],
                    "resources": [
                        {
                            "resource_id": "R_123",
                            "course_id": "C_123",
                            "title": "Video title",
                            "title_fr": "Titre de la vidéo",
                            "title_en": "Video title",
                        }
                    ],
                }
            ]
        },
        "plan": {
            "selected_problems": ["P_123"],
            "learning_goal": "Practise the target concept",
            "priority_concepts": ["K_TEST"],
        },
    }

    result = agent.run(state)

    assert result["error"] is None

    assert len(result["recommendations"]) == 1
    assert result["recommendations"][0]["problem_id"] == "P_123"

    assert len(result["recommended_courses"]) == 1
    assert result["recommended_courses"][0]["course_id"] == "C_123"

    assert len(result["recommended_resources"]) == 1
    assert result["recommended_resources"][0]["resource_id"] == "R_123"

    assert result["recommended_courses"][0]["title_fr"] == "Titre du cours"
    assert result["recommended_resources"][0]["title_en"] == "Video title"

    print("Recommender test passed.")
    print("Result:", result)

def test_recommender_does_not_recommend_problem_not_selected_by_planner():
    agent = RecommenderAgent(llm=FakeLLM())

    state = {
        "graph_context": {
            "weak_concepts": [
                {
                    "concept_id": "K_TEST",
                    "concept": "Test concept",
                    "concept_fr": "Concept de test",
                    "concept_en": "Test concept",
                    "problems": [
                        {
                            "problem_id": "P_123",
                            "title": "Exercise title",
                            "content": "Exercise content",
                        }
                    ],
                    "courses": [],
                    "resources": [],
                }
            ]
        },
        "plan": {
            # Le Planner sélectionne un ID absent de GraphRAG.
            "selected_problems": ["P_UNKNOWN"],
        },
    }

    result = agent.run(state)

    # Aucun exercice ne doit être recommandé.
    assert result["recommendations"] == []

    # Le Recommender doit signaler l'absence de candidat valide.
    assert result["error"] is not None

    # Les cours et ressources restent des listes valides.
    assert isinstance(result["recommended_courses"], list)
    assert isinstance(result["recommended_resources"], list)
    


def test_recommender_preserves_state():
    agent = RecommenderAgent(llm=FakeLLM())

    state = {
        "session_id": "SESSION_TEST",
        "student_id": "U_TEST",
        "custom_field": "must_be_preserved",
        "graph_context": {
            "weak_concepts": [
                {
                    "concept_id": "K_TEST",
                    "concept": "Test concept",
                    "concept_fr": "Concept de test",
                    "concept_en": "Test concept",
                    "problems": [
                        {
                            "problem_id": "P_123",
                            "title": "Exercise title",
                            "content": "Exercise content",
                        }
                    ],
                    "courses": [],
                    "resources": [],
                }
            ]
        },
        "plan": {
            "selected_problems": ["P_123"],
            "learning_goal": "Practise the target concept",
            "priority_concepts": ["K_TEST"],
        },
    }

    result = agent.run(state)

    # Les champs préexistants de l'état doivent être conservés.
    assert result["session_id"] == "SESSION_TEST"
    assert result["student_id"] == "U_TEST"
    assert result["custom_field"] == "must_be_preserved"

    # Le Recommender doit aussi produire ses propres champs.
    assert "recommendations" in result
    assert "recommended_courses" in result
    assert "recommended_resources" in result

    assert result["error"] is None
    assert result["next_step"] == "ask_learner"

