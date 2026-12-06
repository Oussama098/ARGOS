import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(
    str(ROOT_DIR / "src")
)

from learner_model.learner_state_repository import LearnerStateRepository
import os
from dotenv import load_dotenv
load_dotenv()


def test_get_learner_state():

    repository = LearnerStateRepository(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

    try:
        result = repository.get_mastery(
            student_id="U_1005897",
            concept_id="K_主极大_物理学"
        )

        print("\nLearnerState récupéré :")
        print(result)

        assert result["student_id"] == "U_1005897"
        assert result["concept_id"] == "K_主极大_物理学"
        assert 0.0 <= result["mastery_probability"] <= 1.0
        assert result["mastery_level"] in [
            "low",
            "developing",
            "mastered"
        ]

    finally:
        repository.close()

def test_update_mastery():

    repository = LearnerStateRepository(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

    student_id = "U_1005897"
    concept_id = "K_主极大_物理学"

    original_mastery = 0.2315420185054507
    original_level = "low"

    try:
        # --------------------------------------------------
        # 1. Mise à jour temporaire
        # --------------------------------------------------

        result = repository.update_mastery(
            student_id=student_id,
            concept_id=concept_id,
            mastery_probability=0.25,
            mastery_level="low"
        )

        print("\nAprès mise à jour :")
        print(result)

        assert result["student_id"] == student_id
        assert result["concept_id"] == concept_id
        assert result["mastery_probability"] == 0.25
        assert result["mastery_level"] == "low"

        # --------------------------------------------------
        # 2. Vérification par lecture
        # --------------------------------------------------

        verification = repository.get_mastery(
            student_id=student_id,
            concept_id=concept_id
        )

        print("\nVérification Neo4j :")
        print(verification)

        assert verification["mastery_probability"] == 0.25
        assert verification["mastery_level"] == "low"

    finally:

        # --------------------------------------------------
        # 3. Restauration de l'état original
        # --------------------------------------------------

        repository.update_mastery(
            student_id=student_id,
            concept_id=concept_id,
            mastery_probability=original_mastery,
            mastery_level=original_level
        )

        repository.close()