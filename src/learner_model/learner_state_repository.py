from typing import Any, Dict

from neo4j import GraphDatabase


class LearnerStateRepository:

    def __init__(
        self,
        uri: str,
        username: str,
        password: str
    ):
        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password)
        )

    def close(self):
        self.driver.close()
    
    def update_mastery(
        self,
        student_id: str,
        concept_id: str,
        mastery_probability: float,
        mastery_level: str,
        update_key: str | None = None
    ) -> Dict[str, Any]:
        """
        Persist a BKT update.

        Idempotency: when ``update_key`` is given (for example
        "<session_id>:<cycle>:<concept_id>:<index>"), every applied key is
        stored in ``applied_update_keys`` on this node. If the key is already
        present, the update is NOT applied again and the stored values are
        returned with ``already_applied = True``. This protects the learner
        state against a replay of the evaluation step (crash between the
        Neo4j write and the workflow checkpoint, retried request, ...),
        including a replay of one question among several for the same concept.
        The check and the write run in a single Cypher statement, hence
        atomically for this node.
        """

        query = """
        MATCH (l:LearnerState {
            student_id: $student_id,
            concept_id: $concept_id
        })

        WITH l,
             coalesce(l.applied_update_keys, []) AS existing_keys,
             ($update_key IS NOT NULL
              AND $update_key IN coalesce(l.applied_update_keys, []))
                 AS already_applied

        SET
            l.mastery_probability = CASE WHEN already_applied
                THEN l.mastery_probability ELSE $mastery_probability END,
            l.mastery_level = CASE WHEN already_applied
                THEN l.mastery_level ELSE $mastery_level END,
            l.applied_update_keys = CASE
                WHEN $update_key IS NULL OR already_applied
                    THEN existing_keys
                ELSE existing_keys + $update_key END,
            l.last_update_key = CASE WHEN $update_key IS NULL
                THEN l.last_update_key ELSE $update_key END,
            l.last_updated_at = CASE WHEN already_applied
                THEN l.last_updated_at ELSE datetime() END

        RETURN
            l.student_id AS student_id,
            l.concept_id AS concept_id,
            l.mastery_probability AS mastery_probability,
            l.mastery_level AS mastery_level,
            already_applied
        """

        with self.driver.session() as session:

            result = session.run(
                query,
                student_id=student_id,
                concept_id=concept_id,
                mastery_probability=float(
                    mastery_probability
                ),
                mastery_level=mastery_level,
                update_key=update_key
            )

            record = result.single()

            if record is None:
                raise ValueError(
                    "LearnerState not found in Neo4j: "
                    f"student_id={student_id}, "
                    f"concept_id={concept_id}"
                )

            return {
                "student_id": record["student_id"],
                "concept_id": record["concept_id"],
                "mastery_probability": float(
                    record["mastery_probability"]
                ),
                "mastery_level": record["mastery_level"],
                "already_applied": bool(record["already_applied"])
            }
        

        
    def get_mastery(
        self,
        student_id: str,
        concept_id: str
    ) -> Dict[str, Any]:

        query = """
        MATCH (l:LearnerState {
            student_id: $student_id,
            concept_id: $concept_id
        })

        RETURN
            l.student_id AS student_id,
            l.concept_id AS concept_id,
            l.concept_name AS concept_name,
            l.mastery_probability AS mastery_probability,
            l.mastery_level AS mastery_level
        """

        with self.driver.session() as session:

            result = session.run(
                query,
                student_id=student_id,
                concept_id=concept_id
            )

            record = result.single()

            if record is None:
                raise ValueError(
                    "LearnerState not found: "
                    f"student_id={student_id}, "
                    f"concept_id={concept_id}"
                )

            return {
                "student_id": record["student_id"],
                "concept_id": record["concept_id"],
                "concept_name": record["concept_name"],
                "mastery_probability": float(
                    record["mastery_probability"]
                ),
                "mastery_level": record["mastery_level"]
            }    