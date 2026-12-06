"""Section 6.3: experimental environment (read-only).

Collects software versions, database versions, the configured LLM model
(never any secret) and a profile of the data used by the campaign.
Writes test/results/env.json.
"""

from __future__ import annotations

import os
from importlib import metadata

from common import STUDENT_ID, runtime_info, save_json

PACKAGES = [
    "fastapi", "uvicorn", "pydantic", "langgraph",
    "langgraph-checkpoint-postgres", "neo4j", "psycopg", "openai",
    "numpy", "requests", "httpx", "pytest",
]


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def postgres_info() -> dict:
    import psycopg
    from persistence.checkpoints_store import build_postgres_uri

    with psycopg.connect(build_postgres_uri()) as conn:
        version = conn.execute("SHOW server_version").fetchone()[0]
        return {"version": version}


def neo4j_info() -> dict:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )
    info: dict = {}
    # Read-only session: any write attempt would be rejected.
    with driver.session(default_access_mode="READ") as session:
        component = session.run(
            "CALL dbms.components() YIELD name, versions, edition "
            "RETURN name, versions[0] AS version, edition"
        ).single()
        info["version"] = component["version"]
        info["edition"] = component["edition"]

        counts = {}
        for label in ("Concept", "Problem", "Course", "Resource", "LearnerState"):
            counts[label] = session.run(
                f"MATCH (n:{label}) RETURN count(n) AS c"
            ).single()["c"]
        info["node_counts"] = counts

        relations = {}
        for rel in ("PREREQUISITE_OF", "HAS_CONCEPT", "COVERS", "HAS_RESOURCE"):
            relations[rel] = session.run(
                f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c"
            ).single()["c"]
        info["relationship_counts"] = relations

        learner = session.run(
            """
            MATCH (l:LearnerState {student_id: $sid})
            RETURN count(l) AS concepts,
                   sum(CASE WHEN l.mastery_probability < 0.70 THEN 1 ELSE 0 END) AS weak_070,
                   sum(CASE WHEN l.mastery_level = 'low' THEN 1 ELSE 0 END) AS low,
                   sum(CASE WHEN l.mastery_level = 'developing' THEN 1 ELSE 0 END) AS developing,
                   sum(CASE WHEN l.mastery_level = 'mastered' THEN 1 ELSE 0 END) AS mastered,
                   min(l.mastery_probability) AS min_mastery,
                   max(l.mastery_probability) AS max_mastery
            """,
            sid=STUDENT_ID,
        ).single()
        info["learner_profile"] = {"student_id": STUDENT_ID, **dict(learner)}

        weak = session.run(
            """
            MATCH (l:LearnerState {student_id: $sid})
            WHERE l.mastery_probability < 0.70
            RETURN l.concept_id AS concept_id,
                   l.mastery_probability AS mastery
            ORDER BY mastery ASC
            """,
            sid=STUDENT_ID,
        )
        info["learner_weak_concepts"] = [dict(r) for r in weak]

    driver.close()
    return info


def main() -> None:
    data = {
        "runtime": runtime_info(),
        "packages": package_versions(),
        "postgres": postgres_info(),
        "neo4j": neo4j_info(),
        "llm": {
            "provider": "OpenRouter",
            "model": os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b"),
            "temperature_default": 0.2,
            "max_tokens_default": 2000,
            "timeout_s": 90,
            "client_retries": 2,
        },
        "policy": {
            "LEARNING_MAX_CYCLES": os.getenv("LEARNING_MAX_CYCLES", "5 (default)"),
            "LEARNING_MASTERY_THRESHOLD": os.getenv(
                "LEARNING_MASTERY_THRESHOLD", "0.80 (default)"),
            "graphrag_threshold": 0.70,
            "problems_per_concept": 3,
        },
        "learner_state_store": os.environ["LEARNER_STATE_STORE"],
    }
    path = save_json("env.json", data)
    print(f"Written {path}")
    print(data["neo4j"]["node_counts"], data["neo4j"]["learner_profile"])


if __name__ == "__main__":
    main()
