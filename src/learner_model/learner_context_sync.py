from typing import Any, Dict


class LearnerContextSync:

    @staticmethod
    def sync(
        learner_state: dict[str, Any],
        graph_context: dict[str, Any]
    ) -> dict[str, Any]:

        if not isinstance(learner_state, dict):
            return graph_context

        if not isinstance(graph_context, dict):
            return graph_context

        runtime_concepts = learner_state.get("concepts", {})

        if not isinstance(runtime_concepts, dict):
            return graph_context

        weak_concepts = graph_context.get("weak_concepts", [])

        if not isinstance(weak_concepts, list):
            return graph_context

        updated_weak_concepts = []

        for concept in weak_concepts:
            if not isinstance(concept, dict):
                updated_weak_concepts.append(concept)
                continue

            concept_id = concept.get("concept_id")
            runtime_concept = runtime_concepts.get(concept_id)

            if not isinstance(runtime_concept, dict):
                updated_weak_concepts.append(concept)
                continue

            runtime_mastery = runtime_concept.get("mastery")

            if runtime_mastery is None:
                updated_weak_concepts.append(concept)
                continue

            mastery = float(runtime_mastery)

            updated_concept = {
                **concept,
                "mastery": mastery,
                "mastery_percentage": round(mastery * 100, 2),
                "level": runtime_concept.get(
                    "level",
                    concept.get("level")
                )
            }

            updated_weak_concepts.append(updated_concept)

        return {
            **graph_context,
            "weak_concepts": updated_weak_concepts
        }
