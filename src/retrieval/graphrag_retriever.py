
from neo4j import GraphDatabase


class GraphRAGRetriever:

    def __init__(self, uri, username, password):
        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password)
        )

    def close(self):
        self.driver.close()

    def retrieve(
        self,
        student_id,
        mastery_threshold=0.5,
        problems_per_concept=3,
        courses_per_concept=2,
        resources_per_course=3,
    ):
        query = """
        MATCH (l:LearnerState)
        WHERE l.student_id = $student_id
          AND l.mastery_probability < $mastery_threshold

        MATCH (c:Concept {
            concept_id: l.concept_id
        })

        // Prerequisites and related concepts
        CALL {
            WITH c
            OPTIONAL MATCH (prereq:Concept)-[:PREREQUISITE_OF]->(c)
            RETURN collect(DISTINCT prereq.name) AS prerequisites
        }

        CALL {
            WITH c
            OPTIONAL MATCH (c)-[:PREREQUISITE_OF]->(related:Concept)
            RETURN collect(DISTINCT related.name) AS related_concepts
        }

        // Courses covering this concept
        CALL {
            WITH c
            MATCH (c)-[:COVERS]-(course:Course)
            WITH DISTINCT course
            RETURN collect({
                course_id: course.course_id,
                title: course.name,
                field: course.field,
                description: course.about
            })[..$courses_per_concept] AS courses
        }

        // Resources belonging to the associated courses
        CALL {
            WITH c
            MATCH (c)-[:COVERS]-(course:Course)
                  -[:HAS_RESOURCE]-(res:Resource)

            WITH DISTINCT course, res
            ORDER BY res.resource_id

            WITH course, collect({
                resource_id: res.resource_id,
                title: res.resource_title,
                titles: res.titles,
                resource_type: res.resource_type,
                chapter: res.chapter,
                section_title: res.section_title,
                course_title: res.course_title,
                location: res.location,
                context: res.context,
                description: res.about
            })[..$resources_per_course] AS course_resources

            RETURN collect({
                course_id: course.course_id,
                course_title: course.name,
                resources: course_resources
            })[..$courses_per_concept] AS resource_groups
        }

        // Problems associated with the weak concept
        CALL {
            WITH c
            MATCH (p:Problem)-[:HAS_CONCEPT]->(c)
            WHERE p.content IS NOT NULL
              AND trim(p.content) <> ""

            WITH p
            ORDER BY p.score DESC

            RETURN collect({
                problem_id: p.problem_id,
                title: p.title,
                content: p.content,
                type: p.typetext,
                score: p.score,
                exercise_id: p.exercise_id
            })[..$problems_per_concept] AS problems
        }

        RETURN {
            student_id: l.student_id,
            concept_id: c.concept_id,
            weak_concept: c.name,
            mastery: l.mastery_probability,
            prerequisites: prerequisites,
            related_concepts: related_concepts,
            courses: courses,
            resource_groups: resource_groups,
            problems: problems
        } AS graph_context

        ORDER BY l.mastery_probability ASC
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                student_id=student_id,
                mastery_threshold=mastery_threshold,
                problems_per_concept=problems_per_concept,
                courses_per_concept=courses_per_concept,
                resources_per_course=resources_per_course,
            )

            return [
                record["graph_context"]
                for record in result
            ]

    # ============================================================
    # CASE 3 / CASE 4: READ-ONLY PREREQUISITE QUERIES
    # ============================================================

    def find_prerequisite_parents(
        self,
        concept_id,
        limit=200,
    ):
        """Direct and transitive prerequisites (read-only)."""
        query = """
        MATCH (parent:Concept)-[:PREREQUISITE_OF*1..2]->(c:Concept {
            concept_id: $concept_id
        })
        RETURN DISTINCT {
            concept_id: parent.concept_id,
            name: parent.name
        } AS parent
        LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                concept_id=concept_id,
                limit=limit,
            )

            return [
                record["parent"]
                for record in result
            ]

    def find_prerequisite_candidates(
        self,
        concept_id,
        limit=200,
        shared_limit=50,
    ):
        """Co-occurring concepts of a concept, for RefD scoring.

        Returns {
            "target_count": number of problems of the target concept,
            "candidates": [{
                "candidate_id", "shared_problems", "candidate_count"
            }]
        }
        """
        query = """
        MATCH (p:Problem)-[:HAS_CONCEPT]->(c:Concept {
            concept_id: $concept_id
        })
        WITH collect(DISTINCT p.problem_id) AS target_problems,
             count(DISTINCT p) AS target_count
        MATCH (p2:Problem)-[:HAS_CONCEPT]->(other:Concept)
        WHERE p2.problem_id IN target_problems
          AND other.concept_id <> $concept_id
        WITH target_problems, target_count, other,
             collect(DISTINCT p2.problem_id) AS shared,
             count(DISTINCT p2) AS shared_count
        OPTIONAL MATCH (p3:Problem)-[:HAS_CONCEPT]->(other)
        WITH target_count, other.concept_id AS candidate_id,
             shared[..$shared_limit] AS shared_problems,
             shared_count, count(DISTINCT p3) AS candidate_count
        RETURN target_count, {
            candidate_id: candidate_id,
            shared_problems: shared_problems,
            candidate_count: candidate_count
        } AS candidate
        LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                concept_id=concept_id,
                limit=limit,
                shared_limit=shared_limit,
            )

            candidates = []

            target_count = 0

            for record in result:
                target_count = int(
                    record["target_count"] or 0
                )

                candidate = record["candidate"]

                if isinstance(candidate, dict):
                    candidates.append(candidate)

            return {
                "target_count": target_count,
                "candidates": candidates,
            }
