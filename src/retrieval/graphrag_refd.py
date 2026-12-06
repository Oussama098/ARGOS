"""RefD-style prerequisite-candidate scoring (Pan et al. 2017).

Pure functions only: all graph access happens in the caller
(:class:`graphrag_retriever.GraphRAGRetriever`), so this module can be
unit-tested on tiny in-memory datasets without Neo4j.
"""

from __future__ import annotations


def refd_score(
    problems_c: set[str],
    problems_x: set[str],
    shared_problems: set[str],
) -> float:
    """Asymmetry score refd(x -> c).

    refd(x->c) = share of c's problems that also contain x
                 - share of x's problems that also contain c.

    With problem-id sets:
      pc = |shared| / |problems_c|
      px = |shared| / |problems_x|
      refd = pc - px  (>= 0 is expected when x is a prerequisite of c)
    """
    if not problems_c or not problems_x:
        return 0.0

    shared = shared_problems & problems_c & problems_x

    pc = len(shared) / len(problems_c)
    px = len(shared) / len(problems_x)

    return pc - px


def refd_score_from_counts(
    shared_count: int,
    problems_c_count: int,
    problems_x_count: int,
) -> float:
    """Same asymmetry score as :func:`refd_score`, from cardinalities.

    Used when the Cypher query only returns counts (the full problem
    sets are too large to materialize).
    """
    if not problems_c_count or not problems_x_count:
        return 0.0

    return shared_count / problems_c_count - shared_count / problems_x_count


def rank_candidates(
    concept_id: str,
    problems_by_concept: dict[str, set[str]],
    top_k: int = 3,
) -> list[dict]:
    """Rank the co-occurring concepts of ``concept_id`` by RefD score.

    ``problems_by_concept`` maps every concept id (including
    ``concept_id``) to the set of problem ids it appears in. Candidates
    are all other concepts sharing at least one problem with the target.

    Returns the top_k candidates with a strictly positive RefD score
    (a negative score means x is NOT a prerequisite of c), sorted by
    refd desc, then by co-occurrence count desc:
      [{"candidate_id", "refd", "cooccurrence"}]
    """
    problems_c = problems_by_concept.get(concept_id) or set()

    if not problems_c:
        return []

    scored = []

    for candidate_id, problems_x in problems_by_concept.items():
        if candidate_id == concept_id:
            continue

        shared = problems_c & problems_x

        if not shared:
            continue

        refd = refd_score(problems_c, problems_x, shared)

        if refd <= 0:
            continue

        scored.append({
            "candidate_id": candidate_id,
            "refd": refd,
            "cooccurrence": len(shared),
        })

    scored.sort(key=lambda item: (-item["refd"], -item["cooccurrence"]))
    return scored[: max(1, top_k)]
