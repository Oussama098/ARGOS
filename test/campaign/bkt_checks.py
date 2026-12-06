"""T04 (section 6.5.4): BKT update checks.

1. The engine (BKTUpdater) is compared with an independent re-implementation
   of the BKT equations on a grid of masteries and scores.
2. Properties: monotonicity in the score, neutrality of q = 0.5,
   clipping, G + S < 1.
3. Cross-check with the offline estimation (Kaggle notebook): starting from
   the estimated L0, one correct / incorrect answer must reproduce the
   learner-state values exported by the notebook.
4. Persistence in the in-memory repository with idempotency key.

Writes test/results/bkt_checks.json.
"""

from __future__ import annotations

from common import runtime_info, save_json

from learner_model.bkt_updater import BKTUpdater
from learner_model.memory_repository import InMemoryLearnerStateRepository

T, G, S = 0.000738, 0.372501, 0.101178
L0_NOTEBOOK = 0.650685
NOTEBOOK_AFTER_CORRECT = 0.818140   # median / 75th percentile of the export
NOTEBOOK_AFTER_INCORRECT = 0.231542  # 25th percentile of the export
TOL = 1e-9
# Notebook values (and L0) are printed with 6 decimals.
NOTEBOOK_TOL = 5e-6


def reference_update(L: float, q: float) -> float:
    """Independent implementation of the graded BKT update."""
    p_m = q * (1 - S) + (1 - q) * S
    p_u = q * G + (1 - q) * (1 - G)
    post = L * p_m / (L * p_m + (1 - L) * p_u)
    return post + (1 - post) * T


def main() -> None:
    bkt = BKTUpdater()
    grid = [0.001, 0.05, 0.10, 0.20, 0.30, 0.50, 0.65, 0.70, 0.80, 0.95]
    scores = [0.0, 0.5, 1.0]

    comparisons, max_error = [], 0.0
    for L in grid:
        for q in scores:
            engine, ref = bkt.update(L, q), reference_update(L, q)
            error = abs(engine - ref)
            max_error = max(max_error, error)
            comparisons.append({"L": L, "q": q, "engine": engine,
                                "reference": ref, "abs_error": error})

    monotone = all(
        bkt.update(L, 0.0) < bkt.update(L, 0.5) < bkt.update(L, 1.0)
        for L in grid
    )
    neutral = max(abs(bkt.posterior_mastery(L, 0.5) - L) for L in grid)

    invalid_rejected = []
    for bad in (1.5, -0.1):
        try:
            bkt.update(bad, 1.0)
            invalid_rejected.append(False)
        except ValueError:
            invalid_rejected.append(True)
    try:
        bkt.update(0.5, 0.7)
        invalid_rejected.append(False)
    except ValueError:
        invalid_rejected.append(True)
    try:
        BKTUpdater(guess_probability=0.6, slip_probability=0.5)
        invalid_rejected.append(False)
    except ValueError:
        invalid_rejected.append(True)

    after_correct = bkt.update(L0_NOTEBOOK, 1.0)
    after_incorrect = bkt.update(L0_NOTEBOOK, 0.0)

    sequences = {}
    for name, seq in {"correct_x8": [1.0] * 8, "incorrect_x8": [0.0] * 8,
                      "mixed": [0, 1, 0.5, 1, 1, 0, 1, 1]}.items():
        L, values = 0.20, []
        for q in seq:
            L = bkt.update(L, q)
            values.append(round(L, 4))
        sequences[name] = values
    correct_needed = next(i + 1 for i, v in enumerate(sequences["correct_x8"])
                          if v >= 0.80)

    repo = InMemoryLearnerStateRepository()
    first = repo.update_mastery("U", "K", 0.3767, "low", update_key="S:0:K")
    replay = repo.update_mastery("U", "K", 0.9, "mastered", update_key="S:0:K")
    nxt = repo.update_mastery("U", "K", 0.5935, "developing", update_key="S:1:K")

    checks = {
        "engine_equals_reference": max_error < TOL,
        "score_monotonicity": monotone,
        "partial_answer_neutral": neutral < TOL,
        "invalid_inputs_rejected": all(invalid_rejected),
        "notebook_after_correct": abs(after_correct - NOTEBOOK_AFTER_CORRECT) < NOTEBOOK_TOL,
        "notebook_after_incorrect": abs(after_incorrect - NOTEBOOK_AFTER_INCORRECT) < NOTEBOOK_TOL,
        "memory_persistence_idempotent": (
            replay["already_applied"] and replay["mastery_probability"] == 0.3767
            and not nxt["already_applied"] and repo.writes == 2
            and not first["already_applied"]
        ),
    }

    data = {
        "runtime": runtime_info(),
        "parameters": {"T": T, "G": G, "S": S, "L0": L0_NOTEBOOK},
        "max_abs_error_vs_reference": max_error,
        "max_partial_answer_shift": neutral,
        "after_one_correct_from_L0": after_correct,
        "after_one_incorrect_from_L0": after_incorrect,
        "correct_answers_to_reach_mastered_from_0_20": correct_needed,
        "sequences_from_0_20": sequences,
        "comparisons": comparisons,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    save_json("bkt_checks.json", data)
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print("max |engine - reference| =", max_error)
    print("from L0:", after_correct, after_incorrect)


if __name__ == "__main__":
    main()
