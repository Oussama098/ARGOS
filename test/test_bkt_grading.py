

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))
from learner_model.bkt_updater import BKTUpdater


def main():
    bkt = BKTUpdater()
    mastery_before = 0.20

    test_cases = [
        ("incorrect", 0.0),
        ("partially_correct", 0.5),
        ("correct", 1.0),
    ]

    print("\n===== BKT GRADED RESPONSE TEST =====")
    print(f"Initial mastery: {mastery_before:.6f}\n")

    results = {}

    for result, score in test_cases:
        details = bkt.update_with_details(
            mastery_before,
            score
        )

        results[result] = details["mastery_after"]

        print(f"Result: {result}")
        print(f"  Score:             {score}")
        print(f"  Mastery before:    {details['mastery_before']:.6f}")
        print(f"  Posterior mastery: {details['posterior_mastery']:.6f}")
        print(f"  Mastery after:     {details['mastery_after']:.6f}")
        print(f"  Level after:       {details['level_after']}")
        print()

    assert (
        results["incorrect"]
        < results["partially_correct"]
        < results["correct"]
    ), "FAIL: The expected score ordering was not obtained."

    print("PASS: Incorrect < Partially correct < Correct")


if __name__ == "__main__":
    main()
