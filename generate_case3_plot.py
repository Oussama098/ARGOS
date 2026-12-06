
"""Generate a presentation-ready plot for Case 3 (Missing Prerequisite / RefD)."""
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.insert(0, 'src')
from retrieval.graphrag_refd import refd_score_from_counts

# Simulated Neo4j co-occurrence data (small in-memory dataset)
# target concept c = "Fraction Division"
# target_count = number of problems containing c
target_count = 10

candidates = [
    # (name, candidate_count, shared_problems)
    ("Fraction Multiplication", 12, 6),
    ("Common Denominator", 9, 5),
    ("Greatest Common Divisor", 20, 4),
    ("Decimal Division", 30, 3),
    ("Ratio & Proportion", 15, 2),
    ("Geometry Basics", 25, 0),
]

# Compute RefD score: part(problems of c containing x) - part(problems of x containing c)
results = []
for name, ccount, shared in candidates:
    score = refd_score_from_counts(shared, target_count, ccount)
    results.append((name, score, shared))

results.sort(key=lambda r: -r[1])

names = [r[0] for r in results]
scores = [r[1] for r in results]
shared = [r[2] for r in results]

colors = ['#2ca02c' if s > 0 else '#d62728' for s in scores]

plt.figure(figsize=(10, 6))
bars = plt.barh(names, scores, color=colors, alpha=0.85)
plt.axvline(0, color='black', linewidth=1)
plt.xlabel("RefD asymmetry score  refd(x→c)", fontsize=12)
plt.ylabel("Candidate prerequisite concepts", fontsize=12)
plt.title("Cas 3 : Détection de prérequis manquant (score RefD)", fontsize=14)
plt.gca().invert_yaxis()

# Annotate bars with co-occurrence count
for bar, s, sh in zip(bars, scores, shared):
    plt.text(s + (0.01 if s >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
             f" co-occ={sh}", va='center', fontsize=9)

# Highlight top-K (default 3) with a frame
for i, bar in enumerate(bars[:3]):
    bar.set_edgecolor('black')
    bar.set_linewidth(1.5)

plt.text(0.02, 0.95,
         "Vert : candidat retenu (RefD > 0)\nRouge : écarté\nCadre noir : Top-K envoyé en curation",
         transform=plt.gca().transAxes, fontsize=9,
         bbox=dict(facecolor='white', alpha=0.7))
plt.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("case_3_missing_prerequisite.png", dpi=150)
plt.close()
print("Saved case_3_missing_prerequisite.png")
for name, score, sh in results:
    print(f"  {name:30s} RefD={score:+.4f} shared={sh}")
