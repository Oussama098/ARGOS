
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, 'src')
from learner_model.bkt_updater import BKTUpdater

def plot_case_2_carelessness():
    """
    Compares standard BKT slip vs Contextual Slip.
    Scenario: A learner has high mastery (0.9), but makes a mistake.
    """
    bkt = BKTUpdater()
    initial_mastery = 0.9
    
    # Standard BKT path (S = 0.101)
    mastery_std = [initial_mastery]
    curr_std = initial_mastery
    # Sequence: Correct, Error, Correct
    sequence = [1, 0, 1]
    for obs in sequence:
        curr_std = bkt.update(curr_std, obs, slip=None)
        mastery_std.append(curr_std)
        
    # Contextual BKT path (S_ctx = 0.35)
    mastery_ctx = [initial_mastery]
    curr_ctx = initial_mastery
    for obs in sequence:
        # Only use contextual slip for the error (obs=0)
        s = 0.35 if obs == 0 else None
        curr_ctx = bkt.update(curr_ctx, obs, slip=s)
        mastery_ctx.append(curr_ctx)
        
    plt.figure(figsize=(8, 5))
    plt.plot(mastery_std, marker='o', label='Standard BKT (S=0.10)', color='red', linewidth=2)
    plt.plot(mastery_ctx, marker='s', label='Contextual Slip (S=0.35)', color='green', linewidth=2)
    plt.axhline(y=0.8, color='gray', linestyle='--', label='Mastery Threshold (0.8)')
    plt.title("Case 2: Protection against Carelessness", fontsize=14)
    plt.xlabel("Observations", fontsize=12)
    plt.ylabel("Mastery Probability", fontsize=12)
    plt.xticks(range(len(mastery_std)))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("case_2_carelessness.png")
    plt.close()
    print("Saved case_2_carelessness.png")

def plot_case_4_wheelspinning():
    """
    Shows mastery stagnation for a very weak learner.
    Scenario: sequence [0,0,1,0,0,1,0,1,0,0] from L0.
    """
    bkt = BKTUpdater()
    L0 = 0.650685
    sequence = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    
    masteries = [L0]
    curr = L0
    for obs in sequence:
        curr = bkt.update(curr, obs)
        masteries.append(curr)
        
    plt.figure(figsize=(8, 5))
    plt.plot(masteries, marker='o', color='blue', linewidth=2)
    plt.axhline(y=0.8, color='gray', linestyle='--', label='Mastery Threshold')
    plt.fill_between(range(len(masteries)), 0, 0.2, color='red', alpha=0.1, label='Stagnation Zone')
    plt.title("Case 4: Wheel-Spinning Detection", fontsize=14)
    plt.xlabel("Observations", fontsize=12)
    plt.ylabel("Mastery Probability", fontsize=12)
    plt.xticks(range(len(masteries)))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("case_4_wheelspinning.png")
    plt.close()
    print("Saved case_4_wheelspinning.png")

if __name__ == "__main__":
    plot_case_2_carelessness()
    plot_case_4_wheelspinning()
