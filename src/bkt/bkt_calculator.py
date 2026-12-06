# ============================================================
# BKT v3 — PARAMETER ESTIMATION + TEMPORAL EVALUATION
# ============================================================

import pandas as pd
import numpy as np

from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score
)

# ============================================================
# 1. LOAD DATA
# ============================================================

PATH = "/kaggle/input/datasets/oussamaelbakri/mooccubex-bkt/mooccubex_bkt/bkt_interactions.csv"

df = pd.read_csv(PATH)

df["submit_time"] = pd.to_datetime(df["submit_time"])
df["is_correct"] = df["is_correct"].astype(int)

# Remove only rows that are strictly unusable
df = df.dropna(
    subset=[
        "student_id",
        "concept_id",
        "problem_id",
        "submit_time",
        "is_correct"
    ]
).copy()

# Chronological order
df = df.sort_values(
    ["submit_time", "student_id"]
).reset_index(drop=True)

print("============================================================")
print("DATASET")
print("============================================================")
print("Rows      :", len(df))
print("Students  :", df["student_id"].nunique())
print("Problems  :", df["problem_id"].nunique())
print("Concepts  :", df["concept_id"].nunique())
print("First     :", df["submit_time"].min())
print("Last      :", df["submit_time"].max())


# ============================================================
# 2. TEMPORAL TRAIN / TEST SPLIT
# ============================================================

split_time = df["submit_time"].quantile(0.80)

train = df[df["submit_time"] <= split_time].copy()
test = df[df["submit_time"] > split_time].copy()

print("\n============================================================")
print("TEMPORAL SPLIT")
print("============================================================")
print("Split time :", split_time)
print("Train      :", len(train))
print("Test       :", len(test))
print("Train %    :", round(len(train) / len(df) * 100, 2))
print("Test %     :", round(len(test) / len(df) * 100, 2))


# ============================================================
# 3. BUILD SEQUENCES
# ============================================================

def build_sequences(data):
    """
    Each sequence corresponds to:
        student × concept

    Interactions are ordered chronologically.
    """

    data = data.sort_values(
        ["student_id", "concept_id", "submit_time"]
    )

    sequences = []

    for (student, concept), group in data.groupby(
        ["student_id", "concept_id"],
        sort=False
    ):

        responses = group["is_correct"].astype(int).values

        sequences.append(responses)

    return sequences


train_sequences = build_sequences(train)

print("\n============================================================")
print("TRAIN SEQUENCES")
print("============================================================")
print("Sequences :", len(train_sequences))


# ============================================================
# 4. BKT MODEL
# ============================================================

# Retained global BKT parameters (last retained version; source of truth:
# src/core/exception_policy.py). Used as initial values for estimation.
RETAINED_L0 = 0.5524728645149388
RETAINED_T = 0.03232611464345503
RETAINED_G = 0.47443683621344734
RETAINED_S = 0.05081759797866489


def p_correct(L, G, S):
    """
    P(correct | current mastery)
    """

    return L * (1.0 - S) + (1.0 - L) * G


def posterior_mastery(L, response, G, S):
    """
    Bayesian update after observing the response.
    """

    if response == 1:

        numerator = L * (1.0 - S)

        denominator = (
            L * (1.0 - S)
            + (1.0 - L) * G
        )

    else:

        numerator = L * S

        denominator = (
            L * S
            + (1.0 - L) * (1.0 - G)
        )

    denominator = max(denominator, 1e-12)

    return numerator / denominator


def bkt_update(L, response, T, G, S):
    """
    Complete BKT update.

    1. Bayesian inference
    2. Learning transition
    """

    posterior = posterior_mastery(
        L,
        response,
        G,
        S
    )

    # Learning transition
    L_next = posterior + (
        1.0 - posterior
    ) * T

    return np.clip(
        L_next,
        1e-8,
        1.0 - 1e-8
    )


# ============================================================
# 5. PARAMETER TRANSFORMATION
# ============================================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def transform_parameters(x):

    L0 = sigmoid(x[0])
    T  = sigmoid(x[1])
    G  = sigmoid(x[2])
    S  = sigmoid(x[3])

    return L0, T, G, S


# ============================================================
# 6. NEGATIVE LOG-LIKELIHOOD
# ============================================================

def negative_log_likelihood(x, sequences):

    L0, T, G, S = transform_parameters(x)

    # Basic BKT constraint:
    # Guess + Slip should normally remain below 1.
    if G + S >= 0.95:
        return 1e10 + (G + S) * 1e8

    total_loss = 0.0

    for responses in sequences:

        L = L0

        for response in responses:

            # Prediction BEFORE observing response
            p = p_correct(
                L,
                G,
                S
            )

            p = np.clip(
                p,
                1e-8,
                1.0 - 1e-8
            )

            # Negative log likelihood
            if response == 1:
                total_loss -= np.log(p)
            else:
                total_loss -= np.log(1.0 - p)

            # Update AFTER response
            L = bkt_update(
                L,
                response,
                T,
                G,
                S
            )

    return total_loss


# ============================================================
# 7. ESTIMATE PARAMETERS
# ============================================================

print("\n============================================================")
print("BKT PARAMETER ESTIMATION")
print("============================================================")

# Initial values in probability space (retained global BKT parameters)
initial_probability = np.array([
    RETAINED_L0,   # L0
    RETAINED_T,    # T
    RETAINED_G,    # G
    RETAINED_S     # S
])

# Convert probabilities to logits
initial_x = np.log(
    initial_probability /
    (1.0 - initial_probability)
)

result = minimize(
    negative_log_likelihood,
    initial_x,
    args=(train_sequences,),
    method="L-BFGS-B",
    options={
        "maxiter": 500,
        "ftol": 1e-10
    }
)

L0, T, G, S = transform_parameters(
    result.x
)

print("Optimization success :", result.success)
print("Message               :", result.message)

print("\nEstimated parameters:")
print(f"L0 = {L0:.6f}")
print(f"T  = {T:.6f}")
print(f"G  = {G:.6f}")
print(f"S  = {S:.6f}")

print("\nNegative log-likelihood :")
print(result.fun)


# ============================================================
# 8. GENERATE TRAIN PREDICTIONS
# ============================================================

states = {}

train_predictions = []

train_sorted = train.sort_values(
    ["student_id", "concept_id", "submit_time"]
)

for _, row in train_sorted.iterrows():

    student = row["student_id"]
    concept = row["concept_id"]

    key = (
        student,
        concept
    )

    # Initial mastery
    L = states.get(
        key,
        L0
    )

    # Prediction BEFORE response
    probability = p_correct(
        L,
        G,
        S
    )

    response = int(
        row["is_correct"]
    )

    # Update AFTER response
    L_after = bkt_update(
        L,
        response,
        T,
        G,
        S
    )

    states[key] = L_after

    train_predictions.append({
        "student_id": student,
        "concept_id": concept,
        "problem_id": row["problem_id"],
        "submit_time": row["submit_time"],
        "is_correct": response,
        "mastery_before": L,
        "predicted_p_correct": probability,
        "mastery_after": L_after
    })


train_pred = pd.DataFrame(
    train_predictions
)


# ============================================================
# 9. GENERATE TEST PREDICTIONS
# ============================================================

test_predictions = []

test_sorted = test.sort_values(
    ["submit_time", "student_id"]
)

for _, row in test_sorted.iterrows():

    student = row["student_id"]
    concept = row["concept_id"]

    key = (
        student,
        concept
    )

    # State learned from TRAIN.
    # If this student-concept was never seen,
    # initialize with L0.
    L = states.get(
        key,
        L0
    )

    # Prediction BEFORE response
    probability = p_correct(
        L,
        G,
        S
    )

    response = int(
        row["is_correct"]
    )

    # Update after observing test response
    L_after = bkt_update(
        L,
        response,
        T,
        G,
        S
    )

    states[key] = L_after

    test_predictions.append({
        "student_id": student,
        "concept_id": concept,
        "problem_id": row["problem_id"],
        "submit_time": row["submit_time"],
        "is_correct": response,
        "mastery_before": L,
        "predicted_p_correct": probability,
        "mastery_after": L_after
    })


test_pred = pd.DataFrame(
    test_predictions
)


# ============================================================
# 10. BKT EVALUATION
# ============================================================

y_true = test_pred[
    "is_correct"
].values

y_prob = test_pred[
    "predicted_p_correct"
].values

y_pred = (
    y_prob >= 0.50
).astype(int)

accuracy = accuracy_score(
    y_true,
    y_pred
)

brier = brier_score_loss(
    y_true,
    y_prob
)

logloss = log_loss(
    y_true,
    np.clip(
        y_prob,
        1e-8,
        1.0 - 1e-8
    )
)

try:
    auc = roc_auc_score(
        y_true,
        y_prob
    )
except ValueError:
    auc = np.nan


# ============================================================
# 11. GLOBAL BASELINE
# ============================================================

global_probability = train[
    "is_correct"
].mean()

baseline_probability = np.full(
    len(test),
    global_probability
)

baseline_prediction = (
    baseline_probability >= 0.50
).astype(int)

baseline_accuracy = accuracy_score(
    y_true,
    baseline_prediction
)

baseline_brier = brier_score_loss(
    y_true,
    baseline_probability
)

baseline_logloss = log_loss(
    y_true,
    baseline_probability
)

try:
    baseline_auc = roc_auc_score(
        y_true,
        baseline_probability
    )
except ValueError:
    baseline_auc = np.nan


# ============================================================
# 12. LAST-RESPONSE BASELINE
# ============================================================

last_response_predictions = []

# State based on previous observed response
last_response = {}

for _, row in test_sorted.iterrows():

    key = (
        row["student_id"],
        row["concept_id"]
    )

    if key in last_response:

        # Use previous response as probability
        p = float(
            last_response[key]
        )

    else:

        # No previous observation
        p = global_probability

    last_response_predictions.append(p)

    # Update after observing current response
    last_response[key] = int(
        row["is_correct"]
    )


last_response_predictions = np.array(
    last_response_predictions
)

last_response_pred = (
    last_response_predictions >= 0.50
).astype(int)

last_accuracy = accuracy_score(
    y_true,
    last_response_pred
)

last_brier = brier_score_loss(
    y_true,
    last_response_predictions
)

last_logloss = log_loss(
    y_true,
    np.clip(
        last_response_predictions,
        1e-8,
        1.0 - 1e-8
    )
)

try:
    last_auc = roc_auc_score(
        y_true,
        last_response_predictions
    )
except ValueError:
    last_auc = np.nan


# ============================================================
# 13. RESULTS
# ============================================================

print("\n============================================================")
print("BKT v3 RESULTS")
print("============================================================")

print("\nBKT:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Brier    : {brier:.4f}")
print(f"Log-loss : {logloss:.4f}")
print(f"ROC-AUC  : {auc:.4f}")

print("\nGlobal baseline:")
print(f"Accuracy : {baseline_accuracy:.4f}")
print(f"Brier    : {baseline_brier:.4f}")
print(f"Log-loss : {baseline_logloss:.4f}")
print(f"ROC-AUC  : {baseline_auc:.4f}")

print("\nLast-response baseline:")
print(f"Accuracy : {last_accuracy:.4f}")
print(f"Brier    : {last_brier:.4f}")
print(f"Log-loss : {last_logloss:.4f}")
print(f"ROC-AUC  : {last_auc:.4f}")


# ============================================================
# 14. SAVE ALL PREDICTIONS
# ============================================================

all_predictions = pd.concat(
    [
        train_pred.assign(split="train"),
        test_pred.assign(split="test")
    ],
    ignore_index=True
)

all_predictions = all_predictions.sort_values(
    [
        "student_id",
        "concept_id",
        "submit_time"
    ]
).reset_index(drop=True)

all_predictions.to_csv(
    "/kaggle/working/bkt_predictions_v3.csv",
    index=False
)


# ============================================================
# 15. FINAL LEARNER STATE
# ============================================================

learner_state = []

for (
    student,
    concept
), mastery in states.items():

    mastery = float(
        np.clip(
            mastery,
            0.0,
            1.0
        )
    )

    if mastery >= 0.80:
        level = "mastered"

    elif mastery >= 0.50:
        level = "developing"

    else:
        level = "low"

    learner_state.append({
        "student_id": student,
        "concept_id": concept,
        "mastery_probability": mastery,
        "mastery_level": level
    })


learner_state = pd.DataFrame(
    learner_state
)

learner_state.to_csv(
    "/kaggle/working/learner_state_v3.csv",
    index=False
)


# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics = pd.DataFrame([
    {
        "model": "BKT_v3",
        "accuracy": accuracy,
        "brier": brier,
        "logloss": logloss,
        "roc_auc": auc
    },
    {
        "model": "Global_Baseline",
        "accuracy": baseline_accuracy,
        "brier": baseline_brier,
        "logloss": baseline_logloss,
        "roc_auc": baseline_auc
    },
    {
        "model": "Last_Response_Baseline",
        "accuracy": last_accuracy,
        "brier": last_brier,
        "logloss": last_logloss,
        "roc_auc": last_auc
    }
])

metrics.to_csv(
    "/kaggle/working/bkt_metrics_v3.csv",
    index=False
)


# ============================================================
# 17. LEARNER STATE SUMMARY
# ============================================================

print("\n============================================================")
print("LEARNER STATE")
print("============================================================")

print(
    "Student-concept states :",
    len(learner_state)
)

print(
    "Students :",
    learner_state[
        "student_id"
    ].nunique()
)

print(
    "Concepts :",
    learner_state[
        "concept_id"
    ].nunique()
)

print("\nMastery levels:")

print(
    learner_state[
        "mastery_level"
    ].value_counts()
)

print("\nMastery probability:")

print(
    learner_state[
        "mastery_probability"
    ].describe()
)


# ============================================================
# 18. OUTPUT FILES
# ============================================================

print("\n============================================================")
print("FILES")
print("============================================================")

print(
    "/kaggle/working/bkt_predictions_v3.csv"
)

print(
    "/kaggle/working/learner_state_v3.csv"
)

print(
    "/kaggle/working/bkt_metrics_v3.csv"
)