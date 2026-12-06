import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Load validation and test data
validation = pd.read_csv("outputs/validation.csv")
test = pd.read_csv("outputs/test.csv")

X_validation = validation.drop(columns=[
    "churned", "subscriber_id",
    "closure_request_logged", "next_cycle_recharge_inr"
])
y_validation = validation["churned"]

X_test = test.drop(columns=[
    "churned", "subscriber_id",
    "closure_request_logged", "next_cycle_recharge_inr"
])
y_test = test["churned"]

# Load the tuned models from Task 5
logistic_model = joblib.load("outputs/logistic_tuned.joblib")
forest_model = joblib.load("outputs/forest_tuned.joblib")

# Cost calculation
def calculate_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    return cost, tn, fp, fn, tp


# Threshold search using validation data only
thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model
}

best_thresholds = {}
threshold_results = []

print("\nVALIDATION THRESHOLD SEARCH")

for model_name, model in models.items():

    probabilities = model.predict_proba(X_validation)[:, 1]

    model_costs = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_cost(
            y_validation, predictions
        )

        model_costs.append(cost)

        threshold_results.append({
            "model": model_name,
            "threshold": threshold,
            "cost_inr": cost
        })

        print(
            f"{model_name} | "
            f"Threshold: {threshold:.2f} | "
            f"Cost: INR {cost:,}"
        )

    best_index = np.argmin(model_costs)
    best_threshold = thresholds[best_index]
    best_cost = model_costs[best_index]

    best_thresholds[model_name] = best_threshold

    print(f"\nBest threshold: {best_threshold:.2f}")
    print(f"Lowest validation cost: INR {best_cost:,}\n")


# Save the complete validation threshold results
pd.DataFrame(threshold_results).to_csv(
    "outputs/validation_threshold_costs.csv",
    index=False
)


# Test evaluation only after validation thresholds are selected
print("\nFINAL TEST EVALUATION")

test_models = {
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model
}

test_results = {}

for model_name, model in test_models.items():

    threshold = best_thresholds[model_name]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cost, tn, fp, fn, tp = calculate_cost(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    test_results[model_name] = {
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "cost": cost
    }

    print(f"\n{model_name}")
    print("Selected threshold:", threshold)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1: {f1:.3f}")
    print(f"Test cost: INR {cost:,}")


# Compare with simple strategies
print("\nCOST COMPARISON")

no_action_cost = 1200 * int(y_test.sum())

everyone_cost = 300 * int((y_test == 0).sum())

print(f"No action cost: INR {no_action_cost:,}")
print(f"Everyone gets an offer: INR {everyone_cost:,}")

print("\nTASK 6 COMPLETED")