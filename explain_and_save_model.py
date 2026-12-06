import numpy as np
import pandas as pd
import joblib

# Load tuned models
forest_model = joblib.load("outputs/forest_tuned.joblib")
logistic_model = joblib.load("outputs/logistic_tuned.joblib")

# Load test data
test = pd.read_csv("outputs/test.csv")

X_test = test.drop(columns=[
    "churned",
    "subscriber_id",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y_test = test["churned"]

# --------------------------------
# 1. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------

feature_names = (
    forest_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    forest_model
    .named_steps["classifier"]
    .feature_importances_
)

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_table = importance_table.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")

print(importance_table.head(5).to_string(index=False))


# --------------------------------
# 2. LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------

logistic_feature_names = (
    logistic_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    logistic_model
    .named_steps["classifier"]
    .coef_[0]
)

coefficient_table = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": coefficients
})

required_features = [
    "numeric__support_calls_90d",
    "numeric__tenure_months",
    "numeric__n_failed_6m"
]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

for feature in required_features:

    row = coefficient_table[
        coefficient_table["feature"] == feature
    ]

    if not row.empty:
        value = row.iloc[0]["coefficient"]

        print(f"{feature}: {value:.3f}")


# --------------------------------
# 3. SAVE AND RELOAD SELECTED MODEL
# --------------------------------

selected_model = forest_model
selected_threshold = 0.30

model_path = "outputs/churn_model.joblib"

joblib.dump(selected_model, model_path)

print("\nSELECTED MODEL SAVED")


# Reload model
reloaded_model = joblib.load(model_path)

# Compare test probabilities before and after reloading
original_probabilities = selected_model.predict_proba(X_test)[:, 1]

reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]

probabilities_identical = np.array_equal(
    original_probabilities,
    reloaded_probabilities
)

print(
    "Test probabilities identical after reload:",
    probabilities_identical
)

# Compare threshold-based predictions
original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

predictions_identical = np.array_equal(
    original_predictions,
    reloaded_predictions
)

print(
    "Test predictions identical after reload:",
    predictions_identical
)


# --------------------------------
# 4. CREATE TEST SCORES CSV
# --------------------------------

test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "churn_probability": original_probabilities,
    "churned": y_test
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\nTEST SCORES SAVED")

print("Number of rows:", len(test_scores))
print("Columns:", list(test_scores.columns))

print("\nTASK 7 COMPLETED")