import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


# --------------------------------------------------
# TASK 4 - REVENUE AT RISK
# --------------------------------------------------

# 1. LOAD REQUIRED DATA

subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

print("\nDATA LOADED")
print("Clean subscribers:", len(subscribers))
print("Test scores:", len(test_scores))
print("Segment records:", len(segments))


# 2. REBUILD THE BEST RIDGE PIPELINE FROM TASK 3

# Regression is trained only on subscribers who did not churn.

regression_data = subscribers[
    subscribers["churned"] == 0
].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = regression_data[features]
y = regression_data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_

print("\nBEST RIDGE MODEL")
print("Best parameters:", ridge_search.best_params_)
print("Best CV R2:", round(ridge_search.best_score_, 4))


# Save the fitted Ridge pipeline.

joblib.dump(
    best_ridge,
    "outputs/ridge_spend_model.joblib"
)

print("Ridge model saved.")


# 3. PREPARE ALL 480 TEST SUBSCRIBERS

# Retrieve their seven regression features using subscriber_id.

test_data = test_scores.merge(
    subscribers[["subscriber_id"] + features],
    on="subscriber_id",
    how="left"
)

# Check that every required feature is available.

missing_values = test_data[features].isnull().sum()

print("\nMISSING TEST FEATURE VALUES")
print(missing_values)

if missing_values.sum() > 0:
    raise ValueError(
        "Missing feature values found. "
        "Do not predict until their handling is clarified."
    )


# 4. PREDICT NEXT-CYCLE RECHARGE FOR ALL TEST SUBSCRIBERS

test_data["predicted_next_recharge_inr"] = best_ridge.predict(
    test_data[features]
)


# 5. ADD SEGMENT NAMES

test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)


# 6. CALCULATE REVENUE AT RISK

test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"]
    * test_data["predicted_next_recharge_inr"]
)


# 7. SELECT TOP 15 SUBSCRIBERS

priority_list = test_data.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

required_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]

priority_list = priority_list[required_columns]


# 8. SAVE THE PRIORITY LIST

priority_list.to_csv(
    "outputs/retention_priority.csv",
    index=False
)


# 9. REPORT RESULTS

print("\nTOP 15 RETENTION PRIORITY LIST")
print(priority_list.to_string(index=False))

print("\nREVENUE AT RISK")
print(
    "Top 15 total revenue at risk (INR):",
    round(priority_list["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Actually churned among top 15:",
    int(priority_list["churned"].sum())
)

print("\nOUTPUT VERIFICATION")
print("Rows:", len(priority_list))
print("Columns:", list(priority_list.columns))

print("\nTASK 4 COMPLETED")