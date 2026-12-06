import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

train = pd.read_csv("outputs/train.csv")
validation = pd.read_csv("outputs/validation.csv")

target = "churned"

y_train = train[target]
y_validation = validation[target]

# --------------------------------------------------
# 2. DEFINE FEATURES
# --------------------------------------------------

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

features = numeric_features + categorical_features

X_train = train[features]
X_validation = validation[features]

# --------------------------------------------------
# 3. BUILD THE REQUIRED PREPROCESSOR
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 4. MAJORITY-CLASS BASELINE
# --------------------------------------------------

baseline_predictions = [0] * len(y_validation)

print("\n1. MAJORITY-CLASS BASELINE")
print("Accuracy:",
      round(accuracy_score(y_validation, baseline_predictions), 3))
print("Churn-class F1:",
      round(f1_score(y_validation, baseline_predictions), 3))

# --------------------------------------------------
# 5. LOGISTIC REGRESSION
# --------------------------------------------------

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_validation)

print("\n2. LOGISTIC REGRESSION")
print("Accuracy:",
      round(accuracy_score(y_validation, logistic_predictions), 3))
print("Precision:",
      round(precision_score(y_validation, logistic_predictions), 3))
print("Recall:",
      round(recall_score(y_validation, logistic_predictions), 3))
print("Churn-class F1:",
      round(f1_score(y_validation, logistic_predictions), 3))

# --------------------------------------------------
# 6. UNRESTRICTED DECISION TREE
# --------------------------------------------------

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_validation_predictions = tree_model.predict(X_validation)

print("\n3. UNRESTRICTED DECISION TREE")
print("Training accuracy:",
      round(accuracy_score(y_train, tree_train_predictions), 3))
print("Validation churn-class F1:",
      round(f1_score(y_validation, tree_validation_predictions), 3))

# --------------------------------------------------
# 7. DEFAULT RANDOM FOREST
# --------------------------------------------------

forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_validation_predictions = forest_model.predict(X_validation)

print("\n4. DEFAULT RANDOM FOREST")
print("Training accuracy:",
      round(accuracy_score(y_train, forest_train_predictions), 3))
print("Validation churn-class F1:",
      round(f1_score(y_validation, forest_validation_predictions), 3))

# --------------------------------------------------
# 8. DECISION TREE MAX_DEPTH SWEEP
# --------------------------------------------------

print("\n5. DECISION TREE MAX_DEPTH SWEEP")

print(f"{'Depth':<10}{'Training Accuracy':<22}{'Validation F1'}")

depth_results = []

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    validation_predictions = depth_model.predict(X_validation)

    train_accuracy = accuracy_score(y_train, train_predictions)
    validation_f1 = f1_score(y_validation, validation_predictions)

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": train_accuracy,
        "validation_f1": validation_f1
    })

    print(
        f"{depth:<10}"
        f"{train_accuracy:<22.3f}"
        f"{validation_f1:.3f}"
    )

# Save depth results for reference
pd.DataFrame(depth_results).to_csv(
    "outputs/tree_depth_results.csv",
    index=False
)

print("\nDepth results saved to outputs/tree_depth_results.csv")