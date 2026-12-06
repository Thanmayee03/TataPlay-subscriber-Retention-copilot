import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load the three datasets
train = pd.read_csv("outputs/train.csv")
validation = pd.read_csv("outputs/validation.csv")

# Correct feature columns
numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

# Leakage columns
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

# Target
y_train = train["churned"]
y_validation = validation["churned"]

# Function to build and evaluate a pipeline
def run_experiment(numeric_cols, categorical_cols, label):

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_cols
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_cols
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    X_train = train[numeric_cols + categorical_cols]
    X_validation = validation[numeric_cols + categorical_cols]

    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    f1 = f1_score(y_validation, predictions)

    print(f"\n{label}")
    print("Accuracy:", round(accuracy, 3))
    print("Churn-class F1:", round(f1, 3))


# Experiment 1: Incorrectly includes leakage columns
run_experiment(
    numeric_features + leakage_numeric,
    categorical_features + leakage_categorical,
    "WITH LEAKAGE"
)

# Experiment 2: Correctly excludes leakage columns
run_experiment(
    numeric_features,
    categorical_features,
    "WITHOUT LEAKAGE"
)