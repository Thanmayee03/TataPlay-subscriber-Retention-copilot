import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV


# --------------------------------------------------
# 1. LOAD TRAINING DATA ONLY
# --------------------------------------------------

train = pd.read_csv("outputs/train.csv")

X_train = train.drop(columns=[
    "churned",
    "subscriber_id",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])

y_train = train["churned"]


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


# --------------------------------------------------
# 3. BUILD PREPROCESSING PIPELINE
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
# 4. STRATIFIED 5-FOLD CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 5. LOGISTIC REGRESSION GRID SEARCH
# --------------------------------------------------

logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    return_train_score=False
)

logistic_search.fit(X_train, y_train)

logistic_best_index = logistic_search.best_index_

print("\nLOGISTIC REGRESSION RESULTS")
print("Number of combinations:", len(logistic_grid["classifier__C"]))
print("Number of model fits:", len(logistic_grid["classifier__C"]) * 5)
print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:",
      round(logistic_search.best_score_, 3))
print("CV F1 standard deviation:",
      round(
          logistic_search.cv_results_["std_test_score"][
              logistic_best_index
          ], 3
      ))


# --------------------------------------------------
# 6. RANDOM FOREST GRID SEARCH
# --------------------------------------------------

forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

forest_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    return_train_score=False
)

forest_search.fit(X_train, y_train)

forest_best_index = forest_search.best_index_

print("\nRANDOM FOREST RESULTS")
print("Number of combinations:",
      len(forest_search.cv_results_["params"]))

print("Number of model fits:",
      len(forest_search.cv_results_["params"]) * 5)

print("Best parameters:", forest_search.best_params_)

print("Best mean CV F1:",
      round(forest_search.best_score_, 3))

print("CV F1 standard deviation:",
      round(
          forest_search.cv_results_["std_test_score"][
              forest_best_index
          ], 3
      ))


# --------------------------------------------------
# 7. COMPARE MODEL CONSISTENCY
# --------------------------------------------------

logistic_std = logistic_search.cv_results_[
    "std_test_score"
][logistic_best_index]

forest_std = forest_search.cv_results_[
    "std_test_score"
][forest_best_index]

print("\nMODEL CONSISTENCY")
print("Logistic Regression standard deviation:",
      round(logistic_std, 3))

print("Random Forest standard deviation:",
      round(forest_std, 3))

if logistic_std < forest_std:
    print("More consistent: Logistic Regression")
else:
    print("More consistent: Random Forest")


print("\nCROSS-VALIDATION COMPLETED")

joblib.dump(
    logistic_search.best_estimator_,
    "outputs/logistic_tuned.joblib"
)

joblib.dump(
    forest_search.best_estimator_,
    "outputs/forest_tuned.joblib"
)

print("\nTUNED MODELS SAVED")