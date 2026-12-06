import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# TASK 3(a) - CORRELATION MATRIX

df = pd.read_csv("data/clean/subscribers.csv")

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = df[correlation_features].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

print("\nPAIRS WITH ABSOLUTE CORRELATION > 0.9")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        value = correlation_matrix.iloc[i, j]

        if abs(value) > 0.9:
            print(
                f"{correlation_features[i]} - "
                f"{correlation_features[j]}: {value:.3f}"
            )


# TASK 3(b) - DATA PREPARATION

df = df[df["churned"] == 0].copy()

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

X = df[features]
y = df[target]

print("\nDATASET INFORMATION")
print("Non-churned subscribers:", len(df))
print("Missing feature values:")
print(X.isnull().sum())
print("Missing target values:", y.isnull().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN-TEST SPLIT")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# TASK 3(b) - MODEL TRAINING AND HYPERPARAMETER TUNING

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

linear_model.fit(X_train, y_train)
ridge_search.fit(X_train, y_train)
lasso_search.fit(X_train, y_train)

models = {
    "Linear Regression": linear_model,
    "Ridge": ridge_search.best_estimator_,
    "Lasso": lasso_search.best_estimator_
}

print("\nBEST HYPERPARAMETERS")
print("Ridge:", ridge_search.best_params_)
print("Ridge CV R2:", round(ridge_search.best_score_, 4))
print("Lasso:", lasso_search.best_params_)
print("Lasso CV R2:", round(lasso_search.best_score_, 4))

print("\nREGRESSION MODEL PERFORMANCE")

for name, model in models.items():
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("R2:", round(r2_score(y_test, predictions), 4))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))


# TASK 3(c) - LASSO COEFFICIENT ANALYSIS

lasso_coefficients = (
    lasso_search.best_estimator_
    .named_steps["model"]
    .coef_
)

print("\nLASSO COEFFICIENTS")

for feature, coefficient in zip(features, lasso_coefficients):
    print(f"{feature}: {coefficient:.6f}")

zero_features = [
    feature
    for feature, coefficient in zip(features, lasso_coefficients)
    if coefficient == 0
]

print("\nFEATURES WITH EXACT ZERO COEFFICIENTS")
print(zero_features)


# TASK 3(d) - COEFFICIENT STABILITY

linear_coefficients = []
ridge_coefficients = []

hours_index = features.index("hours_watched_per_week")

for k in range(5):

    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_stability.fit(sample_X, sample_y)
    ridge_stability.fit(sample_X, sample_y)

    linear_coefficients.append(
        linear_stability.named_steps["model"].coef_[hours_index]
    )

    ridge_coefficients.append(
        ridge_stability.named_steps["model"].coef_[hours_index]
    )

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCOEFFICIENT STABILITY RESULTS")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print(
    "Linear Regression population standard deviation:",
    round(linear_std, 4)
)

print(
    "Ridge population standard deviation:",
    round(ridge_std, 4)
)

print("\nTASK 3 COMPLETED")