import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Load training and full datasets
train = pd.read_csv("outputs/train.csv")
full_data = pd.read_csv("outputs/modeling_table.csv")

# Target column
target = "churned"

# Twelve numeric features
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

# Four categorical features
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Numeric preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Separate training features
X_train = train[numeric_features + categorical_features]

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Retrieve learned preprocessing statistics
age_median = (
    preprocessor.named_transformers_["numeric"]
    .named_steps["imputer"]
    .statistics_[1]
)

tenure_scaler_mean = (
    preprocessor.named_transformers_["numeric"]
    .named_steps["scaler"]
    .mean_[0]
)

full_tenure_mean = full_data["tenure_months"].mean()

# Verify missing values after transformation
if hasattr(X_train_transformed, "toarray"):
    transformed_array = X_train_transformed.toarray()
else:
    transformed_array = X_train_transformed

print("PREPROCESSING RESULTS")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Output columns:", len(feature_names))

print("\nLEARNED STATISTICS")
print("Median age:", age_median)
print("Training scaler mean - tenure:", round(tenure_scaler_mean, 2))
print("Full-data mean - tenure:", round(full_tenure_mean, 2))

print("\nMISSING VALUE CHECK")
print("Missing values after transformation:",
      pd.isna(transformed_array).sum())

print("\nPREPROCESSING COMPLETED")