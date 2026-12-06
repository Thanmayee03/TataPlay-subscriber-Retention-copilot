import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

from features import build_recharge_features


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD PART A CLEANED DATASETS
# ============================================================

subscribers = pd.read_csv(
    DATA_DIR / "subscribers.csv"
)

recharges = pd.read_csv(
    DATA_DIR / "recharges.csv"
)


# ============================================================
# 3. BUILD SHARED SIX-MONTH RECHARGE FEATURES
# ============================================================

model_data = build_recharge_features(
    subscribers=subscribers,
    recharges=recharges,
    start_date="2025-10-01",
    end_date="2026-03-31",
    as_of_date="2026-03-31"
)


# ============================================================
# 4. SAVE MODELLING TABLE
# ============================================================

model_data.to_csv(
    OUTPUT_DIR / "modeling_table.csv",
    index=False
)


# ============================================================
# 5. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# ============================================================

y = model_data["churned"]

# First split: 80% remaining data, 20% test.
train_val, test = train_test_split(
    model_data,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Second split: 75% training, 25% validation.
train, validation = train_test_split(
    train_val,
    test_size=0.25,
    stratify=train_val["churned"],
    random_state=42
)


# ============================================================
# 6. SAVE THE THREE DATASETS
# ============================================================

train.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

validation.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)


# ============================================================
# 7. DISPLAY VERIFICATION RESULTS
# ============================================================

print("MODELLING TABLE")
print("Shape:", model_data.shape)

print("\nCLASS BALANCE")
print(model_data["churned"].value_counts())

print(
    "Churn percentage:",
    round(model_data["churned"].mean() * 100, 2),
    "%"
)

print("\nRECHARGE FEATURES")
print(
    "Successful recharge counts:",
    model_data["n_success_6m"].sum()
)

print(
    "Failed recharge counts:",
    model_data["n_failed_6m"].sum()
)

print(
    "Missing recency values:",
    model_data["recency_days"].isna().sum()
)

print("\nSPLIT SIZES")

print(
    "Training:",
    len(train),
    "| Churners:",
    train["churned"].sum()
)

print(
    "Validation:",
    len(validation),
    "| Churners:",
    validation["churned"].sum()
)

print(
    "Test:",
    len(test),
    "| Churners:",
    test["churned"].sum()
)

print("\nFILES SAVED")
print("outputs/modeling_table.csv")
print("outputs/train.csv")
print("outputs/validation.csv")
print("outputs/test.csv")

print("\nShared feature function used successfully.")