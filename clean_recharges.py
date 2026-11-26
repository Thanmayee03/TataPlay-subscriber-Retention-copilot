import pandas as pd

# 1. Load raw recharge dataset
recharges = pd.read_csv("data/raw/recharges.csv")

# Load cleaned subscribers dataset
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Original recharge shape:", recharges.shape)

# 2. Remove exact duplicate rows
recharges = recharges.drop_duplicates()

print("After removing duplicates:", recharges.shape)

# 3. Remove recharge records with unknown subscriber IDs
valid_subscriber_ids = subscribers["subscriber_id"]

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

print("After removing unknown subscribers:", recharges.shape)

# 4. Standardize status values
recharges["status"] = (
    recharges["status"].str.strip().str.lower()
)

# 5. Convert amount_inr into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Identify amounts that could not be converted
invalid_amounts = recharges["amount_inr"].isna()

print("Invalid amounts requiring rebuilding:", invalid_amounts.sum())

# 6. Rebuild invalid amounts using subscriber recharge amounts
monthly_amount_mapping = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amount_mapping)
)

# 7. Convert recharge_date into date format
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# 8. Display cleaning results
print("\nFINAL SHAPE:")
print(recharges.shape)

print("\nSTATUS COUNTS:")
print(recharges["status"].value_counts())

print("\nMISSING VALUES:")
print(recharges.isnull().sum())

print("\nSUCCESSFUL RECHARGE AMOUNT:")
successful_amount = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print(successful_amount)

# 9. Save cleaned recharge dataset
recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

print("\nCleaned recharges dataset saved successfully!")