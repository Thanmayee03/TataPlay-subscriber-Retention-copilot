import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

# Audit function
def audit_dataset(df, name):
    print(f"\n{'=' * 60}")
    print(f"DATASET: {name}")
    print(f"{'=' * 60}")

    print("\n1. SHAPE")
    print(df.shape)

    print("\n2. DATA TYPES")
    print(df.dtypes)

    print("\n3. MISSING VALUE COUNT")
    print(df.isnull().sum())

    print("\n4. MISSING VALUE PERCENTAGE")
    print((df.isnull().sum() / len(df) * 100).round(2))

    print("\n5. EXACT DUPLICATE ROWS")
    print(df.duplicated().sum())


# Audit both datasets
audit_dataset(subscribers, "SUBSCRIBERS")
audit_dataset(recharges, "RECHARGES")
# Additional audit checks required by the project PDF

print("\n" + "=" * 60)
print("ADDITIONAL AUDIT CHECKS")
print("=" * 60)

# SUBSCRIBERS

print("\nSUBSCRIBERS")

print("Distinct subscriber IDs:")
print(subscribers["subscriber_id"].nunique())

print("\nAge values outside 10–100:")
print(((subscribers["age"] < 10) | (subscribers["age"] > 100)).sum())

print("\nDistinct raw city spellings:")
print(subscribers["city"].nunique())

print("\nDistinct raw auto_renew spellings:")
print(subscribers["auto_renew"].nunique())


# RECHARGES

print("\nRECHARGES")

print("Distinct recharge IDs:")
print(recharges["recharge_id"].nunique())

print("\nAmount values that are not plain numbers:")
numeric_amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print(numeric_amounts.isna().sum())

print("\nDistinct raw status spellings:")
print(recharges["status"].nunique())

print("\nRecharge records with unknown subscriber IDs:")
unknown_subscribers = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)
print(unknown_subscribers.sum())
# Inspect raw spellings before standardization

print("\n" + "=" * 60)
print("RAW VALUES FOR CLEANING")
print("=" * 60)

print("\nUnique city values:")
print(sorted(subscribers["city"].unique()))

print("\nUnique auto_renew values:")
print(sorted(subscribers["auto_renew"].unique()))