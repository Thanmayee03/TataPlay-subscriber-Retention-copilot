import pandas as pd

# 1. Load raw subscribers dataset
subscribers = pd.read_csv("data/raw/subscribers.csv")

print("Original shape:", subscribers.shape)

# 2. Remove exact duplicate rows
subscribers = subscribers.drop_duplicates()

print("After removing duplicates:", subscribers.shape)

# 3. Standardize city names
subscribers["city"] = subscribers["city"].str.strip().str.lower()

city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

subscribers["city"] = subscribers["city"].map(city_mapping)

# 4. Standardize auto_renew values
auto_renew_mapping = {
    "y": "Yes",
    "yes": "Yes",
    "n": "No",
    "no": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"].str.strip().str.lower().map(auto_renew_mapping)
)

# 5. Convert invalid ages into missing values
subscribers.loc[
    (subscribers["age"] < 10) | (subscribers["age"] > 100),
    "age"
] = pd.NA

# 6. Display cleaning results
print("\nFINAL SHAPE:")
print(subscribers.shape)

print("\nCITY COUNTS:")
print(subscribers["city"].value_counts())

print("\nAUTO RENEW COUNTS:")
print(subscribers["auto_renew"].value_counts())

print("\nMISSING VALUES AFTER CLEANING:")
print(subscribers.isnull().sum())

print("\nCHURN COUNT:")
print(subscribers["churned"].value_counts())

print("\nCHURN PERCENTAGE:")

print(round(subscribers["churned"].mean() * 100, 2))
# 7. Save cleaned subscribers dataset
subscribers.to_csv("data/clean/subscribers.csv", index=False)

print("\nCleaned subscribers dataset saved successfully!")