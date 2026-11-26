import pandas as pd
import sqlite3

# 1. Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# 2. Connect to SQLite database
connection = sqlite3.connect("data/tataplay.db")

# 3. Store DataFrames as SQLite tables
subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

# 4. Verify table names and row counts
cursor = connection.cursor()

print("DATABASE TABLES AND ROW COUNTS")

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]

    print(f"{table}: {count} rows")

# 5. Close database connection
connection.close()

print("\nSQLite database created successfully!")