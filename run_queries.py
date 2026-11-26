import sqlite3
import pandas as pd

# 1. Connect to SQLite database
connection = sqlite3.connect("data/tataplay.db")

# 2. Read SQL queries from the required SQL file
with open("sql/queries.sql", "r") as file:
    sql_content = file.read()

queries = [
    query.strip()
    for query in sql_content.split(";")
    if query.strip()
]

print("Total SQL queries found:", len(queries))

# 3. Execute Query 1: Revenue by Plan
print("\n" + "=" * 60)
print("QUERY 1: REVENUE BY PLAN")
print("=" * 60)

q1 = pd.read_sql_query(queries[0], connection)
print(q1.to_string(index=False))

# 4. Execute Query 2: Never Successfully Recharged
print("\n" + "=" * 60)
print("QUERY 2: NEVER SUCCESSFULLY RECHARGED")
print("=" * 60)

q2 = pd.read_sql_query(queries[1], connection)

print("Total subscribers:", len(q2))
print("Subscribers with zero tenure:",
      (q2["tenure_months"] == 0).sum())

# 5. Execute Query 3: City-wise Ranking
print("\n" + "=" * 60)
print("QUERY 3: CITY-WISE RANKING")
print("=" * 60)

q3 = pd.read_sql_query(queries[2], connection)

print("\nSubscribers with RANK() = 1 in each city:")

print(
    q3[q3["rank_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print("\nFirst four Kolkata subscribers:")

print(
    q3[q3["city"] == "Kolkata"]
    .head(4)
    .to_string(index=False)
)

# 6. Execute Query 4: Running Total
print("\n" + "=" * 60)
print("QUERY 4: RUNNING TOTAL")
print("=" * 60)

q4 = pd.read_sql_query(queries[3], connection)

print(q4.to_string(index=False))

print("\nFinal running total:", q4["running_total"].iloc[-1])

# 7. Close database connection
connection.close()

print("\nAll four SQL queries executed successfully!")