import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

segment_names = {
    0: "Casual Viewers",
    1: "Regular Subscribers",
    2: "Premium Engaged Subscribers",
    3: "At-Risk"
}

df["segment_name"] = df["segment_id"].map(segment_names)

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv("outputs/segments.csv", index=False)

print("SEGMENT FILE CREATED")
print("Number of rows:", len(segments))
print("Columns:", list(segments.columns))
print("\nSegment counts:")
print(segments["segment_name"].value_counts())