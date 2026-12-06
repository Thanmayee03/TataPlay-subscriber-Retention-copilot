import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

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

kmeans.fit(X_scaled)

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber)

distances = cdist(
    new_scaled,
    kmeans.cluster_centers_,
    metric="euclidean"
)[0]

predicted_segment = kmeans.predict(new_scaled)[0]

print("DISTANCE TO EACH CENTROID")

for segment_id, distance in enumerate(distances):
    print(f"Segment {segment_id}: {distance:.4f}")

nearest_segment = distances.argmin()

print("\nNearest centroid:", nearest_segment)
print("KMeans prediction:", predicted_segment)

print(
    "Assignment agrees:",
    nearest_segment == predicted_segment
)