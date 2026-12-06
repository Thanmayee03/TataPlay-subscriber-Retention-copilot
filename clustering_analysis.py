import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

print("Missing values:")
print(X.isnull().sum())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette_score(X_scaled, labels)
    })

results_df = pd.DataFrame(results)

print("\nK-MEANS RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv("outputs/kmeans_metrics.csv", index=False)

print("\nSaved: outputs/kmeans_metrics.csv")