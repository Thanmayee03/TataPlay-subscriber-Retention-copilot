import pandas as pd

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = df[features].corr()

print("CORRELATION MATRIX")
print(correlation_matrix.round(3))

print("\nPAIRS WITH ABSOLUTE CORRELATION > 0.9")

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{features[i]} - {features[j]}: "
                f"{correlation:.3f}"
            )