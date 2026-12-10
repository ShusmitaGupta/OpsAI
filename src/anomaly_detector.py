import pandas as pd
from sklearn.ensemble import IsolationForest

#Step 1: Load dataset
df = pd.read_csv("data/server_metrics.csv")

#Step 2: Standardize column names
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ","_")

df = df.rename(columns={
    "cpu" : "cpu_usage",
    "memory" : "memory_usage",
    "disk" : "disk_usage"
})

#Step 3: Select ML Features
features = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "response_time",
    "error_count"
]

#Step 4: Prepare numerical data
X = df[features].apply(pd.to_numeric, errors="raise")

#Step 5: Create Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=0.25,
    random_state=42
)

#Step 6: Train the model
model.fit(X)

#Step 7: Predict Anomalies
df["anomaly"] = model.predict(X)

#Calculate anomaly scores
df["anomaly_scores"] = model.decision_function(X)
print("Available columns: ", df.columns.tolist())

#Display results
print("\nAnomaly Scores: ")

print(
    df[
        [
            "timestamp",
            "cpu_usage",
            "memory_usage",
            "anomaly",
            "anomaly_scores"
        ]
    ].to_string(index=False)
)

#Step 8: Display results
print(df[["timestamp", "cpu_usage", "memory_usage", "anomaly"]])

print("\nAnomaly Detection Summary: ")
print(df["anomaly"].value_counts())

#Display only anomalous records
anomalies = df[df["anomaly"] == -1]

print("\nDetected Anomalies: ")
print(anomalies.to_string(index=False))

