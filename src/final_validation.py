import pandas as pd
import numpy as np

import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

#Use a different seed for fresh data
rng = np.random.default_rng(2026)

#Number of Validation records
n=500

#Generate timestamps
timestamps = pd.date_range(
    start="2027-01-01 00:00:00",
    periods=n,
    freq="5min"
)

#Generate normal monitoring data 
df= pd.DataFrame({
    "timestamp": timestamps,
    "cpu_usage": rng.normal(40,10,n).clip(5,100),
    "memory_usage": rng.normal(50,10,n).clip(5,100),
    "disk_usage": rng.normal(55,8,n).clip(5,100),
    "response_time": rng.normal(150,30,n).clip(10),
    "error_count": rng.poisson(1, n),
    "incident_label": 0
})

#Select 50 records for simulated incidents
incident_indices = rng.choice(
    n,
    size=50,
    replace=False
)

incident_types = rng.choice(
    [
        "cpu_spike",
        "memory_pressure",
        "disk_pressure",
        "latency_spike",
        "error_spike"
    ],
    size=50
)

#Inject simulated incidents
for idx, incident in zip(incident_indices, incident_types):
    df.loc[idx, "incident_label"] = 1

    if incident == "cpu_spike":
        df.loc[idx, "cpu_usage"] = rng.uniform(90,100)

    elif incident == "memory_pressure":
        df.loc[idx, "memory_usage"] = rng.uniform(90,100)

    elif incident == "disk_pressure":
        df.loc[idx, "disk_usage"] = rng.uniform(90,100)

    elif incident == "latency_spike":
        df.loc[idx, "response_time"] = rng.uniform(1500,4000)

    elif incident == "error_spike":
        df.loc[idx, "error_count"] = rng.integers(15,40)

#Save fresh validation dataset
df.to_csv(
    "data/final_validation_data.csv",
    index=False
)

print("Fresh validation dataset generated successfully!")
print("Total records:", len(df))
print("\nIncident distribution:")
print(df["incident_label"].value_counts())

#--------------------------------------------------------------
#Final Model Evaluation
#--------------------------------------------------------------

#Load the saved model
model_bundle = joblib.load("models/isolation_forest.joblib")

model = model_bundle["model"]
features = model_bundle["features"]

#Prepare input features
X_final = df[features]

#Actual input labels
y_final = df["incident_label"]

#Predict anomalies
predictions = model.predict(X_final)

#Convert predictions into 0 and 1
y_pred = (predictions == -1).astype(int)

#Calculate evaluation metrics
accuracy = accuracy_score(y_final, y_pred)
precision = precision_score(y_final, y_pred, zero_division=0)
recall = recall_score(y_final, y_pred, zero_division=0)
f1 = f1_score(y_final, y_pred, zero_division=0)

#Display results
print("\nOpsAI Final Model Evaluation")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_final,y_pred))