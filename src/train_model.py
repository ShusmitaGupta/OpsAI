import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

#Load monitoring dataset
df = pd.read_csv("data/server_metrics_large.csv")

#Select the same features used during evaluation
features = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "response_time",
    "error_count"
]

X = df[features]

#Train selected Isolation Forest Configuration
model = IsolationForest(
    n_estimators=100,
    contamination=0.10,
    random_state=42
)

model.fit(X)

#Save model and feature order together
model_path = Path("models/isolation_forest.joblib")

joblib.dump(
    {"model": model, "features": features},
    model_path
)

print("OpsAI model saved successfully")
print("Model location:", model_path)
