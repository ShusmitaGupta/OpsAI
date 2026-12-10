import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

#Step 1: Load dataset
df = pd.read_csv("data/server_metrics_large.csv")

#Step 2: Select monitoring features
features = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "response_time",
    "error_count"
]

X = df[features]

#Ground-truth labels from synthetic dataset
y = df["incident_label"]

#Step 3: Split the training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#Step 4: Create Isolation Forest Model
model = IsolationForest(
    n_estimators=100,
    contamination=0.15,
    random_state=42
)

#Step 5: Train model
model.fit(X_train)

#Step 6: Predict anomalies
predictions = model.predict(X_test)

#Step 7: Convert predictions into incident labels
#Isolation Forest: 1 = Normal, -1 = Anomaly
#Our dataset: 0 = Normal, 1 = incident

y_pred = (predictions == -1).astype(int)

#Step 8: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nOpsAI Model Evaluation Results")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nConfusion Matrix: ")
print(confusion_matrix(y_test, y_pred))


#Create a dataframe containing test results
results = X_test.copy()

#Add actual labels
results["actual"] = y_test

#Add predicted labels
results["predicted"] = y_pred

#Identify missed incidents
missed_incidents = results[
    (results["actual"] == 1) &
    (results["predicted"] == 0)
]

print("\nMissed Incidents: ")
print(missed_incidents.to_string(index=False))


#Experimental results on synthetic data: 
#
#contamination = 0.10
#Accuracy: 0.9850
#Precision: 1.0000
#Recall: 0.8500
#F1 Score: 0.9189
#
#contamination = 0.15
#Accuracy: 0.9650
#Precision: 0.7407
#Recall: 1.0000
#F1 Score: 0.8511
#
#These are the exploratory results, not final model performance
