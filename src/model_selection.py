import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

#Load the larger dataset
df = pd.read_csv("data/server_metrics_large.csv")

#Select input features
features = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "response_time",
    "error_count"
]

X = df[features]
y = df["incident_label"]

#First split: 60% training, 40% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

#Second split: Divide remaining data equally
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

#Display dataset sizes
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

#Display incident distribution
print("\nTraining incidents:", y_train.sum())
print("Validation incidents:", y_val.sum())
print("Testing incidents:", y_test.sum())

#Compare different coontamination values
contamination_values = [0.10, 0.15]

#Store model evaluation results
model_results = []

for contamination in contamination_values:
    print("Testing contamination:", contamination)

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42
    )

#Train using training data
    model.fit(X_train)

#Predict using validation data
    predictions = model.predict(X_val)

#Convert predictions: 
#-1 = anomaly becomes 1 = incident
# 1 = normal becomes 0 = normal
    y_pred = (predictions == -1).astype(int)

#Calculate ealuation metrics
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    model_results.append({
        "contamination": contamination,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(f"\nContamination: {contamination}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1:.4f}")

#Convert results into a Dataframe
results_df = pd.DataFrame(model_results)

#Display both model results
print("\nModel Comparison results:")
print(results_df.to_string(index=False))

results_df.to_csv(
    "data/model_comparison.csv",
    index=False
)

#Selected model based on validation F1-score
best_contamination = 0.10

#Create selected model
best_model = IsolationForest(
    n_estimators=100,
    contamination=best_contamination,
    random_state=42
)

#train using training data only
best_model.fit(X_train)

#Predict using reversed test data
test_predictions = best_model.predict(X_test)

#Convert predictions to incident labels
y_test_pred = (test_predictions == -1).astype(int)

#Evaluate selected model
test_precision = precision_score(
    y_test, y_test_pred, zero_division=0
)

test_recall = recall_score(
    y_test, y_test_pred, zero_division=0
)

test_f1 = f1_score(
    y_test, y_test_pred, zero_division=0
)

print ("\nSelected Model Test Results")
print(f"Contamination: {best_contamination}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1 Score: {test_f1:.4f}")

