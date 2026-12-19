
import os
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "system_behavior.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Define features
features = [
    "cpu_usage",
    "memory_usage",
    "network_sent",
    "network_received",
    "disk_read",
    "disk_write"
]

# 3. Separate normal and anomalous observations
normal_data = df[df["label"] == 0]
anomaly_data = df[df["label"] == 1]

X_normal = normal_data[features]

# 4. Split normal observations
X_train, X_test = train_test_split(
    X_normal,
    test_size=0.2,
    random_state=42
)

# 5. Prepare test dataset
X_test_combined = pd.concat(
    [X_test, anomaly_data[features]],
    ignore_index=True
)

y_test = np.concatenate([
    np.zeros(len(X_test)),
    np.ones(len(anomaly_data))
])

# 6. Create and train model
model = IsolationForest(
    n_estimators=100,
    max_samples="auto",
    contamination=0.01,
    random_state=42
)

model.fit(X_train)

print("\nModel training completed!")

# 7. Predict anomalies
predictions = model.predict(X_test_combined)

# Convert predictions: -1 = anomaly, 1 = normal
predictions = np.where(predictions == -1, 1, 0)

# 8. Calculate anomaly scores
anomaly_scores = model.decision_function(X_test_combined)

# 9. Evaluate model
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Accuracy:", accuracy_score(y_test, predictions))

# 10. Save predictions and scores
results_df = X_test_combined.copy()

results_df["actual_label"] = y_test
results_df["predicted_label"] = predictions
results_df["anomaly_score"] = anomaly_scores

results_df.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")
