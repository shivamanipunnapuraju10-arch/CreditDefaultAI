import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Select top 10 features
FEATURES = [
    "PAY_0",
    "PAY_2",
    "LIMIT_BAL",
    "PAY_4",
    "PAY_AMT1",
    "BILL_AMT1",
    "PAY_AMT2",
    "PAY_3",
    "BILL_AMT2",
    "PAY_AMT3"
]

TARGET = "default payment next month"

# Load datasets
train_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "processed", "train.csv")
)

val_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "processed", "validation.csv")
)

test_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "processed", "test.csv")
)

X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_val = val_data[FEATURES]
y_val = val_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

# Train reduced-feature model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest with 10 features...")
model.fit(X_train, y_train)

# Find best threshold using validation data
FN_COST = 5
FP_COST = 1

probabilities = model.predict_proba(X_val)[:, 1]

best_cost = float("inf")
best_threshold = 0.34

for threshold in np.arange(0.05, 0.96, 0.01):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    cost = FN_COST * fn + FP_COST * fp

    if cost < best_cost:
        best_cost = cost
        best_threshold = round(float(threshold), 2)

print("\nBest threshold:", best_threshold)
print("Validation cost:", best_cost)

# Evaluate on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

print("\n========== REDUCED MODEL TEST RESULTS ==========")
print("Features:", len(FEATURES))
print("Model: Random Forest")
print("Threshold:", best_threshold)

print("Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
print("Precision:", round(precision_score(y_test, test_predictions), 4))
print("Recall:", round(recall_score(y_test, test_predictions), 4))
print("F1 Score:", round(f1_score(y_test, test_predictions), 4))
print("ROC AUC:", round(roc_auc_score(y_test, test_probabilities), 4))
print("PR AUC:", round(average_precision_score(y_test, test_probabilities), 4))

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("Test Cost:", FN_COST * fn + FP_COST * fp)

# Save as separate model (old model remains safe)
model_folder = os.path.join(BASE_DIR, "saved_model")
os.makedirs(model_folder, exist_ok=True)

joblib.dump(
    model,
    os.path.join(model_folder, "random_forest_reduced.pkl")
)

model_info = {
    "threshold": best_threshold,
    "false_negative_cost": FN_COST,
    "false_positive_cost": FP_COST,
    "model_name": "Random Forest (10 Features)",
    "features": FEATURES
}

joblib.dump(
    model_info,
    os.path.join(model_folder, "model_info_reduced.pkl")
)

print("\nReduced model saved successfully!")