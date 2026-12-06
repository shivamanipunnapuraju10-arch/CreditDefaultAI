import pandas as pd
import os

from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load training data
train_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "processed", "train.csv")
)

X_train = train_data.drop(columns=["default payment next month"])
y_train = train_data["default payment next month"]

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 10 features
print("\n========== TOP 10 IMPORTANT FEATURES ==========")
print(importance.head(10).to_string(index=False))

# Save feature ranking
output_path = os.path.join(
    BASE_DIR, "dataset", "processed", "feature_importance.csv"
)

importance.to_csv(output_path, index=False)

print("\nFeature ranking saved successfully!")