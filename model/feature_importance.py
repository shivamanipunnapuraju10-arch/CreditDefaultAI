import os
import pickle
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "saved_model", "random_forest_model.pkl"
)

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

features = model.feature_names_in_
importance = model.feature_importances_

result = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

result = result.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RANKING")
print(result.to_string(index=False))

print("\nTOP 10 FEATURES")
print(result.head(10).to_string(index=False))