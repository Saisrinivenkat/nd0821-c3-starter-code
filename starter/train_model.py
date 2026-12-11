# Script to train machine learning model.

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    performance_on_categorical_slice,
    train_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"

# Load the data from the project root.
data_path = PROJECT_ROOT / "data" / "census.csv"
data = pd.read_csv(data_path, skipinitialspace=True)

# Optional: use K-fold cross validation instead of a train-test split.
train, test = train_test_split(data, test_size=0.20, random_state=42)

cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
X_train, y_train, encoder, lb = process_data(
    train, categorical_features=cat_features, label="salary", training=True
)

# Process the test data with the process_data function.
X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

# Train and save a model.
model = train_model(X_train, y_train)

MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(model, MODEL_DIR / "model.joblib", compress=3)
joblib.dump(encoder, MODEL_DIR / "encoder.joblib")
joblib.dump(lb, MODEL_DIR / "lb.joblib")

preds = inference(model, X_test)
precision, recall, fbeta = compute_model_metrics(y_test, preds)
print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {fbeta:.4f}")

# Write model performance on slices of each categorical feature.
with open(PROJECT_ROOT / "slice_output.txt", "w") as f:
    for feature in cat_features:
        for value in sorted(test[feature].unique()):
            p, r, fb = performance_on_categorical_slice(
                test, feature, value, cat_features, "salary", encoder, lb,
                model,
            )
            f.write(
                f"{feature} = {value}: Precision: {p:.4f}, "
                f"Recall: {r:.4f}, F1: {fb:.4f}\n"
            )
