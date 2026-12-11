import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    load_artifacts,
    performance_on_categorical_slice,
    save_artifacts,
    train_model,
)


@pytest.fixture
def toy_data():
    return pd.DataFrame({
        "age": [25, 38, 28, 44, 18, 50, 33, 60],
        "workclass": ["Private", "Local-gov", "Private", "Private",
                      "?", "Self-emp", "Local-gov", "Private"],
        "salary": ["<=50K", ">50K", "<=50K", ">50K",
                   "<=50K", ">50K", ">50K", "<=50K"],
    })


def test_train_model_returns_fitted_random_forest():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5)
    y = np.array([0, 0, 1, 1] * 5)
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    assert np.array_equal(inference(model, X), y)


def test_compute_model_metrics_known_values():
    y = np.array([1, 0, 1, 0])
    preds = np.array([1, 0, 0, 0])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(2 / 3)


def test_process_data_inference_reuses_training_encoder(toy_data):
    X_train, _, encoder, lb = process_data(
        toy_data, categorical_features=["workclass"], label="salary",
        training=True,
    )
    X_test, y_test, enc_out, lb_out = process_data(
        toy_data.drop(columns="salary"), categorical_features=["workclass"],
        training=False, encoder=encoder, lb=lb,
    )
    assert enc_out is encoder
    assert lb_out is lb
    assert X_test.shape[1] == X_train.shape[1]
    assert y_test.size == 0


def test_performance_on_categorical_slice_matches_full_slice(toy_data):
    cat = ["workclass"]
    X, y, encoder, lb = process_data(
        toy_data, categorical_features=cat, label="salary", training=True,
    )
    model = train_model(X, y)
    precision, recall, fbeta = performance_on_categorical_slice(
        toy_data, "workclass", "Private", cat, "salary", encoder, lb, model,
    )
    private = toy_data[toy_data["workclass"] == "Private"]
    X_p, y_p, _, _ = process_data(
        private, categorical_features=cat, label="salary", training=False,
        encoder=encoder, lb=lb,
    )
    expected = compute_model_metrics(y_p, inference(model, X_p))
    assert (precision, recall, fbeta) == pytest.approx(expected)


def test_save_and_load_artifacts_round_trip(toy_data, tmp_path):
    cat = ["workclass"]
    X, y, encoder, lb = process_data(
        toy_data, categorical_features=cat, label="salary", training=True,
    )
    model = train_model(X, y)
    save_artifacts(model, encoder, lb, tmp_path)

    loaded_model, loaded_encoder, loaded_lb = load_artifacts(tmp_path)
    assert isinstance(loaded_model, RandomForestClassifier)
    assert np.array_equal(inference(loaded_model, X), inference(model, X))
    assert loaded_lb.classes_.tolist() == lb.classes_.tolist()
    assert loaded_encoder.categories_[0].tolist() == \
        encoder.categories_[0].tolist()
