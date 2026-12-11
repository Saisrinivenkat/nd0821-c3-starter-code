from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from starter.ml.data import process_data


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def save_artifacts(model, encoder, lb, model_dir):
    """
    Saves the trained model, encoder, and label binarizer to `model_dir`.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    encoder : OneHotEncoder
        Fitted encoder from training.
    lb : LabelBinarizer
        Fitted label binarizer from training.
    model_dir : str or pathlib.Path
        Directory to write the artifacts to. Created if it does not exist.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib", compress=3)
    joblib.dump(encoder, model_dir / "encoder.joblib")
    joblib.dump(lb, model_dir / "lb.joblib")


def load_artifacts(model_dir):
    """
    Loads the model, encoder, and label binarizer saved by `save_artifacts`.

    Inputs
    ------
    model_dir : str or pathlib.Path
        Directory containing the saved artifacts.
    Returns
    -------
    model : RandomForestClassifier
    encoder : OneHotEncoder
    lb : LabelBinarizer
    """
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    encoder = joblib.load(model_dir / "encoder.joblib")
    lb = joblib.load(model_dir / "lb.joblib")
    return model, encoder, lb


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label,
    encoder, lb, model
):
    """
    Computes precision, recall, and F1 on the rows of `data` where
    `column_name` equals `slice_value`.

    Inputs
    ------
    data : pd.DataFrame
        Raw (unprocessed) data containing the features and label.
    column_name : str
        Categorical column used to slice the data.
    slice_value : str
        Value of `column_name` that selects the slice.
    categorical_features : list[str]
        Names of the categorical features.
    label : str
        Name of the label column.
    encoder : OneHotEncoder
        Fitted encoder from training.
    lb : LabelBinarizer
        Fitted label binarizer from training.
    model : RandomForestClassifier
        Trained machine learning model.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    slice_df = data[data[column_name] == slice_value]
    X_slice, y_slice, _, _ = process_data(
        slice_df,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    preds = inference(model, X_slice)
    return compute_model_metrics(y_slice, preds)
