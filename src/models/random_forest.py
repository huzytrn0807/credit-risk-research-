from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.load_data import load_data
from src.data.preprocessing import build_model_pipeline
from src.data.split import split_data

RANDOM_STATE = 42
MODEL_NAME = "random_forest"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "random_forest_baseline.joblib"


def build_random_forest_model(
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    estimator = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight=None,
        random_state=random_state,
        n_jobs=4,
    )

    pipeline = build_model_pipeline(
        estimator=estimator,
        model_name=MODEL_NAME,
    )

    return pipeline


def train_random_forest_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    pipeline = build_random_forest_model(random_state=random_state)
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_default_probability(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Unexpected class order")

    y_proba = model.predict_proba(X)[:, 1]
    return y_proba


def save_random_forest_model(
    model: Pipeline,
    path: Path = MODEL_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print("Model saved to:", path)


def load_random_forest_model(
    path: Path = MODEL_PATH,
) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


if __name__ == "__main__":
    print("RANDOM FOREST BASELINE")
    print("=" * 60)

    X, y = load_data()
    X_train, X_cal, X_test, y_train, y_cal, y_test = split_data(X, y)

    print("Training set:", X_train.shape)
    print("Calibration set:", X_cal.shape)
    print("Testing set:", X_test.shape)

    model = train_random_forest_model(X_train, y_train)
    estimator = model.named_steps["model"]

    print("\nClasses:", model.classes_)
    print("Number of trees:", len(estimator.estimators_))
    print("Number of processed features:", estimator.n_features_in_)

    X_sample = X_train.iloc[:10]
    y_proba = predict_default_probability(model, X_sample)
    y_pred = (y_proba >= 0.5).astype(int)

    if not np.isfinite(y_proba).all():
        raise ValueError("Invalid probability values")

    if not np.all((y_proba >= 0) & (y_proba <= 1)):
        raise ValueError("Probabilities must be between 0 and 1")

    prediction_summary = pd.DataFrame({
        "Actual": y_train.loc[X_sample.index],
        "Probability_Default": y_proba,
        "Prediction": y_pred,
    })

    print("\nSAMPLE TRAINING PREDICTIONS")
    print(prediction_summary)

    save_random_forest_model(model)
    loaded_model = load_random_forest_model()
    loaded_proba = predict_default_probability(loaded_model, X_sample)

    np.testing.assert_allclose(y_proba, loaded_proba)
    print("\nModel loading verification: PASSED")
    print("\nRANDOM FOREST COMPLETED SUCCESSFULLY!")