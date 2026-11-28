
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.load_data import load_data
from src.data.split import split_data
from src.data.preprocessing import build_model_pipeline


# 1. CONFIGURATION

RANDOM_STATE = 42
MAX_ITER = 1000

MODEL_NAME = "logistic_regression"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "models"
    / "logistic_baseline.joblib"
)

# 2. BUILD LOGISTIC REGRESSION MODEL

def build_logistic_model(
    random_state: int = RANDOM_STATE
) -> Pipeline:

    estimator = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=MAX_ITER,
        class_weight=None,
        random_state=random_state
    )

    pipeline = build_model_pipeline(
        estimator=estimator,
        model_name=MODEL_NAME
    )

    return pipeline

# 3. TRAIN LOGISTIC REGRESSION MODEL

def train_logistic_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE
) -> Pipeline:

    pipeline = build_logistic_model(
        random_state=random_state
    )

    pipeline.fit(X_train, y_train)

    return pipeline

# 4. PREDICT DEFAULT PROBABILITY

def predict_default_probability(
    model: Pipeline,
    X: pd.DataFrame
) -> np.ndarray:

    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Unexpected class order")

    y_proba = model.predict_proba(X)[:, 1]

    return y_proba

# 5. SAVE TRAINED MODEL

def save_logistic_model(
    model: Pipeline,
    path: Path = MODEL_PATH
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, path)

    print("Model saved to:", path)

# 6. LOAD TRAINED MODEL


def load_logistic_model(
    path: Path = MODEL_PATH
) -> Pipeline:

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}"
        )

    model = joblib.load(path)

    return model

# 7. TEST MODEL

if __name__ == "__main__":

    print("LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    # Load dataset
    X, y = load_data()

    # Split dataset
    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    print("Training set:", X_train.shape)
    print("Calibration set:", X_cal.shape)
    print("Testing set:", X_test.shape)

    # Train model
    print("\nTraining Logistic Regression...")

    model = train_logistic_model(
        X_train,
        y_train
    )

    print("Training completed!")

    # Check training convergence
    estimator = model.named_steps["model"]

    print("\nClasses:", model.classes_)
    print("Number of iterations:", estimator.n_iter_)
    print("Number of coefficients:", estimator.coef_.shape[1])

    # Predict on a small training sample
    X_sample = X_train.iloc[:10]

    y_proba = predict_default_probability(
        model,
        X_sample
    )

    y_pred = (y_proba >= 0.5).astype(int)

    # Validate probabilities
    if not np.isfinite(y_proba).all():
        raise ValueError("Invalid probability values")

    if not np.all((y_proba >= 0) & (y_proba <= 1)):
        raise ValueError("Probabilities must be between 0 and 1")

    # Display sample predictions
    prediction_summary = pd.DataFrame({
        "Actual": y_train.loc[X_sample.index],
        "Probability_Default": y_proba,
        "Prediction": y_pred
    })

    print("\nSAMPLE TRAINING PREDICTIONS")
    print(prediction_summary)

    # Save trained pipeline
    save_logistic_model(model)

    # Verify saved model
    loaded_model = load_logistic_model()

    loaded_proba = predict_default_probability(
        loaded_model,
        X_sample
    )

    np.testing.assert_allclose(
        y_proba,
        loaded_proba
    )

    print("\nModel loading verification: PASSED")

    print("\nLOGISTIC REGRESSION COMPLETED SUCCESSFULLY!")
