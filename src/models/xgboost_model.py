
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from src.data.load_data import load_data
from src.data.split import split_data
from src.data.preprocessing import build_model_pipeline

# 1. CONFIGURATION

RANDOM_STATE = 42

MODEL_NAME = "xgboost"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "models"
    / "xgboost_baseline.joblib"
)

# 2. BUILD XGBOOST MODEL

def build_xgboost_model(
    random_state: int = RANDOM_STATE
) -> Pipeline:

    estimator = XGBClassifier(
        objective="binary:logistic",
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=1,
        gamma=0,
        reg_alpha=0,
        reg_lambda=1,
        scale_pos_weight=1,
        eval_metric="logloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=4
    )

    pipeline = build_model_pipeline(
        estimator=estimator,
        model_name=MODEL_NAME
    )

    return pipeline

# 3. TRAIN XGBOOST MODEL

def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE
) -> Pipeline:

    pipeline = build_xgboost_model(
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

def save_xgboost_model(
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

def load_xgboost_model(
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

    print("XGBOOST BASELINE")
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
    print("\nTraining XGBoost...")

    model = train_xgboost_model(
        X_train,
        y_train
    )

    print("Training completed!")

    # Get trained estimator
    estimator = model.named_steps["model"]

    print("\nClasses:", model.classes_)

    print(
        "Number of boosting rounds:",
        estimator.get_booster().num_boosted_rounds()
    )

    print(
        "Number of processed features:",
        estimator.n_features_in_
    )

    # Predict on training sample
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

    # Save model
    save_xgboost_model(model)

    # Reload and verify model
    loaded_model = load_xgboost_model()

    loaded_proba = predict_default_probability(
        loaded_model,
        X_sample
    )

    np.testing.assert_allclose(
        y_proba,
        loaded_proba
    )

    print("\nModel loading verification: PASSED")

    print("\nXGBOOST COMPLETED SUCCESSFULLY!")
