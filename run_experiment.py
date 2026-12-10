
import argparse
import importlib
import json

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve

from src.data.load_data import load_data
from src.data.split import split_data

from src.models.logistic import build_logistic_model
from src.models.xgboost_model import build_xgboost_model


# 1. CONFIGURATION


RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5
N_CALIBRATION_BINS = 10

PROJECT_ROOT = Path(__file__).resolve().parent

TUNING_DIR = PROJECT_ROOT / "results" / "tuning"

OUTPUT_DIR = PROJECT_ROOT / "results" / "final"


MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost"
]


CALIBRATION_METHODS = [
    "uncalibrated",
    "sigmoid",
    "isotonic"
]


COST_SCENARIOS = [
    (1, 1),
    (1, 5),
    (1, 10)
]


REQUIRED_INTERFACES = {
    "src.models.random_forest": [
        "build_random_forest_model"
    ],
    "src.evaluation": [
        "evaluate_model"
    ],
    "src.calibration": [
        "calibrate_model"
    ],
    "src.cost_analysis": [
        "calculate_cost"
    ]
}

# 2. CHECK PROJECT READINESS


def check_project_readiness() -> bool:

    errors = []

    print("PROJECT READINESS CHECK")
    print("=" * 60)

    # Check required modules and functions
    for module_name, function_names in (
        REQUIRED_INTERFACES.items()
    ):

        try:

            module = importlib.import_module(
                module_name
            )

            for function_name in function_names:

                function = getattr(
                    module,
                    function_name,
                    None
                )

                if not callable(function):

                    errors.append(
                        f"Missing function: "
                        f"{module_name}.{function_name}"
                    )

                else:

                    print(
                        f"[READY] "
                        f"{module_name}.{function_name}"
                    )

        except ImportError as error:

            errors.append(
                f"Cannot import {module_name}: {error}"
            )

    # Check best hyperparameter files
    for model_name in MODEL_NAMES:

        params_path = (
            TUNING_DIR
            / f"{model_name}_best_params.json"
        )

        if not params_path.exists():

            errors.append(
                f"Missing tuning file: {params_path.name}"
            )

        else:

            print(f"[READY] {params_path.name}")

    # Display readiness status
    if errors:

        print("\nPROJECT IS NOT READY")

        for error in errors:

            print(f"[MISSING] {error}")

        return False

    print("\nALL REQUIRED COMPONENTS ARE READY")

    return True

# 3. LOAD BEST HYPERPARAMETERS

def load_best_params(
    model_name: str
) -> dict:

    if model_name not in MODEL_NAMES:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    params_path = (
        TUNING_DIR
        / f"{model_name}_best_params.json"
    )

    if not params_path.exists():

        raise FileNotFoundError(
            f"Missing tuning file: {params_path}"
        )

    with open(
        params_path,
        "r",
        encoding="utf-8"
    ) as file:

        best_params = json.load(file)

    if not isinstance(best_params, dict):

        raise ValueError(
            "Hyperparameters must be a dictionary"
        )

    for parameter in best_params:

        if not parameter.startswith("model__"):

            raise ValueError(
                f"Invalid parameter: {parameter}"
            )

    return best_params


# 4. BUILD AND TRAIN TUNED MODELS

def train_tuned_models(
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> dict:

    from src.models.random_forest import (
        build_random_forest_model
    )

    model_builders = {
        "logistic_regression":
            build_logistic_model,

        "random_forest":
            build_random_forest_model,

        "xgboost":
            build_xgboost_model
    }

    trained_models = {}

    for model_name, builder in model_builders.items():

        print(f"\nTraining {model_name}...")

        # Build a new pipeline
        model = builder(
            random_state=RANDOM_STATE
        )

        # Load selected hyperparameters
        best_params = load_best_params(
            model_name
        )

        # Apply selected hyperparameters
        model.set_params(**best_params)

        # Train using training data only
        model.fit(
            X_train,
            y_train
        )

        trained_models[model_name] = model

        print(f"[SUCCESS] {model_name}")

    return trained_models

# 5. CREATE CALIBRATED MODEL VARIANTS

def create_calibrated_models(
    trained_models: dict,
    X_cal: pd.DataFrame,
    y_cal: pd.Series
) -> dict:

    from src.calibration import calibrate_model

    model_variants = {}

    for model_name, model in trained_models.items():

        # Original model without calibration
        model_variants[
            (model_name, "uncalibrated")
        ] = model

        # Calibrated models
        for method in ["sigmoid", "isotonic"]:

            print(
                f"Calibrating {model_name} "
                f"with {method}..."
            )

            calibrated_model = calibrate_model(
                deepcopy(model),
                X_cal,
                y_cal,
                method=method
            )

            model_variants[
                (model_name, method)
            ] = calibrated_model

    return model_variants

# 6. PREDICT DEFAULT PROBABILITY

def predict_default_probability(
    model,
    X: pd.DataFrame
) -> np.ndarray:

    if not np.array_equal(
        model.classes_,
        [0, 1]
    ):

        raise ValueError(
            "Unexpected class order"
        )

    y_proba = model.predict_proba(X)[:, 1]

    y_proba = np.asarray(y_proba)

    if y_proba.shape != (len(X),):

        raise ValueError(
            "Invalid probability shape"
        )

    if not np.isfinite(y_proba).all():

        raise ValueError(
            "Non-finite probability values"
        )

    if not np.all(
        (y_proba >= 0) & (y_proba <= 1)
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1"
        )

    return y_proba


# 7. FINAL EXPERIMENT

def run_experiment() -> None:

    from src.evaluation import evaluate_model
    from src.cost_analysis import calculate_cost, optimal_cost_threshold

    print("\nCREDIT RISK RESEARCH EXPERIMENT")
    print("=" * 60)

    # ----------------------------------------------
    # Step 1: Load and split dataset
    # ----------------------------------------------

    X, y = load_data()

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(
        X,
        y,
        random_state=RANDOM_STATE
    )

    print("Training set:", X_train.shape)
    print("Calibration set:", X_cal.shape)
    print("Testing set:", X_test.shape)

    # ----------------------------------------------
    # Step 2: Train tuned models
    # ----------------------------------------------

    trained_models = train_tuned_models(
        X_train,
        y_train
    )

    # ----------------------------------------------
    # Step 3: Calibrate models
    # ----------------------------------------------

    model_variants = create_calibrated_models(
        trained_models,
        X_cal,
        y_cal
    )

    # ----------------------------------------------
    # Step 4: Prepare result storage
    # ----------------------------------------------

    metric_results = []

    cost_results = []

    reliability_results = []
    prediction_results = []
    cost_comparison_results = []
    calibration_threshold_results = []

    # Descriptive threshold analysis on the calibration set only.
    # These curves are in-sample for the calibrated variants;
    # do not select thresholds or models from the test set.
    for (model_name, calibration_method), model in model_variants.items():
        y_cal_proba = predict_default_probability(model, X_cal)

        for c_fp, c_fn in COST_SCENARIOS:
            for threshold_value in np.linspace(0.0, 1.0, 101):
                threshold_value = float(threshold_value)
                result = calculate_cost(
                    y_cal, y_cal_proba, c_fp=c_fp, c_fn=c_fn,
                    threshold=threshold_value
                )
                calibration_threshold_results.append({
                    "model": model_name,
                    "calibration": calibration_method,
                    "c_fp": c_fp,
                    "c_fn": c_fn,
                    "threshold": threshold_value,
                    **result
                })

    # ----------------------------------------------
    # Step 5: Final test evaluation
    # ----------------------------------------------

    for key, model in model_variants.items():

        model_name, calibration_method = key

        print(
            f"\nEvaluating {model_name} "
            f"({calibration_method})"
        )

        # Predict test probabilities
        y_proba = predict_default_probability(
            model,
            X_test
        )

        # Save aligned test predictions for ROC, PR and confusion matrices.
        prediction_results.append(pd.DataFrame({
            "sample_id": X_test.index.to_numpy(),
            "model": model_name,
            "calibration": calibration_method,
            "y_true": y_test.to_numpy(),
            "y_proba": y_proba,
            "y_pred": (y_proba >= DEFAULT_THRESHOLD).astype(int)
        }))

        # Calculate AUC, F1 and Brier Score
        metrics = evaluate_model(
            y_test,
            y_proba,
            threshold=DEFAULT_THRESHOLD
        )

        metric_results.append({

            "model": model_name,

            "calibration": calibration_method,

            "threshold": DEFAULT_THRESHOLD,

            "auc": float(metrics["auc"]),

            "f1": float(metrics["f1"]),

            "brier_score":
                float(metrics["brier_score"])

        })

        # ------------------------------------------
        # Step 6: Reliability curve
        # ------------------------------------------

        fraction_positive, mean_predicted = (
            calibration_curve(
                y_test,
                y_proba,
                n_bins=N_CALIBRATION_BINS,
                strategy="uniform"
            )
        )

        for predicted, observed in zip(
            mean_predicted,
            fraction_positive
        ):

            reliability_results.append({

                "model": model_name,

                "calibration":
                    calibration_method,

                "mean_predicted_probability":
                    float(predicted),

                "fraction_positive":
                    float(observed)

            })

        # ------------------------------------------
        # Step 7: Cost-sensitive evaluation
        # ------------------------------------------

        for c_fp, c_fn in COST_SCENARIOS:

            threshold = optimal_cost_threshold(c_fp, c_fn)

            costs = calculate_cost(
                y_test,
                y_proba,
                c_fp=c_fp,
                c_fn=c_fn,
                threshold=threshold
            )

            cost_results.append({

                "model": model_name,

                "calibration":
                    calibration_method,

                "threshold": threshold,

                "c_fp": c_fp,

                "c_fn": c_fn,

                "fp": int(costs["fp"]),

                "fn": int(costs["fn"]),

                "total_cost":
                    float(costs["total_cost"]),

                "average_cost":
                    float(costs["average_cost"])

            })

            # Compare the fixed 0.5 policy with the theoretical cost threshold.
            default_costs = calculate_cost(
                y_test, y_proba, c_fp=c_fp, c_fn=c_fn,
                threshold=DEFAULT_THRESHOLD
            )
            for policy, policy_threshold, policy_costs in [
                ("default", DEFAULT_THRESHOLD, default_costs),
                ("cost_sensitive", threshold, costs)
            ]:
                cost_comparison_results.append({
                    "model": model_name,
                    "calibration": calibration_method,
                    "policy": policy,
                    "c_fp": c_fp,
                    "c_fn": c_fn,
                    "threshold": policy_threshold,
                    **policy_costs
                })

    # ----------------------------------------------
    # Step 8: Export results
    # ----------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_df = pd.DataFrame(
        metric_results
    )

    costs_df = pd.DataFrame(
        cost_results
    )

    reliability_df = pd.DataFrame(
        reliability_results
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    costs_df.to_csv(
        OUTPUT_DIR / "cost_results.csv",
        index=False
    )

    reliability_df.to_csv(
        OUTPUT_DIR / "reliability_data.csv",
        index=False
    )

    predictions_df = pd.concat(prediction_results, ignore_index=True)
    comparison_df = pd.DataFrame(cost_comparison_results)
    threshold_df = pd.DataFrame(calibration_threshold_results)

    predictions_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    comparison_df.to_csv(OUTPUT_DIR / "cost_comparison.csv", index=False)
    threshold_df.to_csv(
        OUTPUT_DIR / "calibration_threshold_results.csv", index=False
    )

    # Export separate tables for each model
    for model_name in MODEL_NAMES:

        model_results = metrics_df[
            metrics_df["model"] == model_name
        ]

        model_results.to_csv(
            OUTPUT_DIR
            / f"{model_name}_metrics.csv",
            index=False
        )

    # ----------------------------------------------
    # Step 9: Display final results
    # ----------------------------------------------

    print("\nFINAL METRIC RESULTS")
    print("=" * 60)

    print(
        metrics_df.to_string(index=False)
    )

    print("\nFINAL COST RESULTS")
    print("=" * 60)

    print(
        costs_df.to_string(index=False)
    )

    print("\nNumber of metric experiments:",
          len(metrics_df))

    print("Number of cost experiments:",
          len(costs_df))

    print("Number of prediction rows:", len(predictions_df))
    print("Number of cost policy rows:", len(comparison_df))
    print("Number of calibration threshold rows:", len(threshold_df))

    print("\nResults saved to:", OUTPUT_DIR)

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY!")

# 8. MAIN PROGRAM

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Credit Risk Research Experiment"
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Run the official final test experiment"
    )

    args = parser.parse_args()

    ready = check_project_readiness()

    if args.final:

        if not ready:

            raise SystemExit(
                "Cannot run: required components "
                "are missing."
            )

        run_experiment()

    else:

        print(
            "\nReadiness check only. "
            "No final test evaluation was performed."
        )
