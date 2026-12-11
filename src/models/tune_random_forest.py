
import argparse

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_score,
)

from src.data.load_data import load_data
from src.data.split import split_data
from src.models.random_forest import build_random_forest_model

from src.models.tuning import (
    RANDOM_STATE,
    SCORING,
    TUNING_DIR,
    create_cv,
    evaluate_baseline_cv,
    print_tuning_results,
    save_tuning_results,
)


N_ITER = 25
N_JOBS = 4


RANDOM_FOREST_PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [6, 10, 15, 20, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 5, 10],
    "model__max_features": ["sqrt", "log2", 0.3, 0.5],
}


MODEL_ORDER = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]


def tune_random_forest_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:

    pipeline = build_random_forest_model(
        random_state=random_state
    )

    pipeline.set_params(model__n_jobs=1)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=RANDOM_FOREST_PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=create_cv(random_state),
        random_state=random_state,
        n_jobs=N_JOBS,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise",
    )

    search.fit(X_train, y_train)

    return search


def update_tuning_summary(
    summary: dict,
) -> pd.DataFrame:
    """
    Update Random Forest results in the shared tuning summary
    without removing Logistic Regression or XGBoost results.
    """

    TUNING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = TUNING_DIR / "tuning_summary.csv"

    new_row = pd.DataFrame([summary])

    if summary_path.exists():

        existing = pd.read_csv(
            summary_path,
            float_precision="round_trip"
        )

        existing = existing.loc[
            existing["model"] != "random_forest"
        ]

        combined = pd.concat(
            [existing, new_row],
            ignore_index=True
        )

    else:

        combined = new_row

    # Keep model order consistent.
    order = {
        model: i
        for i, model in enumerate(MODEL_ORDER)
    }

    combined["_order"] = combined["model"].map(order)

    combined = (
        combined
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    # Save through a temporary file.
    temp_path = summary_path.with_suffix(".tmp")

    combined.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(summary_path)

    print("\nUpdated tuning summary:")
    print(summary_path)

    return combined


def evaluate_random_forest_baseline_only(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Evaluate only the baseline Random Forest model.

    Reuse existing tuned CV results without repeating
    hyperparameter tuning.
    """

    cv_path = (
        TUNING_DIR /
        "random_forest_cv_results.csv"
    )

    if not cv_path.is_file():

        raise FileNotFoundError(
            "Random Forest CV results not found. "
            "Run full Random Forest tuning first."
        )

    cv_results = pd.read_csv(
        cv_path,
        float_precision="round_trip"
    )

    required_columns = {
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
    }

    if not required_columns.issubset(cv_results.columns):

        raise ValueError(
            "Random Forest CV results are missing "
            "required columns."
        )

    if cv_results.empty:

        raise ValueError(
            "Random Forest CV results are empty."
        )

    # Recover the best existing tuned configuration.
    best = cv_results.loc[
        cv_results["rank_test_score"].idxmin()
    ]

    if best["rank_test_score"] != 1:

        raise ValueError(
            "Best tuning configuration not found."
        )

    # Build the original baseline model.
    baseline_model = build_random_forest_model(
        random_state=random_state
    )

    baseline_model.set_params(
        model__n_jobs=1
    )

    cv = create_cv(random_state)

    print("\nEvaluating Random Forest baseline...")

    scores = cross_val_score(
        estimator=baseline_model,
        X=X_train,
        y=y_train,
        scoring=SCORING,
        cv=cv,
        n_jobs=N_JOBS,
        error_score="raise",
    )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Invalid baseline CV scores."
        )

    baseline_auc = float(np.mean(scores))
    baseline_std = float(np.std(scores))

    tuned_auc = float(best["mean_test_score"])
    tuned_std = float(best["std_test_score"])

    tuned_train_auc = float(
        best["mean_train_score"]
    )

    print("\nBaseline fold scores:")

    for i, score in enumerate(scores, start=1):

        print(
            f"Fold {i}: {score:.6f}"
        )

    summary = {
        "model": "random_forest",

        "baseline_cv_auc": baseline_auc,

        "baseline_cv_std": baseline_std,

        "tuned_cv_auc": tuned_auc,

        "tuned_cv_std": tuned_std,

        "auc_difference": (
            tuned_auc - baseline_auc
        ),

        "tuned_train_auc": tuned_train_auc,

        "train_cv_gap": (
            tuned_train_auc - tuned_auc
        ),

        "n_candidates": len(cv_results),

        "n_splits": cv.get_n_splits(),
    }

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Random Forest hyperparameter tuning "
            "and baseline evaluation."
        )
    )

    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help=(
            "Evaluate baseline Random Forest and "
            "reuse existing tuned CV results."
        )
    )

    args = parser.parse_args()

    print("=" * 60)

    if args.baseline_only:

        print(
            "RANDOM FOREST BASELINE EVALUATION"
        )

    else:

        print(
            "RANDOM FOREST HYPERPARAMETER TUNING"
        )

    print("=" * 60)

    # Load the original dataset.
    X, y = load_data()

    # Only use Training Set.
    X_train, _, _, y_train, _, _ = split_data(
        X,
        y
    )

    print(
        "Training set:",
        X_train.shape
    )

    if args.baseline_only:

        # Evaluate baseline without repeating tuning.
        summary = evaluate_random_forest_baseline_only(
            X_train,
            y_train
        )

    else:

        # Evaluate the original baseline model.
        baseline_model = build_random_forest_model()

        baseline_model.set_params(
            model__n_jobs=1
        )

        baseline_results = evaluate_baseline_cv(
            baseline_model,
            X_train,
            y_train
        )

        # Perform full Random Forest tuning.
        rf_search = tune_random_forest_model(
            X_train,
            y_train
        )

        print_tuning_results(
            rf_search,
            "random_forest"
        )

        # Save tuned parameters and CV results.
        summary = save_tuning_results(
            rf_search,
            "random_forest",
            baseline_results
        )

    # Update the shared summary table.
    combined_summary = update_tuning_summary(
        summary
    )

    print("\nRANDOM FOREST TUNING SUMMARY")

    print("=" * 60)

    print(
        pd.DataFrame([summary]).to_string(
            index=False
        )
    )

    print("\nALL MODEL TUNING RESULTS")

    print("=" * 60)

    print(
        combined_summary.to_string(
            index=False
        )
    )

    print("\nResults saved to:", TUNING_DIR)


if __name__ == "__main__":

    main()
