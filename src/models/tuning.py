
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score
)

from src.data.load_data import load_data
from src.data.split import split_data

from src.models.logistic import build_logistic_model
from src.models.xgboost_model import build_xgboost_model

# 1. CONFIGURATION

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 30
N_JOBS = 2
SCORING = "roc_auc"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "results" / "models"

TUNING_DIR = PROJECT_ROOT / "results" / "tuning"


# 2. LOGISTIC REGRESSION PARAMETER GRID

LOGISTIC_PARAM_GRID = {
    "model__C": [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
        1000.0
    ]
}

# 3. XGBOOST PARAMETER DISTRIBUTIONS

XGBOOST_PARAM_DISTRIBUTIONS = {

    "model__n_estimators": [
        100, 200, 300, 500
    ],

    "model__max_depth": [
        3, 4, 5, 6, 8
    ],

    "model__learning_rate": [
        0.01, 0.03, 0.05, 0.1, 0.2
    ],

    "model__subsample": [
        0.6, 0.8, 1.0
    ],

    "model__colsample_bytree": [
        0.6, 0.8, 1.0
    ],

    "model__min_child_weight": [
        1, 3, 5
    ],

    "model__gamma": [
        0, 0.1, 0.3
    ],

    "model__reg_alpha": [
        0, 0.01, 0.1, 1
    ],

    "model__reg_lambda": [
        0.1, 1, 5, 10
    ]
}

# 4. CREATE CROSS VALIDATION

def create_cv(
    random_state: int = RANDOM_STATE
) -> StratifiedKFold:

    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=random_state
    )

# 5. EVALUATE BASELINE WITH CROSS VALIDATION

def evaluate_baseline_cv(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE
) -> dict:

    scores = cross_val_score(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=create_cv(random_state),
        scoring=SCORING,
        n_jobs=N_JOBS,
        error_score="raise"
    )

    return {
        "mean_cv_auc": float(scores.mean()),
        "std_cv_auc": float(scores.std()),
        "fold_scores": scores.tolist()
    }

# 6. TUNE LOGISTIC REGRESSION

def tune_logistic_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE
) -> GridSearchCV:

    pipeline = build_logistic_model(
        random_state=random_state
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=LOGISTIC_PARAM_GRID,
        scoring=SCORING,
        cv=create_cv(random_state),
        n_jobs=N_JOBS,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    return search

# 7. TUNE XGBOOST


def tune_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE
) -> RandomizedSearchCV:

    pipeline = build_xgboost_model(
        random_state=random_state
    )

    # Avoid excessive nested CPU parallelism
    pipeline.set_params(model__n_jobs=1)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=XGBOOST_PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=create_cv(random_state),
        random_state=random_state,
        n_jobs=N_JOBS,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    return search

# 8. SAVE TUNING RESULTS

def save_tuning_results(
    search,
    model_name: str,
    baseline_results: dict
) -> dict:

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TUNING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the fitted best pipeline
    model_path = (
        MODEL_DIR
        / f"{model_name}_tuned.joblib"
    )

    joblib.dump(
        search.best_estimator_,
        model_path
    )

    # Save all cross-validation results
    cv_results = pd.DataFrame(
        search.cv_results_
    )

    cv_results = cv_results.sort_values(
        by="rank_test_score"
    )

    cv_results.to_csv(
        TUNING_DIR / f"{model_name}_cv_results.csv",
        index=False
    )

    # Save best hyperparameters
    params_path = (
        TUNING_DIR
        / f"{model_name}_best_params.json"
    )

    with open(
        params_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            search.best_params_,
            file,
            indent=4
        )

    # Create tuning summary
    best_index = search.best_index_

    best_std = float(
        search.cv_results_["std_test_score"][best_index]
    )

    best_train_auc = float(
        search.cv_results_["mean_train_score"][best_index]
    )

    summary = {
        "model": model_name,

        "baseline_cv_auc":
            baseline_results["mean_cv_auc"],

        "baseline_cv_std":
            baseline_results["std_cv_auc"],

        "tuned_cv_auc":
            float(search.best_score_),

        "tuned_cv_std":
            best_std,

        "auc_difference":
            float(
                search.best_score_
                - baseline_results["mean_cv_auc"]
            ),

        "tuned_train_auc":
            best_train_auc,

        "train_cv_gap":
            best_train_auc - float(search.best_score_),

        "n_candidates":
            len(search.cv_results_["params"]),

        "n_splits":
            search.n_splits_
    }

    return summary

# 9. DISPLAY TUNING RESULTS

def print_tuning_results(
    search,
    model_name: str
) -> None:

    print("\n" + "=" * 60)

    print(f"TUNING RESULTS: {model_name.upper()}")

    print("=" * 60)

    print(
        "Best cross-validation AUC:",
        round(search.best_score_, 6)
    )

    print("\nBest hyperparameters:")

    for parameter, value in search.best_params_.items():

        print(f"{parameter}: {value}")


# 10. RUN HYPERPARAMETER TUNING

if __name__ == "__main__":

    print("HYPERPARAMETER TUNING")
    print("=" * 60)

    # Load and split dataset
    X, y = load_data()

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    print("Training set:", X_train.shape)

    summaries = []

    # Logistic Regression

    print("\nEvaluating Logistic Regression baseline...")

    logistic_baseline = evaluate_baseline_cv(
        build_logistic_model(),
        X_train,
        y_train
    )

    print("\nTuning Logistic Regression...")

    logistic_search = tune_logistic_model(
        X_train,
        y_train
    )

    print_tuning_results(
        logistic_search,
        "logistic_regression"
    )

    logistic_summary = save_tuning_results(
        logistic_search,
        "logistic_regression",
        logistic_baseline
    )

    summaries.append(logistic_summary)

    # XGBoost

    print("\nEvaluating XGBoost baseline...")

    xgboost_baseline_model = build_xgboost_model()

    xgboost_baseline_model.set_params(
        model__n_jobs=1
    )

    xgboost_baseline = evaluate_baseline_cv(
        xgboost_baseline_model,
        X_train,
        y_train
    )

    print("\nTuning XGBoost...")

    xgboost_search = tune_xgboost_model(
        X_train,
        y_train
    )

    print_tuning_results(
        xgboost_search,
        "xgboost"
    )

    xgboost_summary = save_tuning_results(
        xgboost_search,
        "xgboost",
        xgboost_baseline
    )

    summaries.append(xgboost_summary)

    # Final tuning summary
    

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        TUNING_DIR / "tuning_summary.csv",
        index=False
    )

    print("\nFINAL TUNING SUMMARY")

    print(
        summary_df.to_string(index=False)
    )

    print("\nResults saved to:", TUNING_DIR)

    print("\nHYPERPARAMETER TUNING COMPLETED SUCCESSFULLY!")
