import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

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


def tune_random_forest_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    pipeline = build_random_forest_model(random_state=random_state)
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


if __name__ == "__main__":
    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)

    X, y = load_data()
    X_train, _, _, y_train, _, _ = split_data(X, y)

    print("Training set:", X_train.shape)

    baseline_model = build_random_forest_model()
    baseline_model.set_params(model__n_jobs=1)
    baseline_results = evaluate_baseline_cv(baseline_model, X_train, y_train)

    rf_search = tune_random_forest_model(X_train, y_train)
    print_tuning_results(rf_search, "random_forest")

    summary = save_tuning_results(rf_search, "random_forest", baseline_results)
    summary_df = pd.DataFrame([summary])

    print("\nRANDOM FOREST TUNING SUMMARY")
    print(summary_df.to_string(index=False))
    print("\nResults saved to:", TUNING_DIR)