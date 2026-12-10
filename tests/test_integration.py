import json

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

import run_experiment as experiment


# 1. EXPECTED EXPERIMENT DESIGN

MODELS = ["logistic_regression", "random_forest", "xgboost"]
METHODS = ["uncalibrated", "sigmoid", "isotonic"]
SCENARIOS = [(1, 1), (1, 5), (1, 10)]
KEYS = ["model", "calibration"]
VARIANTS = {(m, c) for m in MODELS for c in METHODS}
FILES = {
    "metrics.csv",
    "cost_results.csv",
    "reliability_data.csv",
    "test_predictions.csv",
    "cost_comparison.csv",
    "calibration_threshold_results.csv",
    *(f"{model}_metrics.csv" for model in MODELS),
}


# 2. TEMPORARY TUNING FILES

@pytest.fixture
def temporary_experiment(monkeypatch, tmp_path):
    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir()
    output_dir = tmp_path / "final"

    # Small parameters for fast testing, not research hyperparameters.
    parameters = {
        "logistic_regression": {"model__C": 1.0},
        "random_forest": {
            "model__n_estimators": 5,
            "model__max_depth": 3,
            "model__n_jobs": 1,
        },
        "xgboost": {
            "model__n_estimators": 5,
            "model__max_depth": 2,
            "model__n_jobs": 1,
        },
    }

    for model, params in parameters.items():
        path = tuning_dir / f"{model}_best_params.json"
        path.write_text(json.dumps(params), encoding="utf-8")

    monkeypatch.setattr(experiment, "TUNING_DIR", tuning_dir)
    monkeypatch.setattr(experiment, "OUTPUT_DIR", output_dir)
    return tuning_dir, output_dir


# 3. READINESS AND PARAMETER VALIDATION

def test_readiness_with_missing_tuning_file(temporary_experiment):
    tuning_dir, _ = temporary_experiment
    assert experiment.check_project_readiness() is True

    (tuning_dir / "random_forest_best_params.json").unlink()
    assert experiment.check_project_readiness() is False


def test_load_best_params_rejects_invalid_keys(temporary_experiment):
    tuning_dir, _ = temporary_experiment
    path = tuning_dir / "logistic_regression_best_params.json"
    path.write_text(json.dumps({"C": 1.0}), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid parameter"):
        experiment.load_best_params("logistic_regression")


# 4. INDEPENDENT COST CHECK

def assert_cost_row(row, y_true, probabilities):
    y_pred = (probabilities >= row.threshold).astype(int)
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = fp * row.c_fp + fn * row.c_fn

    assert row.fp == fp
    assert row.fn == fn
    assert row.total_cost == pytest.approx(total)
    assert row.average_cost == pytest.approx(total / len(y_true))


# 5. FULL PIPELINE INTEGRATION TEST

def test_final_experiment_exports_consistent_results(
    sample_data, temporary_experiment, monkeypatch
):
    _, output_dir = temporary_experiment
    X, y = sample_data  # Existing 120-row fixture from conftest.py.

    # Replace only the dataset loader; keep the actual ML pipeline.
    monkeypatch.setattr(experiment, "load_data", lambda: (X, y))

    X_train, X_cal, X_test, y_train, y_cal, y_test = (
        experiment.split_data(X, y, random_state=42)
    )
    assert (len(X_train), len(X_cal), len(X_test)) == (72, 24, 24)
    assert set(X_train.index).isdisjoint(X_cal.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_cal.index).isdisjoint(X_test.index)

    # Observe the actual inputs passed to training and calibration.
    original_train = experiment.train_tuned_models
    original_calibrate = experiment.create_calibrated_models
    recorded = {}

    def checked_train(X_input, y_input):
        pd.testing.assert_frame_equal(X_input, X_train)
        pd.testing.assert_series_equal(y_input, y_train)
        recorded["train_called"] = True
        return original_train(X_input, y_input)

    def checked_calibrate(models, X_input, y_input):
        pd.testing.assert_frame_equal(X_input, X_cal)
        pd.testing.assert_series_equal(y_input, y_cal)
        variants = original_calibrate(models, X_input, y_input)
        recorded["variants"] = variants
        return variants

    monkeypatch.setattr(experiment, "train_tuned_models", checked_train)
    monkeypatch.setattr(experiment, "create_calibrated_models", checked_calibrate)

    experiment.run_experiment()
    assert recorded["train_called"] is True
    assert set(recorded["variants"]) == VARIANTS

    # A. Check file names and row counts.
    assert {p.name for p in output_dir.glob("*.csv")} == FILES

    def read(name):
        return pd.read_csv(output_dir / name, float_precision="round_trip")

    metrics = read("metrics.csv")
    costs = read("cost_results.csv")
    reliability = read("reliability_data.csv")
    predictions = read("test_predictions.csv")
    comparison = read("cost_comparison.csv")
    threshold_results = read("calibration_threshold_results.csv")

    assert len(metrics) == 9
    assert len(costs) == 27
    assert len(predictions) == 9 * len(X_test)
    assert len(comparison) == 54
    assert len(threshold_results) == 2727
    assert 9 <= len(reliability) <= 90

    for table in [metrics, costs, reliability, predictions,
                  comparison, threshold_results]:
        assert set(table[KEYS].itertuples(index=False, name=None)) == VARIANTS
        assert not table.isna().any().any()

    assert not metrics.duplicated(KEYS).any()
    assert not predictions.duplicated(KEYS + ["sample_id"]).any()
    assert not costs.duplicated(KEYS + ["c_fp", "c_fn"]).any()
    assert not comparison.duplicated(KEYS + ["c_fp", "c_fn", "policy"]).any()
    assert not threshold_results.duplicated(
        KEYS + ["c_fp", "c_fn", "threshold"]
    ).any()

    # B. Check per-model exports.
    for model in MODELS:
        expected = metrics.loc[metrics["model"] == model].reset_index(drop=True)
        actual = read(f"{model}_metrics.csv")
        pd.testing.assert_frame_equal(actual, expected)

    # C. Check probabilities, metrics, reliability and costs for every variant.
    for key, group in predictions.groupby(KEYS):
        model, method = key
        assert len(group) == len(X_test)
        assert set(group["sample_id"]) == set(X_test.index)
        y_true = group["y_true"].to_numpy()
        probabilities = group["y_proba"].to_numpy()
        np.testing.assert_array_equal(y_true, y_test.loc[group["sample_id"]])
        assert np.isfinite(probabilities).all()
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        expected_labels = (probabilities >= 0.5).astype(int)
        np.testing.assert_array_equal(group["y_pred"], expected_labels)

        def select(table):
            return table.loc[(table["model"] == model) &
                             (table["calibration"] == method)]

        metric = select(metrics).iloc[0]
        assert metric.threshold == pytest.approx(0.5)
        assert metric.auc == pytest.approx(roc_auc_score(y_true, probabilities))
        assert metric.f1 == pytest.approx(f1_score(y_true, expected_labels, zero_division=0))
        assert metric.brier_score == pytest.approx(brier_score_loss(y_true, probabilities))

        observed, predicted = calibration_curve(
            y_true, probabilities, n_bins=10, strategy="uniform"
        )
        curve = select(reliability)
        np.testing.assert_allclose(curve["fraction_positive"], observed)
        np.testing.assert_allclose(curve["mean_predicted_probability"], predicted)

        model_costs = select(costs)
        model_comparison = select(comparison)
        model_thresholds = select(threshold_results)
        cal_probabilities = experiment.predict_default_probability(
            recorded["variants"][key], X_cal
        )

        for c_fp, c_fn in SCENARIOS:
            tau = c_fp / (c_fp + c_fn)

            def scenario(table):
                return table.loc[(table["c_fp"] == c_fp) & (table["c_fn"] == c_fn)]

            cost = scenario(model_costs).iloc[0]
            assert cost.threshold == pytest.approx(tau)
            assert_cost_row(cost, y_true, probabilities)

            policies = scenario(model_comparison)
            assert set(policies["policy"]) == {"default", "cost_sensitive"}
            for row in policies.itertuples(index=False):
                expected_tau = 0.5 if row.policy == "default" else tau
                assert row.threshold == pytest.approx(expected_tau)
                assert_cost_row(row, y_true, probabilities)
                if row.policy == "cost_sensitive":
                    assert row.total_cost == pytest.approx(cost.total_cost)

            # All 101 points are evaluated on calibration data, not Test.
            sweep = scenario(model_thresholds).sort_values("threshold")
            np.testing.assert_allclose(sweep["threshold"], np.linspace(0, 1, 101))
            for row in sweep.itertuples(index=False):
                assert_cost_row(row, y_cal.to_numpy(), cal_probabilities)
