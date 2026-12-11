"""Regression tests for the nine-variant confusion matrix analysis.

Use synthetic predictions only. No model training, UCI download, or writes
into results/ are required. Run from the project root with pytest.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from src.visualization import (
    MODELS,
    METHODS,
    calculate_confusion_summary,
    plot_all_confusion_matrices,
    plot_confusion_matrices,
    plot_single_confusion_matrix,
    save_figure,
)
from generate_figures import generate_model_figures


@pytest.fixture
def synthetic_predictions():
    """Six shared customers, three positives and three negatives per variant."""
    probabilities = {
        "uncalibrated": [0.1, 0.5, 0.9, 0.2, 0.5, 0.8],
        "sigmoid": [0.1, 0.2, 0.9, 0.5, 0.6, 0.8],
        "isotonic": [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
    }
    return pd.concat([
        pd.DataFrame({
            "sample_id": [101, 102, 103, 104, 105, 106],
            "model": model,
            "calibration": method,
            "y_true": [0, 0, 0, 1, 1, 1],
            "y_proba": probabilities[method],
            # Deliberately incorrect: summary must use y_proba, not y_pred.
            "y_pred": 0,
        })
        for method in METHODS for model in MODELS
    ], ignore_index=True)


def test_confusion_summary_counts_and_order(synthetic_predictions):
    summary = calculate_confusion_summary(synthetic_predictions)
    assert list(zip(summary.model, summary.calibration)) == [
        (model, method) for method in METHODS for model in MODELS
    ]
    expected = {
        "uncalibrated": [1, 2, 1, 2],
        "sigmoid": [2, 1, 0, 3],
        "isotonic": [3, 0, 3, 0],
    }
    for row in summary.itertuples():
        assert [row.TN, row.FP, row.FN, row.TP] == expected[row.calibration]
        assert row.TN + row.FP + row.FN + row.TP == 6
        assert row.TN + row.FP == 3
        assert row.FN + row.TP == 3


def test_confusion_metrics_match_sklearn(synthetic_predictions):
    summary = calculate_confusion_summary(synthetic_predictions)
    for row in summary.itertuples():
        g = synthetic_predictions.loc[
            (synthetic_predictions.model == row.model)
            & (synthetic_predictions.calibration == row.calibration)
        ]
        y_pred = (g.y_proba >= 0.5).astype(int)
        assert row.precision == pytest.approx(precision_score(g.y_true, y_pred, zero_division=0))
        assert row.recall == pytest.approx(recall_score(g.y_true, y_pred, zero_division=0))
        assert row.f1 == pytest.approx(f1_score(g.y_true, y_pred, zero_division=0))


@pytest.mark.parametrize("threshold, expected", [(0.0, [0, 3, 0, 3]), (1.0, [3, 0, 3, 0])])
def test_threshold_endpoints(synthetic_predictions, threshold, expected):
    summary = calculate_confusion_summary(synthetic_predictions, threshold=threshold)
    for row in summary.itertuples():
        assert [row.TN, row.FP, row.FN, row.TP] == expected


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_threshold(synthetic_predictions, threshold):
    with pytest.raises(ValueError, match="Threshold"):
        calculate_confusion_summary(synthetic_predictions, threshold=threshold)


@pytest.mark.parametrize("value", [-0.01, 1.01, np.nan, np.inf])
def test_invalid_probability(synthetic_predictions, value):
    synthetic_predictions.loc[0, "y_proba"] = value
    with pytest.raises(ValueError, match="Invalid probabilities"):
        calculate_confusion_summary(synthetic_predictions)


def test_invalid_label(synthetic_predictions):
    synthetic_predictions.loc[0, "y_true"] = 2
    with pytest.raises(ValueError, match="Invalid labels"):
        calculate_confusion_summary(synthetic_predictions)


def test_missing_column(synthetic_predictions):
    with pytest.raises(ValueError, match="Missing prediction columns"):
        calculate_confusion_summary(synthetic_predictions.drop(columns="y_proba"))


def test_missing_variant(synthetic_predictions):
    data = synthetic_predictions.loc[~(
        (synthetic_predictions.model == MODELS[-1])
        & (synthetic_predictions.calibration == METHODS[-1])
    )]
    with pytest.raises(ValueError, match="No predictions"):
        calculate_confusion_summary(data)


def test_duplicate_sample_id(synthetic_predictions):
    synthetic_predictions.loc[1, "sample_id"] = synthetic_predictions.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="Invalid sample IDs"):
        calculate_confusion_summary(synthetic_predictions)


def test_different_sample_id(synthetic_predictions):
    synthetic_predictions.loc[6, "sample_id"] = 999
    with pytest.raises(ValueError, match="Sample IDs or labels differ"):
        calculate_confusion_summary(synthetic_predictions)


def test_different_labels_with_same_class_counts(synthetic_predictions):
    synthetic_predictions.loc[[6, 9], "y_true"] = [1, 0]
    with pytest.raises(ValueError, match="Sample IDs or labels differ"):
        calculate_confusion_summary(synthetic_predictions)


def test_different_class_counts(synthetic_predictions):
    synthetic_predictions.loc[6, "y_true"] = 1
    with pytest.raises(ValueError, match="Class counts differ"):
        calculate_confusion_summary(synthetic_predictions)


def test_shuffled_rows_keep_same_summary(synthetic_predictions):
    expected = calculate_confusion_summary(synthetic_predictions)
    shuffled = synthetic_predictions.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(calculate_confusion_summary(shuffled), expected)


def _matrix_images(fig):
    # Ignore the shared colorbar axes; inspect the actual 2x2 images.
    return [image for ax in fig.axes for image in ax.images]


def test_all_nine_matrices_and_common_scale(synthetic_predictions):
    fig = plot_all_confusion_matrices(synthetic_predictions)
    try:
        images = _matrix_images(fig)
        assert len(images) == 9
        summary = calculate_confusion_summary(synthetic_predictions)
        vmax = summary[["TN", "FP", "FN", "TP"]].to_numpy().max()
        for image, row in zip(images, summary.itertuples()):
            np.testing.assert_array_equal(image.get_array(), [[row.TN, row.FP], [row.FN, row.TP]])
            assert image.get_clim() == (0, vmax)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("method", METHODS)
def test_three_matrices_for_each_method(synthetic_predictions, method):
    fig = plot_confusion_matrices(synthetic_predictions, method=method)
    try:
        images = _matrix_images(fig)
        assert len(images) == 3
        summary = calculate_confusion_summary(synthetic_predictions)
        vmax = summary[["TN", "FP", "FN", "TP"]].to_numpy().max()
        assert all(image.get_array().shape == (2, 2) for image in images)
        assert all(image.get_clim() == (0, vmax) for image in images)
    finally:
        plt.close(fig)


def test_legacy_single_method_data(synthetic_predictions):
    data = synthetic_predictions.loc[synthetic_predictions.calibration == "uncalibrated"]
    fig = plot_confusion_matrices(data)
    try:
        assert len(_matrix_images(fig)) == 3
    finally:
        plt.close(fig)


def test_single_matrix_and_save(synthetic_predictions, tmp_path):
    fig = plot_single_confusion_matrix(synthetic_predictions, MODELS[1], "sigmoid")
    try:
        images = _matrix_images(fig)
        assert len(images) == 1
        np.testing.assert_array_equal(images[0].get_array(), [[2, 1], [0, 3]])
        path = save_figure(fig, tmp_path / "nested" / "matrix.png", dpi=80)
        assert path.is_file()
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(fig)


@pytest.fixture
def synthetic_figure_inputs(synthetic_predictions):
    metrics = calculate_confusion_summary(synthetic_predictions)[["model", "calibration", "f1"]]
    metrics = metrics.assign(auc=0.75, brier_score=0.2)
    tuning = pd.DataFrame({
        "model": MODELS,
        "baseline_cv_auc": [0.7, np.nan, 0.72],
        "tuned_cv_auc": [0.71, 0.73, 0.74],
        "tuned_cv_std": [0.01, 0.02, 0.01],
        "tuned_train_auc": [0.73, 0.8, 0.79],
        "train_cv_gap": [0.02, 0.07, 0.05],
        "n_candidates": [7, 25, 30],
    })
    return {"metrics": metrics, "test_predictions": synthetic_predictions}, tuning


def test_generate_model_figures_exports_12_png_and_summary(synthetic_figure_inputs, tmp_path):
    results, tuning = synthetic_figure_inputs
    paths = generate_model_figures(results, tuning, tmp_path, dpi=80)
    expected_names = {
        "baseline_vs_tuned.png", "cv_auc.png", "train_vs_cv.png", "train_cv_gap.png",
        "roc_curve.png", "precision_recall.png", "confusion_matrices.png",
        "confusion_matrices_sigmoid.png", "confusion_matrices_isotonic.png",
        "confusion_matrices_all_9.png", "f1_comparison.png", "test_auc_comparison.png",
    }
    assert len(paths) == 12
    assert {path.name for path in paths} == expected_names
    assert {path.name for path in tmp_path.glob("*.png")} == expected_names
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paths)
    saved = pd.read_csv(tmp_path / "confusion_matrices_summary.csv")
    expected = calculate_confusion_summary(results["test_predictions"])
    pd.testing.assert_frame_equal(saved, expected)


def test_export_rejects_inconsistent_f1(synthetic_figure_inputs, tmp_path):
    results, tuning = synthetic_figure_inputs
    results["metrics"].loc[0, "f1"] = 0.99
    with pytest.raises(AssertionError):
        generate_model_figures(results, tuning, tmp_path, dpi=80)
    assert not list(tmp_path.glob("*.png"))
