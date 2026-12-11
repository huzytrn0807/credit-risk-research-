"""Reusable figures for the credit-risk experiment; no training or threshold selection.

All plot_* functions return a matplotlib Figure. Use save_figure to export it.
CSV paths default to the project root, or can be overridden for testing.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "results" / "final"
TUNING_DIR = PROJECT_ROOT / "results" / "tuning"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
MODELS = ("logistic_regression", "random_forest", "xgboost")
METHODS = ("uncalibrated", "sigmoid", "isotonic")
MODEL_LABELS = dict(zip(MODELS, ("LR", "RF", "XGB")))
METHOD_LABELS = dict(zip(METHODS, ("Uncalibrated", "Sigmoid", "Isotonic")))
SCENARIOS = ((1, 1), (1, 5), (1, 10))


def load_results(final_dir=FINAL_DIR):
    """Read only the five result tables needed for the figures."""
    names = ("metrics", "test_predictions", "reliability_data",
             "cost_comparison", "calibration_threshold_results")
    return {name: pd.read_csv(Path(final_dir) / f"{name}.csv",
                              float_precision="round_trip") for name in names}


def load_tuning_summary(tuning_dir=TUNING_DIR):
    """Recover best CV and train scores from all three CV tables.

    Baseline RF is absent in the original summary: keep it NaN, not zero.
    """
    root = Path(tuning_dir)
    summary = pd.read_csv(root / "tuning_summary.csv").set_index("model")
    records = []
    for model in MODELS:
        cv = pd.read_csv(root / f"{model}_cv_results.csv")
        best = cv.loc[cv["rank_test_score"].idxmin()]
        baseline = (summary.loc[model, "baseline_cv_auc"]
                    if model in summary.index else np.nan)
        records.append({"model": model, "baseline_cv_auc": baseline,
                        "tuned_cv_auc": best["mean_test_score"],
                        "tuned_cv_std": best["std_test_score"],
                        "tuned_train_auc": best["mean_train_score"],
                        "train_cv_gap": best["mean_train_score"] - best["mean_test_score"],
                        "n_candidates": len(cv)})
    return pd.DataFrame(records)


def save_figure(fig, path, dpi=300):
    """Save a publication-ready figure, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def _finish(fig):
    fig.tight_layout()
    return fig


def _grid(ax, axis="y"):
    ax.grid(axis=axis, alpha=0.22)
    ax.set_axisbelow(True)


def _bars(ax, data, ylabel, title, ylim=None, decimals=3):
    """Grouped bars: index = groups; columns = series; NaN = missing."""
    x = np.arange(len(data))
    width = 0.78 / len(data.columns)
    for i, col in enumerate(data.columns):
        vals = data[col].to_numpy(dtype=float)
        offset = (i - (len(data.columns) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=str(col))
        for bar, value in zip(bars, vals):
            if np.isfinite(value):
                ax.annotate(f"{value:.{decimals}f}",
                            (bar.get_x() + bar.get_width()/2, value),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, data.index.tolist())
    ax.set(ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(bottom=0)
        ax.margins(y=0.18)
    if len(data.columns) > 1:
        ax.legend(fontsize=8, loc="best")
    _grid(ax)


def _metric_table(metrics, metric):
    return (metrics.pivot(index="model", columns="calibration", values=metric)
            .reindex(index=MODELS, columns=METHODS)
            .rename(index=MODEL_LABELS, columns=METHOD_LABELS))


def _pred_group(predictions, model, method):
    g = predictions.loc[(predictions["model"] == model) &
                        (predictions["calibration"] == method)]
    if g.empty:
        raise ValueError(f"No predictions for {model}/{method}")
    return g


def _scenario_rows(table, c_fp, c_fn):
    g = table.loc[(table["c_fp"] == c_fp) & (table["c_fn"] == c_fn)]
    if g.empty:
        raise ValueError(f"No results for scenario {c_fp}:{c_fn}")
    return g


def plot_baseline_vs_tuned(tuning):
    data = (tuning.set_index("model").reindex(MODELS)
            [["baseline_cv_auc", "tuned_cv_auc"]]
            .rename(index=MODEL_LABELS, columns={"baseline_cv_auc": "Baseline",
                                                "tuned_cv_auc": "Tuned"}))
    fig, ax = plt.subplots(figsize=(8, 5))
    _bars(ax, data, "Mean CV ROC-AUC", "Baseline vs tuned (training CV)", (0, 1))
    if data["Baseline"].isna().any():
        ax.text(0.02, 0.02, "Missing baseline not reported (RF)", transform=ax.transAxes,
                fontsize=9)
    return _finish(fig)


def plot_train_vs_cv(tuning):
    data = (tuning.set_index("model").reindex(MODELS)
            [["tuned_train_auc", "tuned_cv_auc"]]
            .rename(index=MODEL_LABELS, columns={"tuned_train_auc": "Train fold",
                                                "tuned_cv_auc": "Validation fold"}))
    fig, ax = plt.subplots(figsize=(8, 5))
    _bars(ax, data, "Mean ROC-AUC", "Train vs validation folds (tuned)", (0, 1.04))
    return _finish(fig)


def plot_train_cv_gap(tuning):
    data = (tuning.set_index("model").reindex(MODELS)[["train_cv_gap"]]
            .rename(index=MODEL_LABELS, columns={"train_cv_gap": "Train - CV"}))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _bars(ax, data, "AUC difference", "Train–CV gap (not a test-set estimate)")
    return _finish(fig)


def plot_cv_auc(tuning):
    d = tuning.set_index("model").reindex(MODELS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(list(MODEL_LABELS.values()), d["tuned_cv_auc"],
           yerr=d["tuned_cv_std"], capsize=5)
    ax.set(title="Tuned CV ROC-AUC (mean ± fold SD)", ylabel="ROC-AUC", ylim=(0, 1))
    _grid(ax)
    return _finish(fig)


def plot_roc_curve(predictions, method="uncalibrated"):
    fig, ax = plt.subplots(figsize=(7, 6))
    for model in MODELS:
        g = _pred_group(predictions, model, method)
        fpr, tpr, _ = roc_curve(g.y_true, g.y_proba)
        auc = roc_auc_score(g.y_true, g.y_proba)
        ax.plot(fpr, tpr, lw=2, label=f"{MODEL_LABELS[model]} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"Test ROC curves — {METHOD_LABELS[method]}", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    _grid(ax, "both")
    return _finish(fig)


def plot_precision_recall(predictions, method="uncalibrated"):
    fig, ax = plt.subplots(figsize=(7, 6))
    for model in MODELS:
        g = _pred_group(predictions, model, method)
        precision, recall, _ = precision_recall_curve(g.y_true, g.y_proba)
        ap = average_precision_score(g.y_true, g.y_proba)
        ax.plot(recall, precision, lw=2, label=f"{MODEL_LABELS[model]} (AP={ap:.4f})")
    ax.axhline(g.y_true.mean(), ls="--", color="gray", label="Default prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Test PR curves — {METHOD_LABELS[method]}",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    _grid(ax, "both")
    return _finish(fig)


def _confusion_summary(predictions, methods, threshold):
    """Calculate confusion counts and metrics for the requested variants.

    Compare sample IDs and true labels across variants whenever sample_id
    is available. This also supports small synthetic datasets in tests.
    """
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")

    required = {"model", "calibration", "y_true", "y_proba"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    rows = []
    reference_labels = None
    reference_counts = None
    for method in methods:
        if method not in METHODS:
            raise ValueError(f"Unsupported calibration method: {method}")
        for model in MODELS:
            g = _pred_group(predictions, model, method)
            y = pd.to_numeric(g["y_true"], errors="raise").to_numpy(dtype=float)
            p = pd.to_numeric(g["y_proba"], errors="raise").to_numpy(dtype=float)

            if not np.isin(y, [0, 1]).all():
                raise ValueError(f"Invalid labels for {model}/{method}")
            if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError(f"Invalid probabilities for {model}/{method}")

            counts = (int((y == 0).sum()), int((y == 1).sum()))
            if reference_counts is None:
                reference_counts = counts
            elif counts != reference_counts:
                raise ValueError(f"Class counts differ for {model}/{method}")

            if "sample_id" in g.columns:
                if g.sample_id.isna().any() or not g.sample_id.is_unique:
                    raise ValueError(f"Invalid sample IDs for {model}/{method}")
                labels = pd.Series(y, index=g.sample_id).sort_index()
                if reference_labels is None:
                    reference_labels = labels
                elif not labels.equals(reference_labels):
                    raise ValueError(f"Sample IDs or labels differ for {model}/{method}")

            y_pred = (p >= threshold).astype(int)
            tn, fp, fn, tp = map(int, confusion_matrix(y, y_pred, labels=[0, 1]).ravel())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            rows.append({
                "model": model, "calibration": method,
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "precision": precision, "recall": recall, "f1": f1,
            })
    return pd.DataFrame(rows)


def calculate_confusion_summary(predictions, threshold=0.5):
    """Return one row for each of the nine model/calibration variants.

    Predictions are recomputed from y_proba using the supplied threshold;
    the stored y_pred column is not used. Rows follow METHODS, then MODELS.
    """
    return _confusion_summary(predictions, METHODS, threshold)


def _confusion_plot_data(predictions, method, threshold):
    """Use a shared scale for all nine variants when all are available.

    Retain support for the original API with data for a single method only.
    """
    if method not in METHODS:
        raise ValueError(f"Unsupported calibration method: {method}")
    required = {"model", "calibration"}
    if not required.issubset(predictions.columns):
        raise ValueError("Predictions must contain model and calibration columns")
    pairs = set(zip(predictions["model"], predictions["calibration"]))
    expected = {(m, c) for m in MODELS for c in METHODS}
    if expected.issubset(pairs):
        summary = calculate_confusion_summary(predictions, threshold)
    else:
        summary = _confusion_summary(predictions, (method,), threshold)
    vmax = int(summary[["TN", "FP", "FN", "TP"]].to_numpy().max())
    return summary, max(1, vmax)


def _matrix_from_summary(summary, model, method):
    row = summary.loc[(summary.model == model) &
                      (summary.calibration == method)].iloc[0]
    return np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)


def _draw_confusion_matrix(ax, cm, title, vmax):
    """Draw a 2x2 matrix with a common color scale and explicit axes."""
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center",
                color="white" if value > vmax / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Non-default", "Default"])
    ax.set_yticks([0, 1], ["Non-default", "Default"])
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    return image


def plot_confusion_matrices(predictions, method="uncalibrated", threshold=0.5):
    """Plot all three models for a single calibration method."""
    threshold = float(threshold)
    summary, vmax = _confusion_plot_data(predictions, method, threshold)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, model in zip(axes, MODELS):
        cm = _matrix_from_summary(summary, model, method)
        image = _draw_confusion_matrix(ax, cm, MODEL_LABELS[model], vmax)
    fig.colorbar(image, ax=axes.tolist(), shrink=0.7, label="Customers")
    fig.suptitle(f"Test confusion matrices | {METHOD_LABELS[method]}, t={threshold:.4f}")
    return fig


def plot_all_confusion_matrices(predictions, threshold=0.5):
    """Plot all nine variants: methods as rows and models as columns."""
    threshold = float(threshold)
    summary = calculate_confusion_summary(predictions, threshold)
    vmax = max(1, int(summary[["TN", "FP", "FN", "TP"]].to_numpy().max()))
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), layout="constrained")
    for i, method in enumerate(METHODS):
        for j, model in enumerate(MODELS):
            cm = _matrix_from_summary(summary, model, method)
            title = f"{MODEL_LABELS[model]} | {METHOD_LABELS[method]}"
            image = _draw_confusion_matrix(axes[i, j], cm, title, vmax)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="Customers")
    fig.suptitle(f"Test confusion matrices | All nine variants, t={threshold:.4f}")
    return fig


def plot_single_confusion_matrix(predictions, model, method="uncalibrated",
                                 threshold=0.5):
    """Plot one model/calibration variant, useful for report appendices."""
    if model not in MODELS:
        raise ValueError(f"Unsupported model: {model}")
    threshold = float(threshold)
    summary, vmax = _confusion_plot_data(predictions, method, threshold)
    cm = _matrix_from_summary(summary, model, method)
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    title = f"{MODEL_LABELS[model]} | {METHOD_LABELS[method]}, t={threshold:.4f}"
    image = _draw_confusion_matrix(ax, cm, title, vmax)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Customers")
    return fig


def plot_metric_comparison(metrics, metric="f1"):
    labels = {"f1": "F1 score (higher is better)", "auc": "ROC-AUC (higher is better)",
              "brier_score": "Brier score (lower is better)"}
    if metric not in labels:
        raise ValueError(f"Unsupported metric: {metric}")
    fig, ax = plt.subplots(figsize=(9, 5))
    _bars(ax, _metric_table(metrics, metric), labels[metric],
          f"Test {labels[metric]}", decimals=4)
    return _finish(fig)


def plot_reliability_diagram(reliability, model):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for method in METHODS:
        g = reliability.loc[(reliability.model == model) &
                            (reliability.calibration == method)].sort_values("mean_predicted_probability")
        ax.plot(g.mean_predicted_probability, g.fraction_positive,
                marker="o", label=METHOD_LABELS[method])
    ax.set(xlabel="Mean predicted default probability", ylabel="Observed default fraction",
           title=f"Test reliability — {MODEL_LABELS[model]} (10 uniform bins)",
           xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(loc="upper left")
    _grid(ax, "both")
    return _finish(fig)


def plot_probability_distribution(predictions, model):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, method in zip(axes, METHODS):
        g = _pred_group(predictions, model, method)
        for label, name in [(0, "Non-default"), (1, "Default")]:
            ax.hist(g.loc[g.y_true == label, "y_proba"], bins=np.linspace(0, 1, 21),
                    alpha=0.55, density=True, label=name)
        ax.set(title=METHOD_LABELS[method], xlabel="Predicted probability", xlim=(0, 1))
        _grid(ax)
    axes[0].set_ylabel("Density (within each class)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Test probability distribution — {MODEL_LABELS[model]}")
    return _finish(fig)


def plot_total_cost(comparison, c_fp=1, c_fn=5):
    g = _scenario_rows(comparison, c_fp, c_fn)
    g = g.loc[g.policy == "cost_sensitive"]
    data = _metric_table(g, "total_cost")
    fig, ax = plt.subplots(figsize=(9, 5))
    _bars(ax, data, "Total cost (hypothetical units)",
          f"Test cost-sensitive policy — FP:FN {c_fp}:{c_fn}", decimals=0)
    return _finish(fig)


def _policy_table(comparison, c_fp, c_fn, value):
    g = _scenario_rows(comparison, c_fp, c_fn)
    idx = pd.MultiIndex.from_product([MODELS, METHODS], names=["model", "calibration"])
    d = g.pivot(index=["model", "calibration"], columns="policy", values=value).reindex(idx)
    d.index = [f"{MODEL_LABELS[m]}\n{METHOD_LABELS[c]}" for m, c in d.index]
    return d[["default", "cost_sensitive"]].rename(columns={"default": "Default",
                                                               "cost_sensitive": "Cost-sensitive"})


def plot_cost_policy_comparison(comparison, c_fp=1, c_fn=5):
    data = _policy_table(comparison, c_fp, c_fn, "total_cost")
    fig, ax = plt.subplots(figsize=(13, 5.5))
    _bars(ax, data, "Total cost (hypothetical units)",
          f"Test policy comparison — FP:FN {c_fp}:{c_fn}", decimals=0)
    ax.tick_params(axis="x", labelsize=8)
    return _finish(fig)


def plot_cost_saving(comparison, c_fp=1, c_fn=5):
    data = _policy_table(comparison, c_fp, c_fn, "total_cost")
    savings = 100 * (data["Default"] - data["Cost-sensitive"]) / data["Default"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(savings.index, savings.values)
    ax.axhline(0, color="gray", lw=1)
    ax.set(title=f"Test relative cost reduction — FP:FN {c_fp}:{c_fn}", ylabel="Cost reduction (%)")
    ax.tick_params(axis="x", labelsize=8)
    _grid(ax)
    return _finish(fig)


def plot_threshold_cost(threshold_results, model, c_fp=1, c_fn=5):
    g = _scenario_rows(threshold_results, c_fp, c_fn)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in METHODS:
        s = g.loc[(g.model == model) & (g.calibration == method)].sort_values("threshold")
        ax.plot(s.threshold, s.total_cost, lw=2, label=METHOD_LABELS[method])
    ax.axvline(0.5, ls=":", color="gray", label="Default threshold")
    ax.axvline(c_fp/(c_fp+c_fn), ls="--", color="black", label="Theoretical threshold")
    ax.set(xlabel="Threshold", ylabel="Total cost (hypothetical units)", xlim=(0, 1),
           title=f"Calibration-set exploration — {MODEL_LABELS[model]}, FP:FN {c_fp}:{c_fn}")
    ax.text(0.01, -0.2, "Calibration models were fitted on this set; exploratory only.",
            transform=ax.transAxes, fontsize=9)
    ax.legend(fontsize=8)
    _grid(ax)
    return _finish(fig)


def plot_fp_fn(comparison, model, method="uncalibrated"):
    g = comparison.loc[(comparison.model == model) & (comparison.calibration == method) &
                       (comparison.policy == "cost_sensitive")].copy()
    g["scenario"] = g.apply(lambda r: f"{int(r.c_fp)}:{int(r.c_fn)}", axis=1)
    data = g.set_index("scenario")[["fp", "fn"]].rename(columns={"fp": "False positive", "fn": "False negative"})
    data = data.reindex([f"{a}:{b}" for a, b in SCENARIOS])
    fig, ax = plt.subplots(figsize=(8, 5))
    _bars(ax, data, "Customers", f"Test FP/FN — {MODEL_LABELS[model]}, {METHOD_LABELS[method]}", decimals=0)
    ax.set_xlabel("FP:FN cost ratio")
    return _finish(fig)


def plot_brier_vs_cost(metrics, comparison, c_fp=1, c_fn=5):
    g = _scenario_rows(comparison, c_fp, c_fn)
    g = g.loc[g.policy == "cost_sensitive"].merge(metrics, on=["model", "calibration"], validate="one_to_one")
    fig, ax = plt.subplots(figsize=(8, 6))
    from matplotlib.lines import Line2D
    colors = dict(zip(MODELS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    markers = dict(zip(METHODS, ("o", "s", "^")))
    for row in g.itertuples():
        ax.scatter(row.brier_score, row.total_cost, s=75,
                   color=colors[row.model], marker=markers[row.calibration],
                   edgecolor="white", linewidth=0.6)
    handles = [Line2D([], [], marker="o", linestyle="None", color=colors[m],
                      label=MODEL_LABELS[m]) for m in MODELS]
    handles += [Line2D([], [], marker=markers[m], linestyle="None", color="gray",
                       label=METHOD_LABELS[m]) for m in METHODS]
    ax.set(xlabel="Test Brier score (lower is better)", ylabel="Test total cost (hypothetical units)",
           title=f"Probability quality vs decision cost — FP:FN {c_fp}:{c_fn}")
    ax.margins(x=0.12, y=0.12)
    ax.legend(handles=handles, ncol=2, fontsize=8, loc="best")
    _grid(ax, "both")
    return _finish(fig)
