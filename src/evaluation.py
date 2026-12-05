import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score


def _validate_inputs(
    y_true,
    y_proba,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba, dtype=float)

    if y_true_arr.ndim != 1 or y_proba_arr.ndim != 1:
        raise ValueError("y_true and y_proba must be 1D arrays")

    if len(y_true_arr) == 0 or len(y_true_arr) != len(y_proba_arr):
        raise ValueError("y_true and y_proba must have the same non-empty length")

    if not np.isfinite(y_proba_arr).all():
        raise ValueError("y_proba contains NaN or infinite values")

    if not np.all((y_proba_arr >= 0.0) & (y_proba_arr <= 1.0)):
        raise ValueError("y_proba values must be between 0 and 1")

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0 and 1")

    unique_labels = set(np.unique(y_true_arr))
    if not unique_labels.issubset({0, 1}) or len(unique_labels) < 2:
        raise ValueError("y_true must contain both binary classes 0 and 1")

    return y_true_arr.astype(int), y_proba_arr


def evaluate_model(
    y_true,
    y_proba,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true_arr, y_proba_arr = _validate_inputs(y_true, y_proba, threshold)

    y_pred = (y_proba_arr >= threshold).astype(int)

    auc = float(roc_auc_score(y_true_arr, y_proba_arr))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))

    return {
        "auc": auc,
        "f1": f1,
        "brier_score": brier,
    }


if __name__ == "__main__":
    y_true_sample = [0, 0, 0, 1, 1, 1]
    y_proba_sample = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]

    results = evaluate_model(y_true_sample, y_proba_sample, threshold=0.5)
    print("Sample evaluation results:", results)