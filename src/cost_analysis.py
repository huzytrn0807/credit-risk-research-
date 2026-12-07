import numpy as np


def _validate_cost_inputs(
    y_true,
    y_proba,
    c_fp: float,
    c_fn: float,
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

    if c_fp < 0 or c_fn < 0:
        raise ValueError("c_fp and c_fn must be non-negative")

    unique_labels = set(np.unique(y_true_arr))
    if not unique_labels.issubset({0, 1}):
        raise ValueError("y_true must contain only binary labels 0 and 1")

    return y_true_arr.astype(int), y_proba_arr


def optimal_cost_threshold(c_fp: float, c_fn: float) -> float:
    if c_fp < 0 or c_fn < 0 or (c_fp + c_fn) == 0:
        raise ValueError("c_fp and c_fn must be non-negative with positive sum")

    return float(c_fp / (c_fp + c_fn))


def calculate_cost(
    y_true,
    y_proba,
    c_fp: float,
    c_fn: float,
    threshold: float,
) -> dict[str, int | float]:
    y_true_arr, y_proba_arr = _validate_cost_inputs(
        y_true,
        y_proba,
        c_fp,
        c_fn,
        threshold,
    )

    y_pred = (y_proba_arr >= threshold).astype(int)

    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))

    total_cost = float(fp * c_fp + fn * c_fn)
    average_cost = float(total_cost / len(y_true_arr))

    return {
        "fp": fp,
        "fn": fn,
        "total_cost": total_cost,
        "average_cost": average_cost,
    }


if __name__ == "__main__":
    y_true_sample = [0, 0, 0, 1, 1, 1]
    y_proba_sample = [0.1, 0.4, 0.6, 0.3, 0.7, 0.9]

    for c_fp, c_fn in [(1, 1), (1, 5), (1, 10)]:
        tau = optimal_cost_threshold(c_fp, c_fn)
        result = calculate_cost(y_true_sample, y_proba_sample, c_fp, c_fn, tau)
        print(f"C_FP={c_fp}, C_FN={c_fn}, threshold={tau:.4f} -> {result}")