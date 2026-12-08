import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils.validation import check_is_fitted

SUPPORTED_METHODS = ("sigmoid", "isotonic")


def calibrate_model(
    model,
    X_cal,
    y_cal,
    method: str,
) -> CalibratedClassifierCV:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported calibration method: {method}")

    check_is_fitted(model)

    if not hasattr(model, "classes_") or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Model must be fitted with binary classes [0, 1]")

    y_cal_arr = np.asarray(y_cal)
    if len(X_cal) == 0 or len(X_cal) != len(y_cal_arr):
        raise ValueError("X_cal and y_cal must have the same non-empty length")

    if set(np.unique(y_cal_arr)) != {0, 1}:
        raise ValueError("y_cal must contain both binary classes 0 and 1")

    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method=method,
    )
    calibrator.fit(X_cal, y_cal)

    return calibrator


if __name__ == "__main__":
    from src.data.load_data import load_data
    from src.data.split import split_data
    from src.models.logistic import train_logistic_model

    X, y = load_data()
    X_train, X_cal, _, y_train, y_cal, _ = split_data(X, y)

    base_model = train_logistic_model(X_train, y_train)

    for cal_method in SUPPORTED_METHODS:
        cal_model = calibrate_model(base_model, X_cal, y_cal, method=cal_method)
        sample_proba = cal_model.predict_proba(X_cal.iloc[:5])[:, 1]
        print(f"Method={cal_method} | classes={cal_model.classes_} | sample_proba={sample_proba}")