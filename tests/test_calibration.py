import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from src.calibration import calibrate_model
from src.data.split import split_data
from src.models.logistic import build_logistic_model, train_logistic_model


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrate_model_methods(sample_data, method):
    X, y = sample_data
    X_train, X_cal, X_test, y_train, y_cal, _ = split_data(X, y)

    base_model = train_logistic_model(X_train, y_train)
    cal_model = calibrate_model(base_model, X_cal, y_cal, method=method)

    assert np.array_equal(cal_model.classes_, [0, 1])

    proba = cal_model.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert np.isfinite(proba).all()
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_calibrate_model_does_not_refit_base_model(sample_data):
    X, y = sample_data
    X_train, X_cal, X_test, y_train, y_cal, _ = split_data(X, y)

    base_model = train_logistic_model(X_train, y_train)
    before_proba = base_model.predict_proba(X_test)[:, 1]

    calibrate_model(base_model, X_cal, y_cal, method="sigmoid")
    after_proba = base_model.predict_proba(X_test)[:, 1]

    np.testing.assert_allclose(before_proba, after_proba)


def test_calibrate_model_invalid_method(sample_data):
    X, y = sample_data
    X_train, X_cal, _, y_train, y_cal, _ = split_data(X, y)

    base_model = train_logistic_model(X_train, y_train)

    with pytest.raises(ValueError):
        calibrate_model(base_model, X_cal, y_cal, method="invalid")


def test_calibrate_model_unfitted_raises(sample_data):
    X, y = sample_data
    _, X_cal, _, _, y_cal, _ = split_data(X, y)

    unfitted_model = build_logistic_model()

    with pytest.raises(NotFittedError):
        calibrate_model(unfitted_model, X_cal, y_cal, method="sigmoid")