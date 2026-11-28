
import numpy as np
import pytest

from sklearn.pipeline import Pipeline

from src.data.split import split_data

from src.models.logistic import (
    build_logistic_model,
    train_logistic_model,
    save_logistic_model,
    load_logistic_model,
    predict_default_probability
        as predict_logistic_probability
)

from src.models.xgboost_model import (
    build_xgboost_model,
    train_xgboost_model,
    save_xgboost_model,
    load_xgboost_model,
    predict_default_probability
        as predict_xgboost_probability
)

# MODEL INTERFACES

MODEL_CONFIGS = [

    (
        "logistic_regression",
        build_logistic_model,
        train_logistic_model,
        predict_logistic_probability,
        save_logistic_model,
        load_logistic_model
    ),

    (
        "xgboost",
        build_xgboost_model,
        train_xgboost_model,
        predict_xgboost_probability,
        save_xgboost_model,
        load_xgboost_model
    )

]

# TEST 1: BUILD MODEL

@pytest.mark.parametrize(
    "name, build, train, predict, save, load",
    MODEL_CONFIGS
)
def test_build_model(
    name,
    build,
    train,
    predict,
    save,
    load
):

    model = build()

    assert isinstance(model, Pipeline)

    assert "preprocessor" in model.named_steps

    assert "model" in model.named_steps

# TEST 2: TRAIN AND PREDICT

@pytest.mark.parametrize(
    "name, build, train, predict, save, load",
    MODEL_CONFIGS
)
def test_train_and_predict(
    sample_data,
    name,
    build,
    train,
    predict,
    save,
    load
):

    X, y = sample_data

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    model = train(X_train, y_train)

    assert np.array_equal(
        model.classes_,
        [0, 1]
    )

    probabilities = predict(
        model,
        X_cal
    )

    assert probabilities.shape == (
        len(X_cal),
    )

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    full_probabilities = (
        model.predict_proba(X_cal)
    )

    assert full_probabilities.shape == (
        len(X_cal),
        2
    )

    np.testing.assert_allclose(
        full_probabilities.sum(axis=1),
        1,
        atol=1e-6
    )

    np.testing.assert_allclose(
        probabilities,
        full_probabilities[:, 1]
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    assert set(
        np.unique(predictions)
    ).issubset({0, 1})


# TEST 3: MODEL REPRODUCIBILITY

@pytest.mark.parametrize(
    "name, build, train, predict, save, load",
    MODEL_CONFIGS
)
def test_model_reproducibility(
    sample_data,
    name,
    build,
    train,
    predict,
    save,
    load
):

    X, y = sample_data

    X_train, X_cal, _, y_train, _, _ = (
        split_data(X, y)
    )

    model_1 = train(
        X_train,
        y_train,
        random_state=42
    )

    model_2 = train(
        X_train,
        y_train,
        random_state=42
    )

    proba_1 = predict(model_1, X_cal)

    proba_2 = predict(model_2, X_cal)

    np.testing.assert_allclose(
        proba_1,
        proba_2,
        rtol=1e-5,
        atol=1e-7
    )

# TEST 4: SAVE AND RELOAD MODEL


@pytest.mark.parametrize(
    "name, build, train, predict, save, load",
    MODEL_CONFIGS
)
def test_save_and_reload_model(
    sample_data,
    tmp_path,
    name,
    build,
    train,
    predict,
    save,
    load
):

    X, y = sample_data

    X_train, X_cal, _, y_train, _, _ = (
        split_data(X, y)
    )

    model = train(
        X_train,
        y_train
    )

    original_proba = predict(
        model,
        X_cal
    )

    model_path = (
        tmp_path / f"{name}.joblib"
    )

    save(model, model_path)

    assert model_path.exists()

    loaded_model = load(model_path)

    loaded_proba = predict(
        loaded_model,
        X_cal
    )

    np.testing.assert_allclose(
        original_proba,
        loaded_proba,
        atol=1e-7
    )
