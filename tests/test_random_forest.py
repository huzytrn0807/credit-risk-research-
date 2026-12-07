import numpy as np
from sklearn.pipeline import Pipeline

from src.data.split import split_data
from src.models.random_forest import (
    build_random_forest_model,
    load_random_forest_model,
    predict_default_probability,
    save_random_forest_model,
    train_random_forest_model,
)


def test_build_random_forest_model():
    model = build_random_forest_model()

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "model" in model.named_steps


def test_train_and_predict_random_forest(sample_data):
    X, y = sample_data
    X_train, X_cal, _, y_train, _, _ = split_data(X, y)

    model = train_random_forest_model(X_train, y_train)

    assert np.array_equal(model.classes_, [0, 1])

    probabilities = predict_default_probability(model, X_cal)

    assert probabilities.shape == (len(X_cal),)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_random_forest_reproducibility(sample_data):
    X, y = sample_data
    X_train, X_cal, _, y_train, _, _ = split_data(X, y)

    model_1 = train_random_forest_model(X_train, y_train, random_state=42)
    model_2 = train_random_forest_model(X_train, y_train, random_state=42)

    proba_1 = predict_default_probability(model_1, X_cal)
    proba_2 = predict_default_probability(model_2, X_cal)

    np.testing.assert_allclose(proba_1, proba_2, rtol=1e-5, atol=1e-7)


def test_save_and_reload_random_forest(sample_data, tmp_path):
    X, y = sample_data
    X_train, X_cal, _, y_train, _, _ = split_data(X, y)

    model = train_random_forest_model(X_train, y_train)
    original_proba = predict_default_probability(model, X_cal)

    model_path = tmp_path / "random_forest.joblib"
    save_random_forest_model(model, model_path)

    assert model_path.exists()

    loaded_model = load_random_forest_model(model_path)
    loaded_proba = predict_default_probability(loaded_model, X_cal)

    np.testing.assert_allclose(original_proba, loaded_proba, atol=1e-7)