
import numpy as np
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    SUPPORTED_MODELS,
    get_preprocessor,
    build_model_pipeline,
    get_transformed_feature_names
)

# TEST 1: FEATURE DEFINITIONS

def test_feature_definitions(sample_data):

    X, _ = sample_data

    assert len(NUMERICAL_FEATURES) == 14

    assert len(CATEGORICAL_FEATURES) == 9

    assert not (
        set(NUMERICAL_FEATURES)
        & set(CATEGORICAL_FEATURES)
    )

    all_features = (
        set(NUMERICAL_FEATURES)
        | set(CATEGORICAL_FEATURES)
    )

    assert all_features == set(X.columns)

# TEST 2: PREPROCESSOR OUTPUT

@pytest.mark.parametrize(
    "model_name",
    SUPPORTED_MODELS
)
def test_preprocessor_output(
    sample_data,
    model_name
):

    X, _ = sample_data

    preprocessor = get_preprocessor(
        model_name
    )

    X_processed = preprocessor.fit_transform(X)

    feature_names = (
        get_transformed_feature_names(
            preprocessor
        )
    )

    assert X_processed.shape[0] == len(X)

    assert X_processed.shape[1] == len(
        feature_names
    )

    assert X_processed.shape[1] > 23

    assert np.isfinite(X_processed).all()

# TEST 3: STANDARD SCALER

def test_logistic_standard_scaler(sample_data):

    X, _ = sample_data

    preprocessor = get_preprocessor(
        "logistic_regression"
    )

    X_processed = preprocessor.fit_transform(X)

    numerical_data = X_processed[:, :14]

    np.testing.assert_allclose(
        numerical_data.mean(axis=0),
        0,
        atol=1e-10
    )

    np.testing.assert_allclose(
        numerical_data.std(axis=0),
        1,
        atol=1e-10
    )

# TEST 4: TREE MODELS DO NOT SCALE

@pytest.mark.parametrize(
    "model_name",
    ["random_forest", "xgboost"]
)
def test_tree_no_scaling(
    sample_data,
    model_name
):

    X, _ = sample_data

    preprocessor = get_preprocessor(
        model_name
    )

    X_processed = preprocessor.fit_transform(X)

    numerical_data = X_processed[:, :14]

    np.testing.assert_allclose(
        numerical_data,
        X[NUMERICAL_FEATURES].to_numpy()
    )

# TEST 5: UNKNOWN CATEGORIES

def test_unknown_category(sample_data):

    X, _ = sample_data

    preprocessor = get_preprocessor(
        "logistic_regression"
    )

    preprocessor.fit(X)

    unknown_sample = X.iloc[:1].copy()

    unknown_sample["SEX"] = 99

    result = preprocessor.transform(
        unknown_sample
    )

    feature_names = (
        get_transformed_feature_names(
            preprocessor
        )
    )

    sex_indices = [
        i
        for i, name in enumerate(feature_names)
        if name.startswith("categorical__SEX_")
    ]

    assert len(sex_indices) > 0

    assert np.all(
        result[0, sex_indices] == 0
    )

# TEST 6: TRANSFORM DOES NOT REFIT

def test_transform_does_not_refit(sample_data):

    X, _ = sample_data

    preprocessor = get_preprocessor(
        "logistic_regression"
    )

    preprocessor.fit(X)

    scaler = preprocessor.named_transformers_[
        "numerical"
    ]

    original_mean = scaler.mean_.copy()

    new_data = X.copy()

    new_data["LIMIT_BAL"] *= 10

    preprocessor.transform(new_data)

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean
    )


# TEST 7: PIPELINE STRUCTURE

def test_pipeline_structure():

    estimator = LogisticRegression()

    pipeline = build_model_pipeline(
        estimator=estimator,
        model_name="logistic_regression"
    )

    assert isinstance(pipeline, Pipeline)

    assert list(
        pipeline.named_steps.keys()
    ) == ["preprocessor", "model"]


# TEST 8: UNSUPPORTED MODEL

def test_unsupported_model():

    with pytest.raises(ValueError):

        get_preprocessor("unknown_model")
