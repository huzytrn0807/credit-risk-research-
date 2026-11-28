
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.data.load_data import (
    FEATURE_NAMES,
    rename_features,
    validate_data
)


loader = importlib.import_module(
    "src.data.load_data"
)

# TEST 1: RENAME FEATURES

def test_rename_features(sample_data):

    X, _ = sample_data

    raw_X = X.copy()

    raw_X.columns = [
        f"X{i}"
        for i in range(1, 24)
    ]

    result = rename_features(raw_X)

    assert result.columns.tolist() == FEATURE_NAMES

    pd.testing.assert_frame_equal(result, X)

# TEST 2: INVALID FEATURE COLUMNS

def test_invalid_feature_columns(sample_data):

    X, _ = sample_data

    invalid_X = X.drop(columns=["AGE"])

    with pytest.raises(ValueError):

        rename_features(invalid_X)

# TEST 3: VALID DATASET

def test_validate_correct_data(full_sample_data):

    X, y = full_sample_data

    validate_data(X, y)


# TEST 4: INVALID TARGET LABELS

def test_invalid_target_labels(full_sample_data):

    X, y = full_sample_data

    invalid_y = y.copy()

    invalid_y.iloc[0] = 2

    with pytest.raises(ValueError):

        validate_data(X, invalid_y)

# TEST 5: MISSING VALUES

def test_missing_values(full_sample_data):

    X, y = full_sample_data

    invalid_X = X.copy()

    invalid_X["AGE"] = (
        invalid_X["AGE"].astype(float)
    )

    invalid_X.loc[0, "AGE"] = float("nan")

    with pytest.raises(ValueError):

        validate_data(invalid_X, y)

# TEST 6: MISALIGNED DATA

def test_misaligned_data(full_sample_data):

    X, y = full_sample_data

    invalid_y = y.copy()

    invalid_y.index = invalid_y.index + 1

    with pytest.raises(ValueError):

        validate_data(X, invalid_y)

# TEST 7: DOWNLOAD AND LOCAL CACHE

def test_load_and_cache_data(
    full_sample_data,
    monkeypatch,
    tmp_path
):

    X, y = full_sample_data

    raw_X = X.copy()

    raw_X.columns = [
        f"X{i}"
        for i in range(1, 24)
    ]

    fake_dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=raw_X,
            targets=y.to_frame(name="Y")
        )
    )

    fake_fetch = Mock(
        return_value=fake_dataset
    )

    cache_path = (
        tmp_path / "taiwan_credit.csv"
    )

    monkeypatch.setattr(
        loader,
        "RAW_DATA_PATH",
        cache_path
    )

    monkeypatch.setattr(
        loader,
        "fetch_ucirepo",
        fake_fetch
    )

    # First load: download and save
    X_first, y_first = loader.load_data()

    assert cache_path.exists()

    fake_fetch.assert_called_once_with(
        id=loader.DATASET_ID
    )

    pd.testing.assert_frame_equal(
        X_first,
        X
    )

    pd.testing.assert_series_equal(
        y_first,
        y
    )

    # Second load: read local cache
    X_second, y_second = loader.load_data()

    assert fake_fetch.call_count == 1

    pd.testing.assert_frame_equal(
        X_first,
        X_second
    )

    pd.testing.assert_series_equal(
        y_first,
        y_second
    )

    # Force download
    loader.load_data(force_download=True)

    assert fake_fetch.call_count == 2
