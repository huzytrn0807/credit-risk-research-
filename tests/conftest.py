
import numpy as np
import pandas as pd
import pytest

from src.data.load_data import FEATURE_NAMES


@pytest.fixture
def sample_data():

    rng = np.random.default_rng(42)

    n_samples = 120

    data = {}

    for feature in FEATURE_NAMES:

        if feature == "LIMIT_BAL":

            data[feature] = (
                rng.integers(1, 51, n_samples) * 10000
            )

        elif feature == "AGE":

            data[feature] = rng.integers(
                21, 70, n_samples
            )

        elif feature == "SEX":

            data[feature] = rng.integers(
                1, 3, n_samples
            )

        elif feature == "EDUCATION":

            data[feature] = rng.integers(
                1, 5, n_samples
            )

        elif feature == "MARRIAGE":

            data[feature] = rng.integers(
                1, 4, n_samples
            )

        elif feature.startswith("BILL_AMT"):

            data[feature] = rng.integers(
                -1000, 200000, n_samples
            )

        elif feature.startswith("PAY_AMT"):

            data[feature] = rng.integers(
                0, 50000, n_samples
            )

        else:

            data[feature] = rng.integers(
                -2, 5, n_samples
            )

    X = pd.DataFrame(
        data,
        columns=FEATURE_NAMES
    )

    y = pd.Series(
        (np.arange(n_samples) % 4 == 0).astype(int),
        name="default"
    )

    return X, y


@pytest.fixture
def full_sample_data(sample_data):

    X, y = sample_data

    X_full = pd.concat(
        [X] * 250,
        ignore_index=True
    )

    y_full = pd.concat(
        [y] * 250,
        ignore_index=True
    )

    return X_full, y_full
