
import pandas as pd
import pytest

from src.data.split import (
    split_data,
    validate_split
)

# TEST 1: SPLIT SIZES


def test_split_sizes(sample_data):

    X, y = sample_data

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    assert len(X_train) == 72

    assert len(X_cal) == 24

    assert len(X_test) == 24

    assert len(y_train) == 72

    assert len(y_cal) == 24

    assert len(y_test) == 24

# TEST 2: NO SAMPLE OVERLAP

def test_no_sample_overlap(sample_data):

    X, y = sample_data

    X_train, X_cal, X_test, _, _, _ = (
        split_data(X, y)
    )

    train_indices = set(X_train.index)

    cal_indices = set(X_cal.index)

    test_indices = set(X_test.index)

    assert not train_indices & cal_indices

    assert not train_indices & test_indices

    assert not cal_indices & test_indices

    all_indices = (
        train_indices
        | cal_indices
        | test_indices
    )

    assert all_indices == set(X.index)

    validate_split(
        X_train,
        X_cal,
        X_test,
        len(X)
    )

# TEST 3: STRATIFIED SPLITTING

def test_stratified_splitting(sample_data):

    X, y = sample_data

    _, _, _, y_train, y_cal, y_test = (
        split_data(X, y)
    )

    original_rate = y.mean()

    assert y_train.mean() == pytest.approx(
        original_rate
    )

    assert y_cal.mean() == pytest.approx(
        original_rate
    )

    assert y_test.mean() == pytest.approx(
        original_rate
    )


# TEST 4: REPRODUCIBILITY

def test_reproducibility(sample_data):

    X, y = sample_data

    first_split = split_data(
        X, y, random_state=42
    )

    second_split = split_data(
        X, y, random_state=42
    )

    for first, second in zip(
        first_split,
        second_split
    ):

        if isinstance(first, pd.DataFrame):

            pd.testing.assert_frame_equal(
                first,
                second
            )

        else:

            pd.testing.assert_series_equal(
                first,
                second
            )

# TEST 5: FEATURE-TARGET ALIGNMENT

def test_feature_target_alignment(sample_data):

    X, y = sample_data

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    for features, target in [
        (X_train, y_train),
        (X_cal, y_cal),
        (X_test, y_test)
    ]:

        assert features.index.equals(
            target.index
        )

        pd.testing.assert_series_equal(
            target,
            y.loc[features.index]
        )

# TEST 6: REJECT OVERLAPPING SPLITS

def test_reject_overlapping_splits(sample_data):

    X, y = sample_data

    X_train, X_cal, X_test, _, _, _ = (
        split_data(X, y)
    )

    invalid_cal = X_cal.copy()

    invalid_cal.index = [
        X_train.index[0],
        *invalid_cal.index[1:]
    ]

    with pytest.raises(ValueError):

        validate_split(
            X_train,
            invalid_cal,
            X_test,
            len(X)
        )
