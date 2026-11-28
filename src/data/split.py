
import pandas as pd

from sklearn.model_selection import train_test_split

from src.data.load_data import load_data


RANDOM_STATE = 42
TEST_SIZE = 0.2
CALIBRATION_SIZE = 0.25


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = RANDOM_STATE
) -> tuple:

    if not X.index.equals(y.index):
        raise ValueError("Features and target are misaligned")

    if not X.index.is_unique:
        raise ValueError("Sample indices must be unique")

    # Step 1: Split development and test sets
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y
    )

    # Step 2: Split training and calibration sets
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_dev,
        y_dev,
        test_size=CALIBRATION_SIZE,
        random_state=random_state,
        stratify=y_dev
    )

    return X_train, X_cal, X_test, y_train, y_cal, y_test


def validate_split(
    X_train: pd.DataFrame,
    X_cal: pd.DataFrame,
    X_test: pd.DataFrame,
    total_samples: int
) -> None:

    train_indices = set(X_train.index)
    cal_indices = set(X_cal.index)
    test_indices = set(X_test.index)

    if train_indices & cal_indices:
        raise ValueError("Train and calibration overlap")

    if train_indices & test_indices:
        raise ValueError("Train and test overlap")

    if cal_indices & test_indices:
        raise ValueError("Calibration and test overlap")

    if len(X_train) + len(X_cal) + len(X_test) != total_samples:
        raise ValueError("Incorrect total number of samples")


def print_split_summary(
    name: str,
    X: pd.DataFrame,
    y: pd.Series
) -> None:

    print(f"\n{name}")
    print("-" * 40)

    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    print("Target distribution:")
    print(y.value_counts())

    print("Target proportion:")
    print(y.value_counts(normalize=True))


if __name__ == "__main__":

    X, y = load_data()

    X_train, X_cal, X_test, y_train, y_cal, y_test = split_data(X, y)

    validate_split(
        X_train,
        X_cal,
        X_test,
        len(X)
    )

    print_split_summary("TRAINING SET", X_train, y_train)

    print_split_summary("CALIBRATION SET", X_cal, y_cal)

    print_split_summary("TESTING SET", X_test, y_test)

    print("\nData splitting completed successfully!")
