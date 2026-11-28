import pandas as pd
from ucimlrepo import fetch_ucirepo
from pathlib import Path

DATASET_ID = 350
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "taiwan_credit.csv"

FEATURE_NAMES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6"
]
def rename_features(X: pd.DataFrame) -> pd.DataFrame:

    X = X.copy()

    X.columns = X.columns.str.strip().str.upper()

    column_mapping = {
        f"X{i + 1}": name
        for i, name in enumerate(FEATURE_NAMES)
    }

    X = X.rename(columns=column_mapping)

    if len(X.columns) != 23 or set(X.columns) != set(FEATURE_NAMES):
        raise ValueError("Unexpected feature columns")

    return X[FEATURE_NAMES]

def validate_data(X: pd.DataFrame, y: pd.Series) -> None:

    if X.shape != (30000, 23):
        raise ValueError("Invalid feature shape")

    if y.shape != (30000,):
        raise ValueError("Invalid target shape")

    if not X.index.equals(y.index):
        raise ValueError("Features and target are misaligned")

    if X.isnull().any().any():
        raise ValueError("Missing values in features")

    if y.isnull().any():
        raise ValueError("Missing values in target")

    if set(y.unique()) != {0, 1}:
        raise ValueError("Invalid target labels")


def load_data(
    force_download: bool = False
) -> tuple[pd.DataFrame, pd.Series]:

    # Load local dataset if available
    if RAW_DATA_PATH.exists() and not force_download:
        return read_local_data()

    # Download dataset from UCI
    dataset = fetch_ucirepo(id=DATASET_ID)

    X = dataset.data.features.copy()

    target = dataset.data.targets

    if target.shape[1] != 1:
        raise ValueError("Expected exactly one target column")

    y = target.iloc[:, 0].copy()

    # Standardize column names
    X = rename_features(X)

    y = y.rename("default")

    # Validate dataset
    validate_data(X, y)

    # Standardize index and target type
    X = X.reset_index(drop=True)

    y = y.astype(int).reset_index(drop=True)

    # Save dataset locally
    save_data(X, y)

    return X, y


def save_data(X: pd.DataFrame, y: pd.Series) -> None:

    RAW_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.concat([X, y], axis=1)

    df.to_csv(RAW_DATA_PATH, index=False)

def read_local_data() -> tuple[pd.DataFrame, pd.Series]:

    df = pd.read_csv(RAW_DATA_PATH)

    if "default" not in df.columns:
        raise ValueError("Missing target column")

    X = df.drop(columns=["default"])

    y = df["default"]

    X = rename_features(X)

    validate_data(X, y)

    return X, y.astype(int)

if __name__ == "__main__":

    X, y = load_data()

    print("Dataset loaded successfully!")

    print("\nFeatures shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nFirst 5 rows:")
    print(X.head())

    print("\nTarget distribution:")
    print(y.value_counts())

    print("\nDuplicate feature rows:")
    print(X.duplicated().sum())