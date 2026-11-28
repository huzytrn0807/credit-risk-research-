
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


# 1. FEATURE DEFINITIONS

NUMERICAL_FEATURES = [
    "LIMIT_BAL",
    "AGE",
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


CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]


SUPPORTED_MODELS = (
    "logistic_regression",
    "random_forest",
    "xgboost"
)

# 2. CREATE PREPROCESSOR

def get_preprocessor(
    model_name: str
) -> ColumnTransformer:

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    # Numerical preprocessing
    if model_name == "logistic_regression":
        numerical_transformer = StandardScaler()
    else:
        numerical_transformer = "passthrough"

    # Categorical preprocessing
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    # Combine numerical and categorical preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_transformer,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


# 3. CREATE MODEL PIPELINE


def build_model_pipeline(
    estimator: BaseEstimator,
    model_name: str
) -> Pipeline:

    preprocessor = get_preprocessor(model_name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]
    )

    return pipeline


# 4. GET TRANSFORMED FEATURE NAMES

def get_transformed_feature_names(
    preprocessor: ColumnTransformer
) -> list[str]:

    return preprocessor.get_feature_names_out().tolist()


# 5. TEST PREPROCESSING


if __name__ == "__main__":

    from src.data.load_data import load_data
    from src.data.split import split_data

    X, y = load_data()

    (
        X_train,
        X_cal,
        X_test,
        y_train,
        y_cal,
        y_test
    ) = split_data(X, y)

    print("PREPROCESSING TEST")
    print("=" * 60)

    print("Original training shape:", X_train.shape)

    for model_name in SUPPORTED_MODELS:

        print(f"\nModel: {model_name}")
        print("-" * 60)

        preprocessor = get_preprocessor(model_name)

        # Fit and transform training data only
        X_train_processed = preprocessor.fit_transform(
            X_train
        )

        feature_names = get_transformed_feature_names(
            preprocessor
        )

        print(
            "Processed training shape:",
            X_train_processed.shape
        )

        print(
            "Number of transformed features:",
            len(feature_names)
        )

        print("\nFirst 10 transformed features:")

        print(feature_names[:10])

        processed_df = pd.DataFrame(
            X_train_processed,
            columns=feature_names,
            index=X_train.index
        )

        print("\nFirst 5 processed rows:")

        print(processed_df.iloc[:5, :10])

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
