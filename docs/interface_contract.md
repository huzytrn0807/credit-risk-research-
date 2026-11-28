
# Credit Risk Research - Interface Contract

## 1. Project Information

Research topic: Credit Risk Prediction with Machine Learning

Dataset: UCI Default of Credit Card Clients
Dataset ID: 350

Team members:
- Duy Hung
- Duc Phuong
- Phuong Linh

## 2. Dataset Convention

Number of samples: 30000
Number of input features: 23

Target column: default

Target labels:
- 0: Non-default
- 1: Default

Input format:
- X: pandas.DataFrame
- y: pandas.Series

Feature columns:

LIMIT_BAL
SEX
EDUCATION
MARRIAGE
AGE
PAY_0
PAY_2
PAY_3
PAY_4
PAY_5
PAY_6
BILL_AMT1
BILL_AMT2
BILL_AMT3
BILL_AMT4
BILL_AMT5
BILL_AMT6
PAY_AMT1
PAY_AMT2
PAY_AMT3
PAY_AMT4
PAY_AMT5
PAY_AMT6

Do not include the customer ID as a model feature.

## 3. Data Loading

Module:
src/data/load_data.py

Function:
load_data(force_download=False)

Return:
(X, y)

X shape: (30000, 23)
y shape: (30000,)

Local dataset:
data/raw/taiwan_credit.csv

## 4. Data Splitting

Module:
src/data/split.py

Function:
split_data(X, y, random_state=42)

Return order:

(
    X_train,
    X_cal,
    X_test,
    y_train,
    y_cal,
    y_test
)

Training set: 60% - 18000 samples
Calibration set: 20% - 6000 samples
Testing set: 20% - 6000 samples

Random state: 42

Stratification: enabled

All models must use the same data split.

Do not reset sample indices after splitting.

## 5. Preprocessing

Module:
src/data/preprocessing.py

Available functions:

get_preprocessor(model_name)

build_model_pipeline(estimator, model_name)

get_transformed_feature_names(preprocessor)

Supported model names:

- logistic_regression
- random_forest
- xgboost

Numerical features:
- LIMIT_BAL
- AGE
- BILL_AMT1 to BILL_AMT6
- PAY_AMT1 to PAY_AMT6

Categorical features:
- SEX
- EDUCATION
- MARRIAGE
- PAY_0
- PAY_2 to PAY_6

Logistic Regression:
- StandardScaler for numerical features
- OneHotEncoder for categorical features

Random Forest and XGBoost:
- No numerical scaling
- OneHotEncoder for categorical features

OneHotEncoder:
- handle_unknown="ignore"
- sparse_output=False

Pipeline step names:

- preprocessor
- model

Do not fit preprocessing on calibration or test data.

Do not apply oversampling, SMOTE, class weighting,
or outlier removal in the initial baseline.

## 6. Model Interfaces

### Logistic Regression

Module:
src/models/logistic.py

Functions:

build_logistic_model(random_state=42)

train_logistic_model(X_train, y_train, random_state=42)

### Random Forest

Module:
src/models/random_forest.py

Functions:

build_random_forest_model(random_state=42)

train_random_forest_model(X_train, y_train, random_state=42)

### XGBoost

Module:
src/models/xgboost_model.py

Functions:

build_xgboost_model(random_state=42)

train_xgboost_model(X_train, y_train, random_state=42)

### Common requirements

Build functions must return an unfitted sklearn Pipeline.

Train functions must return a fitted sklearn Pipeline.

All pipelines must support:

pipeline.fit(X_train, y_train)

pipeline.predict(X)

pipeline.predict_proba(X)

Input X must contain the original 23 features.

Do not manually preprocess X before passing it
to the pipeline.

## 7. Probability Prediction

Default probability:

y_proba = pipeline.predict_proba(X)[:, 1]

The class order must be verified as [0, 1].

Probability range: [0, 1]

Probability format:
numpy.ndarray with shape (n_samples,)

Default classification threshold: 0.5

Classification rule:

y_pred = (y_proba >= threshold).astype(int)

## 8. Hyperparameter Tuning

Use cross-validation within the training set only.

Recommended configuration:

- StratifiedKFold
- n_splits=5
- shuffle=True
- random_state=42
- scoring="roc_auc"

The complete preprocessing pipeline must be
included in cross-validation.

Hyperparameter names must use the prefix:

model__

Examples:

model__C
model__n_estimators
model__max_depth
model__learning_rate

Do not use calibration or test data to select
model hyperparameters.

## 9. Evaluation Interface

Proposed module:
src/evaluation.py

Function:

evaluate_model(y_true, y_proba, threshold=0.5)

Return:

{
    "auc": float,
    "f1": float,
    "brier_score": float
}

Required metrics:

- ROC-AUC
- F1 Score
- Brier Score

ROC-AUC:
Calculate using probabilities.

F1 Score:
Calculate using predicted labels.

Brier Score:
Calculate using probabilities.

Higher AUC and F1 are better.
Lower Brier Score is better.

## 10. Probability Calibration

Proposed module:
src/calibration.py

Function:

calibrate_model(model, X_cal, y_cal, method)

Supported methods:

- sigmoid
- isotonic

The input model must already be fitted.

Return a calibrated classifier supporting:

predict_proba(X)

Calibration must not refit the original model
on calibration data.

Calibration must use the calibration set only.

Calibration method names in result tables:

- uncalibrated
- sigmoid
- isotonic

Evaluate all three methods using the same
test samples.

## 11. Cost-Sensitive Evaluation

Proposed module:
src/cost_analysis.py

Positive class: Default

False Positive:
Predict default when actual label is non-default.

False Negative:
Predict non-default when actual label is default.

Cost function:

Total Cost = FP * C_FP + FN * C_FN

Function:

calculate_cost(
    y_true,
    y_proba,
    c_fp,
    c_fn,
    threshold
)

Return:

{
    "fp": int,
    "fn": int,
    "total_cost": float,
    "average_cost": float
}

Initial hypothetical cost scenarios:

- C_FP = 1, C_FN = 1
- C_FP = 1, C_FN = 5
- C_FP = 1, C_FN = 10

Cost-based threshold:

threshold = C_FP / (C_FP + C_FN)

This threshold assumes calibrated probabilities,
constant misclassification costs, and zero costs
for correct predictions.

The cost scenarios are experimental assumptions,
not actual bank financial losses.

## 12. Experimental Result Format

Output directory:

results/

Suggested metric columns:

model
calibration
threshold
auc
f1
brier_score

Suggested cost result columns:

model
calibration
threshold
c_fp
c_fn
fp
fn
total_cost
average_cost

Model names:

- logistic_regression
- random_forest
- xgboost

## 13. Data Leakage Prevention

- Perform exploratory analysis on training data.
- Fit preprocessing within the training pipeline.
- Perform tuning within the training set.
- Fit calibrators using calibration data only.
- Fix thresholds without using the test set.
- Use the test set for final evaluation only.
- Do not modify the test set based on its results.
- Do not use target values as input features.

## 14. Reproducibility

Random state: 42

Install project dependencies:

python -m pip install -r requirements.txt

Run modules from the project root:

python -m src.data.load_data
python -m src.data.split
python -m src.data.preprocessing

Record the package versions, dataset version,
model hyperparameters, and split configuration.

## 15. Git Convention

Main branch:

main

Development branches:

feature/duy-hung
feature/duc-phuong
feature/phuong-linh

Do not commit directly to main.

Use Pull Requests to integrate completed work.

Commit prefixes:

feat: new feature
fix: bug fix
docs: documentation
test: testing
refactor: code restructuring
chore: configuration

## 16. Responsibilities

Duy Hung:

- Data loading
- Data splitting
- Exploratory data analysis
- Data preprocessing
- Logistic Regression
- XGBoost
- Hyperparameter tuning for assigned models
- Final integration

Duc Phuong:

- Random Forest
- Random Forest hyperparameter tuning
- Model evaluation
- Probability calibration
- Reliability diagrams
- Cost-sensitive evaluation

Phuong Linh:

- Literature review
- Data dictionary
- Experiment documentation
- Result interpretation
- Research report
- Presentation

Any changes to shared interfaces must be
communicated to the team before implementation.
