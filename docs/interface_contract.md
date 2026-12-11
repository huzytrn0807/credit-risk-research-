# Credit Risk Research - Interface Contract

Version 3: nine-variant confusion matrix analysis, visualization regression tests and automated export.

Preserves the Version 2 experiment design and original result schemas.

Status: aligned with the supplied source snapshot and exported experiment results.
The contracts below must be preserved when extending the project.

## 1. Project Information

Research topic: Credit Risk Prediction with Machine Learning, Probability Calibration and Cost-Sensitive Evaluation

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

Prediction horizon: default payment in the following month, not annual default probability.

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

Current configuration:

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

Current search design: Logistic Regression uses GridSearchCV (7 candidates);
XGBoost uses RandomizedSearchCV (30 candidates); Random Forest uses
RandomizedSearchCV (25 candidates).

Tuning artifacts in `results/tuning/`:
- `{model}_best_params.json`: dictionary of selected `model__` parameters.
- `{model}_cv_results.csv`: cross-validation results including `rank_test_score`,
  `mean_test_score`, `std_test_score`, and `mean_train_score`.
- `tuning_summary.csv`: saved LR/XGB summary in the supplied snapshot.
  RF baseline CV AUC is missing in this summary; do not replace it with zero.
  RF tuned scores are recovered from its own CV results file.

## 9. Evaluation Interface

Implemented module:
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

Implemented module:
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
on calibration data. The current implementation uses `FrozenEstimator`
with `CalibratedClassifierCV`; the experiment makes a separate deep copy
of the fitted base pipeline for each calibration method.

Calibration must use the calibration set only.

Calibration method names in result tables:

- uncalibrated
- sigmoid
- isotonic

Evaluate all three methods using the same
test samples.

## 11. Cost-Sensitive Evaluation

Implemented module:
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

`optimal_cost_threshold(c_fp, c_fn) -> float`

threshold = C_FP / (C_FP + C_FN)

Costs must be finite, non-negative, with a positive sum for this formula.
The current study uses only the three fixed positive-cost scenarios above.
Compare the `default` policy (0.5) with the `cost_sensitive` policy (formula).

This threshold assumes calibrated probabilities,
constant misclassification costs, and zero costs
for correct predictions.

The cost scenarios are experimental assumptions,
not actual bank financial losses.

## 12. Experimental Result Format

All final CSVs are written to `results/final/` by `run_experiment.py --final`,
without a pandas index column. Preserve full floating-point precision for
computation; round only for presentation.

Model names: `logistic_regression`, `random_forest`, `xgboost`.

Calibration names: `uncalibrated`, `sigmoid`, `isotonic`.

The `(model, calibration)` pair identifies one of nine model variants.

### 12.1. File schemas and cardinality

| File | Columns in export order | Expected data rows (UCI) |
|---|---|---:|
| `metrics.csv` | model, calibration, threshold, auc, f1, brier_score | 9 |
| `cost_results.csv` | model, calibration, threshold, c_fp, c_fn, fp, fn, total_cost, average_cost | 27 |
| `reliability_data.csv` | model, calibration, mean_predicted_probability, fraction_positive | At most 90 (observed 86) |
| `logistic_regression_metrics.csv` | Same as metrics.csv | 3 |
| `random_forest_metrics.csv` | Same as metrics.csv | 3 |
| `xgboost_metrics.csv` | Same as metrics.csv | 3 |
| `test_predictions.csv` | sample_id, model, calibration, y_true, y_proba, y_pred | 54,000 |
| `cost_comparison.csv` | model, calibration, policy, c_fp, c_fn, threshold, fp, fn, total_cost, average_cost | 54 |
| `calibration_threshold_results.csv` | model, calibration, c_fp, c_fn, threshold, fp, fn, total_cost, average_cost | 2,727 |

### 12.2. Keys and validation rules

- `metrics.csv`: unique key `(model, calibration)`; threshold is 0.5.
- Each per-model metrics file is the corresponding subset of `metrics.csv`.
- `test_predictions.csv`: unique key `(model, calibration, sample_id)`.
  All variants have identical sample IDs and aligned true labels. `sample_id`
  is the original DataFrame index, not a feature or necessarily the UCI client ID.
  `y_true` and `y_pred` are binary; `y_proba` is finite and in [0, 1].
  `y_pred = int(y_proba >= 0.5)`.
- `cost_results.csv`: unique key `(model, calibration, c_fp, c_fn)`;
  threshold is the theoretical cost threshold.
- `cost_comparison.csv`: unique key `(model, calibration, c_fp, c_fn, policy)`;
  policy is `default` or `cost_sensitive`. The latter agrees with `cost_results.csv`.
- `calibration_threshold_results.csv`: unique key
  `(model, calibration, c_fp, c_fn, threshold)`. Contains 101 thresholds from
  0 to 1 inclusive, evaluated on **Calibration Set**, not Test Set.
  These curves are descriptive and in-sample for the calibrated variants.
- `reliability_data.csv`: ten uniform probability bins per variant, empty bins
  omitted. Columns record the mean predicted probability and observed positive
  fraction in each occupied bin; they are not bin edges or counts.
- FP and FN are non-negative integers; total_cost = fp*c_fp + fn*c_fn;
  average_cost = total_cost / evaluated sample count (6,000 for each UCI split here).
- Compare and join rows using explicit keys, not row order. Never join solely
  on `model` when calibration method or cost scenario is also required.

## 13. Data Leakage Prevention

- Perform exploratory analysis on training data.
- Fit preprocessing within the training pipeline.
- Perform tuning within the training set.
- Fit calibrators using calibration data only.
- Fix thresholds without using the test set. The current cost thresholds are theoretical, not selected by minimizing observed test cost.
- The calibration-set threshold sweep is descriptive only; independent threshold selection would require a separate validation procedure.
- ECE and additional plots computed after the final run are exploratory; do not use them to revise models and then claim independent test performance.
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
feature/result-analysis (result export and visualization work)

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

## 17. Experiment orchestration

Module: `run_experiment.py`

| Function | Contract |
|---|---|
| `check_project_readiness()` | bool; checks required callable interfaces and tuning file existence, not final evaluation |
| `load_best_params(model_name)` | dict; reads JSON and validates the `model__` prefix |
| `train_tuned_models(X_train, y_train)` | dict keyed by model name; fitted pipelines |
| `create_calibrated_models(trained_models, X_cal, y_cal)` | dict keyed by `(model, calibration)`; nine variants |
| `predict_default_probability(model, X)` | 1D numpy array; validates class order, shape, finiteness and range |
| `run_experiment()` | None; runs the pipeline and writes the nine final CSV files |

`python run_experiment.py` performs a readiness check only.
`python run_experiment.py --final` explicitly performs final evaluation and
may overwrite the result CSVs. Preserve the original final run and record
commit SHA and package versions before rerunning.

## 18. Visualization interfaces

Module: `src/visualization.py`. These functions read existing data; they do
not train models, fit calibrators or select thresholds.

| Function | Return / meaning |
|---|---|
| `load_results(final_dir=FINAL_DIR)` | dict of five DataFrames: metrics, test_predictions, reliability_data, cost_comparison, calibration_threshold_results |
| `load_tuning_summary(tuning_dir=TUNING_DIR)` | DataFrame: model, baseline_cv_auc, tuned_cv_auc, tuned_cv_std, tuned_train_auc, train_cv_gap, n_candidates |
| `save_figure(fig, path, dpi=300)` | Path of saved figure; creates parent directories |
| `plot_baseline_vs_tuned(tuning)` | Figure; missing RF baseline remains missing |
| `plot_cv_auc(tuning)` | Figure; mean CV AUC and fold standard deviation |
| `plot_train_vs_cv(tuning)` | Figure; train and CV AUC |
| `plot_train_cv_gap(tuning)` | Figure; train minus CV AUC |
| `plot_roc_curve(predictions, method="uncalibrated")` | Figure |
| `plot_precision_recall(predictions, method="uncalibrated")` | Figure; average precision is not trapezoidal PR-AUC |
| `calculate_confusion_summary(predictions, threshold=0.5)` | DataFrame; nine rows ordered by METHODS then MODELS |
| `plot_confusion_matrices(predictions, method="uncalibrated", threshold=0.5)` | Figure; three models for one calibration method; backward-compatible signature |
| `plot_all_confusion_matrices(predictions, threshold=0.5)` | Figure; 3 × 3 panels, methods as rows and models as columns |
| `plot_single_confusion_matrix(predictions, model, method="uncalibrated", threshold=0.5)` | Figure; one model/method variant |
| `plot_metric_comparison(metrics, metric="f1")` | Figure; metric is auc, f1 or brier_score |
| `plot_reliability_diagram(reliability, model)` | Figure |
| `plot_probability_distribution(predictions, model)` | Figure |
| `plot_total_cost(comparison, c_fp=1, c_fn=5)` | Figure |
| `plot_cost_policy_comparison(comparison, c_fp=1, c_fn=5)` | Figure |
| `plot_cost_saving(comparison, c_fp=1, c_fn=5)` | Figure |
| `plot_threshold_cost(threshold_results, model, c_fp=1, c_fn=5)` | Figure; Calibration Set only |
| `plot_fp_fn(comparison, model, method="uncalibrated")` | Figure |
| `plot_brier_vs_cost(metrics, comparison, c_fp=1, c_fn=5)` | Figure; descriptive comparison |

### Confusion matrix contract

- Input columns: `model`, `calibration`, `y_true`, `y_proba`; `sample_id` is present in the final experiment export and should be retained for sample-level verification. `y_pred` is not used.
- `threshold` must be finite and in [0, 1]; compute `y_pred = (y_proba >= threshold).astype(int)`.
- Require nonempty groups, binary labels and finite probabilities in [0, 1]. All requested variants must have the same class counts. If `sample_id` is present, IDs must be unique and nonmissing within each variant, and all requested variants must have identical IDs and true labels, regardless of row order. Without IDs only class counts, not identity of customers, can be checked.
- `calculate_confusion_summary` and `plot_all_confusion_matrices` require all nine expected model/method pairs; method-specific plotting retains support for input containing only the three models of the requested method. `plot_single_confusion_matrix` uses the same group data and scale as the method-specific plot.
- Labels are ordered `[0, 1]`. Rows represent actual labels and columns predicted labels: `[[TN, FP], [FN, TP]]`.
- Summary columns, in order: `model`, `calibration`, `TN`, `FP`, `FN`, `TP`, `precision`, `recall`, `f1`. Undefined precision/recall/F1 due to zero denominators are returned as 0.0.
- All panels share `vmin=0` and `vmax=max(1, maximum count)` across all nine variants when available; otherwise the maximum is computed from the requested method's three models. The scale is based on counts, not proportions.
- In the final experiment, each row summarizes 6,000 customers (4,673 negatives and 1,327 positives). These are observed dataset-specific counts, not hard-coded requirements of the reusable functions.
- For the fixed evaluation threshold 0.5, CLI and Notebook merge the summary with `metrics.csv` using the model/calibration key, require all nine matches and verify F1 numerically (`rtol=1e-10`, `atol=1e-12`). No threshold selection or retraining is performed.

Callers own returned figures and should close them after saving/displaying.

## 19. Analysis notebooks and automated export

- `notebooks/01_eda.ipynb`: training data only; 9 EDA figures.
- `notebooks/02_model_comparison.ipynb`: tuning and final evaluation; 12 standard figures and one summary CSV; optionally six individual calibrated confusion matrices (`EXPORT_SINGLE_MATRICES = True` by default).
- `notebooks/03_calibration.ipynb`: Brier, reliability, distribution and ECE; 8 figures.
- `notebooks/04_cost_analysis.ipynb`: cost policies, threshold curves and trade-offs; 24 figures.

`generate_figures.py` reproduces the 44 standard analysis figures (12 models,
8 calibration, 24 cost; not EDA) and six supplementary CSV tables. Its public orchestration function is
`generate_all_figures(final_dir=FINAL_DIR, tuning_dir=TUNING_DIR,
figure_dir=FIGURE_DIR, dpi=300, group="all")`, returning a dict of PNG counts
for the requested groups. CLI options: `--group`, `--dpi`, `--final-dir`,
`--tuning-dir`, `--figure-dir`. The default figure root is `results/figures/`.

### Model comparison figure outputs

`generate_model_figures(results, tuning, output_dir, dpi=300)` returns 12 saved PNG paths and writes the nine-row confusion summary CSV. The four confusion matrix PNGs under `results/figures/models/` are:

- `confusion_matrices.png` (three uncalibrated models; original filename retained)
- `confusion_matrices_sigmoid.png` (three Sigmoid models)
- `confusion_matrices_isotonic.png` (three Isotonic models)
- `confusion_matrices_all_9.png` (all nine variants)

The Notebook optionally produces six extra `confusion_matrix_<model>_<method>.png` images for `sigmoid` and `isotonic`. These are not part of the default CLI count. Setting the option to False does not remove existing images. The full project has 53 standard PNGs including 9 EDA figures, or 59 with the six optional images. Existing outputs with the same names are overwritten, not the final experiment CSVs.

| Supplementary CSV (under results/figures/) | Rows | Key / columns |
|---|---:|---|
| models/confusion_matrices_summary.csv | 9 | model, calibration, TN, FP, FN, TP, precision, recall, f1 |
| calibration/calibration_summary.csv | 9 | model, calibration, ece_10_uniform, mean_probability, observed_rate, unique_probabilities, occupied_bins |
| calibration/calibration_bin_details.csv | 90 | bin, n, mean_probability, observed_rate, absolute_gap, ece_contribution, model, calibration |
| cost/cost_saving_summary.csv | 27 | model, calibration, c_fp, c_fn, default, cost_sensitive, cost_reduction, saving_pct |
| cost/fp_fn_cost_breakdown.csv | 54 | cost_comparison columns plus fp_cost, fn_cost |
| cost/calibration_cost_impact.csv | 18 | model, calibration, c_fp, c_fn, raw_brier, brier_score, delta_brier, raw_cost, total_cost, delta_cost |

ECE uses 10 uniform bins (including empty bins in the details table), with
weighted absolute gaps between mean probability and observed default rate.
Empty bins contribute zero and have missing mean values. `saving_pct` is
undefined when default-policy cost is zero. `delta_brier` and `delta_cost`
are calibrated minus uncalibrated, so negative values represent reductions.
These derived tables must not replace the original final CSVs.

## 20. Integration and visualization tests; release checklist

`tests/test_integration.py` exercises the readiness check, tuning parameter
validation and final experiment on synthetic data with temporary directories.
It must not overwrite real tuning/final results or download UCI data.
The supplied test suite has an expected total of 80 cases: 49 original tests,
3 integration tests and 28 visualization regression tests. Confirm the actual
count and result in the execution log rather than assuming all tests passed.

`tests/test_visualization.py` uses synthetic predictions and temporary output
directories. It checks matrix counts and ordering, metrics against sklearn,
threshold endpoints and invalid values, invalid labels and probabilities,
missing variants/columns, mismatched sample IDs or labels, row-order
invariance, shared color scale, backward-compatible plotting, individual image
export and CLI model-figure export including F1 consistency. No model training
or UCI download is required for these tests. Run them separately with
`python -m pytest tests/test_visualization.py -v`.

Before merging:

1. Confirm the intended branch and review `git status` and `git diff`.
2. Run `python -m pytest tests/ -v` (expected 80 tests if unchanged).
3. Run `python -m pip check` and `python run_experiment.py`.
4. Confirm the nine archived final CSVs conform to section 12.
5. Run `python generate_figures.py` from the project root to reproduce analysis.
6. Verify 44 standard analysis PNGs and six derived CSVs, including nine rows in the confusion summary; preserve the nine EDA PNGs. Optional individual matrices are not counted in the CLI total.
7. Record Python/library versions, dataset identity and commit SHA.
8. Review README, report, source changes and result files before merging via PR.

The synthetic tests establish selected software invariants, not scientific
validity. Observed Test differences are not claims of statistical significance.
No additional Test-driven tuning is permitted under this experiment protocol.

