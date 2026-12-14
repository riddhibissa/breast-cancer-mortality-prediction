# Breast Cancer Mortality Prediction

Predicting patient mortality and survival time from clinical features, using Python and scikit-learn. Coursework project (module BUIS008W).

## Problem
1. Can we predict whether a breast cancer patient is alive or dead from clinical and tumour features? (classification)
2. For patients who died, can we predict how many months they survived? (regression)

## Data
Coursework dataset provided by my university: 4,024 patient records, 18 columns (age, sex, tumour size, T/N/6th stage, grade, hormone status, lymph node counts, survival months, mortality status). The data is not included in this repository.

The classes are imbalanced: about 85% alive and 15% dead.

## Notebook 1: Cleaning and classification
1. Removed identifiers and unusable columns (patient ID, month of birth, occupation, which was almost entirely missing, and tumour differentiation).
2. Removed rows with missing or invalid age, sex or tumour size and fixed a typo (age 502 -> 52): 4,024 -> 4,006 records.
3. Encoded ordinal stages (T, N, 6th stage), one-hot encoded A stage, mapped hormone status to 0/1.
4. Standardised numeric features and log-transformed skewed ones.
5. Stratified split 60/20/20 (train/validation/test), then applied SMOTE to the training set only.
6. Trained Logistic Regression, Naive Bayes and K-Nearest Neighbours.

### Results (test set, 802 patients, 123 deaths)
| Model | Accuracy | Recall (dead) | Precision (dead) | F1 (dead) | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.72 | 0.64 | 0.31 | 0.41 | 0.75 |
| Naive Bayes | 0.73 | 0.56 | 0.30 | 0.39 | 0.71 |
| KNN (k=5) | 0.67 | 0.45 | 0.22 | 0.29 | 0.61 |

Logistic Regression performed best, catching 64% of deaths, but only 31% of its "dead" predictions were correct.

## Notebook 2: Predicting survival months
Used the 615 deceased patients and trained two decision tree regressors (80/20 split).

| Model | MAE (months) | MSE | R2 |
|---|---|---|---|
| DT-1: fully grown tree | 26.34 | 1037.51 | -0.98 |
| DT-2: pruned (max depth 4) | 19.09 | 586.33 | -0.12 |

Pruning reduced overfitting and cut the average error from about 26 to 19 months.

## Limitations
- Moderate predictive power (best AUC 0.75) and low precision for the "dead" class. This is not a clinical tool.
- Survival-time regression has a negative R2: even the pruned tree does not beat predicting the average.
- Only 615 deceased patients are available for regression.
- Feature scaling was fitted on the full dataset before splitting, which can leak information into the test set. A pipeline fitted on training data only would be cleaner.

## Next steps
Tune hyperparameters with cross-validation, try tree ensembles (Random Forest, Gradient Boosting), and use pipelines to prevent leakage.

## Tools
Python, Pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), Matplotlib, Seaborn
