# CMPT 310 — Diabetes Deduction

## Setup

Install the required Python libraries:

```bash
python3 -m pip install -r requirements.txt
```

## 1. Prepare the Dataset

Download the CDC Diabetes Health Indicators dataset (BRFSS 2015).

Place `diabetes_binary_health_indicators_BRFSS2015.csv` in the `data/` folder.

```text
310_Diabetes_Deduction/
├── data/
│   └── diabetes_binary_health_indicators_BRFSS2015.csv
├── src/
│   ├── data_cleaning.py
│   ├── train_models.py
│   ├── tune_models.py
│   └── fairness_analysis.py
├── results/
├── models/
├── requirements.txt
└── README.md
```

## 2. Data Cleaning

Run:

```bash
python3 src/data_cleaning.py
```

The script:
- Checks missing values and duplicate records.
- Removes exact duplicate rows.
- Generates feature statistics and class distribution summaries.
- Converts the cleaned dataset to Parquet format.

### Dataset Summary

| Description | Count |
|---|---:|
| Original records | 253,680 |
| Duplicate rows removed | 24,206 |
| Cleaned records | 229,474 |
| Input features | 21 |
| Missing values | 0 |

### Generated Files

Saved in `results/`:

- `cleaned_diabetes.parquet`
- `cleaning_summary.csv`
- `feature_summary.csv`
- `class_distribution.csv`
- `class_distribution.png`

## 3. Initial Model Training

Run:

```bash
python3 src/train_models.py
```

The script:
- Loads the cleaned Parquet dataset.
- Performs an 80/20 stratified train-test split.
- Applies 5-Fold Stratified Cross-validation to the training set.
- Compares Dummy Baseline, Logistic Regression, Decision Tree, Random Forest, and KNN.
- Saves the comparison results to `results/model_comparison.csv`.

### Initial Cross-validation Results

| Model | Accuracy | Precision | Recall | F1 | Average Precision |
|---|---:|---:|---:|---:|---:|
| Dummy Baseline | 0.8471 | 0.0000 | 0.0000 | 0.0000 | 0.1529 |
| Logistic Regression | 0.8504 | 0.5399 | 0.1486 | 0.2330 | 0.4056 |
| Decision Tree | 0.8515 | 0.5922 | 0.0942 | 0.1625 | 0.3814 |
| Random Forest | 0.8522 | 0.6247 | 0.0849 | 0.1495 | 0.4274 |
| KNN | 0.8412 | 0.4432 | 0.1481 | 0.2220 | 0.3292 |

## 4. Hyperparameter Tuning

Run:

```bash
python3 src/tune_models.py
```

The script:
- Performs GridSearchCV with 5-Fold Stratified Cross-validation.
- Tunes Logistic Regression, Decision Tree, Random Forest, and KNN.
- Uses Average Precision as the model selection metric.
- Refits each model using its best parameters on the full training set.
- Saves the fitted models and selects the best-performing model.

### Tuning Results

| Model | Best CV Average Precision | Best Parameters |
|---|---:|---|
| **Random Forest** | **0.4287** | `max_depth=12`, `min_samples_leaf=20`, `class_weight=None`, `n_estimators=80` |
| Decision Tree | 0.4078 | `max_depth=10`, `min_samples_leaf=50`, `class_weight=balanced` |
| Logistic Regression | 0.4056 | `C=0.1`, `class_weight=None`, `solver=liblinear` |
| KNN | 0.3664 | `n_neighbors=25`, `weights=uniform` |

**Selected model: Random Forest**, based on the highest cross-validation Average Precision.

### Generated Files

```text
results/
└── tuning_results.csv

models/
├── logistic_regression.joblib
├── decision_tree.joblib
├── random_forest.joblib
├── knn.joblib
├── best_model.joblib
└── model_metadata.json
```

## 5. Run the Complete Training Pipeline

From the project root:

```bash
python3 src/data_cleaning.py
python3 src/train_models.py
python3 src/tune_models.py
```

The original CSV must be available in `data/` before running the scripts.

The raw dataset, cleaned Parquet file, and trained `.joblib` files may be excluded from Git tracking and must be generated locally or shared separately.
