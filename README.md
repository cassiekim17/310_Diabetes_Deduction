# CMPT 310 — Diabetes Deduction

## Setup

Install the required Python libraries:

```bash
python3 -m pip install pandas numpy matplotlib pyarrow scikit-learn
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
│   └── train_models.py
└── results/
```

## 2. Data Cleaning

Run:

```bash
python3 src/data_cleaning.py
```

The script:
- Checks missing values and duplicate records.
- Removes duplicate rows.
- Generates feature statistics and class distribution summaries.
- Converts the cleaned dataset to Parquet format.

### Output Files

Generated in `results/`:

- `cleaned_diabetes.parquet` — cleaned dataset used for model training
- `cleaning_summary.csv` — data cleaning summary
- `feature_summary.csv` — descriptive statistics
- `class_distribution.csv` — class counts and percentages
- `class_distribution.png` — class distribution visualization

## 3. Model Training

After data cleaning, run:

```bash
python3 src/train_models.py
```

The script:
- Loads `cleaned_diabetes.parquet`.
- Splits data into 80% training and 20% testing.
- Runs 5-Fold Stratified Cross-validation.
- Evaluates the Dummy Baseline and Decision Tree models.

### Output File

- `results/initial_model_comparison.csv` — model evaluation metrics

## 4. Run the Complete Process

From the project root directory:

```bash
python3 src/data_cleaning.py
python3 src/train_models.py
```

The cleaned Parquet dataset and evaluation results will be generated automatically.
