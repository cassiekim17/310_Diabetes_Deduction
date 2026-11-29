from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split


# 1. File paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "results" / "cleaned_diabetes.parquet"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# 2. Load data
df = pd.read_parquet(DATA_PATH)

X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)

# Recreate same test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# 3. Load the four tuned models and recreate the Dummy Baseline
models = {
    "Dummy Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": joblib.load(MODELS_DIR / "logistic_regression.joblib"),
    "Decision Tree": joblib.load(MODELS_DIR / "decision_tree.joblib"),
    "Random Forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
    "KNN": joblib.load(MODELS_DIR / "knn.joblib")
}

models["Dummy Baseline"].fit(X_train, y_train)

# Make predictions for the same test records
predictions = {}
for name, model in models.items():
    predictions[name] = model.predict(X_test)

X_test["Age Group"] = pd.cut(
    X_test["Age"], bins=[0, 4, 7, 9, 13],
    labels=["18-39", "40-54", "55-64", "65+"]
)
X_test["Sex"] = X_test["Sex"].map({0: "Female", 1: "Male"})

# 4. Calculate the metrics from the confusion matrix
def calculate_metrics(actual, predicted):
    tp = ((actual == 1) & (predicted == 1)).sum()
    tn = ((actual == 0) & (predicted == 0)).sum()
    fp = ((actual == 0) & (predicted == 1)).sum()
    fn = ((actual == 1) & (predicted == 0)).sum()

    if tp + fn == 0:
        recall = float("nan")
    else:
        recall = tp / (tp + fn)

    if fp + tn == 0:
        false_positive_rate = float("nan")
    else:
        false_positive_rate = fp / (fp + tn)

    return recall, false_positive_rate


# 5. Compare each model across Age and Sex groups
results = []

for attribute in ["Age Group", "Sex"]:
    for group in sorted(X_test[attribute].unique()):
        group_rows = X_test[attribute] == group
        actual = y_test[group_rows]

        for name in models:
            predicted = predictions[name][group_rows.to_numpy()]
            recall, fpr = calculate_metrics(actual.to_numpy(), predicted)

            results.append({
                "Attribute": attribute,
                "Group": group,
                "Model": name,
                "Group Count": int(group_rows.sum()),
                "Actual Diabetic": int((actual == 1).sum()),
                "Actual Non-Diabetic": int((actual == 0).sum()),
                "Recall": recall,
                "False Positive Rate": fpr,
                "Diabetes Rate": int((actual == 1).sum()) / int(group_rows.sum())
            })

results_df = pd.DataFrame(results)
results_df.to_csv(RESULTS_DIR / "fairness_group_metrics.csv", index=False)


# 6. Calculate the difference between the highest and lowest group rates
gaps = []

for attribute in ["Age Group", "Sex"]:
    for name in models:
        group_results = results_df[
            (results_df["Attribute"] == attribute)
            & (results_df["Model"] == name)
        ]

        for metric in ["Recall", "False Positive Rate"]:
            lowest = group_results[metric].min()
            highest = group_results[metric].max()

            gaps.append({
                "Attribute": attribute,
                "Model": name,
                "Metric": metric,
                "Lowest Group Rate": lowest,
                "Highest Group Rate": highest,
                "Difference": highest - lowest
            })

gaps_df = pd.DataFrame(gaps)
gaps_df.to_csv(RESULTS_DIR / "fairness_disparity_summary.csv", index=False)


# 7. Create four charts
charts = [
    ("Age Group", "Recall"),
    ("Age Group", "False Positive Rate"),
    ("Sex", "Recall"),
    ("Sex", "False Positive Rate")
]

for attribute, metric in charts:
    chart_data = results_df[results_df["Attribute"] == attribute]

    chart_data.pivot(
        index="Group", columns="Model", values=metric
    ).drop(columns="Dummy Baseline").plot(kind="bar", figsize=(8, 5))

    plt.title(metric + " by " + attribute)
    plt.xlabel(attribute)
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(title="Model", fontsize=8)
    plt.tight_layout()

    filename = attribute.lower() + "_" + metric.lower().replace(" ", "_") + ".png"
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()

print("\n=== FAIRNESS ANALYSIS ===")
print(gaps_df[gaps_df["Model"] != "Dummy Baseline"].round(4).to_string(index=False))

# 8. Compare average disparities across models
fairness_summary = gaps_df[gaps_df["Model"] != "Dummy Baseline"].groupby("Model")["Difference"].mean()

print("\n=== AVERAGE DISPARITY BY MODEL ===")
print(fairness_summary.sort_values().round(4).to_string(header=False))
print("\nModel with lowest average disparity:", fairness_summary.idxmin())

print("\n=========================================================")
print("=== RANDOM FOREST (SELECTED MODEL) FAIRNESS BREAKDOWN ===")
print("=========================================================")
rf_results = results_df[results_df["Model"] == "Random Forest"]
for attribute in ["Age Group", "Sex"]:
    print(f"\n--- {attribute} ---")
    subset = rf_results[rf_results["Attribute"] == attribute].sort_values("Group")

    subset_display = subset[["Group", "Group Count", "Recall", "False Positive Rate"]].copy()
    subset_display["Recall"] = (subset_display["Recall"] * 100).round(2).astype(str) + "%"
    subset_display["False Positive Rate"] = (subset_display["False Positive Rate"] * 100).round(2).astype(str) + "%"
    print(subset_display.to_string(index=False))

    for metric in ["Recall", "False Positive Rate"]:
        low_val = subset[metric].min()
        high_val = subset[metric].max()
        low_group = subset[subset[metric] == low_val]["Group"].values[0]
        high_group = subset[subset[metric] == high_val]["Group"].values[0]
        disparity = high_val - low_val
        
        print(f"{metric} Disparity: {high_group} is highest at {high_val*100:.2f}%, {low_group} is lowest at {low_val*100:.2f}%.")
        print(f"-> Total Disparity (Fairness Difference): {high_val*100:.2f}% - {low_val*100:.2f}% = {disparity*100:.2f}%\n")