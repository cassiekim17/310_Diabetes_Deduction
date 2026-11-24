from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, precision_score

# 1. File paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "results" / "cleaned_diabetes.parquet"
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load cleaned data
df = pd.read_parquet(DATA_PATH)

X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)

print("Dataset:", X.shape)
print("Positive rate:", round(y.mean() * 100, 2), "%")

# 3. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Define models

models = {
    "Dummy Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="liblinear",
            penalty="l2",
            max_iter=2000,
            tol=1e-4,
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=50,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=1
    ),

    "KNN": Pipeline ([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
        n_neighbors=15,
        weights="distance",
        n_jobs=2 ))
    ])
}


# 5. Train and evaluate using CV on training data
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": make_scorer(
            precision_score,
            zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "average_precision": "average_precision"
        },
        n_jobs=2
    )

    result = {
        "Model": name,
        "Accuracy": round(float(scores["test_accuracy"].mean()), 4),
        "Precision": round(float(scores["test_precision"].mean()), 4),
        "Recall": round(float(scores["test_recall"].mean()), 4),
        "F1": round(float(scores["test_f1"].mean()), 4),
        "Average Precision": round(
            float(scores["test_average_precision"].mean()), 4
        )
    }

    results.append(result)

    print(f"\n{name} Results:")
    for metric, value in result.items():
        if metric != "Model":
            print(f"  {metric}: {value:.4f}")

# 6. Save model comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))