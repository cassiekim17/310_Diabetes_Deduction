from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "results" / "cleaned_diabetes.parquet"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_parquet(DATA_PATH)

X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)

# Reproduce the original split
X_train, _, y_train, _ = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Models and parameter grids
experiments = {
    "Logistic Regression": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                solver="liblinear",
                penalty="l2",
                max_iter=2000,
                tol=1e-4,
                random_state=42
            ))
        ]),
        "params": {
            "classifier__C": [0.1, 1.0],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(
            random_state=42
        ),
        "params": {
            "max_depth": [5, 10],
            "min_samples_leaf": [20, 50],
            "class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            n_estimators=80,
            random_state=42,
            n_jobs=1
        ),
        "params": {
            "max_depth": [8, 12],
            "min_samples_leaf": [20, 50],
            "class_weight": [None, "balanced"]
        }
    },

    "KNN": {
    "model": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_jobs=2
        ))
    ]),
    "params": {
        "classifier__n_neighbors": [5, 15, 25],
        "classifier__weights": ["uniform", "distance"]
    }
}
}

results = []

for name, config in experiments.items():
    print(f"\n=== TUNING {name} ===", flush=True)

    search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring="average_precision",
        cv=cv,
        n_jobs=2,
        refit=True,
        verbose=1
    )

    search.fit(X_train, y_train)

    print("Best parameters:", search.best_params_)
    print("Best CV AP:", search.best_score_)

    model_filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        search.best_estimator_,
        MODELS_DIR / model_filename
    )

    results.append({
        "Model": name,
        "CV Average Precision": search.best_score_,
        "Best Parameters": json.dumps(search.best_params_),
        "Model File": model_filename
    })

# Save comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "CV Average Precision",
    ascending=False
)

results_df.to_csv(
    RESULTS_DIR / "tuning_results.csv",
    index=False
)

# Save selected model
best_row = results_df.iloc[0]

selected_model = joblib.load(
    MODELS_DIR / best_row["Model File"]
)

joblib.dump(
    selected_model,
    MODELS_DIR / "best_model.joblib"
)

metadata = {
    "selected_model": best_row["Model"],
    "selection_metric": "average_precision",
    "cv_score": float(best_row["CV Average Precision"]),
    "test_evaluated": False
}

with open(MODELS_DIR / "model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n=== TUNING COMPLETED ===")
print(results_df.to_string(index=False))
print("\nSelected model:", best_row["Model"])