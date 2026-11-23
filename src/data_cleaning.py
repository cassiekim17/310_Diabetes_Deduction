
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. File Paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Dataset

df = pd.read_csv(DATA_PATH)

print("\n=== ORIGINAL DATASET ===")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Features:", df.columns.tolist())

# 3. Check Missing Values

missing_values = df.isnull().sum()

print("\n=== MISSING VALUES ===")
print(missing_values)
print("Total missing values:", missing_values.sum())


# 4. Check Duplicates

duplicate_count = df.duplicated().sum()

print("\n=== DUPLICATE CHECK ===")
print("Duplicate rows:", duplicate_count)

# 5. Remove Duplicates

df_clean = df.drop_duplicates().copy()

print("\n=== AFTER CLEANING ===")
print("Original rows:", len(df))
print("Cleaned rows:", len(df_clean))
print("Removed duplicates:", duplicate_count)


# 6. Class Distribution

target = "Diabetes_binary"

class_counts = df_clean[target].value_counts().sort_index()
class_percentages = (
    df_clean[target].value_counts(normalize=True).sort_index() * 100
)

print("\n=== CLASS DISTRIBUTION ===")

for label in class_counts.index:
    print(
        f"Class {int(label)}: "
        f"{class_counts[label]} records "
        f"({class_percentages[label]:.2f}%)"
    )


# 7. Feature Summary

print("\n=== FEATURE SUMMARY ===")
print(df_clean.describe().T)

print("\n=== DATA TYPES ===")
print(df_clean.dtypes)


# 8. Save Cleaned Dataset to Parquet

df_clean.to_parquet(
    OUTPUT_DIR / "cleaned_diabetes.parquet",
    engine="pyarrow",
    compression="snappy",
    index=False
)

# Save cleaning summary
cleaning_summary = pd.DataFrame({
    "Metric": [
        "Original Records",
        "Duplicate Records Removed",
        "Cleaned Records",
        "Missing Values"
    ],
    "Value": [
        len(df),
        duplicate_count,
        len(df_clean),
        int(missing_values.sum())
    ]
})

cleaning_summary.to_csv(
    OUTPUT_DIR / "cleaning_summary.csv",
    index=False
)

# Save feature statistics
df_clean.describe().T.to_csv(
    OUTPUT_DIR / "feature_summary.csv"
)

# Save class distribution
class_distribution = pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percentages
})

class_distribution.to_csv(
    OUTPUT_DIR / "class_distribution.csv"
)


# 9. Class Distribution Visualization

plt.figure(figsize=(7, 5))

plt.bar(
    ["No Diabetes", "Diabetes"],
    class_counts.values,
    color=["steelblue", "salmon"]
)

plt.title("Diabetes Class Distribution After Cleaning")
plt.xlabel("Class")
plt.ylabel("Number of Records")

for i, count in enumerate(class_counts.values):
    plt.text(i, count, f"{count:,}", ha="center", va="bottom")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution.png",
    dpi=300
)

plt.close()

# 10. Final Summary

print("\n=== DATA CLEANING COMPLETED ===")
print("Original records:", len(df))
print("Cleaned records:", len(df_clean))
print("Duplicates removed:", duplicate_count)
print("Missing values:", int(missing_values.sum()))

print("\nFiles saved to:", OUTPUT_DIR)
