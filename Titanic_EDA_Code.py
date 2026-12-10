import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATA_FILE = "titanic.csv"
OUTPUT_DIR = "eda_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)

df = pd.read_csv(DATA_FILE)

print("DATASET OVERVIEW")
print("Shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nData types and non-null counts:")
df.info()
print("\nDescriptive statistics:")
print(df.describe(include="all").T)

print("\nMISSING VALUE ANALYSIS")
missing_report = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": (df.isna().mean() * 100).round(2)
}).sort_values("missing_count", ascending=False)
print(missing_report)
missing_report.to_csv(os.path.join(OUTPUT_DIR, "missing_value_report.csv"))

plt.figure(figsize=(11, 5))
sns.barplot(
    x=missing_report.index,
    y=missing_report["missing_percentage"]
)
plt.title("Missing Values by Column")
plt.xlabel("Columns")
plt.ylabel("Missing Values (%)")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "missing_values.png"), dpi=300)
plt.show()

clean = df.copy()

if "age" in clean.columns:
    clean["age"] = clean["age"].fillna(clean["age"].median())

for column in ["embarked", "embark_town"]:
    if column in clean.columns and clean[column].isna().any():
        clean[column] = clean[column].fillna(clean[column].mode()[0])

if "deck" in clean.columns:
    clean["deck"] = clean["deck"].fillna("Unknown")

print("\nDUPLICATE ANALYSIS")
duplicate_count = clean.duplicated().sum()
print("Exact duplicate rows:", duplicate_count)
clean = clean.drop_duplicates().reset_index(drop=True)
print("Shape after duplicate removal:", clean.shape)

print("\nOUTLIER DETECTION USING IQR")
outlier_results = []

for column in clean.select_dtypes(include=np.number).columns:
    q1 = clean[column].quantile(0.25)
    q3 = clean[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_mask = (clean[column] < lower_bound) | (clean[column] > upper_bound)

    outlier_results.append({
        "column": column,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": int(outlier_mask.sum())
    })

    clean[column + "_outlier"] = outlier_mask

outlier_report = pd.DataFrame(outlier_results)
print(outlier_report)
outlier_report.to_csv(os.path.join(OUTPUT_DIR, "outlier_report.csv"), index=False)

for column in ["age", "fare"]:
    if column in clean.columns:
        plt.figure(figsize=(7, 4))
        sns.boxplot(y=clean[column])
        plt.title(f"Outlier Detection in {column.title()}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{column}_boxplot.png"), dpi=300)
        plt.show()

print("\nSURVIVAL ANALYSIS")

if "survived" in clean.columns:
    survival_rate = clean["survived"].mean() * 100
    print(f"Overall survival rate: {survival_rate:.2f}%")

    if "sex" in clean.columns:
        sex_survival = (clean.groupby("sex")["survived"].mean() * 100).round(2)
        print("\nSurvival rate by sex:")
        print(sex_survival)

        plt.figure(figsize=(7, 4))
        sns.barplot(data=clean, x="sex", y="survived", errorbar=None)
        plt.title("Survival Rate by Sex")
        plt.ylabel("Survival Rate")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "survival_by_sex.png"), dpi=300)
        plt.show()

    if "pclass" in clean.columns:
        class_survival = (clean.groupby("pclass")["survived"].mean() * 100).round(2)
        print("\nSurvival rate by passenger class:")
        print(class_survival)

        plt.figure(figsize=(7, 4))
        sns.barplot(data=clean, x="pclass", y="survived", errorbar=None)
        plt.title("Survival Rate by Passenger Class")
        plt.xlabel("Passenger Class")
        plt.ylabel("Survival Rate")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "survival_by_class.png"), dpi=300)
        plt.show()

    plt.figure(figsize=(7, 4))
    sns.countplot(data=clean, x="survived")
    plt.title("Passenger Survival Count")
    plt.xlabel("Survival (0 = No, 1 = Yes)")
    plt.ylabel("Number of Passengers")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "survival_count.png"), dpi=300)
    plt.show()

if "age" in clean.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(clean["age"], bins=25, kde=True)
    plt.title("Passenger Age Distribution")
    plt.xlabel("Age")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"), dpi=300)
    plt.show()

if "fare" in clean.columns and "survived" in clean.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=clean,
        x="fare",
        hue="survived",
        bins=30,
        element="step",
        stat="density",
        common_norm=False
    )
    plt.title("Fare Distribution by Survival")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fare_by_survival.png"), dpi=300)
    plt.show()

numeric_data = clean.select_dtypes(include=np.number)
correlation = numeric_data.corr()

plt.figure(figsize=(11, 8))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=300)
plt.show()

clean.to_csv(os.path.join(OUTPUT_DIR, "titanic_cleaned.csv"), index=False)

key_metrics = {
    "original_rows": len(df),
    "rows_after_duplicate_removal": len(clean),
    "columns_after_processing": clean.shape[1],
    "duplicate_rows_found": int(duplicate_count),
    "remaining_missing_values": int(clean.isna().sum().sum())
}

if "survived" in clean.columns:
    key_metrics["overall_survival_rate_percent"] = round(clean["survived"].mean() * 100, 2)

metrics_df = pd.DataFrame(
    list(key_metrics.items()),
    columns=["metric", "value"]
)
metrics_df.to_csv(os.path.join(OUTPUT_DIR, "key_metrics.csv"), index=False)

print("\nKEY METRICS")
print(metrics_df)
print(f"\nAnalysis completed. Results saved in the '{OUTPUT_DIR}' folder.")
