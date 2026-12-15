"""
Titanic Survival Prediction - Supervised Machine Learning
Run:
    python -m pip install -r requirements.txt
    python train_models.py
Dataset is downloaded from the public seaborn-data GitHub repository.
"""
from pathlib import Path
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_PATH = Path("titanic.csv")
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

def load_data():
    if not DATA_PATH.exists():
        print("Downloading Titanic dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    return df

def prepare_data(df):
    # Target: survived (0 = did not survive, 1 = survived)
    y = df["survived"].astype(int)

    # Drop columns that are identifiers, highly incomplete, or duplicate information.
    drop_cols = ["survived", "alive", "class", "who", "adult_male", "embark_town", "deck"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Keep numeric and categorical features; pipelines handle missing values.
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])
    return X, y, preprocessor

def main():
    df = load_data()
    print("\nTarget distribution:")
    print(df["survived"].value_counts().rename(index={0: "Did not survive", 1: "Survived"}))

    X, y, preprocessor = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=42, class_weight="balanced"
        )
    }

    results = []
    fitted_models = {}
    probabilities = {}

    for name, estimator in models.items():
        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator)
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probs)
        })
        fitted_models[name] = model
        probabilities[name] = probs

        cm = confusion_matrix(y_test, predictions)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Did not survive", "Survived"]
        )
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

        print(f"\n{name} classification report:")
        print(classification_report(y_test, predictions, zero_division=0))

    results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison:")
    print(results_df.round(3).to_string(index=False))

    # Model comparison chart
    plot_df = results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]]
    ax = plot_df.plot(kind="bar", figsize=(11, 6), ylim=(0, 1), rot=12)
    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close()

    # ROC curves for all models
    plt.figure(figsize=(8, 6))
    for name, probs in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
    plt.close()

    best_name = results_df.iloc[0]["Model"]
    print(f"\nBest model by F1 Score: {best_name}")
    print(f"All charts and metrics have been saved in: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
