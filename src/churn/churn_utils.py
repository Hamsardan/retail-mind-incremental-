"""Shared helpers for the churn module (created on Day 1, reused on Days 2-5).

Every day imports the same loading, cleaning, split and preprocessing code,
so every model sees exactly the same features and the same hold-out set.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "churn"
MODEL_DIR = PROJECT_ROOT / "models" / "churn"
REPORT_DIR = PROJECT_ROOT / "reports" / "churn"
README_PATH = PROJECT_ROOT / "README.md"

RANDOM_STATE = 67
TARGET = "Churn"

DATA_CANDIDATES = [
    DATA_DIR / "Telco-Customer-Churn.csv",
    DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def find_data_path():
    """Return the path of the Telco CSV inside data/churn/."""
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Place the Kaggle CSV in the project's data/churn/ folder. "
        "Expected Telco-Customer-Churn.csv or WA_Fn-UseC_-Telco-Customer-Churn.csv."
    )


def clean_features(df):
    """Cleaning that must also happen at prediction time."""
    df = df.copy()
    # TotalCharges looks numeric but contains blank strings in the original CSV.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # customerID is an identifier, not a behavioural predictor.
    return df.drop(columns=["customerID", TARGET], errors="ignore")


def load_churn_data():
    """Load the CSV and return X (features) and y (Churn: No = 0, Yes = 1)."""
    df = pd.read_csv(find_data_path())
    y = df[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels. Expected only 'Yes' and 'No'.")
    X = clean_features(df)
    return X, y.astype(int)


def split_data(X, y):
    """The one train/test split used by every day (stratified, fixed seed)."""
    return train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )


def make_preprocessor(input_frame):
    """Scale numeric columns and one-hot encode categorical columns."""
    numeric_columns = input_frame.select_dtypes(include="number").columns.tolist()
    categorical_columns = input_frame.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def make_model_pipeline(input_frame, estimator):
    """Package preprocessing and an estimator into one persistable object."""
    return Pipeline(steps=[
        ("preprocess", make_preprocessor(input_frame)),
        ("model", estimator),
    ])


def evaluate_classifier(model_name, fitted_pipeline, features, target, show_details=True):
    """Calculate consistent metrics. Churn = Yes (1) is the positive class."""
    predictions = fitted_pipeline.predict(features)
    if hasattr(fitted_pipeline, "predict_proba"):
        scores = fitted_pipeline.predict_proba(features)[:, 1]
    else:
        scores = fitted_pipeline.decision_function(features)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(target, predictions),
        "Precision": precision_score(target, predictions, zero_division=0),
        "Recall": recall_score(target, predictions, zero_division=0),
        "F1": f1_score(target, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(target, scores),
    }
    if show_details:
        print(pd.DataFrame([metrics]).set_index("Model").round(4))
        print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
        print(confusion_matrix(target, predictions))
        print("\nClassification report:")
        print(classification_report(
            target, predictions, target_names=["No Churn", "Churn"], zero_division=0
        ))
    return metrics


def to_markdown_table(frame, columns):
    """Turn a DataFrame into a Markdown table (no extra libraries needed)."""
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for _, row in frame.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme_section(section, text):
    """Replace the text between <!-- SECTION:START --> and <!-- SECTION:END -->."""
    start = f"<!-- {section}:START -->"
    end = f"<!-- {section}:END -->"
    readme = README_PATH.read_text(encoding="utf-8")
    if start not in readme or end not in readme:
        raise ValueError(f"README markers for {section} not found.")
    before = readme.split(start)[0]
    after = readme.split(end)[1]
    README_PATH.write_text(f"{before}{start}\n{text}\n{end}{after}", encoding="utf-8")
    print(f"README section {section} updated.")
