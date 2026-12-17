"""Churn prediction service.

Loads a saved pipeline and predicts — no retraining.
Uses the Day 4 production model if it exists, otherwise the Day 1 baseline.

Example (run from the project root):
    import pandas as pd
    from src.churn.predict import predict
    rows = pd.read_csv("data/churn/Telco-Customer-Churn.csv").head(3)
    print(predict(rows))
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The production pipeline uses src.churn.features, so the project root must be importable.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.churn.churn_utils import clean_features  # noqa: E402
from src.churn.features import add_customer_features  # noqa: F401, E402

MODEL_DIR = PROJECT_ROOT / "models" / "churn"
PRODUCTION_MODEL_PATH = MODEL_DIR / "churn_production.joblib"
BASELINE_MODEL_PATH = MODEL_DIR / "churn_day1_baseline.joblib"


def predict(input_df, model_path=None):
    """Return churn prediction (0/1) and churn probability for each input row."""
    if model_path is None:
        model_path = PRODUCTION_MODEL_PATH if PRODUCTION_MODEL_PATH.exists() else BASELINE_MODEL_PATH

    model = joblib.load(model_path)
    features = clean_features(input_df)

    return pd.DataFrame({
        "predicted_churn": model.predict(features),
        "churn_probability": model.predict_proba(features)[:, 1],
    }, index=input_df.index)
