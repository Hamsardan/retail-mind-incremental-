"""Day 4 feature engineering.

Kept in src/churn/ (not in the notebook) so the saved production pipeline can be
loaded by src/churn/predict.py — joblib needs to import this function.
"""
import numpy as np
import pandas as pd

ENGINEERED_FEATURES = [
    "tenure_group",
    "average_charge_per_month",
    "is_month_to_month",
    "uses_electronic_check",
    "has_fiber_optic",
    "num_addon_services",
]

ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_customer_features(input_frame):
    """Add simple, explainable features without using the target column."""
    engineered = input_frame.copy()

    # Tenure buckets.
    tenure = pd.to_numeric(engineered["tenure"], errors="coerce")
    engineered["tenure_group"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype("object")

    # Charge ratio: TotalCharges / tenure (tenure 0 -> NaN, imputed later).
    total = pd.to_numeric(engineered["TotalCharges"], errors="coerce")
    engineered["average_charge_per_month"] = total / tenure.replace(0, np.nan)

    # Contract and service flags.
    engineered["is_month_to_month"] = (engineered["Contract"] == "Month-to-month").astype(int)
    engineered["uses_electronic_check"] = (
        engineered["PaymentMethod"] == "Electronic check"
    ).astype(int)
    engineered["has_fiber_optic"] = (engineered["InternetService"] == "Fiber optic").astype(int)
    engineered["num_addon_services"] = (engineered[ADDON_SERVICES] == "Yes").sum(axis=1)

    return engineered
