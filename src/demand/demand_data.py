from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "demand" / "train.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "demand"
SCALER_PATH = MODEL_DIR / "scaler.json"
LOOK_BACK = 28
TEST_DAYS = 42


def load_sales(store_id):
    sales = pd.read_csv(
        DATA_PATH, low_memory=False, parse_dates=["Date"],
        usecols=["Store", "Date", "Sales", "Open"],
    )
    store = sales[sales["Store"] == store_id].sort_values("Date")
    # Keep closed days. Fill any dates missing from the CSV with zero sales.
    return store.set_index("Date")["Sales"].asfreq("D").fillna(0)


def split_sales(sales):
    before_test = sales.iloc[:-TEST_DAYS]
    validation_start = int(len(before_test) * 0.9)
    train = before_test.iloc[:validation_start]
    validation = before_test.iloc[validation_start:]
    test = sales.iloc[-TEST_DAYS:]
    return train, validation, test


def load_scaler():
    with SCALER_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def scale_sales(sales, scaler):
    return (sales - scaler["min"]) / (scaler["max"] - scaler["min"] or 1)


def undo_scaling(values, scaler):
    return values * (scaler["max"] - scaler["min"] or 1) + scaler["min"]


def make_windows(series, look_back=28, horizon=1):
    values = np.asarray(series, dtype=np.float32)
    inputs = []
    targets = []

    for start in range(len(values) - look_back - horizon + 1):
        end = start + look_back
        inputs.append(values[start:end])
        targets.append(values[end:end + horizon])

    X = np.asarray(inputs, dtype=np.float32).reshape(len(inputs), look_back, 1)
    y = np.asarray(targets, dtype=np.float32).reshape(len(targets), horizon)
    return X, y
