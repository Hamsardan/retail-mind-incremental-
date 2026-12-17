from tensorflow import keras
import pandas as pd

from .demand_data import (
    LOOK_BACK, MODEL_DIR, load_sales, load_scaler, scale_sales, undo_scaling,
)

def forecast_next_day(store_id):
    """Forecast one day after the last date in train.csv for the trained store."""
    scaler = load_scaler()
    model = keras.models.load_model(MODEL_DIR / "demand_lstm_v1.keras", compile=False)

    recent_sales = load_sales(store_id).tail(LOOK_BACK)
    scaled_sales = scale_sales(recent_sales, scaler)
    window = scaled_sales.to_numpy(dtype="float32").reshape(1, LOOK_BACK, 1)

    scaled_prediction = model.predict(window, verbose=0)[0, 0]
    return float(undo_scaling(scaled_prediction, scaler))

def forecast_horizon(store_id, days=14):
    """Return the next 1-14 daily sales forecasts for the store used in training."""
    if not 1 <= days <= 14:
        raise ValueError("Choose a forecast length between 1 and 14 days.")

    scaler = load_scaler()
    model = keras.models.load_model(MODEL_DIR / "demand_seq2seq_v2.keras", compile=False)

    recent_sales = load_sales(store_id).tail(LOOK_BACK)
    scaled_sales = scale_sales(recent_sales, scaler)
    window = scaled_sales.to_numpy(dtype="float32").reshape(1, LOOK_BACK, 1)
    scaled_predictions = model.predict(window, verbose=0)[0, :days, 0]
    predictions = undo_scaling(scaled_predictions, scaler)

    tomorrow = recent_sales.index[-1] + pd.Timedelta(days=1)
    dates = pd.date_range(tomorrow, periods=days, freq="D", name="Date")
    return pd.Series(predictions, index=dates, name="forecast_sales")
