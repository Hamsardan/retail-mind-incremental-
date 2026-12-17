from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models/nlp/sentiment_model.joblib"


def predict_sentiment(text):
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([text])[0]
    return "positive" if prediction == 1 else "negative"
