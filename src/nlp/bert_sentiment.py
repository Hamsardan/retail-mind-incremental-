"""BERT embeddings and sentiment inference (Day 13)."""
from pathlib import Path
import joblib
import numpy as np
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "nlp"


def get_embeddings(texts, extractor):
    vectors = []
    for text in texts:
        tokens = extractor(text, truncation=True, max_length=128)
        vectors.append(np.mean(np.asarray(tokens[0]), axis=0))
    return np.asarray(vectors)


def predict_bert_sentiment(text):
    extractor = pipeline("feature-extraction", model=str(MODEL_DIR / "bert_backbone"),
                         tokenizer=str(MODEL_DIR / "bert_backbone"), device=-1)
    classifier = joblib.load(MODEL_DIR / "bert_sentiment_classifier.joblib")
    prediction = classifier.predict(get_embeddings([text], extractor))[0]
    return "positive" if prediction == 1 else "negative"


def classify_ticket(text):
    extractor = pipeline("feature-extraction", model=str(MODEL_DIR / "bert_backbone"),
                         tokenizer=str(MODEL_DIR / "bert_backbone"), device=-1)
    classifier = joblib.load(MODEL_DIR / "bert_ticket_classifier.joblib")
    return classifier.predict(get_embeddings([text], extractor))[0]
