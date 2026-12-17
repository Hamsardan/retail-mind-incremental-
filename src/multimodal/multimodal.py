"""Day 17: Text-to-speech and CLIP product search."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.io import wavfile
from transformers import pipeline, CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/multimodal"
IMAGE_DIR = ROOT / "data/vision/fashion-product-images-small/images"

device = "cuda" if torch.cuda.is_available() else "cpu"

clip_model = CLIPModel.from_pretrained(MODEL_DIR / "clip").to(device)
processor = CLIPProcessor.from_pretrained(MODEL_DIR / "clip")


def build_catalog_embeddings(limit=100):
    catalog = pd.read_csv(
        ROOT / "data/vision/catalog_split.csv",
        dtype={"id": str}
    ).head(limit)

    embeddings = []

    for image_id in catalog["id"]:
        image = Image.open(IMAGE_DIR / f"{image_id}.jpg").convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            vector = clip_model.get_image_features(**inputs)
            vector = vector.pooler_output if hasattr(vector, "pooler_output") else vector

        embeddings.append(vector.cpu())

    embeddings = torch.cat(embeddings)
    embeddings = torch.nn.functional.normalize(embeddings, dim=1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, MODEL_DIR / "catalog_embeddings.pt")
    catalog.to_csv(MODEL_DIR / "catalog_items.csv", index=False)

    return len(catalog)


def search_products(text_query="", image_query=None, top_k=5):
    if image_query is not None:
        image = Image.open(image_query).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            query = clip_model.get_image_features(**inputs)

    else:
        inputs = processor(
            text=[text_query], return_tensors="pt", padding=True
        ).to(device)

        with torch.no_grad():
            query = clip_model.get_text_features(**inputs)

    query = query.pooler_output if hasattr(query, "pooler_output") else query

    catalog = pd.read_csv(MODEL_DIR / "catalog_items.csv", dtype={"id": str})
    embeddings = torch.load(
        MODEL_DIR / "catalog_embeddings.pt",
        map_location="cpu",
        weights_only=True
    )

    query = torch.nn.functional.normalize(query.cpu(), dim=1)
    scores = (query @ embeddings.T)[0]

    ranked = torch.argsort(scores, descending=True)[:top_k].tolist()

    results = catalog.iloc[ranked].copy()
    results["score"] = [float(scores[i]) for i in ranked]
    results["image_path"] = [
        str(IMAGE_DIR / f"{image_id}.jpg") for image_id in results["id"]
    ]

    return results


def search_by_text(query, top_k=5):
    return search_products(text_query=query, top_k=top_k)


def search_by_image(image_path, top_k=5):
    return search_products(image_query=image_path, top_k=top_k)


def text_to_speech(text, output_path="docs/assets/day-17/support_reply.wav"):
    speaker = pipeline("text-to-speech", model=str(MODEL_DIR / "tts"))
    speech = speaker(text)

    audio = np.asarray(speech["audio"]).squeeze()
    audio = (np.clip(audio, -1, 1) * 32767).astype("int16")

    path = ROOT / output_path
    path.parent.mkdir(parents=True, exist_ok=True)

    wavfile.write(path, speech["sampling_rate"], audio)

    return path