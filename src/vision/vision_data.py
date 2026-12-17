"""Paths and data loading for the product image classifier (Days 6-8)."""
from pathlib import Path

import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# dataset
DATASET_DIR = PROJECT_ROOT / "data" / "vision" / "fashion-product-images-small"
STYLES_CSV = DATASET_DIR / "styles.csv"
IMAGE_DIR = DATASET_DIR / "images"

# files created on Day 6 and reused on Days 7 and 8
SPLIT_CSV = PROJECT_ROOT / "data" / "vision" / "catalog_split.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "vision"
CLASS_NAMES_PATH = MODEL_DIR / "catalog_classes.json"

DOCS_DIR = PROJECT_ROOT / "docs"

SEED = 42
LABEL_COLUMN = "subCategory"


def load_split():
    """Read the train/val/test split saved on Day 6."""
    split = pd.read_csv(SPLIT_CSV, dtype={"id": str})
    split["image_path"] = [str(IMAGE_DIR / f"{image_id}.jpg") for image_id in split["id"]]
    return split


def load_image(image_path, image_size):
    """Read one image file and resize it. Pixel values stay 0-255."""
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)  # jpg or png
    image = tf.image.resize(image, image_size)
    return image


def make_dataset(frame, image_size, shuffle=False, batch_size=32):
    """Build a tf.data pipeline of (image, label) batches from a split dataframe."""
    dataset = tf.data.Dataset.from_tensor_slices((frame["image_path"].values, frame["label_id"].values))

    if shuffle:
        dataset = dataset.shuffle(len(frame), seed=SEED)

    dataset = dataset.map(lambda path, label: (load_image(path, image_size), label))
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset
