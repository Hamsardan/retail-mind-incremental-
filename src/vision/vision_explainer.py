"""Grad-CAM explainability for the Day 7 product classifier (Day 8).

Usage:
    from src.vision.vision_explainer import classify_and_explain
    result = classify_and_explain("path/to/product.jpg")
    print(result["label"], result["confidence"])
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import mobilenet_v2

from src.vision.vision_data import MODEL_DIR, CLASS_NAMES_PATH, load_image

MODEL_PATH = MODEL_DIR / "catalog_tl_v2.keras"
TARGET_LAYER = "out_relu"  # last conv layer of MobileNetV2


def classify_and_explain(image_path, save_path=None, alpha=0.4):
    """Predict the category of an image and show where the model looked."""

    # 1. load the Day 7 model and the class names
    model = keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as file:
        class_names = json.load(file)

    image_size = model.input_shape[1:3]

    # 2. split the model into: backbone up to out_relu, and the head
    #    (MobileNetV2 is a model nested inside our model)
    for layer in model.layers:
        if "mobilenetv2" in layer.name:
            base = layer

    conv_model = keras.Model(base.input, base.get_layer(TARGET_LAYER).output)
    pooling_layer = model.get_layer("pooling")
    dropout_layer = model.get_layer("dropout")
    output_layer = model.get_layer("predictions")

    # 3. load the image the same way as in training
    image = load_image(str(image_path), image_size)
    image_batch = tf.expand_dims(image, axis=0)

    # 4. forward pass, recording the operations after the feature maps
    with tf.GradientTape() as tape:
        x = mobilenet_v2.preprocess_input(image_batch)
        feature_maps = conv_model(x, training=False)
        tape.watch(feature_maps)

        x = pooling_layer(feature_maps)
        x = dropout_layer(x, training=False)
        predictions = output_layer(x)

        predicted_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, predicted_index]

    # 5. gradient of the class score with respect to the feature maps
    gradients = tape.gradient(class_score, feature_maps)

    # 6. Grad-CAM heatmap
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))           # one weight per channel
    heatmap = tf.reduce_sum(feature_maps[0] * channel_weights, axis=-1)   # weighted sum of the maps
    heatmap = tf.nn.relu(heatmap)                                         # keep positive evidence
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)                   # scale to 0-1

    # 7. resize the heatmap (5x5) to the image size
    heatmap = tf.image.resize(heatmap[..., tf.newaxis], image_size)
    heatmap = heatmap.numpy().squeeze()

    # 8. blend the image and the coloured heatmap into one overlay image
    image = image.numpy()
    colored_heatmap = plt.get_cmap("jet")(heatmap)[..., :3]
    overlay = (1 - alpha) * (image / 255.0) + alpha * colored_heatmap

    label = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index])

    # 9. optionally save the image and the overlay side by side
    if save_path is not None:
        plt.figure(figsize=(7, 3.5))

        plt.subplot(1, 2, 1)
        plt.imshow(image.astype("uint8"))
        plt.title("Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(image.astype("uint8"))
        plt.imshow(heatmap, cmap="jet", alpha=alpha)
        plt.title(f"{label} ({confidence:.1%})")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
        plt.close()

    return {
        "label": label,
        "confidence": confidence,
        "overlay": overlay,
        "heatmap": heatmap,
        "image": image,
    }
