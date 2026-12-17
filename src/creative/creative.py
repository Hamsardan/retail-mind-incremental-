"""RetailMind creative images (Days 15 and 16)."""
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image, ImageOps

# Use an approved local Stable Diffusion folder if Hugging Face is blocked.
MODEL_PATH = os.getenv("DIFFUSION_MODEL_PATH", "models/creative/stable-diffusion-v1-5")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
NEGATIVE_PROMPT = "blurry, distorted, watermark, text, bad proportions"


def build_prompt(product_info):
    return (f"Professional advertising photograph of {product_info['category']}, "
            f"{product_info['style']} style, {product_info['setting']}, "
            "soft studio lighting, realistic product photography")


def generate_marketing_image(product_info, seed=42, steps=20, guidance=7.5):
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_PATH, torch_dtype=DTYPE).to(DEVICE)
    pipe.enable_attention_slicing()
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    image = pipe(
        prompt=build_prompt(product_info), negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=steps, guidance_scale=guidance,
        height=384, width=384, generator=generator,
    ).images[0]
    return image


def generate_variations(image_path, prompt, strength=0.5, guidance=7.5, seed=42):
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(MODEL_PATH, torch_dtype=DTYPE).to(DEVICE)
    pipe.enable_attention_slicing()
    original = ImageOps.fit(Image.open(image_path).convert("RGB"), (384, 384))
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return pipe(
        prompt=prompt, image=original, negative_prompt=NEGATIVE_PROMPT,
        strength=strength, guidance_scale=guidance,
        num_inference_steps=20, generator=generator,
    ).images[0]


def generate_promo_video(images, output_path="promo.gif"):
    """Blend the selected images into a short animated GIF."""
    frames = []
    images = [np.asarray(image.convert("RGB").resize((384, 384)), dtype=np.float32)
              for image in images]
    for first, second in zip(images[:-1], images[1:]):
        for step in range(10):
            weight = step / 10
            frame = ((1 - weight) * first + weight * second).astype("uint8")
            frames.append(frame)
    frames.append(images[-1].astype("uint8"))
    imageio.mimsave(output_path, frames, duration=0.12, loop=0)
    return Path(output_path)
