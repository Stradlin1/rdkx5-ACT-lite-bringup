"""Single authoritative image transform for both offline and board-side runners.

NOTE: Pillow RGB and ImageNet normalization are not the same as the X5 BPU's
NV12 preprocessing; model-export YAML must exactly match this contract.
"""
from __future__ import annotations
import io
from PIL import Image, ImageOps
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rgb_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Letterbox to a square without distorting road geometry; pad black."""
    if size <= 0:
        raise ValueError("size must be positive")
    image = ImageOps.exif_transpose(image).convert("RGB")
    out = Image.new("RGB", (size, size), (0, 0, 0))
    resized = image.copy()
    resized.thumbnail((size, size), Image.Resampling.BILINEAR)
    x = (size - resized.width) // 2
    y = (size - resized.height) // 2
    out.paste(resized, (x, y))
    return out


def bytes_to_rgb_jpeg(payload: bytes, size: int = 224, quality: int = 92) -> bytes:
    with Image.open(io.BytesIO(payload)) as img:
        im = rgb_square(img, size)
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def image_to_normalized_nchw(
    image: Image.Image, size: int = 224,
    mean: np.ndarray = IMAGENET_MEAN, std: np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Reference float32 [1,3,H,W] for a no_preprocess/featuremap vision model.

    The DEFAULT ImageNet mean/std are examples ONLY; before BPU use, supply
    the exact `policy.normalize_inputs` stats exported from the checkpoint.
    The function must NOT be applied to models with internal normalization,
    and it is NOT the correct pixel buffer for NV12 runtime input models.
    """
    mean = np.asarray(mean, dtype=np.float32).reshape(3)
    std = np.asarray(std, dtype=np.float32).reshape(3)
    if np.any(std <= 0):
        raise ValueError("Image normalization std must be positive")
    rgb = np.asarray(rgb_square(image, size), dtype=np.float32) / 255.0
    return np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...]
