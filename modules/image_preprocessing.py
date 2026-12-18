"""Mammogram image validation, foreground cropping, resizing, and normalization."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_SIZE: Tuple[int, int] = (224, 224)
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")


def validate_mammogram_input(pil_img: Image.Image) -> Tuple[bool, Optional[str], List[str]]:
    """Validate uploaded image integrity and check mammogram-like visual properties.

    Returns:
        (is_valid, error_message, warnings)
        - is_valid=False rejects corrupt, tiny, or completely blank/uniform images.
        - warnings highlights non-grayscale photos or bright screenshots so the UI
          never falsely claims an ordinary image is a clinical mammogram.
    """
    warnings: List[str] = []
    width, height = pil_img.size

    if width < 64 or height < 64:
        return (
            False,
            f"Image resolution ({width}×{height}) is too small. Please upload a mammogram at least 64×64 pixels.",
            warnings,
        )

    rgb_arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    gray_arr = np.asarray(pil_img.convert("L"), dtype=np.float32)

    if float(np.std(gray_arr)) < 2.0:
        return (
            False,
            "Uploaded image appears blank or uniform (near-zero pixel variance) and cannot be analyzed.",
            warnings,
        )

    # Check if image is effectively grayscale (mammograms are monochrome X-rays)
    ch_diff = (
        np.mean(np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 1]))
        + np.mean(np.abs(rgb_arr[:, :, 1] - rgb_arr[:, :, 2]))
        + np.mean(np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 2]))
    ) / 3.0
    if ch_diff > 15.0:
        warnings.append(
            "This image contains strong RGB color information. Standard mammograms are grayscale X-ray scans; "
            "do not assume an ordinary color photograph is a valid mammogram."
        )

    # Check dark-background radiology intensity heuristic
    dark_bg_ratio = float(np.mean(gray_arr < 20.0))
    mean_intensity = float(np.mean(gray_arr))
    if mean_intensity > 175.0 or (dark_bg_ratio < 0.05 and mean_intensity > 130.0):
        warnings.append(
            "Brightness distribution differs from typical dark-background mammograms. "
            "Ensure the uploaded file is an actual mammogram scan rather than a document or photo."
        )

    return True, None, warnings


def crop_and_pad_breast(gray_arr: np.ndarray) -> np.ndarray:
    """Trim pure-black outer margins around breast tissue and pad cleanly to 1:1 square."""
    mask = gray_arr > 10
    fg_fraction = float(np.mean(mask))

    if 0.05 <= fg_fraction <= 0.96:
        ys, xs = np.where(mask)
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        x_min, x_max = int(xs.min()), int(xs.max()) + 1

        pad_y = max(4, int(0.03 * (y_max - y_min)))
        pad_x = max(4, int(0.03 * (x_max - x_min)))
        y_min = max(0, y_min - pad_y)
        y_max = min(gray_arr.shape[0], y_max + pad_y)
        x_min = max(0, x_min - pad_x)
        x_max = min(gray_arr.shape[1], x_max + pad_x)
        cropped = gray_arr[y_min:y_max, x_min:x_max]
    else:
        cropped = gray_arr

    h, w = cropped.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off : y_off + h, x_off : x_off + w] = cropped
    return square


def preprocess_mammogram_pil(
    pil_img: Image.Image,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, Image.Image]:
    """Convert a PIL image to the exact normalized (1, H, W, 3) tensor expected by the CNN.

    Steps (shared identically between training and Streamlit inference):
    1. Convert to 8-bit grayscale (`L`).
    2. Trim outer empty black margins and pad symmetrically to 1:1 aspect ratio.
    3. Resize with BICUBIC interpolation to `target_size` (224x224).
    4. Expand grayscale into 3 RGB channels and normalize to [-1.0, 1.0].
    """
    gray_img = ImageOps.exif_transpose(pil_img).convert("L")
    gray_arr = np.asarray(gray_img, dtype=np.uint8)
    square_arr = crop_and_pad_breast(gray_arr)

    resized_gray = Image.fromarray(square_arr, mode="L").resize(
        target_size, resample=Image.Resampling.BICUBIC
    )
    rgb_img = Image.merge("RGB", (resized_gray, resized_gray, resized_gray))
    rgb_float = np.asarray(rgb_img, dtype=np.float32)

    # MobileNetV2 / standard [-1, 1] scaling without embedding Lambda layers in .keras
    normalized = (rgb_float / 127.5) - 1.0
    batch_tensor = np.expand_dims(normalized, axis=0)
    return batch_tensor, rgb_img


def load_uploaded_mammogram(
    source: Union[bytes, io.BytesIO, str, Path],
) -> Tuple[Optional[Image.Image], bool, Optional[str], List[str]]:
    """Safely decode an uploaded image or path and run mammogram validation."""
    try:
        if isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        elif isinstance(source, io.BytesIO):
            source.seek(0)
            img = Image.open(source)
        else:
            img = Image.open(source)
        img.load()
        img = ImageOps.exif_transpose(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, False, f"Could not decode uploaded file as a valid JPG/JPEG/PNG image ({exc}).", []

    is_valid, err_msg, warnings = validate_mammogram_input(img)
    if not is_valid:
        return None, False, err_msg, warnings
    return img, True, None, warnings
