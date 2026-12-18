"""Cached model loading and live inference for Option A Mammogram CNN."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from modules.image_preprocessing import preprocess_mammogram_pil


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MAMMOGRAM_MODEL_PATH = MODEL_DIR / "mammogram_cnn.keras"
MAMMOGRAM_METRICS_PATH = MODEL_DIR / "mammogram_metrics.json"
SAMPLE_MAMMOGRAM_DIR = MODEL_DIR / "sample_mammograms"


def check_option_a_artifacts() -> Tuple[bool, list[str]]:
    """Verify trained Option A model and evaluation metrics exist on disk."""
    required = [MAMMOGRAM_MODEL_PATH, MAMMOGRAM_METRICS_PATH]
    missing = [str(p.relative_to(BASE_DIR)) for p in required if not p.exists()]
    return len(missing) == 0, missing


@st.cache_resource(show_spinner=False)
def load_mammogram_model() -> Any:
    """Load the saved Option A Keras CNN model once and cache it."""
    import tensorflow as tf

    if not MAMMOGRAM_MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained mammogram model not found: {MAMMOGRAM_MODEL_PATH}")
    return tf.keras.models.load_model(MAMMOGRAM_MODEL_PATH, compile=False)


@st.cache_data(show_spinner=False)
def load_mammogram_metrics() -> Dict[str, Any]:
    """Load saved Option A evaluation metrics JSON."""
    if not MAMMOGRAM_METRICS_PATH.exists():
        raise FileNotFoundError(f"Mammogram metrics file not found: {MAMMOGRAM_METRICS_PATH}")
    with open(MAMMOGRAM_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_mammogram(pil_img: Image.Image, model: Any) -> Tuple[Dict[str, Any], np.ndarray, Image.Image]:
    """Preprocess an uploaded mammogram image and run live CNN inference."""
    batch_tensor, preprocessed_rgb = preprocess_mammogram_pil(pil_img)
    raw_pred = model.predict(batch_tensor, verbose=0)
    raw_prob = float(np.asarray(raw_pred).ravel()[0])

    malignant_prob = float(np.clip(raw_prob, 0.0, 1.0))
    benign_prob = float(1.0 - malignant_prob)
    is_malignant = malignant_prob >= 0.5
    prediction = "MALIGNANT" if is_malignant else "BENIGN"
    confidence_pct = float(max(malignant_prob, benign_prob) * 100.0)

    result = {
        "prediction": prediction,
        "is_malignant": is_malignant,
        "malignant_prob": malignant_prob,
        "benign_prob": benign_prob,
        "confidence_pct": confidence_pct,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "original_size": list(pil_img.size),
        "processed_size": list(preprocessed_rgb.size),
    }
    return result, batch_tensor, preprocessed_rgb
