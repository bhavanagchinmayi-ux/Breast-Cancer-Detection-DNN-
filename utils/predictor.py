"""Model loading, validation, and live inference utilities."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import ALL_FEATURES


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "breast_cancer_dnn.keras"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
SAMPLES_PATH = MODEL_DIR / "sample_patients.json"


def check_artifacts_exist() -> Tuple[bool, List[str]]:
    """Verify all trained model artifacts exist on disk."""
    required = [MODEL_PATH, SCALER_PATH, METRICS_PATH, SAMPLES_PATH]
    missing = [str(p.relative_to(BASE_DIR)) for p in required if not p.exists()]
    return len(missing) == 0, missing


@st.cache_resource(show_spinner=False)
def load_dnn_model_and_scaler() -> Tuple[Any, Any]:
    """Load the saved Keras DNN model and StandardScaler once and cache them."""
    import tensorflow as tf  # Imported inside function to keep startup clean

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model file not found: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Fitted scaler file not found: {SCALER_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data(show_spinner=False)
def load_model_metrics() -> Dict[str, Any]:
    """Load saved training and evaluation metrics JSON."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file not found: {METRICS_PATH}")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_sample_patients() -> Dict[str, Any]:
    """Load saved real benign and malignant test sample profiles."""
    if not SAMPLES_PATH.exists():
        raise FileNotFoundError(f"Sample patients file not found: {SAMPLES_PATH}")
    with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_patient_inputs(
    feature_values: Dict[str, float],
    feature_names: List[str] = ALL_FEATURES,
) -> Tuple[bool, Optional[str], Optional[pd.DataFrame]]:
    """Validate that all 30 diagnostic features are present, numeric, finite, and non-negative."""
    ordered_values: List[float] = []
    for name in feature_names:
        if name not in feature_values:
            return False, f"Missing required diagnostic measurement: '{name}'.", None
        raw_val = feature_values[name]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return False, f"Invalid non-numeric value for '{name}': {raw_val!r}.", None

        if not np.isfinite(val):
            return False, f"Value for '{name}' must be a finite number.", None
        if val < 0:
            return False, f"Value for '{name}' cannot be negative ({val}).", None
        ordered_values.append(val)

    input_df = pd.DataFrame([ordered_values], columns=feature_names)
    return True, None, input_df


def predict_patient(
    feature_values: Dict[str, float],
    model: Any,
    scaler: Any,
    feature_names: List[str] = ALL_FEATURES,
) -> Dict[str, Any]:
    """Run scaling and live DNN inference on 30 diagnostic inputs."""
    is_valid, error_msg, input_df = validate_patient_inputs(feature_values, feature_names)
    if not is_valid or input_df is None:
        raise ValueError(error_msg or "Invalid input values provided.")

    scaled_features = scaler.transform(input_df)
    raw_prob = float(model.predict(scaled_features, verbose=0)[0][0])
    # Clamp strictly within [0, 1] for display safety
    malignant_prob = float(np.clip(raw_prob, 0.0, 1.0))
    benign_prob = float(1.0 - malignant_prob)

    is_malignant = malignant_prob >= 0.5
    prediction = "MALIGNANT" if is_malignant else "BENIGN"
    confidence_pct = float(max(malignant_prob, benign_prob) * 100.0)

    # Identify top standardized deviations (z-scores from training distribution)
    z_scores = scaled_features[0]
    feature_z = [
        {
            "feature": name,
            "value": float(input_df[name].iloc[0]),
            "z_score": float(z),
            "abs_z": float(abs(z)),
        }
        for name, z in zip(feature_names, z_scores)
    ]
    top_deviations = sorted(feature_z, key=lambda item: item["abs_z"], reverse=True)[:5]

    return {
        "prediction": prediction,
        "is_malignant": is_malignant,
        "malignant_prob": malignant_prob,
        "benign_prob": benign_prob,
        "confidence_pct": confidence_pct,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "top_deviations": top_deviations,
        "input_values": {name: float(input_df[name].iloc[0]) for name in feature_names},
    }
