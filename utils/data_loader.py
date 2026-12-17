"""Dataset loading, target mapping verification, and feature grouping utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


# Logical feature groups corresponding to the 30 Wisconsin Diagnostic features
FEATURE_GROUPS: Dict[str, List[str]] = {
    "A. Mean Measurements": [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
        "mean compactness",
        "mean concavity",
        "mean concave points",
        "mean symmetry",
        "mean fractal dimension",
    ],
    "B. Standard Error Measurements": [
        "radius error",
        "texture error",
        "perimeter error",
        "area error",
        "smoothness error",
        "compactness error",
        "concavity error",
        "concave points error",
        "symmetry error",
        "fractal dimension error",
    ],
    "C. Worst Measurements": [
        "worst radius",
        "worst texture",
        "worst perimeter",
        "worst area",
        "worst smoothness",
        "worst compactness",
        "worst concavity",
        "worst concave points",
        "worst symmetry",
        "worst fractal dimension",
    ],
}

ALL_FEATURES: List[str] = [
    feat for group_feats in FEATURE_GROUPS.values() for feat in group_feats
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "mean radius": "Mean distance from center to points on the perimeter",
    "mean texture": "Standard deviation of gray-scale values (mean)",
    "mean perimeter": "Mean size of the core tumor perimeter",
    "mean area": "Mean area of the cell nuclei",
    "mean smoothness": "Mean local variation in radius lengths",
    "mean compactness": "Mean (perimeter² / area - 1.0)",
    "mean concavity": "Mean severity of concave portions of the contour",
    "mean concave points": "Mean number of concave portions of the contour",
    "mean symmetry": "Mean nuclear symmetry",
    "mean fractal dimension": "Mean 'coastline approximation' - 1",
    "radius error": "Standard error for mean of distances from center to perimeter",
    "texture error": "Standard error for gray-scale value deviation",
    "perimeter error": "Standard error for core tumor perimeter",
    "area error": "Standard error for cell nuclei area",
    "smoothness error": "Standard error for local variation in radius lengths",
    "compactness error": "Standard error for (perimeter² / area - 1.0)",
    "concavity error": "Standard error for severity of concave portions",
    "concave points error": "Standard error for number of concave portions",
    "symmetry error": "Standard error for nuclear symmetry",
    "fractal dimension error": "Standard error for coastline approximation",
    "worst radius": "Mean of the three largest radius values",
    "worst texture": "Mean of the three largest gray-scale texture values",
    "worst perimeter": "Mean of the three largest perimeter values",
    "worst area": "Mean of the three largest area values",
    "worst smoothness": "Mean of the three largest smoothness values",
    "worst compactness": "Mean of the three largest compactness values",
    "worst concavity": "Mean of the three largest concavity values",
    "worst concave points": "Mean of the three largest concave points values",
    "worst symmetry": "Mean of the three largest symmetry values",
    "worst fractal dimension": "Mean of the three largest fractal dimension values",
}

TARGET_LABELS = {
    0: "Benign",
    1: "Malignant",
}


def load_raw_breast_cancer_data() -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Load the Wisconsin Breast Cancer Diagnostic dataset from scikit-learn.

    scikit-learn encodes:
        0 -> 'malignant'
        1 -> 'benign'

    For medical binary classification clarity (positive class = Malignant),
    we explicitly remap the target so that:
        0 -> Benign (Non-cancerous)
        1 -> Malignant (Cancerous)
    """
    dataset = load_breast_cancer(as_frame=True)
    raw_names = [str(n).lower() for n in dataset.target_names]
    if raw_names != ["malignant", "benign"]:
        raise ValueError(f"Unexpected target_names order: {raw_names}")

    X: pd.DataFrame = dataset.data.copy()
    # Explicit inversion: 1 = Malignant, 0 = Benign
    y: pd.Series = (1 - dataset.target).astype(int)
    y.name = "target"

    # Handle missing values gracefully if any ever appear
    missing_before = int(X.isna().sum().sum())
    if missing_before > 0:
        X = X.fillna(X.median(numeric_only=True))

    benign_count = int((y == 0).sum())
    malignant_count = int((y == 1).sum())

    if benign_count != 357 or malignant_count != 212:
        raise ValueError(
            f"Target mapping check failed: benign={benign_count}, malignant={malignant_count}"
        )

    info = {
        "dataset_name": "Wisconsin Breast Cancer Diagnostic Dataset (sklearn)",
        "total_samples": int(len(X)),
        "total_features": int(X.shape[1]),
        "missing_values": missing_before,
        "class_distribution": {
            "Benign": benign_count,
            "Malignant": malignant_count,
        },
        "target_mapping": {
            "0": "Benign (Non-cancerous)",
            "1": "Malignant (Cancerous)",
        },
        "feature_names": list(X.columns),
    }
    return X, y, info


def compute_feature_metadata(X: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute summary statistics and sensible UI input bounds for all 30 features."""
    metadata: Dict[str, Dict[str, float]] = {}
    for col in X.columns:
        series = X[col].astype(float)
        min_val = float(series.min())
        max_val = float(series.max())
        mean_val = float(series.mean())
        median_val = float(series.median())
        std_val = float(series.std())

        span = max_val - min_val
        # Choose appropriate decimal precision & step for UI controls
        if max_val < 0.1:
            decimals = 5
            step = 0.0005
        elif max_val < 2.0:
            decimals = 4
            step = 0.005
        elif max_val < 20.0:
            decimals = 3
            step = 0.05
        elif max_val < 150.0:
            decimals = 2
            step = 0.25
        else:
            decimals = 1
            step = 5.0

        ui_min = max(0.0, round(min_val - 0.15 * span, decimals))
        ui_max = round(max_val + 0.15 * span, decimals)
        if ui_max <= ui_min:
            ui_max = round(max_val + step * 10, decimals)

        metadata[col] = {
            "min": round(min_val, 6),
            "max": round(max_val, 6),
            "mean": round(mean_val, 6),
            "median": round(median_val, 6),
            "std": round(std_val, 6),
            "ui_min": float(ui_min),
            "ui_max": float(ui_max),
            "step": float(step),
            "decimals": int(decimals),
        }
    return metadata


def format_feature_title(feature_name: str) -> str:
    """Return a clean title-cased label for a dataset feature name."""
    return feature_name.replace("_", " ").title()
