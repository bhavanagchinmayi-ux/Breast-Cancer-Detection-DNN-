"""Evaluation utilities for the Option A CBIS-DDSM Mammogram CNN model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
DEFAULT_MODEL_PATH = MODEL_DIR / "mammogram_cnn.keras"
DEFAULT_METRICS_PATH = MODEL_DIR / "mammogram_metrics.json"


def evaluate_mammogram_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    dataset_summary: Dict[str, Any],
    split_summary: Dict[str, Any],
    history_summary: Dict[str, List[float]],
    architecture_summary: Dict[str, Any],
    output_path: Path = DEFAULT_METRICS_PATH,
) -> Dict[str, Any]:
    """Compute unseen test metrics and persist mammogram_metrics.json."""
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist()
    fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr, pos_label=1)

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        output_dict=True,
        zero_division=0,
    )

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_summary,
        "split": split_summary,
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "epochs_trained": len(history_summary.get("loss", [])),
        },
        "confusion_matrix": {
            "labels": ["Benign", "Malignant"],
            "matrix": cm,
        },
        "roc_curve": {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) if np.isfinite(v) else 1.0 for v in thresholds],
            "auc": roc_auc,
        },
        "classification_report": report,
        "training_history": history_summary,
        "architecture": architecture_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n--- Option A Unseen Patient-Disjoint Test Evaluation ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")
    print(f"Saved metrics -> {output_path}")
    return payload
