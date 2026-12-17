"""Training and evaluation pipeline for Breast Cancer Detection using DNN.

This script:
1. Loads the Wisconsin Breast Cancer Diagnostic Dataset from scikit-learn.
2. Verifies target mapping (0 = Benign, 1 = Malignant) and explores the dataset.
3. Exports a copy of the dataset to data/breast_cancer_dataset.csv.
4. Splits data into stratified 80:20 train/test sets.
5. Fits StandardScaler ONLY on training features to prevent data leakage.
6. Builds and trains a TensorFlow/Keras Deep Neural Network with EarlyStopping.
7. Evaluates the trained model on unseen test data.
8. Saves the model, scaler, evaluation metrics, and real test sample profiles.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from utils.data_loader import (
    FEATURE_GROUPS,
    TARGET_LABELS,
    compute_feature_metadata,
    load_raw_breast_cancer_data,
)


SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "breast_cancer_dnn.keras"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
SAMPLES_PATH = MODEL_DIR / "sample_patients.json"
DATASET_CSV_PATH = DATA_DIR / "breast_cancer_dataset.csv"


def set_reproducibility(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_dnn_model(input_dim: int = 30) -> keras.Model:
    """Build the Deep Neural Network architecture for binary tumor classification.

    Architecture design choices for 30 tabular diagnostic features & 569 samples:
    - Input(30): Matches the 30 standardized Wisconsin diagnostic features.
    - Dense(64, ReLU) -> Dropout(0.30): Learns rich non-linear combinations while
      preventing co-adaptation on a relatively small medical dataset.
    - Dense(32, ReLU) -> Dropout(0.20): Compresses representation progressively.
    - Dense(16, ReLU): Distills high-level diagnostic abstractions before scoring.
    - Dense(1, Sigmoid): Outputs a score in (0, 1) representing P(Malignant).
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="input_layer"),
            layers.Dense(64, activation="relu", name="hidden_dense_1"),
            layers.Dropout(0.30, name="dropout_1"),
            layers.Dense(32, activation="relu", name="hidden_dense_2"),
            layers.Dropout(0.20, name="dropout_2"),
            layers.Dense(16, activation="relu", name="hidden_dense_3"),
            layers.Dense(1, activation="sigmoid", name="output_sigmoid"),
        ],
        name="breast_cancer_dnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def extract_architecture_info(model: keras.Model) -> Dict[str, Any]:
    """Extract serializable layer metadata from the compiled Keras model."""
    layers_info: List[Dict[str, Any]] = []
    # Include explicit input entry for clarity in visualizations
    layers_info.append(
        {
            "name": "input_layer",
            "type": "InputLayer",
            "units": int(model.input_shape[-1]),
            "activation": "None (Standardized Features)",
            "dropout_rate": None,
            "params": 0,
            "description": "Receives 30 z-score standardized diagnostic measurements.",
        }
    )

    descriptions = {
        "hidden_dense_1": "Extracts primary non-linear interactions across 30 tumor features.",
        "dropout_1": "Randomly drops 30% of activations during training to curb overfitting.",
        "hidden_dense_2": "Refines mid-level feature abstractions into compact representations.",
        "dropout_2": "Randomly drops 20% of activations for additional regularization.",
        "hidden_dense_3": "Forms final high-level decision representation before classification.",
        "output_sigmoid": "Maps logits to [0, 1] score representing Malignant probability.",
    }

    for layer in model.layers:
        layer_type = layer.__class__.__name__
        units = getattr(layer, "units", None)
        if units is None and hasattr(layer, "output"):
            out_shape = layer.output.shape
            units = int(out_shape[-1]) if out_shape[-1] is not None else 0

        activation = None
        if hasattr(layer, "activation") and layer.activation is not None:
            activation = layer.activation.__name__.upper()

        dropout_rate = float(layer.rate) if hasattr(layer, "rate") else None

        layers_info.append(
            {
                "name": layer.name,
                "type": layer_type,
                "units": int(units) if units is not None else 0,
                "activation": activation or "None",
                "dropout_rate": dropout_rate,
                "params": int(layer.count_params()),
                "description": descriptions.get(layer.name, ""),
            }
        )

    return {
        "model_name": model.name,
        "total_params": int(model.count_params()),
        "trainable_params": int(
            sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        ),
        "optimizer": "Adam (lr=0.001)",
        "loss": "Binary Crossentropy",
        "early_stopping": "Monitor val_loss, patience=15, restore_best_weights=True",
        "layers": layers_info,
    }


def select_sample_patients(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Select real representative Benign and Malignant cases from unseen test data."""
    y_arr = y_test.to_numpy()
    benign_indices = np.where(y_arr == 0)[0]
    malignant_indices = np.where(y_arr == 1)[0]

    # Pick clear, representative test samples (not borderline, to demonstrate class prototypes)
    best_benign_pos = int(benign_indices[np.argmin(y_prob[benign_indices])])
    best_malignant_pos = int(malignant_indices[np.argmax(y_prob[malignant_indices])])

    benign_row = X_test.iloc[best_benign_pos]
    malignant_row = X_test.iloc[best_malignant_pos]

    return {
        "benign": {
            "label": "Benign",
            "dataset_index": int(X_test.index[best_benign_pos]),
            "true_target": 0,
            "model_malignant_prob_at_eval": float(y_prob[best_benign_pos]),
            "features": {col: float(benign_row[col]) for col in X_test.columns},
        },
        "malignant": {
            "label": "Malignant",
            "dataset_index": int(X_test.index[best_malignant_pos]),
            "true_target": 1,
            "model_malignant_prob_at_eval": float(y_prob[best_malignant_pos]),
            "features": {col: float(malignant_row[col]) for col in X_test.columns},
        },
    }


def train_and_evaluate() -> Dict[str, Any]:
    """Execute full ML/DL training pipeline and persist artifacts."""
    set_reproducibility(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BREAST CANCER DETECTION USING DEEP NEURAL NETWORK (DNN)")
    print("=" * 70)

    # 1. Load & explore dataset
    X, y, dataset_info = load_raw_breast_cancer_data()
    print(f"Dataset: {dataset_info['dataset_name']}")
    print(f"Total Samples: {dataset_info['total_samples']}")
    print(f"Total Features: {dataset_info['total_features']}")
    print(f"Missing Values Found: {dataset_info['missing_values']}")
    print(f"Class Distribution: {dataset_info['class_distribution']}")
    print(f"Target Mapping: {dataset_info['target_mapping']}")

    # Save CSV copy for inspection
    export_df = X.copy()
    export_df["target"] = y
    export_df["diagnosis"] = y.map(TARGET_LABELS)
    export_df.to_csv(DATASET_CSV_PATH, index=False)
    print(f"Exported dataset CSV -> {DATASET_CSV_PATH}")

    # 2. Stratified 80:20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    print(
        f"Train Split: {len(X_train)} samples "
        f"(Benign={int((y_train == 0).sum())}, Malignant={int((y_train == 1).sum())})"
    )
    print(
        f"Test Split:  {len(X_test)} samples "
        f"(Benign={int((y_test == 0).sum())}, Malignant={int((y_test == 1).sum())})"
    )

    # 3. StandardScaler fit ONLY on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Build & train DNN
    model = build_dnn_model(input_dim=X_train.shape[1])
    model.summary()

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train_scaled,
        y_train.to_numpy(),
        validation_split=0.15,
        epochs=150,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=1,
    )

    # 5. Evaluate on unseen test set
    y_prob = model.predict(X_test_scaled, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1))
    rec = float(recall_score(y_test, y_pred, pos_label=1))
    f1 = float(f1_score(y_test, y_pred, pos_label=1))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    fpr, tpr, thresholds = roc_curve(y_test, y_prob, pos_label=1)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        output_dict=True,
    )

    print("\n--- Unseen Test Set Evaluation ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")

    # 6. Save model, scaler, sample patients, and metrics JSON
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    sample_patients = select_sample_patients(X_test, y_test, y_prob)
    with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_patients, f, indent=2)

    feature_metadata = compute_feature_metadata(X)
    architecture_info = extract_architecture_info(model)

    metrics_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_info,
        "split": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_size_ratio": 0.20,
            "validation_split_from_train": 0.15,
            "train_class_distribution": {
                "Benign": int((y_train == 0).sum()),
                "Malignant": int((y_train == 1).sum()),
            },
            "test_class_distribution": {
                "Benign": int((y_test == 0).sum()),
                "Malignant": int((y_test == 1).sum()),
            },
            "stratified": True,
            "random_state": SEED,
        },
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "epochs_trained": int(len(history.history["loss"])),
        },
        "confusion_matrix": {
            "labels": ["Benign", "Malignant"],
            "matrix": cm,
        },
        "roc_curve": {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "thresholds": [float(x) if np.isfinite(x) else 1.0 for x in thresholds],
            "auc": roc_auc,
        },
        "classification_report": report,
        "training_history": {
            "epochs": list(range(1, len(history.history["loss"]) + 1)),
            "loss": [float(x) for x in history.history["loss"]],
            "val_loss": [float(x) for x in history.history["val_loss"]],
            "accuracy": [float(x) for x in history.history["accuracy"]],
            "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        },
        "architecture": architecture_info,
        "feature_groups": FEATURE_GROUPS,
        "feature_metadata": feature_metadata,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved Keras model  -> {MODEL_PATH}")
    print(f"Saved scaler       -> {SCALER_PATH}")
    print(f"Saved metrics JSON -> {METRICS_PATH}")
    print(f"Saved samples JSON -> {SAMPLES_PATH}")

    # 7. Verify reload & live prediction round-trip
    reloaded_model = keras.models.load_model(MODEL_PATH)
    reloaded_scaler = joblib.load(SCALER_PATH)
    for key in ("benign", "malignant"):
        sample_feats = np.array(
            [sample_patients[key]["features"][col] for col in X.columns],
            dtype=np.float64,
        ).reshape(1, -1)
        sample_df = pd.DataFrame(sample_feats, columns=X.columns)
        scaled = reloaded_scaler.transform(sample_df)
        prob_mal = float(reloaded_model.predict(scaled, verbose=0)[0][0])
        pred_lbl = "MALIGNANT" if prob_mal >= 0.5 else "BENIGN"
        print(
            f"Verification [{key.upper()} sample] -> Predicted: {pred_lbl} "
            f"(P(Malignant)={prob_mal:.4f}, P(Benign)={1 - prob_mal:.4f})"
        )

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
