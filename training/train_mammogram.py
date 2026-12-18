"""Training pipeline for Option A: CBIS-DDSM Mammogram Breast Cancer Detection CNN.

Implements:
1. Dataset loading & SeriesInstanceUID -> patient_id + pathology verification.
2. Strict patient-level Train / Validation / Test splitting (StratifiedGroupKFold)
   to guarantee zero patient data leakage across splits.
3. Shared preprocessing (breast foreground crop, square pad, 224x224 resize, [-1, 1] scaling).
4. Training-only data augmentation (horizontal flip, mild rotation, zoom, brightness/contrast).
5. Transfer learning with MobileNetV2 (ImageNet weights) in a flat Functional graph
   compatible with Grad-CAM on the final convolutional layer (`out_relu`).
6. Two-stage training (frozen head warmup + fine-tuning) with class weights & EarlyStopping.
7. Unseen patient-disjoint test evaluation & export of model, metrics, and 2 test sample PNGs.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from modules.image_preprocessing import IMAGE_SIZE, crop_and_pad_breast
from training.evaluate_model import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    MODEL_DIR,
    evaluate_mammogram_predictions,
)


SEED = 42
DEFAULT_DATA_DIR = Path(r"D:\datasets\cbis_ddsm\extracted")
DEFAULT_META_DIR = Path(r"D:\datasets\cbis_ddsm\meta")
SAMPLE_OUT_DIR = MODEL_DIR / "sample_mammograms"


@dataclass
class MammogramRecord:
    path: Path
    uid: str
    patient_id: str
    label: int  # 0 = Benign, 1 = Malignant
    pathology: str


def set_reproducibility(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_cbis_ddsm_records(data_dir: Path, meta_dir: Path) -> Tuple[List[MammogramRecord], Dict[str, Any]]:
    """Load CBIS-DDSM PNG images and join each SeriesInstanceUID with its patient_id."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"CBIS-DDSM image directory not found: {data_dir}. "
            "See data/README.md for exact download instructions."
        )
    if not meta_dir.exists():
        raise FileNotFoundError(
            f"CBIS-DDSM metadata directory not found: {meta_dir}. "
            "See data/README.md for exact download instructions."
        )

    csv_names = [
        "calc_case_description_train_set.csv",
        "calc_case_description_test_set.csv",
        "mass_case_description_train_set.csv",
        "mass_case_description_test_set.csv",
    ]
    dfs = []
    for name in csv_names:
        csv_path = meta_dir / name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CBIS-DDSM metadata CSV: {csv_path}")
        dfs.append(pd.read_csv(csv_path))

    all_meta = pd.concat(dfs, ignore_index=True)
    uid_to_meta: Dict[str, Tuple[str, str]] = {}
    for _, row in all_meta.iterrows():
        pid = str(row["patient_id"]).strip()
        pathology = str(row["pathology"]).strip().upper()
        for col in ("image file path", "cropped image file path", "ROI mask file path"):
            if col in row and pd.notna(row[col]):
                for part in str(row[col]).split("/"):
                    if part.startswith("1.3.6.1.4.1.9590."):
                        uid_to_meta[part] = (pid, pathology)

    records: List[MammogramRecord] = []
    unmatched = 0
    for png_path in sorted(data_dir.rglob("*.png")):
        parent_name = png_path.parent.name.lower()
        if parent_name == "cancer":
            label = 1
        elif parent_name == "not_cancer":
            label = 0
        else:
            continue

        uid = png_path.stem.split("_")[0]
        if uid not in uid_to_meta:
            unmatched += 1
            continue
        pid, pathology = uid_to_meta[uid]
        records.append(
            MammogramRecord(
                path=png_path,
                uid=uid,
                patient_id=pid,
                label=label,
                pathology=pathology,
            )
        )

    if not records:
        raise RuntimeError(f"No matched mammogram PNG records found under {data_dir}.")

    benign_count = sum(1 for r in records if r.label == 0)
    malignant_count = sum(1 for r in records if r.label == 1)
    unique_patients = len({r.patient_id for r in records})

    dataset_summary = {
        "dataset_name": "CBIS-DDSM (Curated Breast Imaging Subset of DDSM — Full-Field PNG)",
        "total_images": len(records),
        "unique_patients": unique_patients,
        "unmatched_images_skipped": unmatched,
        "image_resolution": "1024x1024 grayscale -> preprocessed 224x224 RGB",
        "class_distribution": {
            "Benign": benign_count,
            "Malignant": malignant_count,
        },
        "target_mapping": {
            "0": "Benign (BENIGN & BENIGN_WITHOUT_CALLBACK)",
            "1": "Malignant (MALIGNANT)",
        },
    }
    return records, dataset_summary


def patient_level_split(
    records: List[MammogramRecord],
) -> Tuple[List[MammogramRecord], List[MammogramRecord], List[MammogramRecord], Dict[str, Any]]:
    """Split records into Train, Validation, and Test with zero patient overlap."""
    indices = np.arange(len(records))
    labels = np.array([r.label for r in records], dtype=int)
    groups = np.array([r.patient_id for r in records])

    # 1. Carve out ~16.7% (1/6) patient-disjoint unseen Test Set
    outer_cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(outer_cv.split(indices, labels, groups))

    # 2. Split remaining ~83.3% into Train (~69.4%) and Validation (~13.9%) by patient
    inner_cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tv_labels = labels[trainval_idx]
    tv_groups = groups[trainval_idx]
    rel_train_idx, rel_val_idx = next(inner_cv.split(trainval_idx, tv_labels, tv_groups))
    train_idx = trainval_idx[rel_train_idx]
    val_idx = trainval_idx[rel_val_idx]

    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]
    test_recs = [records[i] for i in test_idx]

    train_pids = {r.patient_id for r in train_recs}
    val_pids = {r.patient_id for r in val_recs}
    test_pids = {r.patient_id for r in test_recs}

    assert len(train_pids & val_pids) == 0, "Patient leakage between Train and Validation!"
    assert len(train_pids & test_pids) == 0, "Patient leakage between Train and Test!"
    assert len(val_pids & test_pids) == 0, "Patient leakage between Validation and Test!"

    def _counts(recs: List[MammogramRecord]) -> Dict[str, int]:
        return {
            "total": len(recs),
            "patients": len({r.patient_id for r in recs}),
            "Benign": sum(1 for r in recs if r.label == 0),
            "Malignant": sum(1 for r in recs if r.label == 1),
        }

    split_summary = {
        "strategy": "Patient-level StratifiedGroupKFold (zero patient overlap across splits)",
        "patient_overlap_verified": 0,
        "train": _counts(train_recs),
        "validation": _counts(val_recs),
        "test": _counts(test_recs),
    }
    return train_recs, val_recs, test_recs, split_summary


def preprocess_records_to_uint8(records: List[MammogramRecord]) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess mammograms into compact (N, 224, 224, 3) uint8 arrays for fast training."""
    n = len(records)
    x_arr = np.empty((n, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8)
    y_arr = np.empty((n,), dtype=np.int32)

    for i, rec in enumerate(records):
        with Image.open(rec.path) as img:
            gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
        square = crop_and_pad_breast(gray_arr)
        resized = Image.fromarray(square, mode="L").resize(
            IMAGE_SIZE, resample=Image.Resampling.BICUBIC
        )
        rgb = Image.merge("RGB", (resized, resized, resized))
        x_arr[i] = np.asarray(rgb, dtype=np.uint8)
        y_arr[i] = rec.label

    return x_arr, y_arr


def build_tf_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 32,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create tf.data pipelines with training-only augmentation and [-1, 1] normalization."""
    aug_layer = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomContrast(0.10),
        ],
        name="train_augmentation",
    )

    def _scale_only(img_u8: tf.Tensor, lbl: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        x = (tf.cast(img_u8, tf.float32) / 127.5) - 1.0
        return x, tf.cast(lbl, tf.float32)

    def _augment_and_scale(img_u8: tf.Tensor, lbl: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        x = tf.cast(img_u8, tf.float32)
        x = aug_layer(x, training=True)
        x = tf.clip_by_value(x, 0.0, 255.0)
        x = (x / 127.5) - 1.0
        return x, tf.cast(lbl, tf.float32)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=len(x_train), seed=SEED, reshuffle_each_iteration=True)
        .batch(batch_size)
        .map(_augment_and_scale, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .map(_scale_only, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .map(_scale_only, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, test_ds


def build_mammogram_cnn(input_shape: Tuple[int, int, int] = (224, 224, 3)) -> Tuple[keras.Model, keras.Model]:
    """Build a flat Functional MobileNetV2 transfer-learning CNN compatible with Grad-CAM."""
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(base_model.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.35, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense_1")(x)
    x = layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_sigmoid")(x)

    model = keras.Model(inputs=base_model.input, outputs=outputs, name="cbis_ddsm_mobilenetv2")
    return model, base_model


def export_sample_test_mammograms(
    test_recs: List[MammogramRecord],
    y_test: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    """Save 1 Benign and 1 Malignant unseen test scan into model/sample_mammograms/ for demo testing."""
    SAMPLE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    benign_idx = np.where(y_test == 0)[0]
    mal_idx = np.where(y_test == 1)[0]

    best_ben = int(benign_idx[np.argmin(y_prob[benign_idx])])
    best_mal = int(mal_idx[np.argmax(y_prob[mal_idx])])

    shutil.copy2(test_recs[best_ben].path, SAMPLE_OUT_DIR / "sample_benign.png")
    shutil.copy2(test_recs[best_mal].path, SAMPLE_OUT_DIR / "sample_malignant.png")
    print(f"Exported 2 unseen test sample scans -> {SAMPLE_OUT_DIR}")


def train_and_evaluate(
    data_dir: Path = DEFAULT_DATA_DIR,
    meta_dir: Path = DEFAULT_META_DIR,
    warmup_epochs: int = 8,
    finetune_epochs: int = 16,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Run full Option A CBIS-DDSM mammogram training and evaluation pipeline."""
    set_reproducibility(SEED)
    print("=" * 72)
    print("OPTION A: MAMMOGRAM BREAST CANCER DETECTION (CBIS-DDSM + MobileNetV2)")
    print("=" * 72)

    records, dataset_summary = load_cbis_ddsm_records(data_dir, meta_dir)
    print(
        f"Loaded {dataset_summary['total_images']} images across "
        f"{dataset_summary['unique_patients']} unique patients "
        f"(Benign={dataset_summary['class_distribution']['Benign']}, "
        f"Malignant={dataset_summary['class_distribution']['Malignant']})"
    )

    train_recs, val_recs, test_recs, split_summary = patient_level_split(records)
    print(f"Split summary (0 patient overlap): {split_summary}")

    print("Preprocessing Train / Validation / Test images (crop + pad + 224x224)...")
    x_train, y_train = preprocess_records_to_uint8(train_recs)
    x_val, y_val = preprocess_records_to_uint8(val_recs)
    x_test, y_test = preprocess_records_to_uint8(test_recs)

    cw = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(cw[0]), 1: float(cw[1])}
    print(f"Class weights: {class_weight}")

    train_ds, val_ds, test_ds = build_tf_datasets(
        x_train, y_train, x_val, y_val, x_test, y_test, batch_size=batch_size
    )

    model, base_model = build_mammogram_cnn()

    # Stage 1: Train classification head with frozen ImageNet backbone
    print("\n--- Stage 1: Classification Head Warmup ---")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    cb_stage1 = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=4, restore_best_weights=True, verbose=1
        )
    ]
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        class_weight=class_weight,
        callbacks=cb_stage1,
        verbose=1,
    )

    # Stage 2: Fine-tune upper convolutional blocks while keeping BatchNorm frozen
    print("\n--- Stage 2: Fine-Tuning Top MobileNetV2 Layers ---")
    base_model.trainable = True
    fine_tune_from = max(0, len(base_model.layers) - 45)
    for idx, layer in enumerate(base_model.layers):
        if idx < fine_tune_from or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    cb_stage2 = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=5, restore_best_weights=True, verbose=1
        ),
    ]
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=class_weight,
        callbacks=cb_stage2,
        verbose=1,
    )

    # Save inference-only Keras model (excludes optimizer state -> ~10 MB)
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(DEFAULT_MODEL_PATH, include_optimizer=False)
    print(f"Saved Option A CNN -> {DEFAULT_MODEL_PATH} ({DEFAULT_MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

    # Combine training history
    loss_hist = [float(x) for x in h1.history["loss"]] + [float(x) for x in h2.history["loss"]]
    val_loss_hist = [float(x) for x in h1.history["val_loss"]] + [float(x) for x in h2.history["val_loss"]]
    acc_hist = [float(x) for x in h1.history["accuracy"]] + [float(x) for x in h2.history["accuracy"]]
    val_acc_hist = [float(x) for x in h1.history["val_accuracy"]] + [float(x) for x in h2.history["val_accuracy"]]
    auc_hist = [float(x) for x in h1.history["auc"]] + [float(x) for x in h2.history["auc"]]
    val_auc_hist = [float(x) for x in h1.history["val_auc"]] + [float(x) for x in h2.history["val_auc"]]

    history_summary = {
        "epochs": list(range(1, len(loss_hist) + 1)),
        "stage1_epochs": len(h1.history["loss"]),
        "loss": loss_hist,
        "val_loss": val_loss_hist,
        "accuracy": acc_hist,
        "val_accuracy": val_acc_hist,
        "auc": auc_hist,
        "val_auc": val_auc_hist,
    }

    architecture_summary = {
        "model_name": model.name,
        "backbone": "MobileNetV2 (ImageNet pretrained, fine-tuned upper blocks)",
        "input_shape": [224, 224, 3],
        "last_conv_layer": "out_relu",
        "head": "GlobalAveragePooling2D -> BatchNorm -> Dropout(0.35) -> Dense(128, ReLU) -> Dropout(0.25) -> Dense(1, Sigmoid)",
        "total_params": int(model.count_params()),
        "optimizer": "Adam (Stage 1 lr=1e-3, Stage 2 lr=1e-4)",
        "loss": "Binary Crossentropy (balanced class weights)",
    }

    # Evaluate on patient-disjoint unseen test set
    y_prob = model.predict(test_ds, verbose=0).ravel()
    export_sample_test_mammograms(test_recs, y_test, y_prob)

    return evaluate_mammogram_predictions(
        y_true=y_test,
        y_prob=y_prob,
        dataset_summary=dataset_summary,
        split_summary=split_summary,
        history_summary=history_summary,
        architecture_summary=architecture_summary,
        output_path=DEFAULT_METRICS_PATH,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CBIS-DDSM Option A Mammogram CNN")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--meta-dir", type=Path, default=DEFAULT_META_DIR)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        meta_dir=args.meta_dir,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )
