"""Grad-CAM visual explanation generator for the Option A Mammogram CNN."""

from __future__ import annotations

from typing import Any, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def compute_gradcam_overlay(
    model: Any,
    batch_tensor: np.ndarray,
    preprocessed_rgb: Image.Image,
    *,
    last_conv_layer_name: str = "out_relu",
    target_malignant: bool = True,
    alpha: float = 0.42,
) -> Tuple[np.ndarray, Image.Image]:
    """Compute a real Grad-CAM heatmap over the last convolutional layer and blend it onto the scan.

    Args:
        model: Loaded flat Functional Keras CNN model.
        batch_tensor: Preprocessed float32 tensor of shape (1, 224, 224, 3).
        preprocessed_rgb: The aligned 224x224 RGB PIL image seen by the model.
        last_conv_layer_name: Convolutional activation layer name (`out_relu` in MobileNetV2).
        target_malignant: If True, differentiate Malignant score; else Benign score (1 - p).
        alpha: Overlay opacity for blending the heatmap onto the mammogram.

    Returns:
        (heatmap_2d, blended_overlay_pil)
    """
    import tensorflow as tf

    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output],
    )

    tensor_in = tf.convert_to_tensor(batch_tensor, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tensor_in, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        score = predictions[:, 0] if target_malignant else (1.0 - predictions[:, 0])

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients were None; verify model layer connectivity.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    heatmap_np = heatmap.numpy().astype(np.float32)

    # Upsample 7x7 heatmap smoothly to 224x224
    hm_uint8 = np.uint8(np.clip(heatmap_np * 255.0, 0, 255))
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8, mode="L").resize(preprocessed_rgb.size, resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Apply Jet colormap and blend cleanly onto the mammogram scan
    cmap = plt.get_cmap("jet")
    colored_rgba = cmap(hm_resized)  # (H, W, 4) in [0, 1]
    colored_rgb = (colored_rgba[:, :, :3] * 255.0).astype(np.float32)
    base_rgb = np.asarray(preprocessed_rgb.convert("RGB"), dtype=np.float32)

    # Weight alpha slightly by heatmap intensity so dark empty borders stay crisp
    weight_map = (alpha * (0.25 + 0.75 * hm_resized))[:, :, None]
    blended = np.clip((1.0 - weight_map) * base_rgb + weight_map * colored_rgb, 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(blended, mode="RGB")
    return hm_resized, overlay_img
