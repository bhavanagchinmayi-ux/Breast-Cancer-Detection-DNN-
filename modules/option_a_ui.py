"""Interactive Streamlit UI for Option A: Mammogram Image-Based Detection (CNN + Grad-CAM)."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from modules.gradcam import compute_gradcam_overlay
from modules.image_prediction import (
    SAMPLE_MAMMOGRAM_DIR,
    check_option_a_artifacts,
    load_mammogram_metrics,
    load_mammogram_model,
    predict_mammogram,
)
from modules.image_preprocessing import ALLOWED_EXTENSIONS, load_uploaded_mammogram
from utils.styles import (
    render_confidence_gauge_svg,
    render_metric_card,
)
from utils.visualizations import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_accuracy_curve,
    plot_training_loss_curve,
)


def render_medical_disclaimer() -> str:
    """Return the prominent medical safety disclaimer HTML block."""
    return """
    <div class="disclaimer-box">
        <strong>Medical Safety Disclaimer:</strong> This application is an academic AIML/DL research prototype and is
        <strong>not</strong> a medical diagnostic system. Its predictions and Grad-CAM heatmaps must <strong>not</strong> be
        used to diagnose, exclude, or guide treatment of breast cancer. Clinical evaluation by qualified medical
        professionals is required. Model confidence scores reflect neural network outputs, not clinically validated probabilities.
    </div>
    """


def _render_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _load_sample_mammogram(sample_filename: str, label_name: str) -> None:
    sample_path = SAMPLE_MAMMOGRAM_DIR / sample_filename
    if sample_path.exists():
        st.session_state["opt_a_source_bytes"] = sample_path.read_bytes()
        st.session_state["opt_a_source_name"] = f"CBIS-DDSM Unseen Test Sample ({label_name})"
        st.session_state["opt_a_result"] = None
        st.session_state["opt_a_last_upload_name"] = None
        st.session_state["opt_a_uploader_key"] = st.session_state.get("opt_a_uploader_key", 0) + 1


def _clear_mammogram_input() -> None:
    st.session_state["opt_a_source_bytes"] = None
    st.session_state["opt_a_source_name"] = None
    st.session_state["opt_a_result"] = None
    st.session_state["opt_a_last_upload_name"] = None
    st.session_state["opt_a_uploader_key"] = st.session_state.get("opt_a_uploader_key", 0) + 1


def render_option_a_page() -> None:
    """Render Option A: Mammogram Image Detection (CNN + Grad-CAM + Evaluation)."""
    ready, missing = check_option_a_artifacts()
    if not ready:
        st.error("Option A trained mammogram model artifacts are missing.")
        if missing:
            st.markdown("Missing files:\n" + "\n".join(f"- `{p}`" for p in missing))
        st.info(
            "Train the Option A model locally using the CBIS-DDSM dataset:\n\n"
            "```bash\npython -m training.train_mammogram\n```"
        )
        st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)
        return

    try:
        model = load_mammogram_model()
        metrics_data = load_mammogram_metrics()
    except Exception as exc:
        st.error(f"Failed to load Option A mammogram CNN: {exc}")
        st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)
        return

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Option A · Mammogram Image-Based Breast Cancer Detection (Deep Learning)</div>',
        unsafe_allow_html=True,
    )

    tab_predict, tab_eval = st.tabs([
        "Mammogram Upload & Grad-CAM Analysis",
        "Option A Dataset, Performance & CNN Architecture",
    ])

    with tab_predict:
        _render_option_a_prediction_tab(model)

    with tab_eval:
        _render_option_a_evaluation_tab(metrics_data)


def _render_option_a_prediction_tab(model: Any) -> None:
    if "opt_a_source_bytes" not in st.session_state:
        st.session_state["opt_a_source_bytes"] = None
    if "opt_a_source_name" not in st.session_state:
        st.session_state["opt_a_source_name"] = None
    if "opt_a_result" not in st.session_state:
        st.session_state["opt_a_result"] = None
    if "opt_a_uploader_key" not in st.session_state:
        st.session_state["opt_a_uploader_key"] = 0

    st.markdown(
        """
        <div class="feature-group-banner">
            <div style="font-weight:700; color:#f8fafc; font-size:0.98rem;">
                Upload a Mammogram Image (JPG / JPEG / PNG) or Select a Sample Case
            </div>
            <div style="color:#cbd5e1; font-size:0.82rem;">
                Images are validated, cropped around breast tissue, padded to 1:1, resized to 224×224, normalized to [-1, 1],
                and evaluated by the fine-tuned MobileNetV2 CNN with Grad-CAM visual attribution.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_benign_path = SAMPLE_MAMMOGRAM_DIR / "sample_benign.png"
    sample_mal_path = SAMPLE_MAMMOGRAM_DIR / "sample_malignant.png"
    sample_benign_exists = sample_benign_path.exists()
    sample_mal_exists = sample_mal_path.exists()

    up_col, sample_col = st.columns([1.35, 1.15], gap="medium")
    with up_col:
        uploaded_file = st.file_uploader(
            "Choose a mammogram scan (JPG, JPEG, or PNG)",
            type=list(ALLOWED_EXTENSIONS),
            key=f"opt_a_uploader_{st.session_state['opt_a_uploader_key']}",
        )

    with sample_col:
        st.markdown(
            """
            <div style="font-size:0.82rem; font-weight:700; color:#22d3ee; margin-bottom:0.35rem; letter-spacing:0.04em;">
                QUICK SAMPLE MAMMOGRAM INPUTS (UNSEEN TEST SET)
            </div>
            """,
            unsafe_allow_html=True,
        )
        sb1, sb2, sb3 = st.columns([1.15, 1.15, 0.85])
        with sb1:
            if sample_benign_exists:
                st.button(
                    "Sample Benign Case",
                    width="stretch",
                    on_click=_load_sample_mammogram,
                    args=("sample_benign.png", "Benign"),
                    help="Load a real Benign mammogram from the unseen patient-disjoint CBIS-DDSM test split.",
                )
        with sb2:
            if sample_mal_exists:
                st.button(
                    "Sample Malignant Case",
                    width="stretch",
                    on_click=_load_sample_mammogram,
                    args=("sample_malignant.png", "Malignant"),
                    help="Load a real Malignant mammogram from the unseen patient-disjoint CBIS-DDSM test split.",
                )
        with sb3:
            st.button(
                "RESET",
                width="stretch",
                on_click=_clear_mammogram_input,
                help="Clear the selected or uploaded mammogram image.",
            )

        if sample_benign_exists or sample_mal_exists:
            dl1, dl2 = st.columns(2)
            with dl1:
                if sample_benign_exists:
                    st.download_button(
                        "Download Benign PNG",
                        data=sample_benign_path.read_bytes(),
                        file_name="sample_benign_mammogram.png",
                        mime="image/png",
                        width="stretch",
                    )
            with dl2:
                if sample_mal_exists:
                    st.download_button(
                        "Download Malignant PNG",
                        data=sample_mal_path.read_bytes(),
                        file_name="sample_malignant_mammogram.png",
                        mime="image/png",
                        width="stretch",
                    )

    # Prioritize fresh file upload if present
    active_bytes = None
    active_name = None
    if uploaded_file is not None:
        active_bytes = uploaded_file.getvalue()
        active_name = uploaded_file.name
        if st.session_state.get("opt_a_last_upload_name") != active_name:
            st.session_state["opt_a_result"] = None
            st.session_state["opt_a_last_upload_name"] = active_name
    elif st.session_state.get("opt_a_source_bytes") is not None:
        active_bytes = st.session_state["opt_a_source_bytes"]
        active_name = st.session_state["opt_a_source_name"]

    if active_bytes is None:
        st.info("Upload a JPG/JPEG/PNG mammogram scan above or load an unseen CBIS-DDSM test sample to run inference.")
        st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)
        return

    pil_img, is_valid, err_msg, warnings = load_uploaded_mammogram(active_bytes)
    if not is_valid or pil_img is None:
        st.error(err_msg or "Invalid image file.")
        st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)
        return

    for w in warnings:
        st.warning(w)

    prev_c1, prev_c2 = st.columns([1.15, 1.35])
    with prev_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(
            pil_img,
            caption=f"Uploaded Scan: {active_name} ({pil_img.size[0]}×{pil_img.size[1]} px, mode={pil_img.mode})",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with prev_c2:
        st.markdown(
            f"""
            <div class="glass-card" style="height:100%;">
                <div style="font-weight:700; color:#22d3ee; font-size:0.95rem; margin-bottom:0.5rem;">
                    PREPROCESSING &amp; VALIDATION SUMMARY
                </div>
                <ul style="color:#cbd5e1; font-size:0.86rem; line-height:1.65; margin:0; padding-left:1.2rem;">
                    <li><strong>Source File:</strong> {html.escape(str(active_name))}</li>
                    <li><strong>Original Resolution:</strong> {pil_img.size[0]} × {pil_img.size[1]} pixels</li>
                    <li><strong>Color Mode:</strong> {html.escape(pil_img.mode)} → Grayscale → 3-Channel RGB</li>
                    <li><strong>Pipeline:</strong> Foreground crop → 1:1 square pad → 224×224 BICUBIC resize → [-1, 1] normalization</li>
                    <li><strong>Validation Check:</strong> {'Passed (radiology-like grayscale profile)' if not warnings else 'Passed with non-mammogram visual warnings (review warnings above)'}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        predict_clicked = st.button("PREDICT MAMMOGRAM", type="primary", width="stretch")

    if predict_clicked:
        try:
            with st.spinner("Running preprocessing, MobileNetV2 inference, and Grad-CAM computation..."):
                result, batch_tensor, preprocessed_rgb = predict_mammogram(pil_img, model)
                _, overlay_img = compute_gradcam_overlay(
                    model=model,
                    batch_tensor=batch_tensor,
                    preprocessed_rgb=preprocessed_rgb,
                    last_conv_layer_name="out_relu",
                    target_malignant=result["is_malignant"],
                )
                result["source_name"] = active_name
                result["has_warnings"] = len(warnings) > 0
                st.session_state["opt_a_result"] = {
                    "result": result,
                    "preprocessed_rgb": preprocessed_rgb,
                    "gradcam_overlay": overlay_img,
                }
                # Safely append to in-memory session history
                hist = st.session_state.setdefault("prediction_history", [])
                hist.insert(
                    0,
                    {
                        "Timestamp": result["timestamp"],
                        "Module": "Option A (Mammogram CNN)",
                        "Input": str(active_name),
                        "Prediction": result["prediction"],
                        "Benign Prob": f"{result['benign_prob']*100:.2f}%",
                        "Malignant Prob": f"{result['malignant_prob']*100:.2f}%",
                    },
                )
                del hist[25:]
        except Exception as exc:
            st.error(f"Option A inference or Grad-CAM failed: {exc}")

    stored = st.session_state.get("opt_a_result")
    if stored is not None:
        _render_option_a_result(
            stored["result"],
            stored["preprocessed_rgb"],
            stored["gradcam_overlay"],
        )
    else:
        st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)


def _render_option_a_result(
    result: Dict[str, Any],
    preprocessed_rgb: Image.Image,
    gradcam_overlay: Image.Image,
) -> None:
    is_mal = bool(result["is_malignant"])
    pred_label = result["prediction"]
    ben_pct = result["benign_prob"] * 100.0
    mal_pct = result["malignant_prob"] * 100.0
    conf_pct = result["confidence_pct"]
    cls_key = "malignant" if is_mal else "benign"
    accent_hex = "#ef4444" if is_mal else "#10b981"
    status_badge = "MALIGNANT PATTERN DETECTED" if is_mal else "BENIGN PATTERN DETECTED"

    warning_note = (
        " <strong>Caution:</strong> Visual validation flagged that this image may not be a standard grayscale mammogram; interpret accordingly."
        if result.get("has_warnings")
        else ""
    )

    st.markdown(f'<div class="result-card {cls_key}">', unsafe_allow_html=True)
    c_left, c_mid, c_right = st.columns([1.35, 1.5, 1.0])
    with c_left:
        st.markdown(
            f"""
            <span class="result-pill {cls_key}">{status_badge}</span>
            <div class="result-heading" style="color:{accent_hex};">{pred_label}</div>
            <div style="color:#cbd5e1; font-size:0.9rem; margin-bottom:0.5rem;">
                Model Output Confidence: <strong style="color:#f8fafc;">{conf_pct:.2f}%</strong>
            </div>
            <div style="color:#94a3b8; font-size:0.8rem;">
                Timestamp: <span style="font-family:'JetBrains Mono', monospace; color:#38bdf8;">{html.escape(result['timestamp'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_mid:
        st.markdown(
            f"""
            <div style="padding-top:0.25rem;">
                <div class="prob-bar-wrap">
                    <div class="prob-bar-header">
                        <span style="color:#6ee7b7;">Benign Probability</span>
                        <span style="color:#f8fafc; font-family:'JetBrains Mono', monospace;">{ben_pct:.2f}%</span>
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill-benign" style="width:{ben_pct:.2f}%;"></div>
                    </div>
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-header">
                        <span style="color:#fca5a5;">Malignant Probability</span>
                        <span style="color:#f8fafc; font-family:'JetBrains Mono', monospace;">{mal_pct:.2f}%</span>
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill-malignant" style="width:{mal_pct:.2f}%;"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(render_confidence_gauge_svg(conf_pct, is_mal), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div style="margin-top:0.8rem; padding:0.9rem 1rem; background:rgba(15,23,42,0.7);
                    border:1px solid rgba(148,163,184,0.2); border-radius:12px; font-size:0.86rem;
                    color:#e2e8f0; line-height:1.5;">
            <strong style="color:#38bdf8;">CNN &amp; Grad-CAM Explanation:</strong>
            The CBIS-DDSM fine-tuned MobileNetV2 network processed the 224×224 standardized mammogram and produced a sigmoid
            score of <strong>{result['malignant_prob']:.4f}</strong> (threshold = 0.50), classifying the scan as
            <strong>{pred_label}</strong>. The Grad-CAM heatmap highlights (in warm red/yellow tones) the spatial regions in
            the final convolutional feature map (<code>out_relu</code>) that contributed most strongly toward the predicted
            <strong>{pred_label}</strong> class. This output is an academic model score, not a clinically validated probability.{warning_note}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Preprocessed Input vs. Grad-CAM Activation Heatmap</div>',
        unsafe_allow_html=True,
    )
    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(preprocessed_rgb, caption="Preprocessed Model Input (224×224 Cropped & Padded)", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    with g2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(gradcam_overlay, caption=f"Grad-CAM Overlay (Regions Driving {pred_label} Decision)", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)


def _render_option_a_evaluation_tab(metrics_data: Dict[str, Any]) -> None:
    ds = metrics_data["dataset"]
    sp = metrics_data["split"]
    m = metrics_data["metrics"]
    arch = metrics_data["architecture"]
    cm_data = metrics_data["confusion_matrix"]
    roc_data = metrics_data["roc_curve"]
    hist = metrics_data["training_history"]
    rep = metrics_data["classification_report"]

    cols = st.columns(6)
    kpis = [
        ("Total Scans", f"{ds['total_images']:,}", f"{ds['unique_patients']:,} Unique Patients"),
        ("Test Accuracy", f"{m['accuracy']*100:.2f}%", f"Test Set (n={sp['test']['total']})"),
        ("Precision", f"{m['precision']*100:.2f}%", "Malignant Positive"),
        ("Recall", f"{m['recall']*100:.2f}%", "Malignant Sensitivity"),
        ("F1-Score", f"{m['f1_score']*100:.2f}%", "Harmonic Mean"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}", "Patient-Disjoint Test"),
    ]
    for col, (lbl, val, sub) in zip(cols, kpis):
        with col:
            st.markdown(render_metric_card(lbl, val, sub), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_confusion_matrix(cm_data["matrix"], cm_data["labels"]))
        st.markdown("</div>", unsafe_allow_html=True)
    with r1c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_roc_curve(roc_data))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_training_accuracy_curve(hist))
        st.markdown("</div>", unsafe_allow_html=True)
    with r2c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_training_loss_curve(hist))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom:1rem; line-height:1.6; color:#cbd5e1; font-size:0.9rem;">
            <strong style="color:#22d3ee;">CBIS-DDSM Patient-Disjoint Split &amp; CNN Architecture</strong><br/>
            &bull; <strong>Dataset:</strong> {html.escape(ds['dataset_name'])}<br/>
            &bull; <strong>Patient-Level Split (Overlap = {sp['patient_overlap_verified']}):</strong>
              Train = {sp['train']['total']} scans ({sp['train']['patients']} patients) ·
              Validation = {sp['validation']['total']} scans ({sp['validation']['patients']} patients) ·
              Test = {sp['test']['total']} scans ({sp['test']['patients']} patients)<br/>
            &bull; <strong>Backbone &amp; Head:</strong> {html.escape(arch['backbone'])} → {html.escape(arch['head'])} ({arch['total_params']:,} params)
        </div>
        """,
        unsafe_allow_html=True,
    )

    rep_rows: List[Dict[str, Any]] = []
    for k in ["Benign", "Malignant", "macro avg", "weighted avg"]:
        if k in rep:
            e = rep[k]
            rep_rows.append(
                {
                    "Class / Average": k.title() if "avg" in k else k,
                    "Precision": round(float(e["precision"]), 4),
                    "Recall": round(float(e["recall"]), 4),
                    "F1-Score": round(float(e["f1-score"]), 4),
                    "Support": int(e["support"]),
                }
            )
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)
