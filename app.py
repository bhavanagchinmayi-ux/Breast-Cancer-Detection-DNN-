"""Main Streamlit Web Application for Breast Cancer Detection using DNN."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.data_loader import (
    ALL_FEATURES,
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    format_feature_title,
)
from utils.predictor import (
    check_artifacts_exist,
    load_dnn_model_and_scaler,
    load_model_metrics,
    load_sample_patients,
    predict_patient,
)
from utils.styles import (
    GLOBAL_CSS,
    render_confidence_gauge_svg,
    render_disclaimer,
    render_header,
    render_metric_card,
)
from utils.visualizations import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_performance_overview,
    plot_roc_curve,
    plot_training_accuracy_curve,
    plot_training_loss_curve,
    render_dnn_architecture_svg,
)


st.set_page_config(
    page_title="Breast Cancer Detection AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def _render_fig(fig: plt.Figure) -> None:
    """Render a Matplotlib figure cleanly and close it to prevent memory buildup."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _init_feature_state(feature_metadata: Dict[str, Dict[str, float]]) -> None:
    """Initialize session state for all 30 diagnostic features if not present."""
    if "feat_vals" not in st.session_state:
        st.session_state["feat_vals"] = {
            feat: float(feature_metadata[feat]["mean"]) for feat in ALL_FEATURES
        }
    if "active_profile" not in st.session_state:
        st.session_state["active_profile"] = "Dataset Baseline (Mean Values)"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    for feat in ALL_FEATURES:
        val = float(st.session_state["feat_vals"][feat])
        meta = feature_metadata[feat]
        s_key = f"slider_{feat}"
        n_key = f"num_{feat}"
        if s_key not in st.session_state:
            st.session_state[s_key] = float(min(max(val, meta["ui_min"]), meta["ui_max"]))
        if n_key not in st.session_state:
            st.session_state[n_key] = val


def _apply_preset(
    values: Dict[str, float],
    feature_metadata: Dict[str, Dict[str, float]],
    profile_name: str,
) -> None:
    """Callback to load a preset (Benign, Malignant, or Reset) into session state."""
    for feat in ALL_FEATURES:
        val = float(values[feat])
        meta = feature_metadata[feat]
        st.session_state["feat_vals"][feat] = val
        st.session_state[f"num_{feat}"] = val
        st.session_state[f"slider_{feat}"] = float(
            min(max(val, meta["ui_min"]), meta["ui_max"])
        )
    st.session_state["active_profile"] = profile_name
    st.session_state["last_prediction"] = None


def _sync_from_slider(feat: str) -> None:
    """Sync canonical value and number_input when slider changes."""
    val = float(st.session_state[f"slider_{feat}"])
    st.session_state["feat_vals"][feat] = val
    st.session_state[f"num_{feat}"] = val
    st.session_state["active_profile"] = "Custom Manual Input"


def _sync_from_number(feat: str, ui_min: float, ui_max: float) -> None:
    """Sync canonical value and slider when number_input changes."""
    val = float(st.session_state[f"num_{feat}"])
    st.session_state["feat_vals"][feat] = val
    st.session_state[f"slider_{feat}"] = float(min(max(val, ui_min), ui_max))
    st.session_state["active_profile"] = "Custom Manual Input"


def render_dashboard_page(metrics_data: Dict[str, Any]) -> None:
    """Render the main AI Medical Analysis Dashboard page."""
    ds = metrics_data["dataset"]
    m = metrics_data["metrics"]
    split = metrics_data["split"]
    arch = metrics_data["architecture"]

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Key Model & Dataset Metrics</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(6)
    kpis = [
        ("Total Samples", f"{ds['total_samples']}", "Wisconsin Diagnostic"),
        ("Total Features", f"{ds['total_features']}", "Mean · SE · Worst"),
        ("Model Accuracy", f"{m['accuracy'] * 100:.2f}%", f"Test Set (n={split['test_samples']})"),
        ("Precision", f"{m['precision'] * 100:.2f}%", "Malignant Positive"),
        ("Recall", f"{m['recall'] * 100:.2f}%", "Sensitivity"),
        ("F1 Score", f"{m['f1_score'] * 100:.2f}%", f"ROC-AUC: {m['roc_auc']:.4f}"),
    ]
    for col, (lbl, val, sub) in zip(cols, kpis):
        with col:
            st.markdown(render_metric_card(lbl, val, sub), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_class_distribution(ds["class_distribution"]))
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_performance_overview(m))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # DNN Architecture Overview Card
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>DNN Architecture Overview</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom:1rem;">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:1rem; margin-bottom:0.7rem;">
                <div>
                    <div style="font-size:0.8rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.06em;">Network Topology</div>
                    <div style="font-size:1.1rem; font-weight:700; color:#f8fafc;">Input (30) → Dense (64, ReLU) → Dropout (0.3) → Dense (32, ReLU) → Dropout (0.2) → Dense (16, ReLU) → Output (1, Sigmoid)</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.8rem; color:#94a3b8;">Trainable Parameters</div>
                    <div style="font-size:1.1rem; font-weight:700; color:#22d3ee;">{arch['trainable_params']:,}</div>
                </div>
            </div>
            <div style="font-size:0.86rem; color:#cbd5e1;">
                Trained for <strong>{m['epochs_trained']} epochs</strong> using <strong>{html.escape(arch['optimizer'])}</strong>,
                <strong>{html.escape(arch['loss'])}</strong>, and <strong>EarlyStopping</strong> on standardized features
                (StandardScaler fit strictly on the 80% training split of {split['train_samples']} samples).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(render_dnn_architecture_svg(), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Project Workflow Visualization
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>End-to-End Machine Learning Workflow</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="glass-card">
            <div class="workflow-grid">
                <div class="workflow-step">
                    <div class="workflow-num">STEP 01</div>
                    <div class="workflow-title">Data Ingestion</div>
                    <div class="workflow-desc">Load 569 samples & 30 features; verify missing values & map 0=Benign, 1=Malignant.</div>
                </div>
                <div class="workflow-step">
                    <div class="workflow-num">STEP 02</div>
                    <div class="workflow-title">Stratified 80:20 Split</div>
                    <div class="workflow-desc">Preserve class ratio across 455 training and 114 unseen test records.</div>
                </div>
                <div class="workflow-step">
                    <div class="workflow-num">STEP 03</div>
                    <div class="workflow-title">StandardScaler</div>
                    <div class="workflow-desc">Fit z-score normalization solely on training set to prevent data leakage.</div>
                </div>
                <div class="workflow-step">
                    <div class="workflow-num">STEP 04</div>
                    <div class="workflow-title">DNN Training</div>
                    <div class="workflow-desc">Train multi-layer ReLU + Dropout network with Adam & EarlyStopping.</div>
                </div>
                <div class="workflow-step">
                    <div class="workflow-num">STEP 05</div>
                    <div class="workflow-title">Unseen Evaluation</div>
                    <div class="workflow-desc">Verify Accuracy, Precision, Recall, F1, Confusion Matrix & ROC-AUC.</div>
                </div>
                <div class="workflow-step">
                    <div class="workflow-num">STEP 06</div>
                    <div class="workflow-title">Live Inference</div>
                    <div class="workflow-desc">Scale 30 user measurements & compute real-time DNN classification.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(render_disclaimer(), unsafe_allow_html=True)


def render_prediction_page(
    model: Any,
    scaler: Any,
    metrics_data: Dict[str, Any],
    sample_patients: Dict[str, Any],
) -> None:
    """Render the interactive 30-feature Breast Cancer Prediction page."""
    feature_metadata = metrics_data["feature_metadata"]
    _init_feature_state(feature_metadata)

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Patient Diagnostic Measurements & Live Prediction</div>',
        unsafe_allow_html=True,
    )

    # Preset Profile & Reset Controls
    default_means = {feat: float(feature_metadata[feat]["mean"]) for feat in ALL_FEATURES}
    benign_sample = sample_patients["benign"]["features"]
    malignant_sample = sample_patients["malignant"]["features"]

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.2, 1.2, 1.1, 1.8])
    with ctrl_col1:
        st.button(
            "Sample Benign Case",
            width="stretch",
            on_click=_apply_preset,
            args=(benign_sample, feature_metadata, "Sample Benign Case (Test Set Prototype)"),
            help="Load an actual Benign patient record from the unseen test set.",
        )
    with ctrl_col2:
        st.button(
            "Sample Malignant Case",
            width="stretch",
            on_click=_apply_preset,
            args=(malignant_sample, feature_metadata, "Sample Malignant Case (Test Set Prototype)"),
            help="Load an actual Malignant patient record from the unseen test set.",
        )
    with ctrl_col3:
        st.button(
            "RESET INPUTS",
            width="stretch",
            on_click=_apply_preset,
            args=(default_means, feature_metadata, "Dataset Baseline (Mean Values)"),
            help="Reset all 30 diagnostic measurements to dataset baseline mean values.",
        )
    with ctrl_col4:
        active_prof = html.escape(st.session_state["active_profile"])
        st.markdown(
            f"""
            <div style="background:rgba(15,23,42,0.72); border:1px solid rgba(56,189,248,0.28);
                        border-radius:10px; padding:0.5rem 0.85rem; font-size:0.82rem;">
                <span style="color:#94a3b8;">Active Profile:</span>
                <strong style="color:#22d3ee;">{active_prof}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # 30 Diagnostic Inputs organized into 3 logical sections
    group_names = list(FEATURE_GROUPS.keys())
    tabs = st.tabs(group_names)

    group_descriptions = {
        "A. Mean Measurements": "Average values of cell nucleus characteristics across the fine needle aspirate (FNA) image (10 features).",
        "B. Standard Error Measurements": "Standard error (variability) of the cell nucleus measurements across the sample (10 features).",
        "C. Worst Measurements": "Mean of the three largest (most severe) values observed for each nuclear feature (10 features).",
    }

    for tab, group_name in zip(tabs, group_names):
        with tab:
            st.markdown(
                f"""
                <div class="feature-group-banner">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.98rem;">{html.escape(group_name)}</div>
                    <div style="color:#cbd5e1; font-size:0.82rem;">{html.escape(group_descriptions[group_name])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            feats = FEATURE_GROUPS[group_name]
            # Render 2 features per row for clean alignment
            for idx in range(0, len(feats), 2):
                row_cols = st.columns(2, gap="large")
                for col_idx, col in enumerate(row_cols):
                    if idx + col_idx >= len(feats):
                        continue
                    feat = feats[idx + col_idx]
                    meta = feature_metadata[feat]
                    decimals = int(meta["decimals"])
                    fmt = f"%.{decimals}f"
                    title = format_feature_title(feat)
                    desc = FEATURE_DESCRIPTIONS.get(feat, "")

                    with col:
                        st.markdown(
                            f"<div style='font-weight:600; font-size:0.88rem; color:#e2e8f0; margin-bottom:0.1rem;'>"
                            f"{html.escape(title)} "
                            f"<span style='color:#64748b; font-size:0.75rem; font-weight:400;'>"
                            f"(range {meta['min']:.{decimals}f} – {meta['max']:.{decimals}f})</span></div>",
                            unsafe_allow_html=True,
                        )
                        s_col, n_col = st.columns([1.65, 1.0])
                        with s_col:
                            st.slider(
                                label=f"{title} slider",
                                min_value=float(meta["ui_min"]),
                                max_value=float(meta["ui_max"]),
                                step=float(meta["step"]),
                                format=fmt,
                                key=f"slider_{feat}",
                                label_visibility="collapsed",
                                help=desc,
                                on_change=_sync_from_slider,
                                args=(feat,),
                            )
                        with n_col:
                            st.number_input(
                                label=f"{title} numeric",
                                min_value=0.0,
                                max_value=float(meta["ui_max"] * 5.0),
                                step=float(meta["step"]),
                                format=fmt,
                                key=f"num_{feat}",
                                label_visibility="collapsed",
                                help=desc,
                                on_change=_sync_from_number,
                                args=(feat, float(meta["ui_min"]), float(meta["ui_max"])),
                            )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Primary Prediction CTA
    analyze_col1, analyze_col2, analyze_col3 = st.columns([1, 2, 1])
    with analyze_col2:
        analyze_clicked = st.button(
            "ANALYZE PATIENT",
            type="primary",
            width="stretch",
        )

    if analyze_clicked:
        try:
            with st.spinner("Standardizing 30 diagnostic inputs and running DNN inference..."):
                result = predict_patient(
                    feature_values=st.session_state["feat_vals"],
                    model=model,
                    scaler=scaler,
                    feature_names=ALL_FEATURES,
                )
                st.session_state["last_prediction"] = result
        except ValueError as err:
            st.error(f"Input Validation Error: {err}")
        except Exception as err:
            st.error(f"Prediction Failed: {err}")

    # Display Prediction Result Card if available
    result = st.session_state.get("last_prediction")
    if result is not None:
        _render_prediction_result(result, feature_metadata)
    else:
        st.markdown(render_disclaimer(), unsafe_allow_html=True)


def _render_prediction_result(
    result: Dict[str, Any],
    feature_metadata: Dict[str, Dict[str, float]],
) -> None:
    """Render the detailed prediction result card, gauge, probability bars, and feature summary."""
    is_mal = bool(result["is_malignant"])
    pred_label = result["prediction"]
    mal_pct = result["malignant_prob"] * 100.0
    ben_pct = result["benign_prob"] * 100.0
    conf_pct = result["confidence_pct"]
    timestamp = result["timestamp"]

    cls_key = "malignant" if is_mal else "benign"
    accent_hex = "#ef4444" if is_mal else "#10b981"
    status_badge = "CANCEROUS · HIGH RISK PATTERN" if is_mal else "NON-CANCEROUS · LOW RISK PATTERN"

    # Build explanation text based on top standardized feature deviations
    top_devs = result["top_deviations"]
    dev_phrases = []
    for item in top_devs[:3]:
        direction = "above" if item["z_score"] >= 0 else "below"
        dev_phrases.append(
            f"{format_feature_title(item['feature'])} ({item['value']:.3f}, {abs(item['z_score']):.2f}σ {direction} training mean)"
        )
    dev_summary = "; ".join(dev_phrases)

    explanation_text = (
        f"The Deep Neural Network evaluated all 30 standardized diagnostic measurements and produced a sigmoid activation "
        f"score of <strong>{result['malignant_prob']:.4f}</strong> for the Malignant class (decision threshold = 0.50). "
        f"Because this score is {'greater than or equal to' if is_mal else 'below'} 0.50, the model classifies the case as "
        f"<strong>{pred_label}</strong> with a model output confidence score of <strong>{conf_pct:.2f}%</strong>. "
        f"The strongest standardized feature deviations relative to the training distribution were: {html.escape(dev_summary)}. "
        f"Note: This score reflects statistical patterns learned by the neural network and is not a clinically validated probability."
    )

    st.markdown(f'<div class="result-card {cls_key}">', unsafe_allow_html=True)

    res_left, res_mid, res_right = st.columns([1.4, 1.5, 1.0])
    with res_left:
        st.markdown(
            f"""
            <span class="result-pill {cls_key}">{status_badge}</span>
            <div class="result-heading" style="color:{accent_hex};">{pred_label}</div>
            <div style="color:#cbd5e1; font-size:0.9rem; margin-bottom:0.6rem;">
                Model Confidence Score: <strong style="color:#f8fafc;">{conf_pct:.2f}%</strong>
            </div>
            <div style="color:#94a3b8; font-size:0.8rem;">
                Prediction Timestamp: <span style="font-family:'JetBrains Mono', monospace; color:#38bdf8;">{html.escape(timestamp)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_mid:
        st.markdown(
            f"""
            <div style="padding-top:0.25rem;">
                <div class="prob-bar-wrap">
                    <div class="prob-bar-header">
                        <span style="color:#6ee7b7;">Benign Probability (Non-Cancerous)</span>
                        <span style="color:#f8fafc; font-family:'JetBrains Mono', monospace;">{ben_pct:.2f}%</span>
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill-benign" style="width:{ben_pct:.2f}%;"></div>
                    </div>
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-header">
                        <span style="color:#fca5a5;">Malignant Probability (Cancerous)</span>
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

    with res_right:
        st.markdown(
            render_confidence_gauge_svg(conf_pct, is_mal),
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div style="margin-top:0.8rem; padding:0.9rem 1rem; background:rgba(15,23,42,0.7);
                    border:1px solid rgba(148,163,184,0.2); border-radius:12px; font-size:0.86rem;
                    color:#e2e8f0; line-height:1.5;">
            <strong style="color:#38bdf8;">Model Output Explanation:</strong> {explanation_text}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Mandatory Academic Disclaimer directly below result
    st.markdown(render_disclaimer(), unsafe_allow_html=True)

    # Entered Feature Summary Table
    with st.expander("Entered Feature Summary (All 30 Diagnostic Measurements)", expanded=False):
        summary_rows: List[Dict[str, Any]] = []
        input_vals = result["input_values"]
        for group_name, feats in FEATURE_GROUPS.items():
            short_group = group_name.split(". ", 1)[-1]
            for feat in feats:
                meta = feature_metadata[feat]
                val = float(input_vals[feat])
                z = (val - meta["mean"]) / max(meta["std"], 1e-9)
                summary_rows.append(
                    {
                        "Group": short_group,
                        "Feature": format_feature_title(feat),
                        "Entered Value": round(val, 5),
                        "Dataset Mean": round(meta["mean"], 5),
                        "Dataset Range": f"{meta['min']:.4g} – {meta['max']:.4g}",
                        "Deviation (z-score)": round(z, 2),
                    }
                )
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, width="stretch", hide_index=True)


def render_performance_page(metrics_data: Dict[str, Any]) -> None:
    """Render the Model Performance & Evaluation Metrics page."""
    m = metrics_data["metrics"]
    split = metrics_data["split"]
    cm_data = metrics_data["confusion_matrix"]
    roc_data = metrics_data["roc_curve"]
    history = metrics_data["training_history"]
    report = metrics_data["classification_report"]

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Unseen Test Set Evaluation Metrics</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(5)
    perf_cards = [
        ("Accuracy", f"{m['accuracy'] * 100:.2f}%", f"{split['test_samples']} unseen samples"),
        ("Precision", f"{m['precision'] * 100:.2f}%", "Positive Predictive Value"),
        ("Recall", f"{m['recall'] * 100:.2f}%", "Malignant Sensitivity"),
        ("F1-Score", f"{m['f1_score'] * 100:.2f}%", "Harmonic Mean"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}", "Area Under ROC Curve"),
    ]
    for col, (lbl, val, sub) in zip(cols, perf_cards):
        with col:
            st.markdown(render_metric_card(lbl, val, sub), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_confusion_matrix(cm_data["matrix"], cm_data["labels"]))
        st.markdown("</div>", unsafe_allow_html=True)

    with row1_c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_roc_curve(roc_data))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_training_accuracy_curve(history))
        st.markdown("</div>", unsafe_allow_html=True)

    with row2_c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        _render_fig(plot_training_loss_curve(history))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Classification Report (Unseen Test Set)</div>',
        unsafe_allow_html=True,
    )
    report_rows: List[Dict[str, Any]] = []
    for label_key in ["Benign", "Malignant", "macro avg", "weighted avg"]:
        if label_key in report:
            entry = report[label_key]
            report_rows.append(
                {
                    "Class / Average": label_key.title() if "avg" in label_key else label_key,
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support": int(entry["support"]),
                }
            )
    report_df = pd.DataFrame(report_rows)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(report_df, width="stretch", hide_index=True)
    st.caption(
        f"Evaluated on stratified 20% hold-out test split ({split['test_samples']} samples: "
        f"{split['test_class_distribution']['Benign']} Benign, {split['test_class_distribution']['Malignant']} Malignant). "
        f"EarlyStopping concluded training at epoch {m['epochs_trained']}."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_architecture_page(metrics_data: Dict[str, Any]) -> None:
    """Render the DNN Architecture visualization and layer breakdown page."""
    arch = metrics_data["architecture"]

    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Deep Neural Network Topology</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(render_dnn_architecture_svg(), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Hyperparameters & Config Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(render_metric_card("Input Dimension", "30", "Standardized Features"), unsafe_allow_html=True)
    with c2:
        st.markdown(render_metric_card("Total Parameters", f"{arch['total_params']:,}", "100% Trainable"), unsafe_allow_html=True)
    with c3:
        st.markdown(render_metric_card("Optimizer", "Adam", "Learning Rate = 0.001"), unsafe_allow_html=True)
    with c4:
        st.markdown(render_metric_card("Loss Function", "Binary Crossentropy", "EarlyStopping Patience=15"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Layer-by-layer specification table
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Layer-by-Layer Specification</div>',
        unsafe_allow_html=True,
    )
    layer_rows = []
    for layer in arch["layers"]:
        layer_rows.append(
            {
                "Layer Name": layer["name"],
                "Layer Type": layer["type"],
                "Output Units": layer["units"],
                "Activation": layer["activation"],
                "Dropout Rate": f"{layer['dropout_rate']:.2f}" if layer["dropout_rate"] is not None else "—",
                "Parameters": f"{layer['params']:,}",
                "Functional Role": layer["description"],
            }
        )
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(layer_rows), width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Forward Propagation Explanation
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>How Data Flows Through the Network</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="glass-card" style="line-height:1.65; color:#cbd5e1; font-size:0.92rem;">
            <ol style="margin:0; padding-left:1.25rem;">
                <li><strong style="color:#22d3ee;">Feature Standardization (Input Layer):</strong>
                    All 30 numerical diagnostic features (10 Mean, 10 Standard Error, 10 Worst) are transformed using the saved
                    <code>StandardScaler</code> (fit exclusively on the training set) into zero-mean, unit-variance z-scores so large-scale
                    features like <em>Area</em> do not dominate small-scale features like <em>Smoothness</em>.</li>
                <li><strong style="color:#3b82f6;">Hierarchical Feature Extraction (Dense + ReLU Layers):</strong>
                    The 30-dimensional vector passes through three fully connected hidden layers with <strong>64 → 32 → 16 neurons</strong>.
                    Each layer applies a linear projection followed by <strong>ReLU</strong> (<code>max(0, x)</code>), enabling the network to capture
                    non-linear relationships between nuclear size, texture, concavity, and irregularity.</li>
                <li><strong style="color:#a78bfa;">Regularization (Dropout Layers):</strong>
                    Dropout layers (<strong>30%</strong> after Dense 1 and <strong>20%</strong> after Dense 2) randomly deactivate neurons during
                    training, reducing co-adaptation and preventing overfitting on the 569-sample medical dataset.</li>
                <li><strong style="color:#10b981;">Binary Classification Output (Sigmoid Layer):</strong>
                    The final 1-neuron output layer uses a <strong>Sigmoid</strong> activation function <code>σ(z) = 1 / (1 + e⁻ᶻ)</code>,
                    mapping the network output strictly into <code>[0, 1]</code> as the Malignant class score. Scores ≥ 0.50 are classified
                    as <strong>MALIGNANT</strong>, while scores &lt; 0.50 are classified as <strong>BENIGN</strong>.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entrypoint."""
    artifacts_ready, missing_files = check_artifacts_exist()

    model = None
    scaler = None
    metrics_data: Dict[str, Any] | None = None
    sample_patients: Dict[str, Any] | None = None
    load_error: str | None = None

    if artifacts_ready:
        try:
            model, scaler = load_dnn_model_and_scaler()
            metrics_data = load_model_metrics()
            sample_patients = load_sample_patients()
        except Exception as exc:
            load_error = str(exc)
            artifacts_ready = False

    # Sidebar Navigation & Academic Profile
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding:0.4rem 0 0.8rem 0;">
                <div style="font-family:'Space Grotesk', sans-serif; font-size:1.15rem; font-weight:700;
                            background:linear-gradient(90deg,#22d3ee,#a78bfa);
                            -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                    NAVIGATION
                </div>
                <div style="font-size:0.74rem; color:#94a3b8;">AI Medical Analysis Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Select Module",
            [
                "Dashboard",
                "Breast Cancer Prediction",
                "Model Performance",
                "DNN Architecture",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        if artifacts_ready and metrics_data is not None:
            m = metrics_data["metrics"]
            st.markdown(
                f"""
                <div class="student-card" style="margin-bottom:0.85rem; border-color:rgba(16,185,129,0.4);">
                    <div style="color:#6ee7b7; font-weight:700; margin-bottom:0.25rem;">● MODEL READY</div>
                    <div>Test Accuracy: <strong>{m['accuracy']*100:.2f}%</strong></div>
                    <div>ROC-AUC: <strong>{m['roc_auc']:.4f}</strong></div>
                    <div>Epochs Trained: <strong>{m['epochs_trained']}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="student-card">
                <div style="font-weight:700; color:#f8fafc; margin-bottom:0.35rem; font-size:0.82rem;">
                    ACADEMIC PROJECT DETAILS
                </div>
                <div><strong>Student:</strong> BHAVANA G CHINMAYI</div>
                <div><strong>USN:</strong> 4PS24CI005</div>
                <div><strong>Dept:</strong> CSE (AI&amp;ML)</div>
                <div><strong>College:</strong> P.E.S. College of Engineering, Mandya</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    dataset_info = metrics_data["dataset"] if metrics_data else None
    st.markdown(render_header(artifacts_ready, dataset_info), unsafe_allow_html=True)

    if not artifacts_ready:
        st.error("Trained model artifacts are missing or failed to load.")
        if missing_files:
            st.markdown(
                "Missing files:\n" + "\n".join(f"- `{item}`" for item in missing_files)
            )
        if load_error:
            st.code(load_error, language="text")
        st.info(
            "Run the training pipeline first to generate the DNN model, StandardScaler, and evaluation metrics:\n\n"
            "```bash\npython train_model.py\n```"
        )
        return

    assert metrics_data is not None and sample_patients is not None

    if page == "Dashboard":
        render_dashboard_page(metrics_data)
    elif page == "Breast Cancer Prediction":
        render_prediction_page(model, scaler, metrics_data, sample_patients)
    elif page == "Model Performance":
        render_performance_page(metrics_data)
    elif page == "DNN Architecture":
        render_architecture_page(metrics_data)


if __name__ == "__main__":
    main()
