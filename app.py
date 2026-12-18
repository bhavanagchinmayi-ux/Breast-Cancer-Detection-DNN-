"""Unified Streamlit Web Application: Breast Cancer Detection AI (Option A + Option B)."""

from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st

from modules.existing_option_b import render_option_b_suite
from modules.image_prediction import check_option_a_artifacts, load_mammogram_metrics
from modules.option_a_ui import render_medical_disclaimer, render_option_a_page
from utils.predictor import check_artifacts_exist as check_option_b_artifacts
from utils.predictor import load_model_metrics as load_option_b_metrics
from utils.styles import GLOBAL_CSS, render_metric_card


st.set_page_config(
    page_title="Breast Cancer Detection AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def _render_unified_header(
    opt_a_ready: bool,
    opt_a_metrics: Dict[str, Any] | None,
    opt_b_ready: bool,
    opt_b_metrics: Dict[str, Any] | None,
) -> str:
    """Render persistent dual-module Healthcare AI header."""
    a_cls = "active" if opt_a_ready else "error"
    a_dot = "online" if opt_a_ready else "offline"
    a_txt = (
        f"OPTION A · MAMMOGRAM CNN READY (AUC {opt_a_metrics['metrics']['roc_auc']:.3f})"
        if opt_a_ready and opt_a_metrics
        else "OPTION A · MODEL MISSING"
    )

    b_cls = "active" if opt_b_ready else "error"
    b_dot = "online" if opt_b_ready else "offline"
    b_txt = (
        f"OPTION B · CLINICAL DNN READY (ACC {opt_b_metrics['metrics']['accuracy']*100:.2f}%)"
        if opt_b_ready and opt_b_metrics
        else "OPTION B · MODEL MISSING"
    )

    return f"""
    <div class="hero-header">
        <div class="hero-title">BREAST CANCER DETECTION AI</div>
        <div class="hero-subtitle">
            Dual-Module Deep Learning System &mdash; Mammogram Image Detection (Option A) &amp; Clinical Feature Classification (Option B)
        </div>
        <div class="badge-row">
            <span class="hud-badge {a_cls}">
                <span class="status-dot {a_dot}"></span>
                {html.escape(a_txt)}
            </span>
            <span class="hud-badge {b_cls}">
                <span class="status-dot {b_dot}"></span>
                {html.escape(b_txt)}
            </span>
            <span class="hud-badge purple">Grad-CAM Explainability · TensorFlow / Keras</span>
        </div>
    </div>
    """


def _render_home_page(
    opt_a_ready: bool,
    opt_a_metrics: Dict[str, Any] | None,
    opt_b_ready: bool,
    opt_b_metrics: Dict[str, Any] | None,
) -> None:
    """Render the unified Home / Overview dashboard covering Option A and Option B."""
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>Select a Breast Cancer Detection Module</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        if opt_a_ready and opt_a_metrics is not None:
            am = opt_a_metrics["metrics"]
            ads = opt_a_metrics["dataset"]
            asp = opt_a_metrics["split"]
            a_stats_html = f"""
            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.55rem; margin:0.85rem 0;">
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(34,211,238,0.25); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">TEST ACCURACY</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#22d3ee;">{am['accuracy']*100:.2f}%</div>
                </div>
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(34,211,238,0.25); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">ROC-AUC</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#6ee7b7;">{am['roc_auc']:.4f}</div>
                </div>
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(34,211,238,0.25); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">MAMMOGRAMS</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#f8fafc;">{ads['total_images']:,}</div>
                </div>
            </div>
            <div style="font-size:0.82rem; color:#94a3b8;">
                Dataset: CBIS-DDSM ({ads['unique_patients']:,} patients · patient-disjoint test n={asp['test']['total']}) · Backbone: MobileNetV2 + Grad-CAM
            </div>
            """
        else:
            a_stats_html = "<div style='color:#fca5a5; font-size:0.86rem;'>Model not trained yet. Run <code>python -m training.train_mammogram</code>.</div>"

        st.markdown(
            f"""
            <div class="glass-card" style="height:100%;">
                <span class="hud-badge cyan" style="margin-bottom:0.6rem;">OPTION A · COMPUTER VISION</span>
                <h3 style="margin:0.2rem 0 0.4rem 0; color:#f8fafc;">Mammogram Image Detection</h3>
                <p style="color:#cbd5e1; font-size:0.88rem; line-height:1.5; margin-bottom:0.4rem;">
                    Upload a JPG, JPEG, or PNG mammogram scan for automated Benign vs. Malignant classification powered by
                    a fine-tuned MobileNetV2 Convolutional Neural Network with interactive <strong>Grad-CAM</strong> heatmap overlays.
                </p>
                {a_stats_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        if opt_b_ready and opt_b_metrics is not None:
            bm = opt_b_metrics["metrics"]
            bds = opt_b_metrics["dataset"]
            bsp = opt_b_metrics["split"]
            b_stats_html = f"""
            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.55rem; margin:0.85rem 0;">
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(167,139,250,0.28); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">TEST ACCURACY</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#a78bfa;">{bm['accuracy']*100:.2f}%</div>
                </div>
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(167,139,250,0.28); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">ROC-AUC</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#6ee7b7;">{bm['roc_auc']:.4f}</div>
                </div>
                <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(167,139,250,0.28); border-radius:10px; padding:0.55rem;">
                    <div style="font-size:0.7rem; color:#94a3b8;">SAMPLES</div>
                    <div style="font-size:1.25rem; font-weight:700; color:#f8fafc;">{bds['total_samples']:,}</div>
                </div>
            </div>
            <div style="font-size:0.82rem; color:#94a3b8;">
                Dataset: Wisconsin Diagnostic (30 FNA features · test n={bsp['test_samples']}) · Model: 30→64→32→16→1 DNN
            </div>
            """
        else:
            b_stats_html = "<div style='color:#fca5a5; font-size:0.86rem;'>Model artifacts missing. Run <code>python train_model.py</code>.</div>"

        st.markdown(
            f"""
            <div class="glass-card" style="height:100%;">
                <span class="hud-badge purple" style="margin-bottom:0.6rem;">OPTION B · CLINICAL TABULAR DNN</span>
                <h3 style="margin:0.2rem 0 0.4rem 0; color:#f8fafc;">Patient Data Detection (Existing Model)</h3>
                <p style="color:#cbd5e1; font-size:0.88rem; line-height:1.5; margin-bottom:0.4rem;">
                    Enter 30 FNA diagnostic cell-nucleus measurements (Mean, Standard Error, Worst) or load real unseen
                    test profiles to classify Benign vs. Malignant tumors with standardized z-score explanations.
                </p>
                {b_stats_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Quick comparison metrics strip
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>System Capabilities &amp; Evaluation Summary</div>',
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_metric_card(
                "Option A Dataset",
                f"{opt_a_metrics['dataset']['total_images']:,}" if opt_a_metrics else "CBIS-DDSM",
                "Full-Field Mammogram PNGs",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_metric_card(
                "Option A Explainability",
                "Grad-CAM",
                "Spatial Convolutional Heatmap",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_metric_card(
                "Option B Dataset",
                f"{opt_b_metrics['dataset']['total_samples']:,}" if opt_b_metrics else "569",
                "30 Numerical Diagnostic Features",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_metric_card(
                "Classification Classes",
                "2 Classes",
                "0 = Benign · 1 = Malignant",
            ),
            unsafe_allow_html=True,
        )

    # Safe session-only prediction history
    history = st.session_state.get("prediction_history", [])
    if history:
        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title"><span class="section-accent"></span>Current Session Prediction History (Temporary In-Memory)</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
        if st.button("Clear Session History"):
            st.session_state["prediction_history"] = []
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)


def _render_about_page(
    opt_a_metrics: Dict[str, Any] | None,
    opt_b_metrics: Dict[str, Any] | None,
) -> None:
    """Render the About Project, Datasets & Medical Safety Disclaimer page."""
    st.markdown(
        '<div class="section-title"><span class="section-accent"></span>About This Project &amp; Academic Details</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="glass-card" style="line-height:1.65; color:#cbd5e1; font-size:0.92rem; margin-bottom:1rem;">
            <div style="font-size:1.05rem; font-weight:700; color:#f8fafc; margin-bottom:0.4rem;">
                BREAST CANCER DETECTION USING DEEP NEURAL NETWORK
            </div>
            <strong>Student Name:</strong> BHAVANA G CHINMAYI &nbsp;|&nbsp;
            <strong>USN:</strong> 4PS24CI005<br/>
            <strong>Department:</strong> Computer Science and Engineering (AI&amp;ML)<br/>
            <strong>Institution:</strong> P.E.S. College of Engineering, Mandya
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        a_desc = ""
        if opt_a_metrics:
            ads = opt_a_metrics["dataset"]
            am = opt_a_metrics["metrics"]
            a_desc = (
                f"<strong>Images:</strong> {ads['total_images']:,} ({ads['unique_patients']:,} unique patients)<br/>"
                f"<strong>Test Accuracy:</strong> {am['accuracy']*100:.2f}% · <strong>ROC-AUC:</strong> {am['roc_auc']:.4f}"
            )
        st.markdown(
            f"""
            <div class="glass-card" style="line-height:1.6; color:#cbd5e1; font-size:0.88rem;">
                <h4 style="color:#22d3ee; margin-top:0;">Option A · Mammogram Image CNN</h4>
                <p>Uses the <strong>CBIS-DDSM</strong> full-field mammogram dataset split strictly at the patient level
                (zero patient overlap across Train, Validation, and Test). Images undergo foreground breast cropping,
                1:1 padding, 224×224 resizing, and MobileNetV2 transfer learning with <strong>Grad-CAM</strong> visual attribution.</p>
                {a_desc}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        b_desc = ""
        if opt_b_metrics:
            bds = opt_b_metrics["dataset"]
            bm = opt_b_metrics["metrics"]
            b_desc = (
                f"<strong>Samples:</strong> {bds['total_samples']} ({bds['total_features']} features)<br/>"
                f"<strong>Test Accuracy:</strong> {bm['accuracy']*100:.2f}% · <strong>ROC-AUC:</strong> {bm['roc_auc']:.4f}"
            )
        st.markdown(
            f"""
            <div class="glass-card" style="line-height:1.6; color:#cbd5e1; font-size:0.88rem;">
                <h4 style="color:#a78bfa; margin-top:0;">Option B · Tabular Clinical DNN</h4>
                <p>Uses the <strong>Wisconsin Breast Cancer Diagnostic Dataset</strong> (30 FNA measurements across
                Mean, Standard Error, and Worst groups) with a stratified 80:20 split, leakage-free
                <code>StandardScaler</code>, and a <code>30 → 64 → 32 → 16 → 1</code> Dense + Dropout neural network.</p>
                {b_desc}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(render_medical_disclaimer(), unsafe_allow_html=True)


def main() -> None:
    """Application entrypoint."""
    opt_a_ready, _ = check_option_a_artifacts()
    opt_b_ready, _ = check_option_b_artifacts()

    opt_a_metrics = None
    opt_b_metrics = None
    if opt_a_ready:
        try:
            opt_a_metrics = load_mammogram_metrics()
        except Exception:
            opt_a_ready = False
    if opt_b_ready:
        try:
            opt_b_metrics = load_option_b_metrics()
        except Exception:
            opt_b_ready = False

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

        main_nav = st.radio(
            "Select Module",
            [
                "Home · Overview",
                "Option A · Mammogram Image Detection",
                "Option B · Patient Data Detection",
                "About & Medical Disclaimer",
            ],
            label_visibility="collapsed",
        )

        option_b_subpage = None
        if main_nav == "Option B · Patient Data Detection":
            st.markdown(
                "<div style='font-size:0.76rem; color:#94a3b8; font-weight:600; margin:0.5rem 0 0.25rem 0;'>OPTION B SECTIONS</div>",
                unsafe_allow_html=True,
            )
            option_b_subpage = st.radio(
                "Option B Page",
                [
                    "Dashboard",
                    "Breast Cancer Prediction",
                    "Model Performance",
                    "DNN Architecture",
                ],
                label_visibility="collapsed",
            )

        st.markdown("---")

        if opt_a_ready and opt_a_metrics is not None:
            am = opt_a_metrics["metrics"]
            st.markdown(
                f"""
                <div class="student-card" style="margin-bottom:0.65rem; border-color:rgba(34,211,238,0.4);">
                    <div style="color:#67e8f9; font-weight:700; margin-bottom:0.2rem;">● OPTION A READY (CNN)</div>
                    <div>Test Accuracy: <strong>{am['accuracy']*100:.2f}%</strong></div>
                    <div>ROC-AUC: <strong>{am['roc_auc']:.4f}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if opt_b_ready and opt_b_metrics is not None:
            bm = opt_b_metrics["metrics"]
            st.markdown(
                f"""
                <div class="student-card" style="margin-bottom:0.65rem; border-color:rgba(16,185,129,0.4);">
                    <div style="color:#6ee7b7; font-weight:700; margin-bottom:0.2rem;">● OPTION B READY (DNN)</div>
                    <div>Test Accuracy: <strong>{bm['accuracy']*100:.2f}%</strong></div>
                    <div>ROC-AUC: <strong>{bm['roc_auc']:.4f}</strong></div>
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

    st.markdown(
        _render_unified_header(opt_a_ready, opt_a_metrics, opt_b_ready, opt_b_metrics),
        unsafe_allow_html=True,
    )

    if main_nav == "Home · Overview":
        _render_home_page(opt_a_ready, opt_a_metrics, opt_b_ready, opt_b_metrics)
    elif main_nav == "Option A · Mammogram Image Detection":
        render_option_a_page()
    elif main_nav == "Option B · Patient Data Detection":
        render_option_b_suite(subpage=option_b_subpage)
    elif main_nav == "About & Medical Disclaimer":
        _render_about_page(opt_a_metrics, opt_b_metrics)


if __name__ == "__main__":
    main()
