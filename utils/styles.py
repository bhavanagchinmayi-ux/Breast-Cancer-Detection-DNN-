"""Custom CSS and HTML component builders for the AI Medical Dashboard UI."""

from __future__ import annotations

import html
from typing import Any, Dict


GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg-primary: #050814;
    --bg-secondary: #0b1120;
    --card-bg: rgba(15, 23, 42, 0.68);
    --card-border: rgba(56, 189, 248, 0.22);
    --cyan: #22d3ee;
    --blue: #3b82f6;
    --purple: #8b5cf6;
    --green: #10b981;
    --red: #ef4444;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
}

@keyframes fadeSlideUp {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pulseGlow {
    0%, 100% {
        box-shadow: 0 0 10px rgba(34, 211, 238, 0.35);
    }
    50% {
        box-shadow: 0 0 22px rgba(139, 92, 246, 0.55);
    }
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(59, 130, 246, 0.16), transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(139, 92, 246, 0.16), transparent 40%),
        radial-gradient(circle at 50% 95%, rgba(6, 182, 212, 0.10), transparent 45%),
        linear-gradient(180deg, #040711 0%, #090f1f 55%, #050814 100%);
    background-attachment: fixed;
}

/* Main container spacing */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 13, 28, 0.96) 0%, rgba(12, 18, 38, 0.98) 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.18);
}

[data-testid="stSidebar"] .stRadio > div {
    gap: 0.45rem;
}

[data-testid="stSidebar"] .stRadio label {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 10px;
    padding: 0.6rem 0.85rem;
    transition: all 0.2s ease;
    width: 100%;
}

[data-testid="stSidebar"] .stRadio label:hover {
    border-color: rgba(34, 211, 238, 0.5);
    background: rgba(30, 41, 59, 0.75);
}

/* Headings */
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.02em;
}

/* Glassmorphism Cards */
.glass-card {
    background: var(--card-bg);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    animation: fadeSlideUp 0.4s ease-out;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.glass-card:hover {
    border-color: rgba(34, 211, 238, 0.45);
}

/* Header Banner */
.hero-header {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(30, 27, 75, 0.72) 55%, rgba(12, 74, 110, 0.62) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(34, 211, 238, 0.32);
    border-radius: 18px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    animation: fadeSlideUp 0.35s ease-out;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 0.02em;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 0.98rem;
    margin-top: 0.25rem;
    margin-bottom: 0.95rem;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    align-items: center;
}

.hud-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.3);
    color: #e2e8f0;
}

.hud-badge.cyan {
    border-color: rgba(34, 211, 238, 0.5);
    color: #67e8f9;
}

.hud-badge.purple {
    border-color: rgba(167, 139, 250, 0.5);
    color: #ddd6fe;
}

.hud-badge.active {
    border-color: rgba(16, 185, 129, 0.55);
    color: #6ee7b7;
}

.hud-badge.error {
    border-color: rgba(239, 68, 68, 0.6);
    color: #fca5a5;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

.status-dot.online {
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
}

.status-dot.offline {
    background: #ef4444;
    box-shadow: 0 0 8px #ef4444;
}

/* Metric KPI Cards */
.metric-card {
    background: linear-gradient(155deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.55));
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    animation: fadeSlideUp 0.4s ease-out;
}

.metric-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #06b6d4, #3b82f6, #8b5cf6);
}

.metric-card:hover {
    transform: translateY(-2px);
    border-color: rgba(34, 211, 238, 0.5);
    box-shadow: 0 8px 24px rgba(6, 182, 212, 0.14);
}

.metric-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    font-weight: 600;
}

.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.72rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.25rem 0 0.15rem 0;
}

.metric-sub {
    font-size: 0.76rem;
    color: #38bdf8;
}

/* Section title */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0.2rem 0 0.8rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.section-accent {
    width: 4px;
    height: 18px;
    border-radius: 4px;
    background: linear-gradient(180deg, #22d3ee, #8b5cf6);
    display: inline-block;
}

/* Workflow Steps */
.workflow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
    margin-top: 0.6rem;
}

.workflow-step {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 12px;
    padding: 0.85rem 0.9rem;
    text-align: center;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.workflow-step:hover {
    border-color: rgba(34, 211, 238, 0.55);
    transform: translateY(-2px);
}

.workflow-num {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: #22d3ee;
    background: rgba(34, 211, 238, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.3);
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
}

.workflow-title {
    font-weight: 600;
    font-size: 0.88rem;
    color: #f1f5f9;
    margin-bottom: 0.2rem;
}

.workflow-desc {
    font-size: 0.75rem;
    color: #94a3b8;
    line-height: 1.35;
}

/* Result Card */
.result-card {
    border-radius: 18px;
    padding: 1.5rem;
    backdrop-filter: blur(16px);
    animation: fadeSlideUp 0.4s ease-out;
    margin-top: 1rem;
    margin-bottom: 1rem;
}

.result-card.benign {
    background: linear-gradient(145deg, rgba(6, 78, 59, 0.45), rgba(15, 23, 42, 0.88));
    border: 1.5px solid rgba(16, 185, 129, 0.6);
    box-shadow: 0 12px 36px rgba(16, 185, 129, 0.16);
}

.result-card.malignant {
    background: linear-gradient(145deg, rgba(127, 29, 29, 0.48), rgba(15, 23, 42, 0.88));
    border: 1.5px solid rgba(239, 68, 68, 0.65);
    box-shadow: 0 12px 36px rgba(239, 68, 68, 0.18);
}

.result-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.result-pill.benign {
    background: rgba(16, 185, 129, 0.2);
    border: 1px solid rgba(16, 185, 129, 0.6);
    color: #6ee7b7;
}

.result-pill.malignant {
    background: rgba(239, 68, 68, 0.22);
    border: 1px solid rgba(239, 68, 68, 0.65);
    color: #fca5a5;
}

.result-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.1rem;
    font-weight: 700;
    margin: 0.45rem 0 0.2rem 0;
}

/* Probability Bar */
.prob-bar-wrap {
    margin: 0.7rem 0;
}

.prob-bar-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
}

.prob-bar-track {
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.2);
    overflow: hidden;
}

.prob-bar-fill-benign {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #059669, #34d399);
    transition: width 0.6s ease;
}

.prob-bar-fill-malignant {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #dc2626, #fb7185);
    transition: width 0.6s ease;
}

/* Disclaimer box */
.disclaimer-box {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.42);
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    color: #fde68a;
    font-size: 0.86rem;
    line-height: 1.45;
    margin-top: 0.9rem;
}

/* Feature input container */
.feature-group-banner {
    background: linear-gradient(90deg, rgba(59, 130, 246, 0.16), rgba(139, 92, 246, 0.12));
    border: 1px solid rgba(56, 189, 248, 0.26);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.9rem;
}

/* Streamlit Buttons */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 50%, #8b5cf6 100%) !important;
    border: none !important;
    color: #ffffff !important;
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.35);
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 26px rgba(34, 211, 238, 0.45);
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(15, 23, 42, 0.6);
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(56, 189, 248, 0.18);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    color: #94a3b8;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.32), rgba(139, 92, 246, 0.32)) !important;
    color: #f8fafc !important;
}

/* Student footer card in sidebar */
.student-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 12px;
    padding: 0.9rem;
    font-size: 0.78rem;
    line-height: 1.5;
    color: #cbd5e1;
}

.student-card strong {
    color: #38bdf8;
}
</style>
"""


def render_header(model_loaded: bool, dataset_info: Dict[str, Any] | None = None) -> str:
    """Build HTML for the persistent AI medical analysis header."""
    samples = dataset_info.get("total_samples", 569) if dataset_info else 569
    features = dataset_info.get("total_features", 30) if dataset_info else 30

    if model_loaded:
        status_cls = "active"
        dot_cls = "online"
        status_text = "MODEL ACTIVE · READY FOR INFERENCE"
    else:
        status_cls = "error"
        dot_cls = "offline"
        status_text = "MODEL OFFLINE · RUN train_model.py"

    return f"""
    <div class="hero-header">
        <div class="hero-title">BREAST CANCER DETECTION AI</div>
        <div class="hero-subtitle">Deep Learning Powered Breast Tumor Classification System</div>
        <div class="badge-row">
            <span class="hud-badge purple">DNN Architecture: 30 → 64 → 32 → 16 → 1 (Sigmoid)</span>
            <span class="hud-badge cyan">Dataset: Wisconsin Diagnostic ({samples} Samples · {features} Features)</span>
            <span class="hud-badge {status_cls}">
                <span class="status-dot {dot_cls}"></span>
                {html.escape(status_text)}
            </span>
        </div>
    </div>
    """


def render_metric_card(label: str, value: str, subtitle: str) -> str:
    """Render a styled glassmorphism KPI metric card."""
    return f"""
    <div class="metric-card">
        <div class="metric-label">{html.escape(label)}</div>
        <div class="metric-value">{html.escape(value)}</div>
        <div class="metric-sub">{html.escape(subtitle)}</div>
    </div>
    """


def render_confidence_gauge_svg(confidence_pct: float, is_malignant: bool) -> str:
    """Generate a crisp circular SVG confidence gauge."""
    radius = 56
    circumference = 2 * 3.14159265 * radius
    pct_clamped = max(0.0, min(100.0, confidence_pct))
    dash_offset = circumference * (1.0 - pct_clamped / 100.0)

    stroke_color = "#ef4444" if is_malignant else "#10b981"
    glow_color = "rgba(239, 68, 68, 0.45)" if is_malignant else "rgba(16, 185, 129, 0.45)"
    label_text = "MALIGNANT" if is_malignant else "BENIGN"

    return f"""
    <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:0.4rem;">
        <svg width="150" height="150" viewBox="0 0 150 150" style="filter: drop-shadow(0 0 10px {glow_color});">
            <circle cx="75" cy="75" r="{radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="12" />
            <circle cx="75" cy="75" r="{radius}" fill="none"
                stroke="{stroke_color}"
                stroke-width="12"
                stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}"
                stroke-dashoffset="{dash_offset:.2f}"
                transform="rotate(-90 75 75)" />
            <text x="75" y="70" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk, sans-serif" font-size="24" font-weight="700">
                {pct_clamped:.1f}%
            </text>
            <text x="75" y="92" text-anchor="middle" fill="#94a3b8" font-family="Inter, sans-serif" font-size="10" font-weight="600" letter-spacing="1.2">
                {label_text} SCORE
            </text>
        </svg>
    </div>
    """


def render_disclaimer() -> str:
    """Return the mandatory academic demonstration disclaimer HTML."""
    return """
    <div class="disclaimer-box">
        <strong>Academic Disclaimer:</strong> This application is an academic demonstration and is not a medical diagnostic tool.
        Predictions must not replace professional medical evaluation. Model output scores reflect neural network sigmoid activations
        on standardized dataset features and are not clinically validated probabilities.
    </div>
    """
