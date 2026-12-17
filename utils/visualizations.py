"""Matplotlib, Seaborn, and SVG visualizations for Breast Cancer Detection AI."""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# Unified dark-navy medical AI palette
BG_COLOR = "#0b1120"
PANEL_COLOR = "#0f172a"
GRID_COLOR = "#1e293b"
TEXT_COLOR = "#e2e8f0"
MUTED_TEXT = "#94a3b8"
CYAN = "#22d3ee"
BLUE = "#3b82f6"
PURPLE = "#8b5cf6"
GREEN = "#10b981"
RED = "#ef4444"


def _apply_dark_axes_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply consistent dark navy styling to a Matplotlib figure & axes."""
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9.5)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color("#334155")
        spine.set_linewidth(0.8)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.8)


def plot_class_distribution(class_dist: Dict[str, int]) -> plt.Figure:
    """Plot Benign vs Malignant sample counts and percentages."""
    labels = ["Benign\n(Non-Cancerous)", "Malignant\n(Cancerous)"]
    counts = [int(class_dist.get("Benign", 0)), int(class_dist.get("Malignant", 0))]
    total = max(sum(counts), 1)
    colors = [GREEN, RED]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=130)
    _apply_dark_axes_style(ax, fig)
    ax.grid(axis="x", visible=False)

    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#e2e8f0", linewidth=0.6, alpha=0.9)
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_ylabel("Number of Samples", fontsize=10, fontweight="bold")
    ax.set_title("Dataset Class Distribution (n = 569)", fontsize=11.5, fontweight="bold", pad=12)

    for bar, cnt in zip(bars, counts):
        pct = (cnt / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.03,
            f"{cnt} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_performance_overview(metrics: Dict[str, float]) -> plt.Figure:
    """Plot summary bar chart of unseen test evaluation metrics."""
    names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    values = [
        float(metrics.get("accuracy", 0.0)) * 100.0,
        float(metrics.get("precision", 0.0)) * 100.0,
        float(metrics.get("recall", 0.0)) * 100.0,
        float(metrics.get("f1_score", 0.0)) * 100.0,
        float(metrics.get("roc_auc", 0.0)) * 100.0,
    ]
    palette = [CYAN, BLUE, PURPLE, "#38bdf8", GREEN]

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=130)
    _apply_dark_axes_style(ax, fig)
    ax.grid(axis="x", visible=False)

    bars = ax.bar(names, values, color=palette, width=0.55, edgecolor="#e2e8f0", linewidth=0.5, alpha=0.92)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Test Set Performance Summary", fontsize=11.5, fontweight="bold", pad=12)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=9.2,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: List[List[int]], labels: List[str]) -> plt.Figure:
    """Plot Seaborn Confusion Matrix heatmap with counts and row-normalized percentages."""
    cm_arr = np.array(cm, dtype=int)
    total = max(int(cm_arr.sum()), 1)

    annot_labels = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = cm_arr[i, j]
            pct = (count / total) * 100.0
            annot_labels[i, j] = f"{count}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.6, 4.3), dpi=130)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    cmap = sns.color_palette("blend:#0f172a,#1d4ed8,#22d3ee", as_cmap=True)
    sns.heatmap(
        cm_arr,
        annot=annot_labels,
        fmt="",
        cmap=cmap,
        cbar=True,
        xticklabels=[f"Pred {lbl}" for lbl in labels],
        yticklabels=[f"Actual {lbl}" for lbl in labels],
        linewidths=1.2,
        linecolor="#1e293b",
        annot_kws={"size": 11, "weight": "bold", "color": "#f8fafc"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Unseen Test Set)", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, pad=12)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9.5)
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(colors=TEXT_COLOR, labelsize=8.5)

    fig.tight_layout()
    return fig


def plot_training_accuracy_curve(history: Dict[str, List[float]]) -> plt.Figure:
    """Plot Training vs Validation Accuracy curve across epochs."""
    epochs = history.get("epochs", list(range(1, len(history.get("accuracy", [])) + 1)))
    train_acc = [v * 100.0 for v in history.get("accuracy", [])]
    val_acc = [v * 100.0 for v in history.get("val_accuracy", [])]

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    _apply_dark_axes_style(ax, fig)

    ax.plot(epochs, train_acc, color=CYAN, linewidth=2.2, label="Training Accuracy")
    ax.plot(epochs, val_acc, color=PURPLE, linewidth=2.2, linestyle="--", label="Validation Accuracy")
    ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("Training vs Validation Accuracy", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylim(max(0.0, min(train_acc + val_acc, default=50.0) - 5.0), 102.0)

    leg = ax.legend(facecolor=PANEL_COLOR, edgecolor="#334155", labelcolor=TEXT_COLOR, fontsize=9)
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    return fig


def plot_training_loss_curve(history: Dict[str, List[float]]) -> plt.Figure:
    """Plot Training vs Validation Binary Crossentropy Loss curve."""
    epochs = history.get("epochs", list(range(1, len(history.get("loss", [])) + 1)))
    train_loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    _apply_dark_axes_style(ax, fig)

    ax.plot(epochs, train_loss, color=BLUE, linewidth=2.2, label="Training Loss")
    ax.plot(epochs, val_loss, color="#f472b6", linewidth=2.2, linestyle="--", label="Validation Loss")

    if val_loss:
        best_idx = int(np.argmin(val_loss))
        ax.scatter(
            [epochs[best_idx]],
            [val_loss[best_idx]],
            color=GREEN,
            s=55,
            zorder=5,
            label=f"Best Val Loss (Epoch {epochs[best_idx]})",
        )

    ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Binary Crossentropy Loss", fontsize=10, fontweight="bold")
    ax.set_title("Training vs Validation Loss", fontsize=11.5, fontweight="bold", pad=12)

    leg = ax.legend(facecolor=PANEL_COLOR, edgecolor="#334155", labelcolor=TEXT_COLOR, fontsize=9)
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    return fig


def plot_roc_curve(roc_data: Dict[str, Any]) -> plt.Figure:
    """Plot Receiver Operating Characteristic (ROC) curve with AUC."""
    fpr = roc_data.get("fpr", [0.0, 1.0])
    tpr = roc_data.get("tpr", [0.0, 1.0])
    auc_score = float(roc_data.get("auc", 0.0))

    fig, ax = plt.subplots(figsize=(6.0, 4.3), dpi=130)
    _apply_dark_axes_style(ax, fig)

    ax.plot(fpr, tpr, color=CYAN, linewidth=2.5, label=f"DNN Classifier (AUC = {auc_score:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.18, color=CYAN)
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle=":", linewidth=1.4, label="Random Baseline (AUC = 0.50)")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=10, fontweight="bold")
    ax.set_title("ROC Curve (Positive Class: Malignant)", fontsize=11.5, fontweight="bold", pad=12)

    leg = ax.legend(loc="lower right", facecolor=PANEL_COLOR, edgecolor="#334155", labelcolor=TEXT_COLOR, fontsize=9)
    leg.get_frame().set_alpha(0.92)
    fig.tight_layout()
    return fig


def render_dnn_architecture_svg() -> str:
    """Generate a crisp, interactive-style SVG diagram of the 30->64->32->16->1 DNN."""
    # Layer column specs: (x, title, subtitle, color, visual_nodes, badge_text)
    columns = [
        (85, "Input Layer", "30 Features", "#22d3ee", 7, "Standardized"),
        (275, "Dense 1", "64 Neurons · ReLU", "#3b82f6", 8, "Dropout 0.30"),
        (465, "Dense 2", "32 Neurons · ReLU", "#6366f1", 6, "Dropout 0.20"),
        (655, "Dense 3", "16 Neurons · ReLU", "#8b5cf6", 5, "Feature Distill"),
        (835, "Output", "1 Neuron · Sigmoid", "#10b981", 1, "P(Malignant)"),
    ]

    width, height = 930, 340
    svg_parts: List[str] = [
        f'<div style="width:100%; overflow-x:auto; padding:0.4rem 0;">',
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-height:360px; background:rgba(11,17,32,0.85); border-radius:14px; border:1px solid rgba(56,189,248,0.25);">',
        """
        <defs>
            <linearGradient id="connGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#22d3ee" stop-opacity="0.28" />
                <stop offset="100%" stop-color="#8b5cf6" stop-opacity="0.28" />
            </linearGradient>
            <filter id="nodeGlow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="2.5" result="blur" />
                <feMerge>
                    <feMergeNode in="blur" />
                    <feMergeNode in="SourceGraphic" />
                </feMerge>
            </filter>
        </defs>
        """,
    ]

    def node_y_positions(count: int) -> List[float]:
        center_y = 165.0
        if count == 1:
            return [center_y]
        span = min(210.0, count * 28.0)
        step = span / max(count - 1, 1)
        start = center_y - span / 2.0
        return [start + i * step for i in range(count)]

    # Connections between adjacent layers
    for idx in range(len(columns) - 1):
        x1, _, _, _, n1, _ = columns[idx]
        x2, _, _, _, n2, _ = columns[idx + 1]
        ys1 = node_y_positions(n1)
        ys2 = node_y_positions(n2)
        for y1 in ys1:
            for y2 in ys2:
                svg_parts.append(
                    f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" '
                    f'stroke="url(#connGrad)" stroke-width="1.05" />'
                )

    # Nodes and labels
    for x, title, subtitle, color, n_nodes, badge in columns:
        ys = node_y_positions(n_nodes)
        # Header label
        svg_parts.append(
            f'<text x="{x}" y="30" text-anchor="middle" fill="#f8fafc" '
            f'font-family="Space Grotesk, sans-serif" font-size="14" font-weight="700">{title}</text>'
        )
        svg_parts.append(
            f'<text x="{x}" y="48" text-anchor="middle" fill="{color}" '
            f'font-family="Inter, sans-serif" font-size="11.5" font-weight="600">{subtitle}</text>'
        )

        for y in ys:
            svg_parts.append(
                f'<circle cx="{x}" cy="{y:.1f}" r="9.5" fill="#0f172a" stroke="{color}" '
                f'stroke-width="2.2" filter="url(#nodeGlow)" />'
            )
            svg_parts.append(
                f'<circle cx="{x}" cy="{y:.1f}" r="3.6" fill="{color}" />'
            )

        # Bottom badge
        svg_parts.append(
            f'<rect x="{x - 54}" y="294" width="108" height="24" rx="12" '
            f'fill="rgba(15,23,42,0.92)" stroke="{color}" stroke-opacity="0.65" stroke-width="1.1" />'
        )
        svg_parts.append(
            f'<text x="{x}" y="310" text-anchor="middle" fill="#e2e8f0" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600">{badge}</text>'
        )

    svg_parts.append("</svg></div>")
    return "\n".join(svg_parts)
