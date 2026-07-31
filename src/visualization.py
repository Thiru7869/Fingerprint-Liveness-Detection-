"""Generate all required and supplementary evaluation plots.

See EVALUATION_PLAN.md section 13 for the plot set and data sources, and
PIPELINE_DESIGN.md section 14 for the exact spec each plot must satisfy.
One function per plot, no shared plotting state between them
(EVALUATION_PLAN.md section 13).
"""

from __future__ import annotations

from pathlib import Path
from statistics import NormalDist
from typing import Sequence, Union

import matplotlib

matplotlib.use("Agg")  # headless-safe backend; this module never opens an interactive window

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import ConfusionCounts, ThresholdPoint

LIVE_LABEL = 0
SPOOF_LABEL = 1

_PROBIT_EPSILON = 1e-4  # keeps NormalDist().inv_cdf() finite at the sweep's 0.0/1.0 extremes


def _probit(p: float) -> float:
    """Standard-normal inverse CDF (probit), clipped away from 0/1 to stay finite."""
    clipped = min(max(p, _PROBIT_EPSILON), 1.0 - _PROBIT_EPSILON)
    return NormalDist().inv_cdf(clipped)


def _draw_score_distribution(ax: plt.Axes, scores: np.ndarray, labels: Sequence[int], threshold: float) -> None:
    labels_arr = np.asarray(labels)
    live_scores = scores[labels_arr == LIVE_LABEL]
    spoof_scores = scores[labels_arr == SPOOF_LABEL]

    bins = np.linspace(0.0, 1.0, 21)
    ax.hist(live_scores, bins=bins, color="green", alpha=0.6, label="LIVE")
    ax.hist(spoof_scores, bins=bins, color="red", alpha=0.6, label="SPOOF")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"threshold = {threshold:.2f}")
    ax.set_xlabel("Liveness score s = P(LIVE)")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution: LIVE vs SPOOF")
    ax.legend()


def plot_score_distribution(
    scores: np.ndarray, labels: Sequence[int], threshold: float, output_path: Union[str, Path]
) -> None:
    """Overlaid LIVE (green) vs SPOOF (red) score histogram with the threshold marked (FR-14, PIPELINE_DESIGN.md section 14)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _draw_score_distribution(ax, scores, labels, threshold)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_apcer_bpcer_curve(
    sweep: Sequence[ThresholdPoint], operating_threshold: float, output_path: Union[str, Path]
) -> None:
    """APCER (Y-axis) vs BPCER (X-axis) tradeoff curve with the operating point marked (FR-15)."""
    ordered = sorted(sweep, key=lambda point: point.threshold)
    bpcer_values = [point.bpcer for point in ordered]
    apcer_values = [point.apcer for point in ordered]

    operating_point = min(ordered, key=lambda point: abs(point.threshold - operating_threshold))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(bpcer_values, apcer_values, color="steelblue", label="APCER-BPCER tradeoff")
    ax.scatter(
        [operating_point.bpcer],
        [operating_point.apcer],
        color="black",
        zorder=5,
        label=f"operating point (t={operating_threshold:.2f})",
    )
    ax.set_xlabel("BPCER")
    ax.set_ylabel("APCER")
    ax.set_title("APCER-BPCER Tradeoff Curve")
    ax.legend()
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_roc_curve(
    fpr: np.ndarray, tpr: np.ndarray, auc: float, output_path: Union[str, Path]
) -> None:
    """Standard ROC curve (TPR vs FPR, LIVE-positive convention), annotated with AUC (METRICS.md section 4.11-4.12)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="darkorange", label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_xlabel("False Positive Rate (APCER)")
    ax.set_ylabel("True Positive Rate (1 - BPCER)")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_det_curve(sweep: Sequence[ThresholdPoint], output_path: Union[str, Path]) -> None:
    """DET curve: BPCER (Y) vs APCER (X) on a normal-deviate (probit) axis scale (METRICS.md section 4.13).

    Uses Python's standard-library statistics.NormalDist for the probit
    transform - no additional dependency beyond REQUIREMENTS.md section 5's
    approved software list.
    """
    ordered = sorted(sweep, key=lambda point: point.threshold)
    apcer_probit = [_probit(point.apcer) for point in ordered]
    bpcer_probit = [_probit(point.bpcer) for point in ordered]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(apcer_probit, bpcer_probit, color="purple")
    ax.set_xlabel("APCER (probit scale)")
    ax.set_ylabel("BPCER (probit scale)")
    ax.set_title("DET Curve")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_confusion_matrix(counts: ConfusionCounts, output_path: Union[str, Path]) -> None:
    """2x2 confusion matrix at the calibrated threshold, annotated with raw counts (EVALUATION_PLAN.md section 7).

    Rows/columns ordered [LIVE, SPOOF] under the LIVE-positive convention:
    row 0 (actual LIVE) = [TP, FN], row 1 (actual SPOOF) = [FP, TN].
    """
    matrix = np.array([[counts.tp, counts.fn], [counts.fp, counts.tn]])
    labels = ["LIVE", "SPOOF"]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([f"Predicted {label}" for label in labels])
    ax.set_yticklabels([f"Actual {label}" for label in labels])
    ax.set_title("Confusion Matrix")

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="black",
                fontsize=14,
                fontweight="bold",
            )

    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
