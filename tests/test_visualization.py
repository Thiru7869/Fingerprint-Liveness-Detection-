"""Unit tests for src/visualization.py (TESTING_STRATEGY.md section 4)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import ConfusionCounts, compute_auc, compute_roc_points, sweep_thresholds
from src.visualization import (
    _draw_score_distribution,
    plot_apcer_bpcer_curve,
    plot_confusion_matrix,
    plot_det_curve,
    plot_roc_curve,
    plot_score_distribution,
)

_SCORES = np.array([0.9, 0.8, 0.7, 0.2, 0.3, 0.1, 0.6, 0.4])
_LABELS = [0, 0, 0, 0, 1, 1, 1, 1]  # 4 live, 4 spoof, deliberately overlapping around 0.5-0.6


def _non_empty_png(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def test_plot_score_distribution_creates_non_empty_file(tmp_path: Path):
    output_path = tmp_path / "score_distribution.png"
    plot_score_distribution(_SCORES, _LABELS, threshold=0.5, output_path=output_path)

    assert _non_empty_png(output_path)


def test_draw_score_distribution_actually_places_a_vertical_line_at_the_threshold():
    fig, ax = plt.subplots()
    _draw_score_distribution(ax, _SCORES, _LABELS, threshold=0.42)

    vertical_lines = [line for line in ax.get_lines() if line.get_linestyle() == "--"]
    assert len(vertical_lines) == 1

    line = vertical_lines[0]
    x_data = line.get_xdata()
    assert all(x == x_data[0] for x in x_data)  # a true vertical line: constant x
    assert x_data[0] == 0.42

    plt.close(fig)


def test_plot_apcer_bpcer_curve_creates_non_empty_file(tmp_path: Path):
    sweep = sweep_thresholds(_SCORES, _LABELS, step=0.01)
    output_path = tmp_path / "apcer_bpcer_curve.png"

    plot_apcer_bpcer_curve(sweep, operating_threshold=0.5, output_path=output_path)

    assert _non_empty_png(output_path)


def test_plot_roc_curve_creates_non_empty_file(tmp_path: Path):
    sweep = sweep_thresholds(_SCORES, _LABELS, step=0.01)
    fpr, tpr = compute_roc_points(sweep)
    auc = compute_auc(fpr, tpr)
    output_path = tmp_path / "roc_curve.png"

    plot_roc_curve(fpr, tpr, auc, output_path=output_path)

    assert _non_empty_png(output_path)


def test_plot_det_curve_creates_non_empty_file(tmp_path: Path):
    sweep = sweep_thresholds(_SCORES, _LABELS, step=0.01)
    output_path = tmp_path / "det_curve.png"

    plot_det_curve(sweep, output_path=output_path)

    assert _non_empty_png(output_path)


def test_plot_det_curve_handles_zero_and_one_rates_without_error(tmp_path: Path):
    # Perfectly separated scores produce APCER/BPCER values of exactly 0.0 and 1.0
    # at the sweep extremes - the probit transform must not raise or produce inf/nan plots.
    perfect_scores = np.array([0.99, 0.95, 0.05, 0.01])
    perfect_labels = [0, 0, 1, 1]
    sweep = sweep_thresholds(perfect_scores, perfect_labels, step=0.01)
    output_path = tmp_path / "det_curve_extreme.png"

    plot_det_curve(sweep, output_path=output_path)

    assert _non_empty_png(output_path)


def test_plot_confusion_matrix_creates_non_empty_file(tmp_path: Path):
    counts = ConfusionCounts(tp=5, fn=1, fp=2, tn=4)
    output_path = tmp_path / "confusion_matrix.png"

    plot_confusion_matrix(counts, output_path=output_path)

    assert _non_empty_png(output_path)


def test_plots_create_parent_directories_if_missing(tmp_path: Path):
    nested_path = tmp_path / "nested" / "dir" / "score_distribution.png"
    plot_score_distribution(_SCORES, _LABELS, threshold=0.5, output_path=nested_path)

    assert _non_empty_png(nested_path)
