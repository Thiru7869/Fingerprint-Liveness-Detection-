"""Unit tests for src/metrics.py (TESTING_STRATEGY.md section 4).

All cases use small, hand-verifiable synthetic score/label arrays with a
known-correct answer — real fingerprint data is reserved for integration
testing and manual verification (TESTING_STRATEGY.md section 3).
"""

from __future__ import annotations

import pytest

from src.metrics import (
    LIVE_LABEL,
    SPOOF_LABEL,
    bootstrap_confidence_interval,
    compute_apcer_bpcer,
    compute_apcer_by_attack_type,
    compute_auc,
    compute_roc_points,
    confusion_at_threshold,
    find_eer,
    mean_latency_ms,
    select_operating_threshold,
    sweep_thresholds,
)


def test_confusion_perfectly_separated_scores():
    scores = [1.0, 1.0, 0.0, 0.0]
    labels = [LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    counts = confusion_at_threshold(scores, labels, threshold=0.5)

    assert counts.tp == 2
    assert counts.fn == 0
    assert counts.fp == 0
    assert counts.tn == 2


def test_apcer_bpcer_zero_for_perfectly_separated_scores():
    scores = [1.0, 1.0, 0.0, 0.0]
    labels = [LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    apcer, bpcer = compute_apcer_bpcer(scores, labels, threshold=0.5)

    assert apcer == pytest.approx(0.0)
    assert bpcer == pytest.approx(0.0)


def test_apcer_bpcer_hand_computed_overlapping_case():
    # 4 live scores, 4 spoof scores, deliberately overlapping around t=0.5.
    scores = [0.9, 0.8, 0.6, 0.4, 0.7, 0.55, 0.3, 0.1]
    labels = [LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    # At t=0.5: live scores >= 0.5 -> {0.9, 0.8, 0.6} accepted, {0.4} rejected -> BPCER = 1/4
    # spoof scores >= 0.5 -> {0.7, 0.55} accepted, {0.3, 0.1} rejected -> APCER = 2/4
    apcer, bpcer = compute_apcer_bpcer(scores, labels, threshold=0.5)

    assert bpcer == pytest.approx(0.25)
    assert apcer == pytest.approx(0.5)


def test_compute_apcer_bpcer_raises_on_missing_class():
    scores = [1.0, 0.9]
    labels = [LIVE_LABEL, LIVE_LABEL]  # no SPOOF samples present

    with pytest.raises(ValueError):
        compute_apcer_bpcer(scores, labels, threshold=0.5)


def test_validate_inputs_rejects_out_of_range_scores():
    with pytest.raises(ValueError):
        compute_apcer_bpcer([1.2, 0.5], [LIVE_LABEL, SPOOF_LABEL], threshold=0.5)


def test_validate_inputs_rejects_unknown_labels():
    with pytest.raises(ValueError):
        compute_apcer_bpcer([0.5, 0.5], [LIVE_LABEL, 2], threshold=0.5)


def test_sweep_thresholds_returns_101_points_at_default_step():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    sweep = sweep_thresholds(scores, labels, step=0.01)

    assert len(sweep) == 101
    assert sweep[0].threshold == pytest.approx(0.0)
    assert sweep[-1].threshold == pytest.approx(1.0)


def test_sweep_thresholds_bpcer_is_zero_at_threshold_zero():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    sweep = sweep_thresholds(scores, labels, step=0.01)

    assert sweep[0].bpcer == pytest.approx(0.0)


def test_select_operating_threshold_picks_largest_qualifying_threshold():
    scores = [0.95, 0.85, 0.75, 0.65, 0.05, 0.15, 0.25, 0.35]
    labels = [LIVE_LABEL] * 4 + [SPOOF_LABEL] * 4

    sweep = sweep_thresholds(scores, labels, step=0.01)
    operating_point = select_operating_threshold(sweep, target_bpcer=0.03)

    # With 4 live samples, BPCER can only be a multiple of 0.25; the largest
    # threshold satisfying BPCER <= 0.03 is therefore the largest threshold
    # with BPCER == 0.0, i.e. just below the lowest live score (0.65).
    assert operating_point.bpcer == pytest.approx(0.0)
    assert operating_point.threshold == pytest.approx(0.65)


def test_find_eer_locates_known_crossing_point():
    # Hand-verified: live=[0.9,0.8,0.7,0.4], spoof=[0.6,0.3,0.2,0.1].
    # BPCER(t)=0 for t<=0.40, then jumps to 0.25 for 0.40<t<=0.70.
    # APCER(t)=0.25 for 0.30<t<=0.60, then drops to 0.0 for t>0.60.
    # So BPCER(t)-APCER(t) crosses from -0.25 (t=0.40) to 0 (t=0.41) and stays
    # 0 through t=0.60 -> EER = 0.25, first crossing threshold = 0.41.
    live_scores = [0.9, 0.8, 0.7, 0.4]
    spoof_scores = [0.6, 0.3, 0.2, 0.1]
    scores = live_scores + spoof_scores
    labels = [LIVE_LABEL] * 4 + [SPOOF_LABEL] * 4

    sweep = sweep_thresholds(scores, labels, step=0.01)
    result = find_eer(sweep)

    assert result.eer == pytest.approx(0.25, abs=1e-6)
    assert 0.40 <= result.threshold <= 0.61


def test_compute_roc_points_and_auc_perfect_separation():
    scores = [0.9, 0.8, 0.1, 0.2]
    labels = [LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    sweep = sweep_thresholds(scores, labels, step=0.01)
    fpr, tpr = compute_roc_points(sweep)
    auc = compute_auc(fpr, tpr)

    assert auc == pytest.approx(1.0, abs=0.02)


def test_mean_latency_ms():
    assert mean_latency_ms([100.0, 200.0, 300.0]) == pytest.approx(200.0)


def test_mean_latency_ms_rejects_empty_input():
    with pytest.raises(ValueError):
        mean_latency_ms([])


def test_compute_apcer_by_attack_type_hand_computed():
    # 4 live + 4 spoof (2 print, 2 screen); print fully rejected, screen half-accepted.
    scores = [0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.85]
    labels = [LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL]
    attack_types = ["none", "none", "none", "none", "print", "print", "screen", "screen"]

    result = compute_apcer_by_attack_type(scores, labels, attack_types, threshold=0.5)

    assert result == pytest.approx({"print": 0.0, "screen": 0.5})


def test_compute_apcer_by_attack_type_excludes_live_samples():
    scores = [0.9, 0.1]
    labels = [LIVE_LABEL, SPOOF_LABEL]
    attack_types = ["none", "print"]

    result = compute_apcer_by_attack_type(scores, labels, attack_types, threshold=0.5)

    assert "none" not in result
    assert result == pytest.approx({"print": 0.0})


def test_bootstrap_confidence_interval_bounds_are_valid_and_ordered():
    scores = [0.9, 0.8, 0.6, 0.4, 0.7, 0.55, 0.3, 0.1]
    labels = [LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    result = bootstrap_confidence_interval(scores, labels, threshold=0.5, num_bootstrap=200, seed=42)

    for key in ("apcer_ci", "bpcer_ci"):
        low, high = result[key]
        assert 0.0 <= low <= high <= 1.0


def test_bootstrap_confidence_interval_is_deterministic_given_seed():
    scores = [0.9, 0.8, 0.6, 0.4, 0.7, 0.55, 0.3, 0.1]
    labels = [LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    first = bootstrap_confidence_interval(scores, labels, threshold=0.5, num_bootstrap=200, seed=7)
    second = bootstrap_confidence_interval(scores, labels, threshold=0.5, num_bootstrap=200, seed=7)

    assert first == second


def test_bootstrap_confidence_interval_perfectly_separated_scores_are_zero_width():
    scores = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    labels = [LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, LIVE_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL, SPOOF_LABEL]

    result = bootstrap_confidence_interval(scores, labels, threshold=0.5, num_bootstrap=200, seed=42)

    assert result["apcer_ci"] == pytest.approx((0.0, 0.0))
    assert result["bpcer_ci"] == pytest.approx((0.0, 0.0))
