"""Single source of truth for APCER, BPCER, EER, confusion-matrix, ROC/AUC, and latency math.

See METRICS.md for metric definitions/formulas, THRESHOLD_CALIBRATION.md for the
sweep/operating-point/EER algorithms this module implements, and
SYSTEM_ARCHITECTURE.md section 9 ("one metric implementation") for why every
consumer (calibration, evaluation, visualization) must call into this module
rather than recompute these formulas independently.

Confusion-matrix convention (METRICS.md section 3): LIVE (label 0) is the
positive class. A sample is predicted LIVE if its score >= threshold.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

LIVE_LABEL = 0
SPOOF_LABEL = 1


@dataclasses.dataclass(frozen=True)
class ConfusionCounts:
    """Confusion matrix counts under the LIVE-positive convention."""

    tp: int  # actual LIVE, predicted LIVE
    fn: int  # actual LIVE, predicted SPOOF (BPCER numerator)
    fp: int  # actual SPOOF, predicted LIVE (APCER numerator)
    tn: int  # actual SPOOF, predicted SPOOF

    def as_dict(self) -> dict[str, int]:
        """Serialize to the {"tp","fn","fp","tn"} shape used in metrics.json (EVALUATION_PLAN.md section 12)."""
        return {"tp": self.tp, "fn": self.fn, "fp": self.fp, "tn": self.tn}


@dataclasses.dataclass(frozen=True)
class ThresholdPoint:
    """APCER/BPCER at a single swept threshold."""

    threshold: float
    apcer: float
    bpcer: float


@dataclasses.dataclass(frozen=True)
class EERResult:
    """Equal Error Rate: the rate and threshold where APCER(t) and BPCER(t) cross."""

    eer: float
    threshold: float


def _validate_inputs(scores: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce raw scores/labels into aligned NumPy arrays; raises on any malformed input."""
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    if scores_arr.shape != labels_arr.shape:
        raise ValueError(f"scores and labels must have the same shape, got {scores_arr.shape} vs {labels_arr.shape}")
    if scores_arr.ndim != 1:
        raise ValueError("scores and labels must be 1-dimensional")
    if scores_arr.size == 0:
        raise ValueError("scores and labels must not be empty")
    if not np.all((scores_arr >= 0.0) & (scores_arr <= 1.0)):
        raise ValueError("all scores must lie in [0.0, 1.0]")
    if not np.all(np.isin(labels_arr, [LIVE_LABEL, SPOOF_LABEL])):
        raise ValueError(f"labels must be {LIVE_LABEL} (live) or {SPOOF_LABEL} (spoof)")

    return scores_arr, labels_arr


def confusion_at_threshold(scores: Sequence[float], labels: Sequence[int], threshold: float) -> ConfusionCounts:
    """Compute the LIVE-positive confusion matrix at a single threshold (PIPELINE_DESIGN.md section 12)."""
    scores_arr, labels_arr = _validate_inputs(scores, labels)
    predicted_live = scores_arr >= threshold

    live_mask = labels_arr == LIVE_LABEL
    spoof_mask = labels_arr == SPOOF_LABEL

    return ConfusionCounts(
        tp=int(np.sum(live_mask & predicted_live)),
        fn=int(np.sum(live_mask & ~predicted_live)),
        fp=int(np.sum(spoof_mask & predicted_live)),
        tn=int(np.sum(spoof_mask & ~predicted_live)),
    )


def compute_apcer_bpcer(scores: Sequence[float], labels: Sequence[int], threshold: float) -> tuple[float, float]:
    """Compute (APCER, BPCER) at a single threshold — the sole implementation of these formulas (METRICS.md 4.5-4.6).

    APCER = FP / (FP + TN): fraction of SPOOF samples wrongly accepted as LIVE.
    BPCER = FN / (TP + FN): fraction of LIVE samples wrongly rejected as SPOOF.
    """
    counts = confusion_at_threshold(scores, labels, threshold)

    if counts.fp + counts.tn == 0:
        raise ValueError("no SPOOF samples present in this slice; cannot compute APCER")
    if counts.tp + counts.fn == 0:
        raise ValueError("no LIVE samples present in this slice; cannot compute BPCER")

    apcer = counts.fp / (counts.fp + counts.tn)
    bpcer = counts.fn / (counts.tp + counts.fn)
    return apcer, bpcer


def sweep_thresholds(scores: Sequence[float], labels: Sequence[int], step: float = 0.01) -> list[ThresholdPoint]:
    """Sweep thresholds 0.00-1.00 inclusive at the given step (THRESHOLD_CALIBRATION.md section 6).

    With the default step of 0.01 this returns exactly 101 points.
    """
    if not (0.0 < step <= 1.0):
        raise ValueError(f"step must be in (0.0, 1.0], got {step}")

    scores_arr, labels_arr = _validate_inputs(scores, labels)

    num_steps = round(1.0 / step)
    thresholds = np.round(np.linspace(0.0, 1.0, num_steps + 1), decimals=10)

    return [
        ThresholdPoint(threshold=float(t), apcer=apcer, bpcer=bpcer)
        for t in thresholds
        for apcer, bpcer in (compute_apcer_bpcer(scores_arr, labels_arr, float(t)),)
    ]


def select_operating_threshold(sweep: Sequence[ThresholdPoint], target_bpcer: float) -> ThresholdPoint:
    """Select the largest threshold with BPCER <= target_bpcer (THRESHOLD_CALIBRATION.md section 8).

    BPCER(0.00) = 0.0 always holds by construction, so a qualifying point always exists.
    """
    qualifying = [point for point in sweep if point.bpcer <= target_bpcer]
    if not qualifying:
        raise ValueError(
            f"No threshold in the sweep satisfies BPCER <= {target_bpcer}; "
            "this should be impossible since BPCER(0.00) = 0.0 by construction — check sweep_thresholds() output"
        )
    return max(qualifying, key=lambda point: point.threshold)


def find_eer(sweep: Sequence[ThresholdPoint]) -> EERResult:
    """Locate the Equal Error Rate: where APCER(t) and BPCER(t) cross (THRESHOLD_CALIBRATION.md section 9).

    Walks the sweep in ascending threshold order and finds the sign change of
    D(t) = BPCER(t) - APCER(t), which is non-decreasing by construction.
    Uses linear interpolation between bracketing grid points for precision.
    """
    if len(sweep) < 2:
        raise ValueError("sweep must contain at least two points to locate an EER crossing")

    ordered = sorted(sweep, key=lambda point: point.threshold)

    for previous, current in zip(ordered, ordered[1:]):
        prev_diff = previous.bpcer - previous.apcer
        curr_diff = current.bpcer - current.apcer

        if prev_diff == 0.0:
            return EERResult(eer=(previous.apcer + previous.bpcer) / 2.0, threshold=previous.threshold)

        if prev_diff < 0.0 <= curr_diff:
            span = curr_diff - prev_diff
            fraction = (-prev_diff) / span if span != 0.0 else 0.0
            threshold = previous.threshold + fraction * (current.threshold - previous.threshold)
            apcer = previous.apcer + fraction * (current.apcer - previous.apcer)
            bpcer = previous.bpcer + fraction * (current.bpcer - previous.bpcer)
            return EERResult(eer=(apcer + bpcer) / 2.0, threshold=threshold)

    # No sign change found (e.g. a perfectly flat difference) — fall back to the closest point.
    closest = min(ordered, key=lambda point: abs(point.bpcer - point.apcer))
    return EERResult(eer=(closest.apcer + closest.bpcer) / 2.0, threshold=closest.threshold)


def compute_roc_points(sweep: Sequence[ThresholdPoint]) -> tuple[np.ndarray, np.ndarray]:
    """Derive (FPR, TPR) arrays from a threshold sweep under the LIVE-positive convention (METRICS.md 4.10-4.11).

    FPR = APCER, TPR = 1 - BPCER (EVALUATION_PLAN.md section 8).
    """
    ordered = sorted(sweep, key=lambda point: point.threshold)
    fpr = np.array([point.apcer for point in ordered], dtype=float)
    tpr = np.array([1.0 - point.bpcer for point in ordered], dtype=float)
    return fpr, tpr


def compute_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Trapezoidal-integrate the ROC curve to obtain AUC (METRICS.md 4.12).

    `fpr`/`tpr` must be ordered by a single common parameter (threshold) —
    exactly what `compute_roc_points()` returns. Do NOT independently sort by
    FPR value before calling this: FPR(t) can plateau across a range of
    thresholds while TPR(t) keeps changing underneath it (both are merely
    non-increasing in t, not strictly), so sorting by FPR value alone ties
    each plateau point to an arbitrary TPR and silently corrupts the integral.
    Integrating in threshold order instead correctly assigns zero area to any
    flat (vertical, in ROC space) segment, which is the mathematically
    correct contribution of a plateau.
    """
    fpr_arr = np.asarray(fpr, dtype=float)
    tpr_arr = np.asarray(tpr, dtype=float)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(abs(trapezoid(tpr_arr, fpr_arr)))


def mean_latency_ms(latencies_ms: Sequence[float]) -> float:
    """Mean per-image inference latency in milliseconds (REQUIREMENTS.md NFR-1)."""
    if len(latencies_ms) == 0:
        raise ValueError("latencies_ms must be non-empty")
    return float(np.mean(np.asarray(latencies_ms, dtype=float)))


def bootstrap_confidence_interval(
    scores: Sequence[float],
    labels: Sequence[int],
    threshold: float,
    num_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Bootstrap-resampled confidence intervals for APCER and BPCER at a fixed threshold.

    Small test/validation sets (RISKS_AND_LIMITATIONS.md section 3.13) make a
    single point estimate of APCER/BPCER easy to over-read as more precise
    than it actually is. This resamples the LIVE and SPOOF score sets
    independently, with replacement, `num_bootstrap` times, recomputes
    APCER/BPCER on each resample, and returns the percentile interval - a
    standard, model-free way to quantify that uncertainty
    (TRAINING_IMPROVEMENTS_ANALYSIS.md), without requiring more real data to
    do so. Deterministic given `seed` (reproducibility, REQUIREMENTS.md RR-1).
    """
    scores_arr, labels_arr = _validate_inputs(scores, labels)
    live_scores = scores_arr[labels_arr == LIVE_LABEL]
    spoof_scores = scores_arr[labels_arr == SPOOF_LABEL]

    if live_scores.size == 0 or spoof_scores.size == 0:
        raise ValueError("bootstrap requires at least one LIVE and one SPOOF sample")
    if num_bootstrap < 1:
        raise ValueError(f"num_bootstrap must be >= 1, got {num_bootstrap}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0.0, 1.0), got {confidence}")

    rng = np.random.default_rng(seed)
    apcer_samples = np.empty(num_bootstrap)
    bpcer_samples = np.empty(num_bootstrap)

    for i in range(num_bootstrap):
        resampled_live = rng.choice(live_scores, size=live_scores.size, replace=True)
        resampled_spoof = rng.choice(spoof_scores, size=spoof_scores.size, replace=True)
        bpcer_samples[i] = np.mean(resampled_live < threshold)
        apcer_samples[i] = np.mean(resampled_spoof >= threshold)

    alpha = (1.0 - confidence) / 2.0
    return {
        "apcer_ci": (float(np.quantile(apcer_samples, alpha)), float(np.quantile(apcer_samples, 1.0 - alpha))),
        "bpcer_ci": (float(np.quantile(bpcer_samples, alpha)), float(np.quantile(bpcer_samples, 1.0 - alpha))),
    }


def compute_apcer_by_attack_type(
    scores: Sequence[float],
    labels: Sequence[int],
    attack_types: Sequence[str],
    threshold: float,
) -> dict[str, float]:
    """APCER computed separately per SPOOF attack sub-type (e.g. 'print' vs 'screen').

    A single aggregate APCER can hide large differences between attack types
    (METRICS.md section 4.5's documented limitation; assignment report
    question 5 asks exactly this). Applies the same APCER definition
    (fraction of that subgroup's SPOOF images with score >= threshold,
    METRICS.md section 4.5) to each subgroup independently, using real
    labeled test data instead of speculation.
    """
    scores_arr, labels_arr = _validate_inputs(scores, labels)
    attack_types_arr = np.asarray(attack_types)

    if attack_types_arr.shape != labels_arr.shape:
        raise ValueError(
            f"attack_types must have the same shape as scores/labels, got {attack_types_arr.shape} vs {labels_arr.shape}"
        )

    spoof_mask = labels_arr == SPOOF_LABEL
    distinct_attack_types = sorted(set(attack_types_arr[spoof_mask].tolist()))
    if not distinct_attack_types:
        raise ValueError("no SPOOF samples present; cannot compute a per-attack-type APCER breakdown")

    breakdown: dict[str, float] = {}
    for attack_type in distinct_attack_types:
        subgroup_scores = scores_arr[spoof_mask & (attack_types_arr == attack_type)]
        breakdown[attack_type] = float(np.mean(subgroup_scores >= threshold))
    return breakdown
