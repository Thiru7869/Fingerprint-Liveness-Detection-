"""Threshold calibration: score validation, sweep thresholds, select the BPCER=3% operating point and EER.

See THRESHOLD_CALIBRATION.md for the full methodology this module
implements. Calibration reads the VALIDATION split only, never the test
split (PIPELINE_DESIGN.md section 16) - the operating threshold this module
selects is the single value `liveness_infer.py` and the test-set evaluation
stage will ever use.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import yaml
from torch import nn

from src.inference import score_dataset
from src.metrics import EERResult, ThresholdPoint, find_eer, select_operating_threshold, sweep_thresholds

if TYPE_CHECKING:
    from src.dataset import LivenessDataset


@dataclasses.dataclass(frozen=True)
class CalibrationResult:
    """Full result of a calibration run against the validation split."""

    threshold: float
    apcer_at_threshold: float
    bpcer_at_threshold: float
    eer: EERResult
    sweep: list[ThresholdPoint]
    validation_scores: "object"  # numpy.ndarray of P(LIVE) scores, one per validation image
    validation_labels: "object"  # numpy.ndarray of {0,1} labels, aligned with validation_scores


def calibrate(
    model: nn.Module,
    val_dataset: "LivenessDataset",
    image_size: int,
    device: torch.device,
    target_bpcer: float,
    threshold_sweep_step: float,
) -> CalibrationResult:
    """Score the validation split, sweep thresholds, and select the operating point (THRESHOLD_CALIBRATION.md sections 4-9)."""
    scores = score_dataset(model, val_dataset.filepaths, image_size, device)
    labels = val_dataset.labels

    sweep = sweep_thresholds(scores, labels, step=threshold_sweep_step)
    operating_point = select_operating_threshold(sweep, target_bpcer)
    eer_result = find_eer(sweep)

    return CalibrationResult(
        threshold=operating_point.threshold,
        apcer_at_threshold=operating_point.apcer,
        bpcer_at_threshold=operating_point.bpcer,
        eer=eer_result,
        sweep=sweep,
        validation_scores=scores,
        validation_labels=labels,
    )


def write_calibrated_threshold(config_path: "str | Path", threshold: float) -> None:
    """Write the calibrated threshold back into configs/config.yaml's calibration.threshold field.

    This is the only field the pipeline ever writes back to the config file
    (PROJECT_STRUCTURE.md section 7); every other field is author-set and
    static. The rewrite preserves every other field and key ordering as
    closely as PyYAML's round-trip allows.
    """
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)

    document["calibration"]["threshold"] = threshold

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)
