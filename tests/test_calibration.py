"""Unit tests for src/calibration.py (TESTING_STRATEGY.md section 4).

Threshold-selection and EER-crossing math themselves are already
hand-verified in tests/test_metrics.py; these tests focus on calibration.py's
own responsibilities: wiring scoring + sweep + operating-point + EER
together end-to-end, and the config.yaml write-back round trip.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from src.calibration import calibrate, write_calibrated_threshold
from src.dataset import LivenessDataset
from src.model import build_model
from src.transforms import build_base_transform


def _make_placeholder_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (50, 50), color=color).save(path)


@pytest.fixture
def val_dataset(tmp_path: Path) -> LivenessDataset:
    processed_dir = tmp_path / "processed"
    live_dir = processed_dir / "val" / "live"
    spoof_dir = processed_dir / "val" / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)

    for i in range(6):
        _make_placeholder_image(live_dir / f"live_{i:03d}.jpg", color=(200, 180, 160))
    for i in range(6):
        _make_placeholder_image(spoof_dir / f"spoof_{i:03d}.jpg", color=(10, 10, 10))

    return LivenessDataset(processed_dir, "val", build_base_transform(64))


def test_calibrate_end_to_end_produces_valid_operating_point(val_dataset: LivenessDataset):
    model = build_model(pretrained=False)
    model.eval()

    result = calibrate(
        model,
        val_dataset,
        image_size=64,
        device=torch.device("cpu"),
        target_bpcer=0.03,
        threshold_sweep_step=0.01,
    )

    assert len(result.sweep) == 101
    assert result.bpcer_at_threshold <= 0.03
    assert 0.0 <= result.threshold <= 1.0
    assert 0.0 <= result.apcer_at_threshold <= 1.0
    assert 0.0 <= result.eer.eer <= 1.0
    assert len(result.validation_scores) == len(val_dataset)
    assert len(result.validation_labels) == len(val_dataset)


def test_calibrate_operating_point_matches_sweep_entry(val_dataset: LivenessDataset):
    model = build_model(pretrained=False)
    model.eval()

    result = calibrate(
        model,
        val_dataset,
        image_size=64,
        device=torch.device("cpu"),
        target_bpcer=0.03,
        threshold_sweep_step=0.01,
    )

    matching_points = [p for p in result.sweep if p.threshold == pytest.approx(result.threshold, abs=1e-9)]
    assert len(matching_points) == 1
    assert matching_points[0].apcer == pytest.approx(result.apcer_at_threshold)
    assert matching_points[0].bpcer == pytest.approx(result.bpcer_at_threshold)


_VALID_DOC = {
    "seed": 42,
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "manifest_path": "data/processed/manifest.csv",
        "image_size": 224,
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
    },
    "training": {
        "backbone": "mobilenet_v3_small",
        "batch_size": 8,
        "epochs": 20,
        "optimizer": "adam",
        "learning_rate": 0.001,
    },
    "calibration": {"target_bpcer": 0.03, "threshold_sweep_step": 0.01, "threshold": None},
    "paths": {
        "checkpoint": "outputs/checkpoints/liveness_model.pth",
        "plots_dir": "outputs/plots",
        "metrics_path": "outputs/metrics/metrics.json",
        "logs_dir": "outputs/logs",
    },
    "device": "auto",
}


def test_write_calibrated_threshold_updates_only_the_threshold_field(tmp_path: Path):
    import copy

    config_path = tmp_path / "config.yaml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(copy.deepcopy(_VALID_DOC), handle)

    write_calibrated_threshold(config_path, 0.62)

    with config_path.open("r", encoding="utf-8") as handle:
        updated = yaml.safe_load(handle)

    assert updated["calibration"]["threshold"] == pytest.approx(0.62)

    # Every other field must be untouched.
    expected = copy.deepcopy(_VALID_DOC)
    expected["calibration"]["threshold"] = 0.62
    assert updated == expected


def test_write_calibrated_threshold_is_idempotent_and_overwritable(tmp_path: Path):
    import copy

    config_path = tmp_path / "config.yaml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(copy.deepcopy(_VALID_DOC), handle)

    write_calibrated_threshold(config_path, 0.5)
    write_calibrated_threshold(config_path, 0.7)

    with config_path.open("r", encoding="utf-8") as handle:
        updated = yaml.safe_load(handle)

    assert updated["calibration"]["threshold"] == pytest.approx(0.7)
