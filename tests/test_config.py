"""Unit tests for src/config.py (TESTING_STRATEGY.md section 4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config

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
        "weight_decay": 0.0001,
        "label_smoothing": 0.05,
        "early_stopping_patience": None,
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


def _write_doc(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "config.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(doc, handle)
    return path


def test_load_config_repo_config_yaml_has_no_missing_fields():
    cfg = load_config("configs/config.yaml")

    assert cfg.seed == 42
    assert cfg.device == "auto"
    assert cfg.data.image_size == 224
    assert cfg.data.split.train == pytest.approx(0.70)
    assert cfg.training.backbone == "mobilenet_v3_small"
    assert cfg.training.optimizer == "adam"
    # calibration.threshold is Optional[float]: null until liveness_eval.py has
    # run at least once, a real float afterward - either is valid config state,
    # so this checks the field's type/presence, not one specific value, since
    # this test loads whatever configs/config.yaml currently contains.
    assert cfg.calibration.threshold is None or isinstance(cfg.calibration.threshold, float)
    assert cfg.paths.checkpoint == "outputs/checkpoints/liveness_model.pth"


def test_load_config_missing_file_raises_config_error(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_missing_required_field_raises_config_error(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    del doc["training"]["learning_rate"]
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="training.learning_rate"):
        load_config(path)


def test_load_config_missing_top_level_section_raises_config_error(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    del doc["calibration"]
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="calibration"):
        load_config(path)


def test_load_config_rejects_invalid_split_ratios(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["data"]["split"] = {"train": 0.5, "val": 0.3, "test": 0.3}  # sums to 1.1
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="sum to 1.0"):
        load_config(path)


def test_load_config_rejects_invalid_device(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["device"] = "tpu"
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="device"):
        load_config(path)


def test_load_config_rejects_wrong_type_for_image_size(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["data"]["image_size"] = "224"  # string instead of int
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_allows_null_calibration_threshold(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["calibration"]["threshold"] = None
    path = _write_doc(tmp_path, doc)

    cfg = load_config(path)
    assert cfg.calibration.threshold is None


def test_load_config_accepts_populated_calibration_threshold(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["calibration"]["threshold"] = 0.62
    path = _write_doc(tmp_path, doc)

    cfg = load_config(path)
    assert cfg.calibration.threshold == pytest.approx(0.62)


def test_load_config_reads_new_training_hyperparameters():
    cfg = load_config("configs/config.yaml")

    assert isinstance(cfg.training.weight_decay, float)
    assert cfg.training.weight_decay >= 0.0
    assert 0.0 <= cfg.training.label_smoothing < 1.0
    assert cfg.training.early_stopping_patience is None or cfg.training.early_stopping_patience >= 1


def test_load_config_rejects_negative_weight_decay(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["training"]["weight_decay"] = -0.01
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="weight_decay"):
        load_config(path)


def test_load_config_rejects_label_smoothing_out_of_range(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["training"]["label_smoothing"] = 1.0
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="label_smoothing"):
        load_config(path)


def test_load_config_rejects_zero_early_stopping_patience(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["training"]["early_stopping_patience"] = 0
    path = _write_doc(tmp_path, doc)

    with pytest.raises(ConfigError, match="early_stopping_patience"):
        load_config(path)


def test_load_config_accepts_positive_early_stopping_patience(tmp_path: Path):
    import copy

    doc = copy.deepcopy(_VALID_DOC)
    doc["training"]["early_stopping_patience"] = 5
    path = _write_doc(tmp_path, doc)

    cfg = load_config(path)
    assert cfg.training.early_stopping_patience == 5


def test_load_config_rejects_non_mapping_top_level(tmp_path: Path):
    path = tmp_path / "config.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump([1, 2, 3], handle)

    with pytest.raises(ConfigError):
        load_config(path)
