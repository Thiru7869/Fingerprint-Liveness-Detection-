"""Typed loader/validator for configs/config.yaml — the pipeline's single source of truth.

See PROJECT_STRUCTURE.md section 7 for the authoritative schema and
REQUIREMENTS.md CR-1 for the requirement this module satisfies.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional

import yaml

_VALID_DEVICES = {"auto", "cpu", "cuda"}
_VALID_OPTIMIZERS = {"adam"}


class ConfigError(Exception):
    """Raised when configs/config.yaml is missing, malformed, or incomplete."""


@dataclasses.dataclass(frozen=True)
class SplitConfig:
    """Train/validation/test split ratios (must sum to 1.0)."""

    train: float
    val: float
    test: float


@dataclasses.dataclass(frozen=True)
class DataConfig:
    """Dataset paths, image size, and split ratios (DATASET_STRATEGY.md)."""

    raw_dir: str
    processed_dir: str
    manifest_path: str
    image_size: int
    split: SplitConfig


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters (TRAINING_PIPELINE.md).

    backbone/optimizer/learning_rate/epochs remain exactly what the
    assignment fixes (REQUIREMENTS.md FR-6) - weight_decay, label_smoothing,
    and early_stopping_patience are additive regularization/efficiency
    controls layered on top, not a change to those fixed values
    (TRAINING_IMPROVEMENTS_ANALYSIS.md).
    """

    backbone: str
    batch_size: int
    epochs: int
    optimizer: str
    learning_rate: float
    weight_decay: float
    label_smoothing: float
    early_stopping_patience: Optional[int]


@dataclasses.dataclass(frozen=True)
class CalibrationConfig:
    """Threshold calibration policy and the calibrated operating point (THRESHOLD_CALIBRATION.md).

    `threshold` is the only field in the entire config this pipeline ever writes
    back to disk (by src/calibration.py, after M6 runs). It is legitimately
    `None` before the first calibration run.
    """

    target_bpcer: float
    threshold_sweep_step: float
    threshold: Optional[float]


@dataclasses.dataclass(frozen=True)
class PathsConfig:
    """Canonical output artifact locations (PROJECT_STRUCTURE.md section 5)."""

    checkpoint: str
    plots_dir: str
    metrics_path: str
    logs_dir: str


@dataclasses.dataclass(frozen=True)
class Config:
    """Fully validated, typed view of configs/config.yaml."""

    seed: int
    data: DataConfig
    training: TrainingConfig
    calibration: CalibrationConfig
    paths: PathsConfig
    device: str
    config_path: Path


def _require_section(document: dict[str, Any], key: str) -> dict[str, Any]:
    """Fetch a required top-level mapping section, raising ConfigError if absent or malformed."""
    if key not in document:
        raise ConfigError(f"Missing required config section: '{key}'")
    section = document[key]
    if not isinstance(section, dict):
        raise ConfigError(f"Config section '{key}' must be a mapping, got {type(section).__name__}")
    return section


def _require_field(section: dict[str, Any], key: str, section_name: str) -> Any:
    """Fetch a required field from a config section, raising ConfigError if the key is absent.

    Presence, not truthiness, is checked here so that legitimately falsy/None
    values (e.g. calibration.threshold: null) are not mistaken for missing keys.
    """
    if key not in section:
        qualified_key = f"{section_name}.{key}" if section_name else key
        raise ConfigError(f"Missing required config key: '{qualified_key}'")
    return section[key]


def _require_type(value: Any, expected: type | tuple[type, ...], field_name: str) -> Any:
    """Validate a field's type, raising ConfigError with a precise message on mismatch."""
    if not isinstance(value, expected) or isinstance(value, bool) and expected is not bool:
        expected_name = (
            expected.__name__ if isinstance(expected, type) else " or ".join(t.__name__ for t in expected)
        )
        raise ConfigError(f"Config field '{field_name}' must be of type {expected_name}, got {type(value).__name__}")
    return value


def _build_split_config(data_section: dict[str, Any]) -> SplitConfig:
    split_section = _require_field(data_section, "split", "data")
    if not isinstance(split_section, dict):
        raise ConfigError("Config field 'data.split' must be a mapping")

    train = _require_type(_require_field(split_section, "train", "data.split"), (int, float), "data.split.train")
    val = _require_type(_require_field(split_section, "val", "data.split"), (int, float), "data.split.val")
    test = _require_type(_require_field(split_section, "test", "data.split"), (int, float), "data.split.test")

    total = train + val + test
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"data.split ratios must sum to 1.0, got {total}")

    return SplitConfig(train=float(train), val=float(val), test=float(test))


def _build_data_config(document: dict[str, Any]) -> DataConfig:
    section = _require_section(document, "data")
    return DataConfig(
        raw_dir=_require_type(_require_field(section, "raw_dir", "data"), str, "data.raw_dir"),
        processed_dir=_require_type(_require_field(section, "processed_dir", "data"), str, "data.processed_dir"),
        manifest_path=_require_type(_require_field(section, "manifest_path", "data"), str, "data.manifest_path"),
        image_size=_require_type(_require_field(section, "image_size", "data"), int, "data.image_size"),
        split=_build_split_config(section),
    )


def _build_training_config(document: dict[str, Any]) -> TrainingConfig:
    section = _require_section(document, "training")
    optimizer = _require_type(_require_field(section, "optimizer", "training"), str, "training.optimizer")
    if optimizer not in _VALID_OPTIMIZERS:
        raise ConfigError(f"training.optimizer must be one of {sorted(_VALID_OPTIMIZERS)}, got '{optimizer}'")

    early_stopping_patience = _require_field(section, "early_stopping_patience", "training")
    if early_stopping_patience is not None:
        early_stopping_patience = _require_type(
            early_stopping_patience, int, "training.early_stopping_patience"
        )
        if early_stopping_patience < 1:
            raise ConfigError("training.early_stopping_patience must be null or a positive integer")

    weight_decay = float(
        _require_type(_require_field(section, "weight_decay", "training"), (int, float), "training.weight_decay")
    )
    if weight_decay < 0.0:
        raise ConfigError(f"training.weight_decay must be >= 0.0, got {weight_decay}")

    label_smoothing = float(
        _require_type(
            _require_field(section, "label_smoothing", "training"), (int, float), "training.label_smoothing"
        )
    )
    if not (0.0 <= label_smoothing < 1.0):
        raise ConfigError(f"training.label_smoothing must be in [0.0, 1.0), got {label_smoothing}")

    return TrainingConfig(
        backbone=_require_type(_require_field(section, "backbone", "training"), str, "training.backbone"),
        batch_size=_require_type(_require_field(section, "batch_size", "training"), int, "training.batch_size"),
        epochs=_require_type(_require_field(section, "epochs", "training"), int, "training.epochs"),
        optimizer=optimizer,
        learning_rate=float(
            _require_type(_require_field(section, "learning_rate", "training"), (int, float), "training.learning_rate")
        ),
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        early_stopping_patience=early_stopping_patience,
    )


def _build_calibration_config(document: dict[str, Any]) -> CalibrationConfig:
    section = _require_section(document, "calibration")
    threshold = _require_field(section, "threshold", "calibration")
    if threshold is not None:
        threshold = float(_require_type(threshold, (int, float), "calibration.threshold"))

    return CalibrationConfig(
        target_bpcer=float(
            _require_type(_require_field(section, "target_bpcer", "calibration"), (int, float), "calibration.target_bpcer")
        ),
        threshold_sweep_step=float(
            _require_type(
                _require_field(section, "threshold_sweep_step", "calibration"),
                (int, float),
                "calibration.threshold_sweep_step",
            )
        ),
        threshold=threshold,
    )


def _build_paths_config(document: dict[str, Any]) -> PathsConfig:
    section = _require_section(document, "paths")
    return PathsConfig(
        checkpoint=_require_type(_require_field(section, "checkpoint", "paths"), str, "paths.checkpoint"),
        plots_dir=_require_type(_require_field(section, "plots_dir", "paths"), str, "paths.plots_dir"),
        metrics_path=_require_type(_require_field(section, "metrics_path", "paths"), str, "paths.metrics_path"),
        logs_dir=_require_type(_require_field(section, "logs_dir", "paths"), str, "paths.logs_dir"),
    )


def load_config(config_path: str | Path = "configs/config.yaml") -> Config:
    """Load, validate, and return the typed Config object from a config.yaml file.

    Raises ConfigError naming the exact missing/malformed field rather than
    falling back to an undocumented default (REQUIREMENTS.md CR-1, DOC-1).
    """
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: '{path}'")

    with path.open("r", encoding="utf-8") as handle:
        try:
            document = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse '{path}' as YAML: {exc}") from exc

    if not isinstance(document, dict):
        raise ConfigError(f"Config file '{path}' must contain a YAML mapping at the top level")

    seed = _require_type(_require_field(document, "seed", ""), int, "seed")
    device = _require_type(_require_field(document, "device", ""), str, "device")
    if device not in _VALID_DEVICES:
        raise ConfigError(f"device must be one of {sorted(_VALID_DEVICES)}, got '{device}'")

    return Config(
        seed=seed,
        data=_build_data_config(document),
        training=_build_training_config(document),
        calibration=_build_calibration_config(document),
        paths=_build_paths_config(document),
        device=device,
        config_path=path,
    )
