"""Unit tests for src/engine.py (TESTING_STRATEGY.md section 4).

Three tiers, matching the testing philosophy in TESTING_STRATEGY.md section 3:
1. Deterministic tests that mock `_run_epoch` to script an exact
   train/val-loss sequence, so checkpoint-selection and early-stopping logic
   can be verified by hand, independent of real gradient descent.
2. Direct unit tests of `_compute_class_weights` against known synthetic
   label distributions.
3. A small real (unmocked) smoke test on synthetic placeholder images,
   confirming the actual training loop (now including weight decay, label
   smoothing, and the class-weight safety net) runs end-to-end without error.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

import src.engine as engine_module
from src.config import CalibrationConfig, Config, DataConfig, PathsConfig, SplitConfig, TrainingConfig
from src.dataset import build_dataloaders
from src.engine import ASSIGNMENT_MIN_EPOCHS, _compute_class_weights, train
from src.model import load_checkpoint


class _LabeledTensorDataset(TensorDataset):
    """TensorDataset plus a `.labels` list, matching enough of LivenessDataset's interface
    for engine.train()'s class-weight safety net to inspect the split's label distribution."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        super().__init__(images, labels)
        self.labels = labels.tolist()


def _make_config(
    tmp_path: Path,
    epochs: int,
    image_size: int = 32,
    weight_decay: float = 0.0001,
    label_smoothing: float = 0.05,
    early_stopping_patience: "int | None" = None,
) -> Config:
    return Config(
        seed=42,
        data=DataConfig(
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
            manifest_path=str(tmp_path / "processed" / "manifest.csv"),
            image_size=image_size,
            split=SplitConfig(train=0.70, val=0.15, test=0.15),
        ),
        training=TrainingConfig(
            backbone="mobilenet_v3_small",
            batch_size=4,
            epochs=epochs,
            optimizer="adam",
            learning_rate=0.001,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            early_stopping_patience=early_stopping_patience,
        ),
        calibration=CalibrationConfig(target_bpcer=0.03, threshold_sweep_step=0.01, threshold=None),
        paths=PathsConfig(
            checkpoint=str(tmp_path / "outputs" / "checkpoints" / "liveness_model.pth"),
            plots_dir=str(tmp_path / "outputs" / "plots"),
            metrics_path=str(tmp_path / "outputs" / "metrics" / "metrics.json"),
            logs_dir=str(tmp_path / "outputs" / "logs"),
        ),
        device="cpu",
        config_path=tmp_path / "config.yaml",
    )


def _make_balanced_loader() -> DataLoader:
    dummy_images = torch.zeros(2, 3, 32, 32)
    dummy_labels = torch.tensor([0, 1])
    return DataLoader(_LabeledTensorDataset(dummy_images, dummy_labels), batch_size=2)


def test_train_checkpoints_the_lowest_validation_loss_epoch(tmp_path: Path):
    config = _make_config(tmp_path, epochs=4)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    # Scripted (loss, acc) per call, in call order: train1, val1, train2, val2, ...
    # val_loss sequence: 0.8, 0.30, 0.50, 0.60 -> epoch 2 is the true minimum.
    scripted_calls = [
        (0.9, 0.5),  # epoch1 train
        (0.8, 0.5),  # epoch1 val
        (0.7, 0.6),  # epoch2 train
        (0.30, 0.7),  # epoch2 val  <- lowest
        (0.6, 0.6),  # epoch3 train
        (0.50, 0.6),  # epoch3 val
        (0.5, 0.7),  # epoch4 train
        (0.60, 0.6),  # epoch4 val
    ]

    with patch("src.engine._run_epoch", side_effect=scripted_calls):
        result = train(config, loaders, device=torch.device("cpu"))

    assert result.best_epoch == 2
    assert result.best_val_loss == pytest.approx(0.30)
    assert result.epochs_run == 4
    assert result.stopped_early is False

    # The saved checkpoint's own metadata must agree with what train() reported.
    _, metadata = load_checkpoint(result.checkpoint_path)
    assert metadata.epoch == 2
    assert metadata.val_loss == pytest.approx(0.30)


def test_train_log_has_exactly_one_row_per_epoch(tmp_path: Path):
    config = _make_config(tmp_path, epochs=3)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    scripted_calls = [(0.5, 0.5)] * 6  # 3 epochs x (train, val)

    with patch("src.engine._run_epoch", side_effect=scripted_calls):
        result = train(config, loaders, device=torch.device("cpu"))

    with result.log_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 3
    assert [row["epoch"] for row in rows] == ["1", "2", "3"]


def test_train_rerun_starts_a_fresh_log_not_appended(tmp_path: Path):
    config = _make_config(tmp_path, epochs=2)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5)] * 4):
        train(config, loaders, device=torch.device("cpu"))
    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5)] * 4):
        result = train(config, loaders, device=torch.device("cpu"))

    with result.log_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2  # not 4 - the second run replaced, not appended to, the first run's log


def test_train_passes_weight_decay_to_optimizer(tmp_path: Path):
    config = _make_config(tmp_path, epochs=1, weight_decay=0.0123)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    captured_optimizer = {}
    real_adam = torch.optim.Adam

    def _spy_adam(*args, **kwargs):
        optimizer = real_adam(*args, **kwargs)
        captured_optimizer["optimizer"] = optimizer
        return optimizer

    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5), (0.5, 0.5)]), patch(
        "torch.optim.Adam", side_effect=_spy_adam
    ):
        train(config, loaders, device=torch.device("cpu"))

    assert captured_optimizer["optimizer"].param_groups[0]["weight_decay"] == pytest.approx(0.0123)


def test_train_passes_label_smoothing_to_criterion(tmp_path: Path):
    config = _make_config(tmp_path, epochs=1, label_smoothing=0.07)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    captured_criterion = {}

    def _capturing_run_epoch(model, loader_, criterion, device, optimizer):
        captured_criterion["criterion"] = criterion
        return (0.5, 0.5)

    with patch.object(engine_module, "_run_epoch", side_effect=_capturing_run_epoch):
        train(config, loaders, device=torch.device("cpu"))

    assert captured_criterion["criterion"].label_smoothing == pytest.approx(0.07)


def test_train_never_stops_before_assignment_minimum_epochs(tmp_path: Path):
    """Even with an aggressive patience, early stopping must never fire before epoch 20 (REQUIREMENTS.md FR-6)."""
    config = _make_config(tmp_path, epochs=ASSIGNMENT_MIN_EPOCHS + 5, early_stopping_patience=1)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    # val_loss improves once, then plateaus forever - patience=1 would normally
    # stop after epoch 2, but must be held off until epoch ASSIGNMENT_MIN_EPOCHS.
    scripted_calls = [(0.5, 0.5), (0.10, 0.5)] + [(0.5, 0.5), (0.10, 0.5)] * (ASSIGNMENT_MIN_EPOCHS + 4)

    with patch("src.engine._run_epoch", side_effect=scripted_calls):
        result = train(config, loaders, device=torch.device("cpu"))

    assert result.epochs_run >= ASSIGNMENT_MIN_EPOCHS
    assert result.stopped_early is True


def test_train_early_stopping_fires_after_patience_once_past_minimum(tmp_path: Path):
    total_epochs = ASSIGNMENT_MIN_EPOCHS + 10
    config = _make_config(tmp_path, epochs=total_epochs, early_stopping_patience=2)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    # Best val_loss occurs exactly at ASSIGNMENT_MIN_EPOCHS; every epoch after
    # that is worse -> should stop 2 epochs later (patience=2).
    scripted_calls = []
    for epoch in range(1, total_epochs + 1):
        val_loss = 0.10 if epoch == ASSIGNMENT_MIN_EPOCHS else 0.50
        scripted_calls.append((0.5, 0.5))  # train
        scripted_calls.append((val_loss, 0.5))  # val

    with patch("src.engine._run_epoch", side_effect=scripted_calls):
        result = train(config, loaders, device=torch.device("cpu"))

    assert result.best_epoch == ASSIGNMENT_MIN_EPOCHS
    assert result.epochs_run == ASSIGNMENT_MIN_EPOCHS + 2
    assert result.stopped_early is True


def test_train_early_stopping_disabled_by_default_runs_full_epochs(tmp_path: Path):
    config = _make_config(tmp_path, epochs=5, early_stopping_patience=None)
    loader = _make_balanced_loader()
    loaders = {"train": loader, "val": loader, "test": loader}

    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5)] * 10):
        result = train(config, loaders, device=torch.device("cpu"))

    assert result.epochs_run == 5
    assert result.stopped_early is False


# ---------- _compute_class_weights unit tests ----------


def test_compute_class_weights_returns_none_for_balanced_split():
    labels = [0, 1] * 20  # perfectly balanced
    weights = _compute_class_weights(labels, device=torch.device("cpu"))
    assert weights is None


def test_compute_class_weights_returns_none_within_tolerance():
    # 22 live vs 20 spoof -> ratio 1.1, within CLASS_IMBALANCE_TOLERANCE=1.15
    labels = [0] * 22 + [1] * 20
    weights = _compute_class_weights(labels, device=torch.device("cpu"))
    assert weights is None


def test_compute_class_weights_activates_beyond_tolerance():
    # 40 live vs 10 spoof -> ratio 4.0, well beyond tolerance
    labels = [0] * 40 + [1] * 10
    weights = _compute_class_weights(labels, device=torch.device("cpu"))
    assert weights is not None
    assert weights.shape == (2,)
    # the minority class (spoof, label=1) must receive the larger weight
    assert weights[1] > weights[0]


def test_compute_class_weights_handles_degenerate_single_class():
    labels = [0] * 10  # no spoof samples at all
    weights = _compute_class_weights(labels, device=torch.device("cpu"))
    assert weights is None


def _make_placeholder_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (50, 50), color=color).save(path)


def test_train_real_smoke_run_on_synthetic_placeholder_images(tmp_path: Path):
    """PIPELINE VERIFICATION ONLY - not a meaningful model performance test.

    Runs the real (unmocked) training loop for 2 epochs on tiny synthetic
    placeholder images so the end-to-end mechanics (forward/backward pass
    with weight decay + label smoothing + class-weight safety net,
    checkpointing, logging) are proven to work together. The resulting
    checkpoint and losses carry no meaningful liveness-detection performance
    whatsoever.
    """
    raw_dir = tmp_path / "raw"
    live_dir = raw_dir / "live"
    spoof_dir = raw_dir / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)

    for i in range(30):
        _make_placeholder_image(live_dir / f"live_{i:03d}.jpg", color=(200, 180, 160))
    for i in range(15):
        _make_placeholder_image(spoof_dir / f"spoof_print_{i:03d}.jpg", color=(40, 40, 40))
    for i in range(15):
        _make_placeholder_image(spoof_dir / f"spoof_screen_{i:03d}.jpg", color=(10, 10, 200))

    config = _make_config(tmp_path, epochs=2, image_size=64)
    loaders = build_dataloaders(config)

    result = train(config, loaders, device=torch.device("cpu"))

    assert result.checkpoint_path.is_file()
    assert result.log_path.is_file()
    assert result.best_epoch in (1, 2)
    assert result.epochs_run == 2
    assert not (result.final_train_loss != result.final_train_loss)  # not NaN
    assert not (result.best_val_loss != result.best_val_loss)  # not NaN
