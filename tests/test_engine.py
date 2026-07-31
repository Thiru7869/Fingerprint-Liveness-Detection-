"""Unit tests for src/engine.py (TESTING_STRATEGY.md section 4).

Two tiers, matching the testing philosophy in TESTING_STRATEGY.md section 3:
1. A deterministic test that mocks `_run_epoch` to script an exact
   train/val-loss sequence, so the checkpoint-selection logic (best
   validation loss, not last epoch) can be verified by hand, independent of
   real gradient descent.
2. A small real (unmocked) smoke test on synthetic placeholder images,
   confirming the actual training loop runs end-to-end without error.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.config import CalibrationConfig, Config, DataConfig, PathsConfig, SplitConfig, TrainingConfig
from src.dataset import build_dataloaders
from src.engine import train
from src.model import load_checkpoint


def _make_config(tmp_path: Path, epochs: int, image_size: int = 32) -> Config:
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
            backbone="mobilenet_v3_small", batch_size=4, epochs=epochs, optimizer="adam", learning_rate=0.001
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


def test_train_checkpoints_the_lowest_validation_loss_epoch(tmp_path: Path):
    config = _make_config(tmp_path, epochs=4)

    # Trivial 1-batch loaders (content is irrelevant - _run_epoch is mocked).
    dummy_images = torch.zeros(2, 3, 32, 32)
    dummy_labels = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(dummy_images, dummy_labels), batch_size=2)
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

    # The saved checkpoint's own metadata must agree with what train() reported.
    _, metadata = load_checkpoint(result.checkpoint_path)
    assert metadata.epoch == 2
    assert metadata.val_loss == pytest.approx(0.30)


def test_train_log_has_exactly_one_row_per_epoch(tmp_path: Path):
    config = _make_config(tmp_path, epochs=3)

    dummy_images = torch.zeros(2, 3, 32, 32)
    dummy_labels = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(dummy_images, dummy_labels), batch_size=2)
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
    dummy_images = torch.zeros(2, 3, 32, 32)
    dummy_labels = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(dummy_images, dummy_labels), batch_size=2)
    loaders = {"train": loader, "val": loader, "test": loader}

    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5)] * 4):
        train(config, loaders, device=torch.device("cpu"))
    with patch("src.engine._run_epoch", side_effect=[(0.5, 0.5)] * 4):
        result = train(config, loaders, device=torch.device("cpu"))

    with result.log_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2  # not 4 - the second run replaced, not appended to, the first run's log


def _make_placeholder_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (50, 50), color=color).save(path)


def test_train_real_smoke_run_on_synthetic_placeholder_images(tmp_path: Path):
    """PIPELINE VERIFICATION ONLY - not a meaningful model performance test.

    Runs the real (unmocked) training loop for 2 epochs on tiny synthetic
    placeholder images so the end-to-end mechanics (forward/backward pass,
    checkpointing, logging) are proven to work. The resulting checkpoint and
    losses carry no meaningful liveness-detection performance whatsoever.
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
    assert not (result.final_train_loss != result.final_train_loss)  # not NaN
    assert not (result.best_val_loss != result.best_val_loss)  # not NaN
