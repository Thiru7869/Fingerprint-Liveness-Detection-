"""Training loop: epoch iteration, optimizer step, validation, checkpointing, CSV logging.

See TRAINING_PIPELINE.md sections 4 and 13-18 for the exact workflow this
module implements. This module only fits the model - it never touches
APCER, BPCER, or threshold calibration (src/calibration.py's responsibility,
per SYSTEM_ARCHITECTURE.md's module-responsibility split).
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.model import build_model, save_checkpoint

if TYPE_CHECKING:
    from src.config import Config

LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "timestamp"]


@dataclasses.dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run."""

    checkpoint_path: Path
    log_path: Path
    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    final_val_loss: float


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
) -> tuple[float, float]:
    """Run one epoch of training (optimizer given) or evaluation (optimizer=None).

    Returns (mean_loss, accuracy) over the whole loader. Accuracy here is a
    coarse training-health signal only, never a substitute for APCER/BPCER
    (TRAINING_PIPELINE.md section 14, METRICS.md section 4.1).
    """
    is_training = optimizer is not None
    model.train(mode=is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += batch_size

    mean_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return mean_loss, accuracy


def _append_log_row(log_path: Path, row: dict) -> None:
    is_new_file = not log_path.is_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)


def train(config: "Config", loaders: dict[str, DataLoader], device: torch.device) -> TrainingResult:
    """Full training loop (TRAINING_PIPELINE.md sections 4, 13): fit, validate, checkpoint, log.

    Saves the checkpoint with the lowest validation loss seen so far - never
    unconditionally the last epoch (TRAINING_PIPELINE.md section 15). Starts
    a fresh log file each call so re-running training does not append to a
    stale log from a previous run.
    """
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    criterion = nn.CrossEntropyLoss()

    checkpoint_path = Path(config.paths.checkpoint)
    log_path = Path(config.paths.logs_dir) / "train_log.csv"
    if log_path.is_file():
        log_path.unlink()

    best_val_loss = float("inf")
    best_epoch = -1
    final_train_loss = float("nan")
    final_val_loss = float("nan")

    for epoch in range(1, config.training.epochs + 1):
        train_loss, train_acc = _run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, loaders["val"], criterion, device, optimizer=None)

        _append_log_row(
            log_path,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            },
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                model, checkpoint_path, image_size=config.data.image_size, epoch=epoch, val_loss=val_loss
            )

        final_train_loss = train_loss
        final_val_loss = val_loss

    return TrainingResult(
        checkpoint_path=checkpoint_path,
        log_path=log_path,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
    )
