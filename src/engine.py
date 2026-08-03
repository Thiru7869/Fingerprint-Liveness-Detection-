"""Training loop: epoch iteration, optimizer step, validation, checkpointing, CSV logging.

See TRAINING_PIPELINE.md sections 4 and 13-18 for the exact workflow this
module implements, and TRAINING_IMPROVEMENTS_ANALYSIS.md for the
regularization/robustness additions (weight decay, label smoothing,
class-weight safety net, opt-in early stopping) layered on top of that
original workflow. This module only fits the model - it never touches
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

from src.metrics import LIVE_LABEL, SPOOF_LABEL
from src.model import build_model, save_checkpoint

if TYPE_CHECKING:
    from src.config import Config

LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "timestamp"]

# REQUIREMENTS.md FR-6: the assignment fixes a 20-epoch minimum. Early
# stopping (opt-in via training.early_stopping_patience) must never
# terminate a run before this many epochs have completed, regardless of the
# configured patience value.
ASSIGNMENT_MIN_EPOCHS = 20

# A train split within this ratio of 1:1 is treated as "balanced enough" and
# left on the simple unweighted loss (DATASET_STRATEGY.md section 10's
# documented default); beyond it, inverse-frequency class weighting kicks in
# automatically as a safety net for real-world collection that lands
# imperfectly balanced (TRAINING_IMPROVEMENTS_ANALYSIS.md).
CLASS_IMBALANCE_TOLERANCE = 1.15


@dataclasses.dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run."""

    checkpoint_path: Path
    log_path: Path
    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    final_val_loss: float
    epochs_run: int
    stopped_early: bool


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


def _compute_class_weights(labels: list[int], device: torch.device) -> Optional[torch.Tensor]:
    """Inverse-frequency class weights for CrossEntropyLoss, or None if the split is close enough to balanced.

    Safety net for real-world data collection that doesn't land exactly at
    the documented 1:1 target (DATASET_STRATEGY.md section 10): rather than
    silently assuming perfect balance always holds, this measures the
    *actual* train-split composition every run and only intervenes when the
    imbalance exceeds CLASS_IMBALANCE_TOLERANCE - so a genuinely balanced
    split (the common case) is completely unaffected.
    """
    live_count = sum(1 for label in labels if label == LIVE_LABEL)
    spoof_count = sum(1 for label in labels if label == SPOOF_LABEL)

    if live_count == 0 or spoof_count == 0:
        return None  # degenerate split; not this function's job to raise, just don't divide by zero

    ratio = max(live_count, spoof_count) / min(live_count, spoof_count)
    if ratio <= CLASS_IMBALANCE_TOLERANCE:
        return None

    total = live_count + spoof_count
    live_weight = total / (2 * live_count)
    spoof_weight = total / (2 * spoof_count)
    weights = torch.zeros(2, dtype=torch.float32)
    weights[LIVE_LABEL] = live_weight
    weights[SPOOF_LABEL] = spoof_weight
    return weights.to(device)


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

    Adam's optimizer/lr and CrossEntropyLoss remain exactly what
    REQUIREMENTS.md FR-6 fixes; weight_decay, label_smoothing, an automatic
    class-weight safety net, and opt-in early stopping (never below
    ASSIGNMENT_MIN_EPOCHS) are additive regularization/robustness layered on
    top (TRAINING_IMPROVEMENTS_ANALYSIS.md).
    """
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay
    )

    class_weights = _compute_class_weights(loaders["train"].dataset.labels, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.training.label_smoothing)

    checkpoint_path = Path(config.paths.checkpoint)
    log_path = Path(config.paths.logs_dir) / "train_log.csv"
    if log_path.is_file():
        log_path.unlink()

    best_val_loss = float("inf")
    best_epoch = -1
    final_train_loss = float("nan")
    final_val_loss = float("nan")
    epochs_since_improvement = 0
    epochs_run = 0
    stopped_early = False

    for epoch in range(1, config.training.epochs + 1):
        train_loss, train_acc = _run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, loaders["val"], criterion, device, optimizer=None)
        epochs_run = epoch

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
            epochs_since_improvement = 0
            save_checkpoint(
                model, checkpoint_path, image_size=config.data.image_size, epoch=epoch, val_loss=val_loss
            )
        else:
            epochs_since_improvement += 1

        final_train_loss = train_loss
        final_val_loss = val_loss

        patience = config.training.early_stopping_patience
        if patience is not None and epoch >= ASSIGNMENT_MIN_EPOCHS and epochs_since_improvement >= patience:
            stopped_early = True
            break

    return TrainingResult(
        checkpoint_path=checkpoint_path,
        log_path=log_path,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        epochs_run=epochs_run,
        stopped_early=stopped_early,
    )
