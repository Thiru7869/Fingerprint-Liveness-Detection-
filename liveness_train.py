#!/usr/bin/env python
"""Training entry point (IMPLEMENTATION_ROADMAP.md M4).

See TRAINING_PIPELINE.md for the full training workflow this script
orchestrates. Contains no business logic itself - it loads config, calls
into src/, and reports results (SYSTEM_ARCHITECTURE.md section 4).

Usage:
    python liveness_train.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.config import load_config
from src.dataset import build_dataloaders
from src.engine import train
from src.utils import get_device, seed_everything, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the fingerprint liveness (PAD) classifier.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml (default: configs/config.yaml)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging()

    config = load_config(args.config)
    seed_everything(config.seed)
    device = get_device(config.device)
    logger.info("Using device: %s", device)

    logger.info("Preparing data loaders (resizes/splits raw images into data/processed/ on first run)...")
    loaders = build_dataloaders(config)
    logger.info(
        "Dataset sizes - train=%d val=%d test=%d",
        len(loaders["train"].dataset),
        len(loaders["val"].dataset),
        len(loaders["test"].dataset),
    )

    logger.info(
        "Training backbone '%s' for up to %d epochs (Adam, lr=%s, weight_decay=%s, label_smoothing=%s, "
        "early_stopping_patience=%s)...",
        config.training.backbone,
        config.training.epochs,
        config.training.learning_rate,
        config.training.weight_decay,
        config.training.label_smoothing,
        config.training.early_stopping_patience,
    )
    result = train(config, loaders, device)

    logger.info(
        "Training complete after %d epoch(s)%s. Best checkpoint at epoch %d "
        "(val_loss=%.4f, final train_loss=%.4f, final val_loss=%.4f).",
        result.epochs_run,
        " (stopped early)" if result.stopped_early else "",
        result.best_epoch,
        result.best_val_loss,
        result.final_train_loss,
        result.final_val_loss,
    )
    logger.info("Checkpoint written to: %s", result.checkpoint_path)
    logger.info("Training log written to: %s", result.log_path)

    # Mirror the deliverable checkpoint to the repository root (PROJECT_STRUCTURE.md section 4).
    root_checkpoint = Path("liveness_model.pth")
    shutil.copy2(result.checkpoint_path, root_checkpoint)
    logger.info("Deliverable copy written to: %s", root_checkpoint)


if __name__ == "__main__":
    main()
