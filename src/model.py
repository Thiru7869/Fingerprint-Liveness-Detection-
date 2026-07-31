"""MobileNetV3-Small backbone construction and checkpoint I/O.

See MODEL_SELECTION.md for backbone selection rationale and
TRAINING_PIPELINE.md sections 9 and 15 for the exact head-replacement and
checkpoint-format contract this module implements.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Union

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

BACKBONE_NAME = "mobilenet_v3_small"
NUM_CLASSES = 2
CLASS_MAPPING: dict[int, str] = {0: "live", 1: "spoof"}

_REQUIRED_CHECKPOINT_KEYS = ("state_dict", "backbone", "image_size", "class_mapping")


class ModelError(Exception):
    """Raised when a model checkpoint is missing, malformed, or incompatible with this codebase."""


@dataclasses.dataclass(frozen=True)
class CheckpointMetadata:
    """Self-describing metadata stored alongside a checkpoint's state_dict."""

    backbone: str
    image_size: int
    class_mapping: dict[int, str]
    epoch: int
    val_loss: float


def build_model(pretrained: bool = True) -> nn.Module:
    """Construct MobileNetV3-Small with its classifier head replaced for 2-class LIVE/SPOOF output.

    Full fine-tuning, not linear probing: all backbone parameters remain
    trainable (MODEL_SELECTION.md section 9). The replaced head produces
    [live_logit, spoof_logit], matching the class-index convention in
    PIPELINE_DESIGN.md section 11.
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)

    return model


def save_checkpoint(
    model: nn.Module,
    path: Union[str, Path],
    image_size: int,
    epoch: int,
    val_loss: float,
) -> None:
    """Save model weights plus self-describing metadata (TRAINING_PIPELINE.md section 15).

    The checkpoint is reconstructible without depending on training-time code:
    it stores enough metadata (backbone name, image size, class mapping) for
    load_checkpoint() to rebuild an equivalent model from scratch.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "backbone": BACKBONE_NAME,
        "image_size": image_size,
        "class_mapping": CLASS_MAPPING,
        "epoch": epoch,
        "val_loss": val_loss,
    }
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    path: Union[str, Path], device: Union[torch.device, str] = "cpu"
) -> tuple[nn.Module, CheckpointMetadata]:
    """Load a checkpoint saved by save_checkpoint(), rebuilding the model and returning its metadata.

    Raises ModelError if the file is missing, malformed, or was saved with an
    incompatible backbone, rather than silently loading a mismatched model.
    The returned model is already moved to `device` and set to eval() mode.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise ModelError(f"Checkpoint file not found: '{checkpoint_path}'")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ModelError(f"Checkpoint '{checkpoint_path}' does not contain the expected dictionary format")

    for key in _REQUIRED_CHECKPOINT_KEYS:
        if key not in checkpoint:
            raise ModelError(f"Checkpoint '{checkpoint_path}' is missing required key: '{key}'")

    if checkpoint["backbone"] != BACKBONE_NAME:
        raise ModelError(
            f"Checkpoint '{checkpoint_path}' was saved with backbone '{checkpoint['backbone']}', "
            f"but this codebase only supports '{BACKBONE_NAME}'"
        )

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    metadata = CheckpointMetadata(
        backbone=checkpoint["backbone"],
        image_size=checkpoint["image_size"],
        class_mapping=checkpoint["class_mapping"],
        epoch=checkpoint.get("epoch", -1),
        val_loss=checkpoint.get("val_loss", float("nan")),
    )
    return model, metadata
