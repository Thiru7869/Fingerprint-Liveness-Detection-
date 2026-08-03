"""Single-image scoring, decision, and timing logic.

Shared by CLI inference (liveness_infer.py), the webcam demo, calibration
(validation scoring), and evaluation (test scoring) - the single
implementation of "how a raw image becomes a LIVE/SPOOF decision"
(SYSTEM_ARCHITECTURE.md section 8, PIPELINE_DESIGN.md sections 15-16).
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from src.transforms import build_base_transform

LIVE_LABEL = 0
SPOOF_LABEL = 1


class InferenceError(Exception):
    """Raised when inference cannot proceed - e.g. no calibrated threshold is available yet."""


@dataclasses.dataclass(frozen=True)
class PredictionResult:
    """Single-image inference result (PIPELINE_DESIGN.md section 15)."""

    label: str  # "live" or "spoof"
    score: float  # s = P(LIVE), in [0, 1]
    confidence: float  # score if LIVE, 1 - score if SPOOF
    latency_ms: float  # preprocessing + forward pass time, excluding model load


@torch.no_grad()
def score_image(model: nn.Module, image: Image.Image, image_size: int, device: torch.device) -> float:
    """Score a single PIL image: returns s = P(LIVE) in [0,1] (PIPELINE_DESIGN.md section 16).

    Uses build_base_transform() only - never augmentation - matching the
    calibration-relevant, real-world preprocessing used at validation/test
    time (PIPELINE_DESIGN.md section 5).
    """
    transform = build_base_transform(image_size)
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    logits = model(tensor)
    probabilities = F.softmax(logits, dim=1)
    return float(probabilities[0, LIVE_LABEL].item())


def score_dataset(
    model: nn.Module,
    filepaths: Sequence[Union[str, Path]],
    image_size: int,
    device: torch.device,
) -> np.ndarray:
    """Score every image in a list of filepaths, in order, using the single score_image() implementation.

    Used by calibration (validation scoring, THRESHOLD_CALIBRATION.md section
    4) and evaluation (test scoring, EVALUATION_PLAN.md section 5) so both
    stages score images identically to real single-image inference.
    """
    scores = np.empty(len(filepaths), dtype=float)
    for index, filepath in enumerate(filepaths):
        with Image.open(filepath) as image:
            scores[index] = score_image(model, image, image_size, device)
    return scores


def decide(score: float, threshold: float) -> str:
    """Decision rule: LIVE if score >= threshold, else SPOOF (PIPELINE_DESIGN.md section 16)."""
    return "live" if score >= threshold else "spoof"


def predict(
    model: nn.Module,
    image_path: Union[str, Path],
    threshold: "float | None",
    image_size: int,
    device: torch.device,
) -> PredictionResult:
    """Full single-image inference: preprocess, score, decide, time it (PIPELINE_DESIGN.md section 15).

    Raises InferenceError if threshold is None: calibration has not produced
    an operating point yet (configs/config.yaml calibration.threshold is
    still null), so no decision can honestly be made
    (IMPLEMENTATION_ROADMAP.md M8 dependency note; never falls back to an
    undocumented default such as 0.5).
    """
    if threshold is None:
        raise InferenceError(
            "No calibrated threshold is available (configs/config.yaml calibration.threshold is null). "
            "Run calibration (liveness_eval.py) at least once before running inference."
        )

    start = time.perf_counter()
    with Image.open(image_path) as image:
        score = score_image(model, image, image_size, device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    label = decide(score, threshold)
    confidence = score if label == "live" else 1.0 - score

    return PredictionResult(label=label, score=score, confidence=confidence, latency_ms=elapsed_ms)


def predict_image(
    model: nn.Module,
    image: Image.Image,
    threshold: "float | None",
    image_size: int,
    device: torch.device,
) -> PredictionResult:
    """Full single-image inference from an already-loaded PIL Image, not a file path.

    Sibling to predict() for callers that already have image data in memory
    - e.g. the web backend's uploaded files or browser-captured webcam
    frames - and therefore have no file to open. Reuses the exact same
    score_image() and decide() primitives predict() uses, so no scoring or
    decision logic is duplicated; only the thin path-vs-bytes orchestration
    differs. predict() itself is unchanged and remains what the CLI scripts
    use.
    """
    if threshold is None:
        raise InferenceError(
            "No calibrated threshold is available (configs/config.yaml calibration.threshold is null). "
            "Run calibration (liveness_eval.py) at least once before running inference."
        )

    start = time.perf_counter()
    score = score_image(model, image, image_size, device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    label = decide(score, threshold)
    confidence = score if label == "live" else 1.0 - score

    return PredictionResult(label=label, score=score, confidence=confidence, latency_ms=elapsed_ms)
