#!/usr/bin/env python
"""Single-image inference entry point (IMPLEMENTATION_ROADMAP.md M8).

See PIPELINE_DESIGN.md section 15 for the inference workflow this script
orchestrates. Contains no business logic itself - it loads config, calls
into src/inference.py, and prints the result.

Usage:
    python liveness_infer.py --config configs/config.yaml --image path/to/image.jpg
"""

from __future__ import annotations

import argparse
import sys

from src.config import ConfigError, load_config
from src.inference import InferenceError, predict
from src.model import ModelError, load_checkpoint
from src.utils import get_device, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify a single fingerprint image as LIVE or SPOOF.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml (default: configs/config.yaml)"
    )
    parser.add_argument("--image", required=True, help="Path to the fingerprint image to classify")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    try:
        config = load_config(args.config)
        device = get_device(config.device)
        model, _ = load_checkpoint(config.paths.checkpoint, device=device)

        result = predict(
            model,
            args.image,
            threshold=config.calibration.threshold,
            image_size=config.data.image_size,
            device=device,
        )
    except (ConfigError, ModelError, InferenceError) as exc:
        logger.error(str(exc))
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    label_display = "LIVE" if result.label == "live" else "SPOOF"
    print(
        f"{label_display}  (confidence={result.confidence:.4f}, score={result.score:.4f}, "
        f"latency={result.latency_ms:.2f}ms)"
    )
    logger.info(
        "Prediction for '%s': %s (confidence=%.4f, score=%.4f, latency=%.2fms)",
        args.image,
        label_display,
        result.confidence,
        result.score,
        result.latency_ms,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
