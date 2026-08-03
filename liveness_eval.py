#!/usr/bin/env python
"""Evaluation entry point (IMPLEMENTATION_ROADMAP.md M7).

See EVALUATION_PLAN.md for the full workflow this script orchestrates:
calibrate against validation, then evaluate the calibrated threshold once
against the held-out test split, generating all required and supplementary
plots plus metrics.json.

Usage:
    python liveness_eval.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from PIL import Image

from src.calibration import calibrate, write_calibrated_threshold
from src.config import load_config
from src.dataset import LivenessDataset, infer_attack_type, prepare_dataset
from src.inference import score_dataset, score_image
from src.metrics import (
    bootstrap_confidence_interval,
    compute_apcer_bpcer,
    compute_apcer_by_attack_type,
    compute_auc,
    compute_roc_points,
    confusion_at_threshold,
    find_eer,
    mean_latency_ms,
    sweep_thresholds,
)
from src.model import load_checkpoint
from src.transforms import build_base_transform
from src.utils import get_device, setup_logging
from src.visualization import (
    plot_apcer_bpcer_curve,
    plot_confusion_matrix,
    plot_det_curve,
    plot_roc_curve,
    plot_score_distribution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the fingerprint liveness (PAD) classifier.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml (default: configs/config.yaml)"
    )
    return parser.parse_args()


def _measure_mean_latency_ms(model, filepaths, image_size: int, device) -> float:
    """Mean single-image latency (preprocessing + forward pass), excluding model-load time (REQUIREMENTS.md NFR-1)."""
    latencies_ms = []
    for filepath in filepaths:
        start = time.perf_counter()
        with Image.open(filepath) as image:
            score_image(model, image, image_size, device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return mean_latency_ms(latencies_ms)


def main() -> None:
    args = parse_args()
    logger = setup_logging()

    config = load_config(args.config)
    device = get_device(config.device)
    logger.info("Using device: %s", device)

    prepare_dataset(config)
    processed_dir = Path(config.data.processed_dir)
    image_size = config.data.image_size

    val_dataset = LivenessDataset(processed_dir, "val", build_base_transform(image_size))
    test_dataset = LivenessDataset(processed_dir, "test", build_base_transform(image_size))

    logger.info("Loading trained checkpoint: %s", config.paths.checkpoint)
    model, _ = load_checkpoint(config.paths.checkpoint, device=device)

    logger.info("Calibrating threshold against the validation split (%d images)...", len(val_dataset))
    calibration_result = calibrate(
        model,
        val_dataset,
        image_size=image_size,
        device=device,
        target_bpcer=config.calibration.target_bpcer,
        threshold_sweep_step=config.calibration.threshold_sweep_step,
    )
    threshold = calibration_result.threshold
    logger.info(
        "Calibrated threshold = %.2f (validation APCER=%.4f, BPCER=%.4f; EER=%.4f at t=%.4f)",
        threshold,
        calibration_result.apcer_at_threshold,
        calibration_result.bpcer_at_threshold,
        calibration_result.eer.eer,
        calibration_result.eer.threshold,
    )
    write_calibrated_threshold(config.config_path, threshold)

    logger.info("Scoring the test split (%d images) at the calibrated threshold...", len(test_dataset))
    test_scores = score_dataset(model, test_dataset.filepaths, image_size, device)
    test_labels = test_dataset.labels

    test_apcer, test_bpcer = compute_apcer_bpcer(test_scores, test_labels, threshold)
    test_confusion = confusion_at_threshold(test_scores, test_labels, threshold)

    test_sweep = sweep_thresholds(test_scores, test_labels, step=config.calibration.threshold_sweep_step)
    test_eer = find_eer(test_sweep)
    fpr, tpr = compute_roc_points(test_sweep)
    auc = compute_auc(fpr, tpr)

    # Per-attack-type APCER breakdown (TRAINING_IMPROVEMENTS_ANALYSIS.md; assignment report question 5) -
    # reuses the same filename-prefix rule dataset.py already applies, so this never drifts from the manifest.
    test_attack_types = [
        infer_attack_type(Path(filepath).name, label) for filepath, label in zip(test_dataset.filepaths, test_labels)
    ]
    apcer_by_attack_type = compute_apcer_by_attack_type(test_scores, test_labels, test_attack_types, threshold)
    logger.info("APCER by attack type: %s", apcer_by_attack_type)

    # Bootstrap 95% CIs - quantifies how much to trust APCER/BPCER given how small the test set is
    # (RISKS_AND_LIMITATIONS.md section 3.13).
    confidence_intervals = bootstrap_confidence_interval(test_scores, test_labels, threshold)
    logger.info(
        "95%% CI - APCER: [%.4f, %.4f], BPCER: [%.4f, %.4f]",
        *confidence_intervals["apcer_ci"],
        *confidence_intervals["bpcer_ci"],
    )

    mean_latency = _measure_mean_latency_ms(model, test_dataset.filepaths, image_size, device)
    logger.info("Mean inference latency: %.2f ms (budget: <500 ms)", mean_latency)

    plots_dir = Path(config.paths.plots_dir)
    plot_score_distribution(test_scores, test_labels, threshold, plots_dir / "score_distribution.png")
    plot_apcer_bpcer_curve(calibration_result.sweep, threshold, plots_dir / "apcer_bpcer_curve.png")
    plot_roc_curve(fpr, tpr, auc, plots_dir / "roc_curve.png")
    plot_det_curve(test_sweep, plots_dir / "det_curve.png")
    plot_confusion_matrix(test_confusion, plots_dir / "confusion_matrix.png")
    logger.info("Plots written to: %s", plots_dir)

    metrics = {
        "threshold": threshold,
        "test": {
            "apcer": test_apcer,
            "bpcer": test_bpcer,
            "eer": test_eer.eer,
            "eer_threshold": test_eer.threshold,
            "auc": auc,
            "mean_inference_latency_ms": mean_latency,
            "confusion_matrix": test_confusion.as_dict(),
            "apcer_by_attack_type": apcer_by_attack_type,
            "apcer_ci_95": list(confidence_intervals["apcer_ci"]),
            "bpcer_ci_95": list(confidence_intervals["bpcer_ci"]),
        },
        "calibration": {
            "eer": calibration_result.eer.eer,
            "eer_threshold": calibration_result.eer.threshold,
            "apcer_at_threshold": calibration_result.apcer_at_threshold,
            "bpcer_at_threshold": calibration_result.bpcer_at_threshold,
        },
    }
    metrics_path = Path(config.paths.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    logger.info("Metrics written to: %s", metrics_path)

    # Deliverable mirrors at repository root (PROJECT_STRUCTURE.md section 4).
    shutil.copy2(plots_dir / "score_distribution.png", "score_distribution.png")
    shutil.copy2(plots_dir / "apcer_bpcer_curve.png", "apcer_bpcer_curve.png")
    logger.info("Deliverable plot copies written to repository root.")

    logger.info(
        "Evaluation complete. Test APCER=%.4f BPCER=%.4f EER=%.4f AUC=%.4f latency=%.2fms",
        test_apcer,
        test_bpcer,
        test_eer.eer,
        auc,
        mean_latency,
    )


if __name__ == "__main__":
    main()
