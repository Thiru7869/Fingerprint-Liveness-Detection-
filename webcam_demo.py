#!/usr/bin/env python
"""Real-time webcam liveness demo (IMPLEMENTATION_ROADMAP.md M9, Assignment Part F - bonus).

Streams the default webcam, overlaying a LIVE/SPOOF prediction and
confidence on each frame, using the same calibrated threshold and scoring
logic as liveness_infer.py (src/inference.py) - PIPELINE_DESIGN.md's
"inference.py shared by CLI and webcam demo" design decision
(SYSTEM_ARCHITECTURE.md section 8).

Note on the assignment's "LIVE (checkmark) / SPOOF (cross)" framing:
OpenCV's built-in text rendering (Hershey fonts) does not reliably render
Unicode emoji glyphs, so this demo conveys the same live/reject signal with
plain, ASCII-safe text plus color coding (green "LIVE" / red "SPOOF")
instead of literal emoji characters.

Usage:
    python webcam_demo.py --config configs/config.yaml
Press 'q' to quit.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys

import cv2
from PIL import Image

from src.config import ConfigError, load_config
from src.inference import InferenceError, decide, score_image
from src.model import ModelError, load_checkpoint
from src.utils import get_device, setup_logging

_WINDOW_NAME = "Fingerprint Liveness Demo (press 'q' to quit)"
_LIVE_COLOR_BGR = (0, 200, 0)
_SPOOF_COLOR_BGR = (0, 0, 220)
_CAMERA_PROBE_TIMEOUT_SECONDS = 5.0
_MAX_CONSECUTIVE_FAILED_READS = 3


def _camera_probe_worker(camera_index: int, result_queue: "mp.Queue") -> None:
    """Child-process worker: try to open the camera and read exactly one frame."""
    capture = cv2.VideoCapture(camera_index)
    opened = capture.isOpened()
    was_read = False
    if opened:
        was_read, _ = capture.read()
    capture.release()
    result_queue.put(bool(opened and was_read))


def _camera_is_functional(camera_index: int, timeout_seconds: float) -> bool:
    """Probe whether the camera actually delivers a frame, with a hard process-level timeout.

    A thread-level timeout is not sufficient here: some VideoCapture backends
    block inside a native call that does not release the GIL, so even
    concurrent.futures' timeout would itself hang waiting for the GIL. A
    separate OS process can always be forcibly terminated regardless of what
    its native code is doing, which is what TESTING_STRATEGY.md section 14
    requires ("exits with a clear error message rather than hanging").
    """
    result_queue: "mp.Queue" = mp.Queue()
    process = mp.Process(target=_camera_probe_worker, args=(camera_index, result_queue), daemon=True)
    process.start()
    process.join(timeout=timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        return False

    return (not result_queue.empty()) and result_queue.get()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time webcam fingerprint liveness demo.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml (default: configs/config.yaml)"
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera device index (default: 0)")
    return parser.parse_args()


def _overlay_prediction(frame, label: str, confidence: float) -> None:
    """Draw the LIVE/SPOOF label and confidence onto a BGR frame in-place."""
    text = f"{'LIVE' if label == 'live' else 'SPOOF'}  {confidence * 100:.1f}%"
    color = _LIVE_COLOR_BGR if label == "live" else _SPOOF_COLOR_BGR
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    try:
        config = load_config(args.config)
        device = get_device(config.device)
        model, _ = load_checkpoint(config.paths.checkpoint, device=device)
        threshold = config.calibration.threshold
        if threshold is None:
            raise InferenceError(
                "No calibrated threshold is available (configs/config.yaml calibration.threshold is null). "
                "Run calibration (liveness_eval.py) at least once before running the webcam demo."
            )
    except (ConfigError, ModelError, InferenceError) as exc:
        logger.error(str(exc))
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    logger.info("Probing camera at device index %d (timeout %.0fs)...", args.camera_index, _CAMERA_PROBE_TIMEOUT_SECONDS)
    if not _camera_is_functional(args.camera_index, _CAMERA_PROBE_TIMEOUT_SECONDS):
        message = (
            f"Could not open a functional webcam at device index {args.camera_index} "
            f"(no frame delivered within {_CAMERA_PROBE_TIMEOUT_SECONDS:.0f}s). "
            "Check that a camera is physically connected and not held by another application."
        )
        logger.error(message)
        print(f"Error: {message}", file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        message = f"Webcam at device index {args.camera_index} passed the probe but could not be reopened."
        logger.error(message)
        print(f"Error: {message}", file=sys.stderr)
        capture.release()
        return 1

    logger.info("Webcam opened at device index %d. Press 'q' to quit.", args.camera_index)
    consecutive_failed_reads = 0

    try:
        while True:
            was_read, frame = capture.read()

            if not was_read:
                consecutive_failed_reads += 1
                logger.error(
                    "Failed to read a frame from the webcam (attempt %d/%d).",
                    consecutive_failed_reads,
                    _MAX_CONSECUTIVE_FAILED_READS,
                )
                if consecutive_failed_reads >= _MAX_CONSECUTIVE_FAILED_READS:
                    message = "The webcam stopped delivering frames; exiting rather than hanging."
                    logger.error(message)
                    print(f"Error: {message}", file=sys.stderr)
                    return 1
                continue

            consecutive_failed_reads = 0

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_frame)
            score = score_image(model, image, config.data.image_size, device)
            label = decide(score, threshold)
            confidence = score if label == "live" else 1.0 - score

            _overlay_prediction(frame, label, confidence)
            cv2.imshow(_WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Quit key pressed.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        logger.info("Webcam demo exited cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
