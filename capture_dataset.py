#!/usr/bin/env python
"""Interactive webcam capture tool for building the raw LIVE/SPOOF image set.

This is a data-collection utility, not part of the ML pipeline: it contains
no preprocessing, inference, or training logic and never touches src/config.py,
src/model.py, src/engine.py, or configs/config.yaml. It exists solely to save
webcam frames to disk with the sequential naming convention DATASET_STRATEGY.md
requires, so they can be checked with verify_dataset.py before ever reaching
the training pipeline.

Usage:
    python capture_dataset.py --output-dir data/raw_staging/live --prefix live
    python capture_dataset.py --output-dir data/raw_staging/spoof --prefix spoof_print --count 20

Controls (in the preview window): SPACE or 'c' captures the current frame,
'q' quits. Captured frames are saved at the camera's negotiated native
resolution - no resizing happens here, since resizing to the model's 224x224
input is the training pipeline's job (src/transforms.py), not this tool's.

Resolution selection: OpenCV's set()/get() on CAP_PROP_FRAME_WIDTH/HEIGHT
cannot be trusted alone - many DirectShow/MSMF backends report back whatever
value was requested even when the delivered frame doesn't actually match it.
On startup this tool probes a list of common candidate resolutions, reads one
real frame at each, and only trusts the frame's actual measured shape - then
selects the largest one that was genuinely confirmed. It also reports the
camera's CAP_PROP_AUTOFOCUS/CAP_PROP_FOCUS values where the backend exposes
them (many fixed-focus webcams do not; a reported -1 typically means
"unsupported by this device/backend", not "focus is at position -1").
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

from src.dataset import IMAGE_EXTENSIONS
from src.utils import setup_logging

_WINDOW_NAME = "Dataset Capture  (SPACE/c = capture, q = quit)"
_MAX_CONSECUTIVE_FAILED_READS = 5
_OVERLAY_COLOR_BGR = (0, 220, 0)

# Common webcam resolutions, largest first is irrelevant here - the probe
# tries every candidate and ranks by what's actually confirmed afterward.
_CANDIDATE_RESOLUTIONS = [
    (640, 480),
    (800, 600),
    (1024, 768),
    (1280, 720),
    (1280, 960),
    (1600, 900),
    (1600, 1200),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture dataset images from a webcam, saved sequentially and never overwritten."
    )
    parser.add_argument(
        "--output-dir", required=True, help="Destination directory, e.g. data/raw_staging/live"
    )
    parser.add_argument(
        "--prefix", required=True, help="Filename prefix, e.g. 'live', 'spoof_print', 'spoof_screen'"
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera device index (default: 0)")
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Stop automatically after this many NEW captures this run (default: unlimited, quit with 'q')",
    )
    return parser.parse_args()


def _next_index(output_dir: Path, prefix: str) -> int:
    """Return the next free '{prefix}_NNN' index by scanning existing files.

    Only files whose stem exactly matches '{prefix}_<digits>' count - unrelated
    files already sitting in the same directory (e.g. a prior trial batch
    named differently) never affect numbering or get overwritten.
    """
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    highest = 0
    if output_dir.is_dir():
        for path in output_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            match = pattern.match(path.stem)
            if match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


_CANDIDATE_RESOLUTIONS_DESC = sorted(_CANDIDATE_RESOLUTIONS, key=lambda size: size[0] * size[1], reverse=True)


def _try_resolution(capture: "cv2.VideoCapture", width: int, height: int) -> "tuple[int, int] | None":
    """Request one candidate resolution and confirm it via an actual delivered frame's measured shape.

    A throwaway frame is read and discarded before the one actually measured
    - on at least one tested backend (MSMF on Windows) the very next frame
    after set() can still reflect the previous mode, so a single immediate
    read is not reliable confirmation on its own. Returns None if this
    backend/driver rejects the mode outright, including the case where
    read() raises cv2.error rather than returning False (observed on the
    same backend for several odd candidate sizes).
    """
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    try:
        capture.read()  # throwaway - lets the mode change settle
        was_read, frame = capture.read()
    except cv2.error:
        return None
    if not was_read or frame is None:
        return None
    actual_height, actual_width = frame.shape[:2]
    return actual_width, actual_height


def _probe_supported_resolutions(capture: "cv2.VideoCapture") -> list[tuple[int, int]]:
    """Enumerate every candidate resolution the camera confirms it can deliver, most pixels first.

    Diagnostic use only - not called during normal tool startup. Cycling
    through every candidate in one session is what destabilized this same
    camera's MSMF capture graph during testing (every mode after the first
    silently degraded to 640x480, even though 1280x720 works cleanly when
    requested directly) - see _select_best_resolution for the strategy
    normal startup actually uses to avoid that.
    """
    confirmed: set[tuple[int, int]] = set()
    for width, height in _CANDIDATE_RESOLUTIONS_DESC:
        result = _try_resolution(capture, width, height)
        if result is not None:
            confirmed.add(result)
    return sorted(confirmed, key=lambda size: size[0] * size[1], reverse=True)


def _select_best_resolution(capture: "cv2.VideoCapture", logger) -> tuple[int, int]:
    """Try candidates from highest to lowest resolution, stopping at the first confirmed success.

    This - not exhaustively probing every candidate and picking the best
    afterward - is what normal tool startup uses: testing found that rapidly
    cycling through many resolution changes in one session can destabilize
    at least one real backend (MSMF on Windows) into falling back to 640x480
    for every subsequent request, even though a single direct request for a
    much higher resolution (1280x720) succeeds reliably. Stopping at the
    first success keeps the number of mode switches minimal.
    """
    for width, height in _CANDIDATE_RESOLUTIONS_DESC:
        result = _try_resolution(capture, width, height)
        if result is not None:
            logger.info("Selected resolution %dx%d (requested %dx%d).", result[0], result[1], width, height)
            return result
    raise RuntimeError("Camera did not deliver a frame at any candidate resolution.")


def _report_focus_properties(capture: "cv2.VideoCapture", logger) -> None:
    """Report CAP_PROP_AUTOFOCUS/CAP_PROP_FOCUS if the backend exposes them.

    Read-only - this never attempts to change focus. Many consumer webcams
    are fixed-focus and simply don't expose these controls through OpenCV;
    on those devices both values typically read back as -1, which this
    reports plainly rather than guessing at an interpretation.
    """
    autofocus = capture.get(cv2.CAP_PROP_AUTOFOCUS)
    focus = capture.get(cv2.CAP_PROP_FOCUS)
    logger.info(
        "Focus properties reported by backend - CAP_PROP_AUTOFOCUS=%s, CAP_PROP_FOCUS=%s "
        "(a value of -1 typically means the device/backend does not expose this control, "
        "which is common on fixed-focus webcams).",
        autofocus,
        focus,
    )
    print(f"Autofocus property: {autofocus}   Focus property: {focus}")


def _overlay_status(frame, filename: str, captured_this_run: int, target: "int | None") -> None:
    progress = f"{captured_this_run}/{target}" if target is not None else str(captured_this_run)
    lines = [
        f"Next file: {filename}",
        f"Captured this session: {progress}",
        "SPACE/c = capture   q = quit",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line, (20, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _OVERLAY_COLOR_BGR, 2, cv2.LINE_AA
        )


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.camera_index)

    if not capture.isOpened():
        message = f"Could not open webcam at device index {args.camera_index}."
        logger.error(message)
        print(f"Error: {message}", file=sys.stderr)
        capture.release()
        return 1

    _report_focus_properties(capture, logger)
    actual_width, actual_height = _select_best_resolution(capture, logger)
    logger.info(
        "Webcam opened at device index %d (selected %dx%d, the highest confirmed-working resolution). "
        "Saving to '%s' with prefix '%s'.",
        args.camera_index,
        actual_width,
        actual_height,
        output_dir,
        args.prefix,
    )
    print(f"Selected resolution: {actual_width}x{actual_height}")

    next_index = _next_index(output_dir, args.prefix)
    captured_this_run = 0
    consecutive_failed_reads = 0

    try:
        while True:
            was_read, frame = capture.read()
            if not was_read:
                consecutive_failed_reads += 1
                if consecutive_failed_reads >= _MAX_CONSECUTIVE_FAILED_READS:
                    message = "The webcam stopped delivering frames; exiting rather than hanging."
                    logger.error(message)
                    print(f"Error: {message}", file=sys.stderr)
                    return 1
                continue
            consecutive_failed_reads = 0

            filename = f"{args.prefix}_{next_index:03d}.jpg"
            destination = output_dir / filename

            display_frame = frame.copy()
            _overlay_status(display_frame, filename, captured_this_run, args.count)
            cv2.imshow(_WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit key pressed.")
                break

            if key in (ord(" "), ord("c")):
                if destination.exists():
                    # _next_index already prevents this in normal use; guarded
                    # anyway in case a file with the same name was dropped in
                    # mid-session, so an existing file can never be overwritten.
                    logger.error("Refusing to overwrite existing file: %s", destination)
                    print(f"Error: '{destination}' already exists - skipping this index.", file=sys.stderr)
                    next_index += 1
                    continue

                # Save the raw, un-annotated frame - never the overlaid preview copy.
                cv2.imwrite(str(destination), frame)
                print(f"Saved: {destination}  ({frame.shape[1]}x{frame.shape[0]})")
                logger.info("Saved capture: %s (%dx%d)", destination, frame.shape[1], frame.shape[0])
                captured_this_run += 1
                next_index += 1

                if args.count is not None and captured_this_run >= args.count:
                    logger.info("Reached target count of %d captures for this run.", args.count)
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"\nDone. {captured_this_run} image(s) saved to '{output_dir}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
