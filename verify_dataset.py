#!/usr/bin/env python
"""Pre-training dataset verification for real, self-collected LIVE/SPOOF images.

Run this after collecting real images into data/raw/live/ and data/raw/spoof/
and BEFORE running liveness_train.py. It never modifies or generates any
image - it only inspects what you placed on disk and reports pass/fail
against the same rules src/dataset.py enforces (reused directly, not
reimplemented, so this script can never drift from what training will
actually accept) plus extra human-review flags (blur, near-duplicates,
suspiciously flat/uniform images, low source resolution) that the training
pipeline itself does not check.

Usage:
    python verify_dataset.py --config configs/config.yaml
    python verify_dataset.py --raw-dir data/raw_staging   # verify a staging copy before touching data/raw/

Exit code 0 means every HARD requirement (folder structure, minimum counts,
valid naming, no leftover placeholder files, readable files) is satisfied.
A non-zero exit code means at least one hard requirement failed. WARNINGS
(blur/duplicates/low-variance/low-resolution) never affect the exit code -
only you can judge whether a flagged image is actually bad, so they are
printed for manual review rather than auto-rejected.

--raw-dir lets you verify a staging directory (with the same live/spoof
layout) independently of whatever currently sits in data/raw/ - this is
what makes a "collect -> verify -> clean -> train" order safe: you can
confirm your newly captured images are valid BEFORE deleting the old
placeholder set, rather than being forced to overwrite first and find out
after. Regardless of which directory is scanned, any file whose name
contains "placeholder" is a hard failure - real captures should never be
named that, so its presence means either the synthetic set hasn't been
fully removed yet or a real file was misnamed.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.dataset import (
    IMAGE_EXTENSIONS,
    LIVE_DIR_NAME,
    MIN_SAMPLES_PER_CLASS,
    SPOOF_DIR_NAME,
    SPOOF_LABEL,
    DatasetError,
    infer_attack_type,
)
from src.constants import TARGET_SAMPLES_PER_CLASS as _TARGET_SAMPLES_PER_CLASS
from src.engine import CLASS_IMBALANCE_TOLERANCE

# Re-exported from src/constants.py so the web layer can read the same
# target without importing this module (which pulls in cv2 + torch).
TARGET_SAMPLES_PER_CLASS = _TARGET_SAMPLES_PER_CLASS
BLUR_VARIANCE_THRESHOLD = 80.0  # Laplacian variance below this is flagged as possibly blurry
LOW_VARIANCE_THRESHOLD = 5.0  # pixel intensity std-dev below this is flagged as suspiciously flat/uniform
DUPLICATE_HAMMING_THRESHOLD = 5  # average-hash Hamming distance <= this is flagged as a likely near-duplicate
HASH_SIZE = 8  # 8x8 average hash -> 64-bit fingerprint
PLACEHOLDER_NAME_MARKER = "placeholder"  # any filename containing this is rejected outright, in any directory scanned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify a real, self-collected LIVE/SPOOF dataset before training.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml (default: configs/config.yaml)"
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Directory containing live/ and spoof/ subfolders to verify, overriding config.data.raw_dir. "
        "Use this to check a staging directory before it replaces data/raw/.",
    )
    return parser.parse_args()


def _discover(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _average_hash(image: Image.Image) -> np.ndarray:
    """8x8 average hash: resize, grayscale, threshold against the mean -> 64-bit boolean fingerprint."""
    small = image.convert("L").resize((HASH_SIZE, HASH_SIZE), Image.LANCZOS)
    pixels = np.asarray(small, dtype=float)
    return pixels > pixels.mean()


def _hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    raw_dir = Path(args.raw_dir) if args.raw_dir else Path(config.data.raw_dir)
    image_size = config.data.image_size

    hard_failures: list[str] = []
    warnings: list[str] = []

    print(f"Scanning '{raw_dir}' ...\n")

    live_dir = raw_dir / LIVE_DIR_NAME
    spoof_dir = raw_dir / SPOOF_DIR_NAME

    if not live_dir.is_dir():
        hard_failures.append(f"Missing required directory: '{live_dir}'")
    if not spoof_dir.is_dir():
        hard_failures.append(f"Missing required directory: '{spoof_dir}'")
    if hard_failures:
        _print_summary(hard_failures, warnings)
        return 1

    live_files = _discover(live_dir)
    spoof_files = _discover(spoof_dir)

    # ---- 0. Reject leftover/contaminating placeholder files outright ----
    # A mixed real+synthetic directory would otherwise pass every other check
    # (counts, naming, readability) while silently training on fake images.
    for path in live_files + spoof_files:
        if PLACEHOLDER_NAME_MARKER in path.name.lower():
            hard_failures.append(
                f"Placeholder file still present: '{path}'. Real captures must not contain "
                f"'{PLACEHOLDER_NAME_MARKER}' in their filename - remove or replace it before proceeding."
            )

    # ---- 1. Naming / attack-type validation (reuses src/dataset.py's own rule) ----
    attack_type_by_file: dict[Path, str] = {}
    for path in live_files:
        attack_type_by_file[path] = "none"
        if path.name.lower().startswith("spoof"):
            warnings.append(f"LIVE file looks misnamed (starts with 'spoof'), check it belongs in live/: '{path}'")

    for path in spoof_files:
        try:
            attack_type_by_file[path] = infer_attack_type(path.name, SPOOF_LABEL)
        except DatasetError as exc:
            hard_failures.append(str(exc))

    # ---- 2. Minimum / target counts ----
    live_count = len(live_files)
    spoof_count = len(spoof_files)
    attack_counts = Counter(attack_type_by_file[p] for p in spoof_files if p in attack_type_by_file)

    print(f"LIVE images found:  {live_count}")
    print(f"SPOOF images found: {spoof_count}  (print={attack_counts.get('print', 0)}, screen={attack_counts.get('screen', 0)})\n")

    if live_count < MIN_SAMPLES_PER_CLASS:
        hard_failures.append(
            f"Only {live_count} LIVE image(s); assignment requires at least {MIN_SAMPLES_PER_CLASS}."
        )
    if spoof_count < MIN_SAMPLES_PER_CLASS:
        hard_failures.append(
            f"Only {spoof_count} SPOOF image(s); assignment requires at least {MIN_SAMPLES_PER_CLASS}."
        )
    if live_count < TARGET_SAMPLES_PER_CLASS:
        warnings.append(f"LIVE count ({live_count}) is below the project target of {TARGET_SAMPLES_PER_CLASS}.")
    if spoof_count < TARGET_SAMPLES_PER_CLASS:
        warnings.append(f"SPOOF count ({spoof_count}) is below the project target of {TARGET_SAMPLES_PER_CLASS}.")
    if attack_counts.get("print", 0) == 0 and spoof_count > 0:
        hard_failures.append("No 'spoof_print_*' images found - both print and screen attack types are required.")
    if attack_counts.get("screen", 0) == 0 and spoof_count > 0:
        hard_failures.append("No 'spoof_screen_*' images found - both print and screen attack types are required.")

    print_count, screen_count = attack_counts.get("print", 0), attack_counts.get("screen", 0)
    if print_count and screen_count and abs(print_count - screen_count) / max(print_count, screen_count) > 0.15:
        warnings.append(
            f"Print ({print_count}) vs screen ({screen_count}) spoof sub-types are noticeably imbalanced; "
            "aim for roughly equal counts (DATASET_STRATEGY.md section 4)."
        )

    if live_count and spoof_count:
        ratio = max(live_count, spoof_count) / min(live_count, spoof_count)
        if ratio > CLASS_IMBALANCE_TOLERANCE:
            warnings.append(
                f"LIVE:SPOOF ratio is {ratio:.2f}:1, beyond the {CLASS_IMBALANCE_TOLERANCE} tolerance training "
                "treats as 'balanced enough' - the automatic class-weight safety net will engage."
            )

    # ---- 3. Per-image checks: corrupt, resolution, blur, low-variance ----
    hashes: dict[Path, np.ndarray] = {}
    for path in live_files + spoof_files:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image = image.convert("RGB")
                width, height = image.size
                if width < image_size or height < image_size:
                    warnings.append(
                        f"Low source resolution {width}x{height} (< {image_size}x{image_size}): '{path}'"
                    )

                gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                if laplacian_var < BLUR_VARIANCE_THRESHOLD:
                    warnings.append(f"Possibly blurry (sharpness={laplacian_var:.1f}): '{path}'")

                std_dev = float(np.std(gray))
                if std_dev < LOW_VARIANCE_THRESHOLD:
                    warnings.append(
                        f"Suspiciously flat/uniform image (std-dev={std_dev:.2f}) - verify this is a real "
                        f"photo, not a blank/placeholder frame: '{path}'"
                    )

                hashes[path] = _average_hash(image)
        except (UnidentifiedImageError, OSError) as exc:
            hard_failures.append(f"Corrupt or unreadable image: '{path}' ({exc})")

    # ---- 4. Near-duplicate detection, within each class only ----
    for group_name, group in (("LIVE", live_files), ("SPOOF", spoof_files)):
        for path_a, path_b in combinations(group, 2):
            if path_a not in hashes or path_b not in hashes:
                continue
            distance = _hamming_distance(hashes[path_a], hashes[path_b])
            if distance <= DUPLICATE_HAMMING_THRESHOLD:
                warnings.append(
                    f"Likely near-duplicate in {group_name} (hash distance={distance}): '{path_a}' vs '{path_b}'"
                )

    _print_summary(hard_failures, warnings)
    return 1 if hard_failures else 0


def _print_summary(hard_failures: list[str], warnings: list[str]) -> None:
    if warnings:
        print(f"WARNINGS ({len(warnings)}) - review manually, these do not block training:")
        for message in warnings:
            print(f"  - {message}")
        print()

    if hard_failures:
        print(f"HARD FAILURES ({len(hard_failures)}) - must fix before training:")
        for message in hard_failures:
            print(f"  - {message}")
        print("\nResult: FAIL - do not run liveness_train.py yet.")
    else:
        print("Result: PASS - all hard requirements satisfied. Safe to proceed to training.")


if __name__ == "__main__":
    sys.exit(main())
