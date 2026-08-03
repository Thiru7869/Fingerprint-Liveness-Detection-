"""Shared, race-safe helpers for saving captured dataset images to disk.

Used by capture_dataset.py (CLI - one operator pressing one key at a time,
no real concurrency) and web/backend/capture.py (a FastAPI process that can
receive a local capture and a paired phone upload at nearly the same time,
or two phone uploads racing each other). Kept here as the single
implementation of "how a captured image becomes a numbered file on disk" so
naming and no-overwrite behavior can never drift between entry points -
the same principle src/dataset.py's infer_attack_type() and
src/inference.py's score_image() already apply within the ML pipeline
itself, extended to this pre-pipeline data-collection layer.
"""

from __future__ import annotations

import re
from pathlib import Path

# From src/constants.py, not src/dataset.py: identical values, but this
# module must stay torch-free so the FastAPI process doesn't pay a ~37s
# torch import at startup just to save a captured image to disk.
from src.constants import IMAGE_EXTENSIONS

# The unverified-capture staging convention this whole project uses: nothing
# lands in data/raw/ (what the training pipeline actually reads) until it's
# passed verify_dataset.py. Not read from configs/config.yaml because it is
# a data-collection workflow convention, not a pipeline hyperparameter.
DEFAULT_STAGING_ROOT = Path("data/raw_staging")

# Generous ceiling on how many times save_captured_image() will advance past
# a collision before giving up - a real dataset never approaches this many
# files under one prefix; this only guards against an infinite loop.
_MAX_INDEX_ATTEMPTS = 10_000


def _iter_matching_captures(output_dir: Path, prefix: str):
    """Yield (path, index) for every file under output_dir matching '{prefix}_<digits>'.

    Shared by next_capture_index() and count_captures() so the "what counts
    as a capture for this prefix" rule has exactly one implementation.
    """
    if not output_dir.is_dir():
        return
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    for path in output_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = pattern.match(path.stem)
        if match:
            yield path, int(match.group(1))


def next_capture_index(output_dir: Path, prefix: str) -> int:
    """Return the next free '{prefix}_NNN' index by scanning existing files.

    Only files whose stem exactly matches '{prefix}_<digits>' count -
    unrelated files already sitting in the same directory (e.g. a prior
    trial batch named differently) never affect numbering or get
    overwritten. This is a hint for callers that want to preview the next
    filename (e.g. an on-screen overlay) - it is NOT a reservation, and is
    not by itself safe against concurrent writers. See save_captured_image()
    for the actual race-safe write.
    """
    highest = 0
    for _, index in _iter_matching_captures(output_dir, prefix):
        highest = max(highest, index)
    return highest + 1


def count_captures(output_dir: Path, prefix: str) -> int:
    """Count how many real files currently match '{prefix}_<digits>' under output_dir.

    Unlike next_capture_index(), this is an actual count, not "highest index
    + 1" - the two differ if any file has ever been deleted, leaving a gap.
    """
    return sum(1 for _ in _iter_matching_captures(output_dir, prefix))


def save_captured_image(image_bytes: bytes, prefix: str, output_dir: Path) -> Path:
    """Save raw image bytes to '{output_dir}/{prefix}_NNN.jpg', guaranteed never to overwrite.

    Race-safe by construction: rather than "scan for the next free index,
    then write" (safe for a single interactive operator, but not for a
    server that can receive concurrent requests - two uploads could compute
    the same "next free" index and one would silently clobber the other),
    each candidate path is opened with the OS-level exclusive-create mode
    ('xb', i.e. os.O_EXCL) and the index only advances if that exact path
    already exists. The filesystem guarantees at most one caller can win
    the create for any given index, so no two callers can ever save to the
    same filename.

    image_bytes is written as-is (already-encoded JPEG bytes expected,
    e.g. from cv2.imencode() or a browser's canvas.toBlob()) - this
    function does no image decoding/re-encoding, so a caller's original
    bytes are preserved exactly.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    index = next_capture_index(output_dir, prefix)

    for _ in range(_MAX_INDEX_ATTEMPTS):
        destination = output_dir / f"{prefix}_{index:03d}.jpg"
        try:
            with destination.open("xb") as handle:
                handle.write(image_bytes)
            return destination
        except FileExistsError:
            index += 1

    raise RuntimeError(
        f"Could not find a free index for prefix '{prefix}' under '{output_dir}' "
        f"after {_MAX_INDEX_ATTEMPTS} attempts."
    )
