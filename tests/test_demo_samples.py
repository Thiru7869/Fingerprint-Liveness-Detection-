"""Tests for the synthetic demo gallery tiles.

The point of these tests is not that the tiles look nice - it's that the
generated illustrations can never be mistaken for, or promoted into, real
capture data. Each guard described in tools/generate_demo_samples.py is
asserted here so removing one fails the suite rather than silently widening
what counts as a "sample".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from web.backend.inference_service import (
    _DEMO_SAMPLE_NAME_PATTERN,
    _SAMPLE_NAME_PATTERN,
    InferenceService,
)

DEMO_DIR = Path("web/demo_samples")


@pytest.fixture
def service(tmp_path):
    """A service pointed at an empty real-samples dir and the real demo dir."""
    return InferenceService(samples_dir=tmp_path / "samples", demo_samples_dir=DEMO_DIR)


def test_demo_tiles_exist_so_the_gallery_is_never_empty():
    tiles = sorted(DEMO_DIR.glob("demo_*.png"))
    assert len(tiles) >= 6, "run tools/generate_demo_samples.py"


def test_demo_names_cannot_match_the_real_sample_pattern():
    """The guard that stops a demo tile being loaded as a real capture.

    If someone widens _SAMPLE_NAME_PATTERN, this fails loudly.
    """
    for tile in DEMO_DIR.glob("demo_*.png"):
        assert _SAMPLE_NAME_PATTERN.match(tile.name) is None, (
            f"{tile.name} matches the real-sample pattern - a generated image "
            f"could be served as a genuine capture"
        )
        assert _DEMO_SAMPLE_NAME_PATTERN.match(tile.name) is not None


def test_demo_tiles_live_outside_the_dataset_tree():
    """Generated images must never sit where the training pipeline looks."""
    resolved = DEMO_DIR.resolve()
    assert "data" not in resolved.parts, "demo tiles must not live under data/"
    assert not (Path("data") / "demo_samples").exists()


def test_list_samples_marks_demo_tiles_synthetic(service):
    samples = service.list_samples()
    assert samples, "expected the generated tiles to be discovered"
    assert all(s["synthetic"] for s in samples)
    assert {s["label_hint"] for s in samples} <= {"LIVE-STYLE", "PRINT-STYLE", "SCREEN-STYLE"}


def test_real_samples_sort_ahead_of_demo_tiles(tmp_path):
    """Dropping a real image into web/samples/ must need no code change."""
    real_dir = tmp_path / "samples"
    real_dir.mkdir()
    (real_dir / "live_1.jpg").write_bytes(b"not-a-real-jpeg-but-the-name-is-what-matters")

    service = InferenceService(samples_dir=real_dir, demo_samples_dir=DEMO_DIR)
    samples = service.list_samples()

    assert samples[0]["id"] == "live_1"
    assert samples[0]["synthetic"] is False
    assert all(s["synthetic"] for s in samples[1:])


def test_is_synthetic_sample_distinguishes_the_two_tiers(service):
    assert service.is_synthetic_sample("demo_live_1") is True
    assert service.is_synthetic_sample("demo_screen_2") is True
    assert service.is_synthetic_sample("live_1") is False
    assert service.is_synthetic_sample("spoof_3") is False


def test_resolve_sample_path_finds_demo_tiles(service):
    path = service.resolve_sample_path("demo_print_1")
    assert path is not None and path.exists()


def test_resolve_sample_path_rejects_traversal_and_unknown_names(service):
    for bad in ("../config", "demo_live_1/../../secret", "README", "..", ""):
        assert service.resolve_sample_path(bad) is None


def test_every_demo_tile_carries_a_visible_watermark():
    """The last-resort guard: a file that escapes the gallery self-identifies.

    Checked structurally rather than by OCR - the watermark is a darkened band
    running the full width at mid-height, so its absence shows up as that band
    matching the rows above it.
    """
    for tile in sorted(DEMO_DIR.glob("demo_*.png")):
        with Image.open(tile) as img:
            arr = np.asarray(img.convert("L")).astype(float)

        mid = arr.shape[0] // 2
        band = arr[mid - 8 : mid + 8, :].mean()
        above = arr[mid - 60 : mid - 40, :].mean()

        assert abs(band - above) > 8, f"{tile.name} has no detectable watermark band"
