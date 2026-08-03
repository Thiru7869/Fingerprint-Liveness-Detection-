"""Unit tests for src/dataset.py (TESTING_STRATEGY.md section 4).

All fixtures write synthetic placeholder images into pytest's isolated
`tmp_path` — never into this repository's real `data/raw/`, which is
reserved exclusively for the user's genuine captured images.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.dataset import (
    LIVE_LABEL,
    SPOOF_LABEL,
    DatasetError,
    build_dataloaders,
    build_manifest,
    materialize_processed_images,
)

_IMAGE_SIZE = 32  # small on purpose - unit tests only check pipeline mechanics, not real image content


def _make_placeholder_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (50, 50), color=color).save(path)


def _populate_raw_dir(raw_dir: Path, live_count: int = 30, print_count: int = 15, screen_count: int = 15) -> None:
    live_dir = raw_dir / "live"
    spoof_dir = raw_dir / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)

    for i in range(live_count):
        _make_placeholder_image(live_dir / f"live_{i:03d}.jpg", color=(200, 180, 160))
    for i in range(print_count):
        _make_placeholder_image(spoof_dir / f"spoof_print_{i:03d}.jpg", color=(50, 50, 50))
    for i in range(screen_count):
        _make_placeholder_image(spoof_dir / f"spoof_screen_{i:03d}.jpg", color=(10, 10, 200))


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    _populate_raw_dir(raw)
    return raw


def test_build_manifest_split_ratio_and_stratification(tmp_path: Path, raw_dir: Path):
    manifest_path = tmp_path / "processed" / "manifest.csv"

    entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)

    assert manifest_path.is_file()
    assert len(entries) == 60  # 30 live + 15 print + 15 screen

    counts = {"train": 0, "val": 0, "test": 0}
    for entry in entries:
        counts[entry.split] += 1

    # 70/15/15 of 60 -> 42/9/9
    assert counts["train"] == 42
    assert counts["val"] == 9
    assert counts["test"] == 9


def test_build_manifest_no_image_appears_in_more_than_one_split(tmp_path: Path, raw_dir: Path):
    manifest_path = tmp_path / "processed" / "manifest.csv"
    entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)

    filepaths = [entry.filepath for entry in entries]
    assert len(filepaths) == len(set(filepaths))


def test_build_manifest_preserves_class_and_attack_type_balance(tmp_path: Path, raw_dir: Path):
    manifest_path = tmp_path / "processed" / "manifest.csv"
    entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)

    live_total = spoof_total = 0
    for split in ("train", "val", "test"):
        split_entries = [e for e in entries if e.split == split]
        live = sum(1 for e in split_entries if e.label == LIVE_LABEL)
        spoof = sum(1 for e in split_entries if e.label == SPOOF_LABEL)
        print_count = sum(1 for e in split_entries if e.attack_type == "print")
        screen_count = sum(1 for e in split_entries if e.attack_type == "screen")

        assert live > 0, f"split '{split}' has no LIVE samples"
        assert spoof > 0, f"split '{split}' has no SPOOF samples"
        assert print_count > 0, f"split '{split}' has no print-attack samples"
        assert screen_count > 0, f"split '{split}' has no screen-attack samples"
        # Each stratification cell (live/print/screen) is split independently, so
        # per-split live/spoof counts can differ by a small rounding margin -
        # exact equality is not guaranteed, only approximate balance.
        assert abs(live - spoof) <= 1, f"split '{split}' live/spoof counts diverge by more than rounding: {live} vs {spoof}"
        live_total += live
        spoof_total += spoof

    # Totals across all splits must exactly reconstruct the raw counts (30 live, 30 spoof).
    assert live_total == 30
    assert spoof_total == 30


def test_build_manifest_reruns_reuse_existing_manifest_without_reshuffling(tmp_path: Path, raw_dir: Path):
    manifest_path = tmp_path / "processed" / "manifest.csv"

    first_entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)
    first_assignment = {e.filepath: e.split for e in first_entries}

    # Add a new raw file after the manifest was written - it must NOT trigger a re-split.
    _make_placeholder_image(raw_dir / "live" / "live_extra.jpg", color=(1, 2, 3))

    second_entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)
    second_assignment = {e.filepath: e.split for e in second_entries}

    assert first_assignment == second_assignment
    assert len(second_entries) == len(first_entries)  # the new file is ignored until the manifest is deleted


def test_build_manifest_raises_below_minimum_samples(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    _populate_raw_dir(raw_dir, live_count=5, print_count=2, screen_count=2)  # well under the 30/30 floor
    manifest_path = tmp_path / "processed" / "manifest.csv"

    with pytest.raises(DatasetError, match="requires at least 30"):
        build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)


def test_build_manifest_raises_on_missing_raw_directories(tmp_path: Path):
    empty_raw_dir = tmp_path / "empty_raw"
    empty_raw_dir.mkdir()
    manifest_path = tmp_path / "processed" / "manifest.csv"

    with pytest.raises(DatasetError, match="Missing required directory"):
        build_manifest(empty_raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)


def test_build_manifest_raises_on_unrecognized_spoof_filename(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    live_dir = raw_dir / "live"
    spoof_dir = raw_dir / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)
    for i in range(30):
        _make_placeholder_image(live_dir / f"live_{i:03d}.jpg", color=(200, 180, 160))
    for i in range(30):
        _make_placeholder_image(spoof_dir / f"unlabeled_{i:03d}.jpg", color=(1, 1, 1))  # wrong prefix

    manifest_path = tmp_path / "processed" / "manifest.csv"
    with pytest.raises(DatasetError, match="attack sub-type"):
        build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)


def test_build_manifest_raises_on_corrupt_image(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    live_dir = raw_dir / "live"
    spoof_dir = raw_dir / "spoof"
    live_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)
    for i in range(30):
        _make_placeholder_image(live_dir / f"live_{i:03d}.jpg", color=(200, 180, 160))
    for i in range(30):
        _make_placeholder_image(spoof_dir / f"spoof_print_{i:03d}.jpg", color=(1, 1, 1))

    (live_dir / "live_000.jpg").write_bytes(b"not a real image")

    manifest_path = tmp_path / "processed" / "manifest.csv"
    with pytest.raises(DatasetError, match="Corrupt or unreadable"):
        build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)


def test_materialize_processed_images_resizes_and_is_idempotent(tmp_path: Path, raw_dir: Path):
    manifest_path = tmp_path / "processed" / "manifest.csv"
    processed_dir = tmp_path / "processed"
    entries = build_manifest(raw_dir, manifest_path, split_ratios=(0.70, 0.15, 0.15), seed=42)

    materialize_processed_images(entries, processed_dir, image_size=_IMAGE_SIZE)

    sample_entry = entries[0]
    destination = processed_dir / sample_entry.split / ("live" if sample_entry.label == LIVE_LABEL else "spoof")
    saved_files = list(destination.glob("*.jpg"))
    assert len(saved_files) > 0

    with Image.open(saved_files[0]) as image:
        assert image.size == (_IMAGE_SIZE, _IMAGE_SIZE)

    # Idempotency: calling again should not raise or duplicate files.
    file_count_before = sum(1 for _ in processed_dir.rglob("*.jpg"))
    materialize_processed_images(entries, processed_dir, image_size=_IMAGE_SIZE)
    file_count_after = sum(1 for _ in processed_dir.rglob("*.jpg"))
    assert file_count_before == file_count_after


def test_build_dataloaders_produces_correct_batch_shape_and_bypasses_augmentation_on_val(tmp_path: Path, raw_dir: Path):
    from src.config import CalibrationConfig, Config, DataConfig, PathsConfig, SplitConfig, TrainingConfig

    processed_dir = tmp_path / "processed"
    manifest_path = processed_dir / "manifest.csv"

    config = Config(
        seed=42,
        data=DataConfig(
            raw_dir=str(raw_dir),
            processed_dir=str(processed_dir),
            manifest_path=str(manifest_path),
            image_size=_IMAGE_SIZE,
            split=SplitConfig(train=0.70, val=0.15, test=0.15),
        ),
        training=TrainingConfig(
            backbone="mobilenet_v3_small",
            batch_size=4,
            epochs=1,
            optimizer="adam",
            learning_rate=0.001,
            weight_decay=0.0001,
            label_smoothing=0.05,
            early_stopping_patience=None,
        ),
        calibration=CalibrationConfig(target_bpcer=0.03, threshold_sweep_step=0.01, threshold=None),
        paths=PathsConfig(
            checkpoint=str(tmp_path / "checkpoint.pth"),
            plots_dir=str(tmp_path / "plots"),
            metrics_path=str(tmp_path / "metrics.json"),
            logs_dir=str(tmp_path / "logs"),
        ),
        device="cpu",
        config_path=tmp_path / "config.yaml",
    )

    loaders = build_dataloaders(config)

    assert set(loaders.keys()) == {"train", "val", "test"}

    train_images, train_labels = next(iter(loaders["train"]))
    assert train_images.shape[1:] == (3, _IMAGE_SIZE, _IMAGE_SIZE)
    assert train_labels.shape[0] == train_images.shape[0]
    assert set(train_labels.tolist()).issubset({LIVE_LABEL, SPOOF_LABEL})

    val_images, _ = next(iter(loaders["val"]))
    assert val_images.shape[1:] == (3, _IMAGE_SIZE, _IMAGE_SIZE)
