"""Dataset discovery, stratified splitting, manifest persistence, and DataLoader construction.

See DATASET_STRATEGY.md sections 3-11 for the full dataset strategy and
PIPELINE_DESIGN.md sections 4, 6, and 8 for the stage-by-stage behavior this
module implements.
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.transforms import build_base_transform, build_train_transform
from src.utils import make_generator

if TYPE_CHECKING:
    from src.config import Config

# Re-exported from src/constants.py (a torch-free module) so the web layer
# can import these without pulling torch in. Every existing
# `from src.dataset import IMAGE_EXTENSIONS`-style import keeps working.
from src.constants import (  # noqa: F401  (re-exported for backward compatibility)
    IMAGE_EXTENSIONS,
    LIVE_DIR_NAME,
    LIVE_LABEL,
    MANIFEST_COLUMNS,
    MIN_SAMPLES_PER_CLASS,
    SPOOF_DIR_NAME,
    SPOOF_LABEL,
)


class DatasetError(Exception):
    """Raised for dataset integrity problems: corrupt files, insufficient samples, empty stratification cells."""


@dataclasses.dataclass(frozen=True)
class ManifestEntry:
    """One row of data/processed/manifest.csv (DATASET_STRATEGY.md section 5)."""

    filepath: str
    label: int
    attack_type: str
    split: str


def infer_attack_type(filename: str, label: int) -> str:
    """Derive attack sub-type from filename prefix (DATASET_STRATEGY.md section 5).

    LIVE images have no attack sub-type ("none"). SPOOF images must be
    prefixed 'spoof_print' or 'spoof_screen'. Public (not module-private) so
    liveness_eval.py can reuse this exact logic for the per-attack-type
    APCER breakdown (TRAINING_IMPROVEMENTS_ANALYSIS.md) without duplicating
    the parsing rule.
    """
    if label == LIVE_LABEL:
        return "none"

    lowered = filename.lower()
    if lowered.startswith("spoof_print"):
        return "print"
    if lowered.startswith("spoof_screen"):
        return "screen"

    raise DatasetError(
        f"Cannot infer attack sub-type for SPOOF file '{filename}'; expected a filename prefixed with "
        "'spoof_print' or 'spoof_screen' (DATASET_STRATEGY.md section 5)"
    )


def _validate_image_readable(path: Path) -> None:
    """Raise DatasetError naming the file if it cannot be opened/verified as an image (PIPELINE_DESIGN.md section 4)."""
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise DatasetError(f"Corrupt or unreadable image file: '{path}' ({exc})") from exc


def _discover_raw_images(raw_dir: Path) -> list[tuple[Path, int]]:
    """Scan data/raw/{live,spoof}/ and return (filepath, label) pairs, validating readability."""
    live_dir = raw_dir / LIVE_DIR_NAME
    spoof_dir = raw_dir / SPOOF_DIR_NAME

    if not live_dir.is_dir():
        raise DatasetError(f"Missing required directory: '{live_dir}'")
    if not spoof_dir.is_dir():
        raise DatasetError(f"Missing required directory: '{spoof_dir}'")

    entries: list[tuple[Path, int]] = []
    for directory, label in ((live_dir, LIVE_LABEL), (spoof_dir, SPOOF_LABEL)):
        files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        for filepath in files:
            _validate_image_readable(filepath)
            entries.append((filepath, label))

    return entries


def _check_minimum_samples(entries: list[tuple[Path, int]]) -> None:
    """Raise DatasetError if either class falls below the assignment's 30-image floor (DATASET_STRATEGY.md section 4)."""
    live_count = sum(1 for _, label in entries if label == LIVE_LABEL)
    spoof_count = sum(1 for _, label in entries if label == SPOOF_LABEL)

    if live_count < MIN_SAMPLES_PER_CLASS:
        raise DatasetError(
            f"Only {live_count} LIVE image(s) found under data/raw/live/; "
            f"the assignment requires at least {MIN_SAMPLES_PER_CLASS} (DATASET_STRATEGY.md section 4)"
        )
    if spoof_count < MIN_SAMPLES_PER_CLASS:
        raise DatasetError(
            f"Only {spoof_count} SPOOF image(s) found under data/raw/spoof/; "
            f"the assignment requires at least {MIN_SAMPLES_PER_CLASS} (DATASET_STRATEGY.md section 4)"
        )


def _stratify_key(label: int, attack_type: str) -> str:
    return f"{label}:{attack_type}"


def _stratified_split(
    filepaths: list[str],
    keys: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Two-stage stratified split by class+attack-subtype (DATASET_STRATEGY.md section 6).

    Raises DatasetError if any stratification cell is too small to split
    (the documented empty-class edge case).
    """
    try:
        train_paths, remainder_paths, _, remainder_keys = train_test_split(
            filepaths, keys, train_size=train_ratio, random_state=seed, stratify=keys
        )
    except ValueError as exc:
        raise DatasetError(
            "Stratified train split failed - a class/attack-subtype cell is too small to split "
            f"(DATASET_STRATEGY.md section 6 edge-case handling): {exc}"
        ) from exc

    remainder_fraction_for_val = val_ratio / (val_ratio + test_ratio)
    try:
        val_paths, test_paths, _, _ = train_test_split(
            remainder_paths,
            remainder_keys,
            train_size=remainder_fraction_for_val,
            random_state=seed,
            stratify=remainder_keys,
        )
    except ValueError as exc:
        raise DatasetError(
            f"Stratified val/test split failed - a class/attack-subtype cell is too small to split: {exc}"
        ) from exc

    assignment: dict[str, str] = {}
    assignment.update({path: "train" for path in train_paths})
    assignment.update({path: "val" for path in val_paths})
    assignment.update({path: "test" for path in test_paths})
    return assignment


def _write_manifest(manifest_path: Path, entries: list[ManifestEntry]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for entry in entries:
            writer.writerow(dataclasses.asdict(entry))


def _read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [
            ManifestEntry(
                filepath=row["filepath"],
                label=int(row["label"]),
                attack_type=row["attack_type"],
                split=row["split"],
            )
            for row in reader
        ]


def build_manifest(
    raw_dir: Path,
    manifest_path: Path,
    split_ratios: tuple[float, float, float],
    seed: int,
) -> list[ManifestEntry]:
    """Build (or load, if already persisted) the manifest mapping every raw image to a split.

    Reproducibility: if manifest_path already exists, it is read back as-is
    rather than recomputed (DATASET_STRATEGY.md section 11) so re-running
    training never reshuffles which images are train/val/test. Deleting the
    manifest file is the explicit way to force a fresh re-split.
    """
    if manifest_path.is_file():
        return _read_manifest(manifest_path)

    raw_entries = _discover_raw_images(raw_dir)
    _check_minimum_samples(raw_entries)

    labeled_entries = [
        (filepath, label, infer_attack_type(filepath.name, label)) for filepath, label in raw_entries
    ]

    filepaths = [str(path) for path, _, _ in labeled_entries]
    keys = [_stratify_key(label, attack_type) for _, label, attack_type in labeled_entries]

    train_ratio, val_ratio, test_ratio = split_ratios
    assignment = _stratified_split(filepaths, keys, train_ratio, val_ratio, test_ratio, seed)

    manifest_entries = [
        ManifestEntry(filepath=str(path), label=label, attack_type=attack_type, split=assignment[str(path)])
        for path, label, attack_type in labeled_entries
    ]
    _write_manifest(manifest_path, manifest_entries)
    return manifest_entries


def _class_dir_name(label: int) -> str:
    return LIVE_DIR_NAME if label == LIVE_LABEL else SPOOF_DIR_NAME


def materialize_processed_images(manifest_entries: list[ManifestEntry], processed_dir: Path, image_size: int) -> None:
    """One-time resize+copy of every raw image into data/processed/{split}/{class}/ (DATASET_STRATEGY.md section 5).

    Idempotent: skips any file that already exists at its destination path,
    so re-running the pipeline does not redo work.
    """
    for entry in manifest_entries:
        source = Path(entry.filepath)
        destination_dir = processed_dir / entry.split / _class_dir_name(entry.label)
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / source.name

        if destination.exists():
            continue

        with Image.open(source) as image:
            resized = image.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
            resized.save(destination)


class LivenessDataset(Dataset):
    """PyTorch Dataset over one split's processed images (train/val/test)."""

    def __init__(self, processed_dir: Path, split: str, transform: Callable):
        self._transform = transform
        self._samples: list[tuple[Path, int]] = []

        for label, dir_name in ((LIVE_LABEL, LIVE_DIR_NAME), (SPOOF_LABEL, SPOOF_DIR_NAME)):
            split_class_dir = processed_dir / split / dir_name
            if not split_class_dir.is_dir():
                continue
            files = sorted(p for p in split_class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            self._samples.extend((filepath, label) for filepath in files)

        if not self._samples:
            raise DatasetError(f"No processed images found for split '{split}' under '{processed_dir / split}'")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        filepath, label = self._samples[index]
        with Image.open(filepath) as image:
            tensor = self._transform(image)
        return tensor, label

    @property
    def filepaths(self) -> list[Path]:
        return [path for path, _ in self._samples]

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self._samples]


def prepare_dataset(config: "Config") -> list[ManifestEntry]:
    """Full one-time data preparation: discover, split, manifest, resize+materialize.

    Safe to call on every run: reuses an existing manifest and skips already
    materialized processed images (DATASET_STRATEGY.md sections 5, 11).
    """
    raw_dir = Path(config.data.raw_dir)
    processed_dir = Path(config.data.processed_dir)
    manifest_path = Path(config.data.manifest_path)
    split_ratios = (config.data.split.train, config.data.split.val, config.data.split.test)

    manifest_entries = build_manifest(raw_dir, manifest_path, split_ratios, config.seed)
    materialize_processed_images(manifest_entries, processed_dir, config.data.image_size)
    return manifest_entries


def build_dataloaders(config: "Config") -> dict[str, DataLoader]:
    """Construct train/val/test DataLoaders from the processed dataset (TRAINING_PIPELINE.md sections 5, 8).

    Train loader is shuffled with a seeded generator; validation and test
    loaders are unshuffled so scores can be traced back to filenames.
    """
    prepare_dataset(config)

    processed_dir = Path(config.data.processed_dir)
    image_size = config.data.image_size
    batch_size = config.training.batch_size

    train_dataset = LivenessDataset(processed_dir, "train", build_train_transform(image_size))
    val_dataset = LivenessDataset(processed_dir, "val", build_base_transform(image_size))
    test_dataset = LivenessDataset(processed_dir, "test", build_base_transform(image_size))

    train_generator = make_generator(config.seed)

    return {
        "train": DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, generator=train_generator, drop_last=False
        ),
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False),
    }
