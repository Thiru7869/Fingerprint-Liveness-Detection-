"""Preprocessing and train-only augmentation pipelines.

See PIPELINE_DESIGN.md sections 5 and 7, and TRAINING_PIPELINE.md sections 6
and 7, for the original preprocessing/augmentation sequence this module
implements, and TRAINING_IMPROVEMENTS_ANALYSIS.md for the probabilistic
composition and mild sensor-noise augmentation added on top of it.
`build_base_transform()` is the ONLY transform ever used at validation,
test, and inference time — augmentation is train-only.
"""

from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_ROTATION_DEGREES = 15
_COLOR_JITTER_FACTOR = 0.2
_HORIZONTAL_FLIP_PROBABILITY = 0.5
_RANDOM_RESIZED_CROP_SCALE = (0.9, 1.0)

# Each geometric/color transform below is applied independently with this
# probability (rather than unconditionally every time) so consecutive epochs
# see a more varied mix of augmentation combinations from the same small
# training set (TRAINING_IMPROVEMENTS_ANALYSIS.md).
_AUGMENTATION_PROBABILITY = 0.8

# Mild additive Gaussian noise on the [0,1]-scale tensor, simulating
# sensor/compression noise across different camera sources. Deliberately
# small: large enough to discourage the model keying on exact per-pixel
# sensor artifacts, far too small to erase the ridge/print-dot/screen-moire
# texture cues the model must actually learn (PIPELINE_DESIGN.md section 7's
# augmentation constraint).
_NOISE_STD = 0.02
_NOISE_PROBABILITY = 0.5


class _AddGaussianNoise:
    """Callable tensor transform: adds mild Gaussian noise with a fixed probability, then clamps to [0,1]."""

    def __init__(self, std: float, probability: float):
        self._std = std
        self._probability = probability

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self._probability:
            return tensor
        noise = torch.randn_like(tensor) * self._std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert grayscale/RGBA/etc. images to RGB uniformly (PIPELINE_DESIGN.md section 5)."""
    return image.convert("RGB")


def _normalization_transform() -> transforms.Normalize:
    """The single, shared ImageNet normalization definition (DATASET_STRATEGY.md section 8)."""
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def build_base_transform(image_size: int = 224) -> transforms.Compose:
    """Resize -> tensor -> ImageNet-normalize. The only transform used outside training."""
    return transforms.Compose(
        [
            transforms.Lambda(_to_rgb),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            _normalization_transform(),
        ]
    )


def build_train_transform(image_size: int = 224) -> transforms.Compose:
    """Base preprocessing plus train-only augmentation, inserted between resize and tensor conversion.

    Augmentation deliberately excludes transforms that could erase the
    live-vs-spoof texture cues (ridge continuity, print dot pattern, screen
    moire/glare) the model must learn (PIPELINE_DESIGN.md section 7). Each
    geometric/color transform is wrapped in RandomApply so it fires
    independently and probabilistically rather than every single time
    (TRAINING_IMPROVEMENTS_ANALYSIS.md), increasing the effective diversity
    of augmented views a small training set produces across epochs.
    """
    return transforms.Compose(
        [
            transforms.Lambda(_to_rgb),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=_ROTATION_DEGREES)], p=_AUGMENTATION_PROBABILITY
            ),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=_COLOR_JITTER_FACTOR, contrast=_COLOR_JITTER_FACTOR)],
                p=_AUGMENTATION_PROBABILITY,
            ),
            transforms.RandomHorizontalFlip(p=_HORIZONTAL_FLIP_PROBABILITY),
            transforms.RandomApply(
                [transforms.RandomResizedCrop(size=image_size, scale=_RANDOM_RESIZED_CROP_SCALE)],
                p=_AUGMENTATION_PROBABILITY,
            ),
            transforms.ToTensor(),
            _AddGaussianNoise(std=_NOISE_STD, probability=_NOISE_PROBABILITY),
            _normalization_transform(),
        ]
    )
