"""Preprocessing and train-only augmentation pipelines.

See PIPELINE_DESIGN.md sections 5 and 7, and TRAINING_PIPELINE.md sections 6
and 7, for the exact preprocessing/augmentation sequence this module
implements. `build_base_transform()` is the ONLY transform ever used at
validation, test, and inference time — augmentation is train-only.
"""

from __future__ import annotations

from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_ROTATION_DEGREES = 15
_COLOR_JITTER_FACTOR = 0.2
_HORIZONTAL_FLIP_PROBABILITY = 0.5
_RANDOM_RESIZED_CROP_SCALE = (0.9, 1.0)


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
    moire/glare) the model must learn (PIPELINE_DESIGN.md section 7).
    """
    return transforms.Compose(
        [
            transforms.Lambda(_to_rgb),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomRotation(degrees=_ROTATION_DEGREES),
            transforms.ColorJitter(brightness=_COLOR_JITTER_FACTOR, contrast=_COLOR_JITTER_FACTOR),
            transforms.RandomHorizontalFlip(p=_HORIZONTAL_FLIP_PROBABILITY),
            transforms.RandomResizedCrop(size=image_size, scale=_RANDOM_RESIZED_CROP_SCALE),
            transforms.ToTensor(),
            _normalization_transform(),
        ]
    )
