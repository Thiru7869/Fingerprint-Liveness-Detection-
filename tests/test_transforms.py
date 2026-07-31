"""Unit tests for src/transforms.py (TESTING_STRATEGY.md section 4)."""

from __future__ import annotations

import torch
from PIL import Image

from src.transforms import build_base_transform, build_train_transform

_IMAGE_SIZE = 224


def _make_dummy_image(mode: str = "RGB", size: tuple[int, int] = (300, 200)) -> Image.Image:
    return Image.new(mode, size, color=(128, 64, 200) if mode == "RGB" else 128)


def test_build_base_transform_output_shape_and_type():
    transform = build_base_transform(_IMAGE_SIZE)
    tensor = transform(_make_dummy_image())

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, _IMAGE_SIZE, _IMAGE_SIZE)
    assert tensor.dtype == torch.float32


def test_build_base_transform_handles_grayscale_input():
    transform = build_base_transform(_IMAGE_SIZE)
    tensor = transform(_make_dummy_image(mode="L"))

    assert tensor.shape == (3, _IMAGE_SIZE, _IMAGE_SIZE)


def test_build_base_transform_handles_rgba_input():
    transform = build_base_transform(_IMAGE_SIZE)
    tensor = transform(_make_dummy_image(mode="RGBA"))

    assert tensor.shape == (3, _IMAGE_SIZE, _IMAGE_SIZE)


def test_build_base_transform_is_deterministic():
    transform = build_base_transform(_IMAGE_SIZE)
    image = _make_dummy_image()

    first = transform(image)
    second = transform(image)

    assert torch.equal(first, second)


def test_build_train_transform_output_shape_matches_base():
    transform = build_train_transform(_IMAGE_SIZE)
    tensor = transform(_make_dummy_image())

    assert tensor.shape == (3, _IMAGE_SIZE, _IMAGE_SIZE)
    assert tensor.dtype == torch.float32


def test_build_train_transform_is_stochastic():
    torch.manual_seed(0)
    transform = build_train_transform(_IMAGE_SIZE)
    image = _make_dummy_image()

    torch.manual_seed(1)
    first = transform(image)
    torch.manual_seed(2)
    second = transform(image)

    assert not torch.equal(first, second)
