"""Unit tests for src/utils.py (TESTING_STRATEGY.md section 4)."""

from __future__ import annotations

import logging

import pytest
import torch

from src.utils import get_device, make_generator, seed_everything, setup_logging


def test_seed_everything_produces_identical_torch_output_across_calls():
    seed_everything(42)
    first = torch.rand(3).tolist()

    seed_everything(42)
    second = torch.rand(3).tolist()

    assert first == second


def test_seed_everything_different_seeds_produce_different_output():
    seed_everything(1)
    first = torch.rand(3).tolist()

    seed_everything(2)
    second = torch.rand(3).tolist()

    assert first != second


def test_get_device_cpu():
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_auto_returns_valid_device():
    device = get_device("auto")
    assert device.type in ("cpu", "cuda")


def test_get_device_cuda_raises_when_unavailable():
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine; cannot test the unavailable-CUDA path")
    with pytest.raises(RuntimeError):
        get_device("cuda")


def test_get_device_rejects_unknown_preference():
    with pytest.raises(ValueError):
        get_device("tpu")


def test_make_generator_is_seeded_and_reproducible():
    gen1 = make_generator(42)
    gen2 = make_generator(42)

    assert gen1.initial_seed() == gen2.initial_seed() == 42

    tensor1 = torch.rand(3, generator=make_generator(123))
    tensor2 = torch.rand(3, generator=make_generator(123))
    assert torch.equal(tensor1, tensor2)


def test_setup_logging_returns_configured_logger_without_duplicate_handlers():
    logger1 = setup_logging(level=logging.DEBUG)
    logger2 = setup_logging(level=logging.INFO)

    assert logger1 is logger2
    assert len(logger1.handlers) == 1
    assert logger1.level == logging.INFO
    assert logger1.propagate is False
