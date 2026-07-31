"""Global seeding, device selection, and logging setup.

See SYSTEM_ARCHITECTURE.md section 4 (src/utils.py responsibility) and
REQUIREMENTS.md RR-1 (reproducibility) for the requirements this module satisfies.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import torch

_LOGGER_NAME = "liveness_pad"


def seed_everything(seed: int) -> None:
    """Seed Python's random, NumPy, and PyTorch (CPU + CUDA) RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_generator(seed: int) -> torch.Generator:
    """Build a seeded torch.Generator for reproducible DataLoader shuffling (TRAINING_PIPELINE.md section 17)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def get_device(preference: str = "auto") -> torch.device:
    """Resolve a config device preference ("auto", "cpu", "cuda") to a concrete torch.device."""
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device preference is 'cuda' but no CUDA device is available on this machine")
        return torch.device("cuda")
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device preference '{preference}' (expected 'auto', 'cpu', or 'cuda')")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project's shared logger with a consistent, single-handler format."""
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
