"""Loads the trained model once and exposes prediction + sample-browsing to the API routes.

This is orchestration/state only - it reuses src.config.load_config,
src.model.load_checkpoint, and src.inference exactly as liveness_infer.py
and webcam_demo.py do. No inference, preprocessing, or decision math is
implemented here; see src/inference.py for that (predict_image() is the
function this service ultimately delegates every prediction to).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from torch import nn

from src.config import Config, ConfigError, load_config
from src.model import ModelError, load_checkpoint
from src.utils import get_device, setup_logging

logger = setup_logging()

_DEFAULT_CONFIG_PATH = "configs/config.yaml"
_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_SAMPLE_NAME_PATTERN = re.compile(r"^(live|spoof)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


class InferenceService:
    """Holds the loaded model, config, and device for the lifetime of the API process.

    Model loading failure (no checkpoint trained yet, or no calibrated
    threshold yet) is captured, not raised, so the API can start and report
    a clear "not ready" status via /api/health instead of crashing - the
    same "explicit error, never a silent default" discipline as
    liveness_infer.py (PIPELINE_DESIGN.md section 15,
    IMPLEMENTATION_ROADMAP.md M8's dependency note).
    """

    def __init__(self, config_path: str = _DEFAULT_CONFIG_PATH, samples_dir: Path = _SAMPLES_DIR):
        self._config_path = config_path
        self._samples_dir = samples_dir
        self._config: Optional[Config] = None
        self._model: Optional[nn.Module] = None
        self._device = None
        self._load_error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        try:
            self._config = load_config(self._config_path)
            self._device = get_device(self._config.device)
            self._model, _ = load_checkpoint(self._config.paths.checkpoint, device=self._device)
            logger.info("InferenceService: model loaded from '%s'", self._config.paths.checkpoint)
        except (ConfigError, ModelError) as exc:
            self._load_error = str(exc)
            logger.error("InferenceService: model unavailable - %s", exc)

    @property
    def is_ready(self) -> bool:
        return (
            self._model is not None
            and self._config is not None
            and self._config.calibration.threshold is not None
        )

    @property
    def status_message(self) -> str:
        if self._load_error:
            return self._load_error
        if self._config is not None and self._config.calibration.threshold is None:
            return (
                "Model checkpoint loaded, but no calibrated threshold is available yet. "
                "Run 'python liveness_eval.py' at least once before requesting predictions."
            )
        return "ready"

    @property
    def model(self) -> Optional[nn.Module]:
        return self._model

    @property
    def device(self):
        return self._device

    @property
    def image_size(self) -> Optional[int]:
        return self._config.data.image_size if self._config else None

    @property
    def threshold(self) -> Optional[float]:
        return self._config.calibration.threshold if self._config else None

    def list_samples(self) -> list[dict]:
        """Discover bundled demo images under web/samples/ matching live_N.jpg / spoof_N.jpg.

        Returns an empty list if the directory is empty or missing - the
        gallery is expected to be empty until real fingerprint sample images
        are added (see web/samples/README.md); this is not an error state.
        """
        if not self._samples_dir.is_dir():
            return []

        samples = []
        for path in sorted(self._samples_dir.iterdir()):
            match = _SAMPLE_NAME_PATTERN.match(path.name)
            if not match:
                continue
            label, index, _ext = match.groups()
            samples.append({"id": path.stem, "label_hint": label.upper(), "filename": path.name})
        return samples

    def resolve_sample_path(self, sample_id: str) -> Optional[Path]:
        if not self._samples_dir.is_dir():
            return None
        for path in self._samples_dir.iterdir():
            if path.stem == sample_id and _SAMPLE_NAME_PATTERN.match(path.name):
                return path
        return None
