"""Loads the trained model lazily and exposes prediction + sample-browsing to the API routes.

This is orchestration/state only - it reuses src.config.load_config,
src.model.load_checkpoint, and src.inference exactly as liveness_infer.py
and webcam_demo.py do. No inference, preprocessing, or decision math is
implemented here; see src/inference.py for that (predict_image() is the
function this service ultimately delegates every prediction to).

Startup cost is the reason this module is structured the way it is.
Importing torch + torchvision measured ~37s on a warm developer machine and
is worse on Render's free tier (0.1 CPU), and it used to happen at module
import - so uvicorn could not serve a single request, not even a static
page or a health check, until it finished. Now:

  * __init__ loads only configs/config.yaml (pure YAML, no torch) so the
    app is importable and serving in well under a second;
  * the torch import and checkpoint load happen inside ensure_loaded(),
    guarded by a lock so concurrent callers wait rather than duplicating
    the work;
  * start_background_load() kicks that off on a daemon thread at startup,
    so the model warms up while the site is already serving pages;
  * is_ready stays a pure state query and never triggers a load, so
    /api/health can be polled cheaply (including by Render's own health
    check) without blocking on the model.

Model loading failure is captured, not raised, so the API can start and
report a clear "not ready" status instead of crashing - the same "explicit
error, never a silent default" discipline as liveness_infer.py.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Optional

# NOTE: only torch-free imports at module scope. src.model / src.utils /
# src.inference are imported inside ensure_loaded() on purpose - see the
# module docstring.
from src.config import Config, ConfigError, load_config

logger = logging.getLogger("liveness_pad")

_DEFAULT_CONFIG_PATH = "configs/config.yaml"
_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_SAMPLE_NAME_PATTERN = re.compile(r"^(live|spoof)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

# Model lifecycle states, reported verbatim by /api/health so the frontend
# can distinguish "still warming up" from "genuinely unavailable".
STATE_IDLE = "idle"
STATE_LOADING = "loading"
STATE_READY = "ready"
STATE_ERROR = "error"


class InferenceService:
    """Holds the loaded model, config, and device for the lifetime of the API process."""

    def __init__(self, config_path: str = _DEFAULT_CONFIG_PATH, samples_dir: Path = _SAMPLES_DIR):
        self._config_path = config_path
        self._samples_dir = samples_dir
        self._config: Optional[Config] = None
        self._model = None
        self._device = None
        self._load_error: Optional[str] = None
        self._state = STATE_IDLE
        self._lock = threading.Lock()
        self._load_config_only()

    def _load_config_only(self) -> None:
        """Read configs/config.yaml. Cheap and torch-free, so it's safe at construction time."""
        try:
            self._config = load_config(self._config_path)
        except ConfigError as exc:
            self._load_error = str(exc)
            self._state = STATE_ERROR
            logger.error("InferenceService: config unavailable - %s", exc)

    def ensure_loaded(self) -> bool:
        """Import torch and load the checkpoint if that hasn't happened yet. Returns True if the model is usable.

        Idempotent and thread-safe: the lock is held across the whole load
        so a second caller arriving mid-load waits for the first to finish
        rather than starting a duplicate (expensive) load of its own.
        """
        with self._lock:
            if self._state == STATE_READY:
                return True
            if self._state == STATE_ERROR:
                return False
            if self._config is None:
                self._state = STATE_ERROR
                return False

            self._state = STATE_LOADING
            try:
                # Deferred on purpose - this is the ~37s import.
                from src.model import load_checkpoint
                from src.utils import get_device

                logger.info("InferenceService: loading model (this is the one-time torch import + checkpoint read)...")
                self._device = get_device(self._config.device)
                self._model, _ = load_checkpoint(self._config.paths.checkpoint, device=self._device)
                self._state = STATE_READY
                logger.info("InferenceService: model loaded from '%s'", self._config.paths.checkpoint)
                return True
            except Exception as exc:  # noqa: BLE001 - any failure here must degrade to "not ready", never crash the app
                self._load_error = str(exc)
                self._state = STATE_ERROR
                logger.error("InferenceService: model unavailable - %s", exc)
                return False

    def start_background_load(self) -> None:
        """Warm the model up on a daemon thread so the first real prediction isn't the one that pays for it."""
        if self._state in (STATE_READY, STATE_ERROR):
            return
        threading.Thread(target=self.ensure_loaded, name="model-warmup", daemon=True).start()

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_ready(self) -> bool:
        """True only if the model is loaded AND a calibrated threshold exists. Never triggers a load."""
        return (
            self._state == STATE_READY
            and self._model is not None
            and self._config is not None
            and self._config.calibration.threshold is not None
        )

    @property
    def status_message(self) -> str:
        if self._load_error:
            return self._load_error
        if self._state == STATE_IDLE:
            return "Model has not been loaded yet. It will load on the first prediction request."
        if self._state == STATE_LOADING:
            return "Model is still loading (first-run PyTorch import). Predictions will work shortly."
        if self._config is not None and self._config.calibration.threshold is None:
            return (
                "Model checkpoint loaded, but no calibrated threshold is available yet. "
                "Run 'python liveness_eval.py' at least once before requesting predictions."
            )
        return "ready"

    @property
    def model(self):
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
            label, _index, _ext = match.groups()
            samples.append({"id": path.stem, "label_hint": label.upper(), "filename": path.name})
        return samples

    def resolve_sample_path(self, sample_id: str) -> Optional[Path]:
        if not self._samples_dir.is_dir():
            return None
        for path in self._samples_dir.iterdir():
            if path.stem == sample_id and _SAMPLE_NAME_PATTERN.match(path.name):
                return path
        return None
