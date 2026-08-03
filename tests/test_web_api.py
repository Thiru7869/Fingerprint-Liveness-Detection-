"""Lightweight tests for the web/ deployment layer (FastAPI backend).

Fully self-contained: every test that depends on the model being "ready" or
"not ready" swaps in a fake InferenceService rather than relying on the
real repository's ambient state (whether a checkpoint has been trained
yet). The real repo's train/calibrate state legitimately changes over the
project's lifecycle (untrained -> placeholder-demo-trained -> trained on
real data), so tests must not assume one particular state holds - only the
routing/orchestration contract is under test here, not the actual model
weights. This mirrors the project's existing testing philosophy
(TESTING_STRATEGY.md section 3): synthetic/mocked state for automated unit
tests, real CLI runs reserved for manual pipeline verification.

No inference math is re-implemented or duplicated here - these tests only
verify the HTTP routing/orchestration layer wraps src/inference.py
correctly.
"""

from __future__ import annotations

import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import web.backend.main as main_module
from src.model import build_model


class _FakeReadyService:
    """Test double standing in for InferenceService when a calibrated model is available."""

    def __init__(self):
        self._model = build_model(pretrained=False)
        self._model.eval()

    def ensure_loaded(self) -> bool:
        # Already "loaded" - the double holds a real model built in __init__.
        return True

    @property
    def state(self) -> str:
        return "ready"

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def status_message(self) -> str:
        return "ready"

    @property
    def model(self):
        return self._model

    @property
    def device(self):
        return torch.device("cpu")

    @property
    def image_size(self) -> int:
        return 64

    @property
    def threshold(self) -> float:
        return 0.5

    def list_samples(self):
        return [{"id": "live_1", "label_hint": "LIVE", "filename": "live_1.jpg"}]

    def resolve_sample_path(self, sample_id: str):
        return None  # no real sample files bundled in this repo yet


class _FakeNotReadyService:
    """Test double standing in for InferenceService before a checkpoint has been trained."""

    is_ready = False
    state = "error"
    status_message = "Checkpoint file not found: 'outputs/checkpoints/liveness_model.pth'"

    def ensure_loaded(self) -> bool:
        # Mirrors the real service's terminal-error behaviour: a failed load
        # is not retried on every request.
        return False

    def list_samples(self):
        return []

    def resolve_sample_path(self, sample_id: str):
        return None


@pytest.fixture
def client():
    return TestClient(main_module.app)


def _make_jpeg_bytes(color=(128, 64, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (50, 50), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


# ---------- Tests with a fake "not ready" service (no checkpoint / no threshold yet) ----------


def test_health_reports_not_ready(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeNotReadyService())

    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["model_ready"] is False
    assert "checkpoint" in body["detail"].lower() or "threshold" in body["detail"].lower()


def test_predict_returns_503_when_model_not_ready(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeNotReadyService())

    response = client.post(
        "/api/predict", files={"file": ("test.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    assert response.status_code == 503


def test_samples_list_empty_when_service_reports_none(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeNotReadyService())

    response = client.get("/api/samples")
    assert response.status_code == 200
    assert response.json() == []


def test_unknown_sample_id_returns_404(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeNotReadyService())

    predict_response = client.post("/api/samples/does-not-exist/predict")
    image_response = client.get("/api/samples/does-not-exist/image")
    assert predict_response.status_code == 404
    assert image_response.status_code == 404


def test_predict_rejects_unsupported_content_type(client):
    response = client.post(
        "/api/predict", files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 415


def test_predict_rejects_corrupt_image_with_valid_content_type(client):
    response = client.post(
        "/api/predict", files={"file": ("bad.jpg", b"not actually a jpeg", "image/jpeg")}
    )
    assert response.status_code == 400


def test_frontend_index_is_served_at_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Fingerprint Liveness Detection" in response.text


# ---------- Tests with a fake "ready" service (real model, real predict_image() path) ----------


def test_predict_succeeds_with_ready_model(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeReadyService())

    response = client.post(
        "/api/predict", files={"file": ("test.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in ("LIVE", "SPOOF")
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["score"] <= 1.0
    assert body["inference_time_ms"] > 0.0


def test_samples_list_reflects_fake_service(client, monkeypatch):
    monkeypatch.setattr(main_module, "service", _FakeReadyService())

    response = client.get("/api/samples")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["id"] == "live_1"


# ---------- Cold-start regression guard ----------


def test_importing_the_app_does_not_import_torch():
    """The web app must be importable without paying torch's ~37s import cost.

    This is the invariant that makes Render's free tier usable: uvicorn has
    to finish startup and serve static pages / health checks immediately,
    with the model loading on a background thread afterwards. A stray
    module-level `from src.inference import ...` (or anything that reaches
    src.dataset / src.model / src.utils) silently reintroduces the stall,
    so it's asserted here rather than left to code review.

    Runs in a subprocess because torch is almost certainly already in
    sys.modules by the time the rest of this suite has run.
    """
    import subprocess
    import sys

    probe = (
        "import sys; import web.backend.main;"
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, (
        "Importing web.backend.main pulled in torch. Something now imports "
        "src.inference/src.model/src.utils/src.dataset at module scope - move it "
        "inside the function that needs it."
    )


def test_health_does_not_trigger_a_model_load(monkeypatch):
    """/api/health must stay a cheap state query - Render polls it as the service health check."""
    calls = []

    class _TrackingService(_FakeNotReadyService):
        def ensure_loaded(self):
            calls.append("loaded")
            return False

    monkeypatch.setattr(main_module, "service", _TrackingService())
    client = TestClient(main_module.app)
    response = client.get("/api/health")

    assert response.status_code == 200
    assert calls == [], "health check triggered a model load; it must not block on torch"
