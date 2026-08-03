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
    status_message = "Checkpoint file not found: 'outputs/checkpoints/liveness_model.pth'"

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
