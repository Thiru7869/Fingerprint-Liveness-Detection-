"""Tests for the MongoDB layer and the analytics API.

The central guarantee under test: **every read endpoint answers correctly
with no database configured**, returning demo data flagged `is_demo: true`.
That's what lets the dashboard ship before Atlas credentials exist, and
what stops illustrative numbers from ever being mistaken for measurements.

No test here requires (or contacts) a real MongoDB instance.
"""

from __future__ import annotations

import datetime as dt

import pytest
from fastapi.testclient import TestClient

import web.backend.main as main_module
from web.backend.db import demo_data
from web.backend.db.client import DatabaseClient
from web.backend.db.models import DetectionDocument, DetectionSource, Prediction
from web.backend.db.repositories import DetectionRepository


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    return TestClient(main_module.app)


# ---------- Client behaviour without credentials ----------


def test_client_reports_not_configured_without_uri(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    db = DatabaseClient()
    assert db.is_configured is False
    assert db.is_available() is False
    assert "MONGODB_URI" in db.status_message


def test_client_never_raises_on_unreachable_host(monkeypatch):
    """A bad URI must degrade to "unavailable", not propagate an exception into a request."""
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:1/doesnotexist")
    db = DatabaseClient()
    assert db.is_configured is True
    assert db.is_available() is False  # must not raise
    assert db.get_db() is None
    assert db.collection("anything") is None


def test_collection_returns_none_when_unavailable(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    db = DatabaseClient()
    assert db.collection("detections") is None


# ---------- Repositories degrade rather than fail ----------


def test_detection_record_is_a_noop_without_database(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    repo = DetectionRepository()
    doc = DetectionDocument(
        prediction=Prediction.LIVE,
        score=0.91,
        confidence=0.91,
        threshold=0.5,
        latency_ms=42.0,
        source=DetectionSource.UPLOAD,
    )
    assert repo.record(doc) is False  # reported, not raised


def test_detection_reads_fall_back_to_demo_data(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    repo = DetectionRepository()
    assert repo.recent(5)["is_demo"] is True
    assert repo.daily_series(7)["is_demo"] is True
    assert repo.summary(7)["is_demo"] is True


# ---------- Demo data shape ----------


def test_demo_series_is_deterministic_for_the_same_day():
    """A dashboard that reshuffles its chart on every refresh reads as broken."""
    assert demo_data.demo_daily_series(14) == demo_data.demo_daily_series(14)


def test_demo_series_has_one_point_per_day_and_consistent_counts():
    series = demo_data.demo_daily_series(30)
    assert len(series) == 30
    dates = [row["date"] for row in series]
    assert dates == sorted(dates), "series must run oldest -> newest"
    assert len(set(dates)) == 30, "no duplicate days"
    for row in series:
        assert row["live_count"] + row["spoof_count"] == row["total"]
        assert 0.0 <= row["avg_confidence"] <= 1.0
        dt.date.fromisoformat(row["date"])  # parses


def test_demo_attack_distribution_covers_only_in_scope_attacks():
    """3D moulds / latex fingers are out of this dataset's scope and must not be invented."""
    dist = demo_data.demo_attack_distribution()
    assert {row["attack_type"] for row in dist} == {"print", "screen"}
    assert sum(row["share_pct"] for row in dist) == 100


# ---------- API surface ----------


def test_status_endpoint_reports_demo_mode(client):
    body = client.get("/api/analytics/status").json()
    assert body["configured"] is False
    assert body["connected"] is False


@pytest.mark.parametrize(
    "path",
    [
        "/api/analytics/summary",
        "/api/analytics/trend",
        "/api/analytics/attacks",
        "/api/analytics/recent",
    ],
)
def test_every_read_endpoint_answers_without_a_database(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.json()["is_demo"] is True


def test_summary_totals_are_internally_consistent(client):
    body = client.get("/api/analytics/summary?days=30").json()
    assert body["live_count"] + body["spoof_count"] == body["total_detections"]
    assert 0.0 <= body["live_rate"] <= 1.0
    assert round(body["live_rate"] + body["spoof_rate"], 4) == 1.0


def test_trend_respects_the_requested_window(client):
    assert len(client.get("/api/analytics/trend?days=7").json()["series"]) == 7


def test_recent_respects_the_requested_limit(client):
    assert len(client.get("/api/analytics/recent?limit=3").json()["items"]) == 3


@pytest.mark.parametrize(
    "path",
    [
        "/api/analytics/summary?days=0",
        "/api/analytics/summary?days=9999",
        "/api/analytics/trend?days=0",
        "/api/analytics/recent?limit=0",
        "/api/analytics/recent?limit=5000",
    ],
)
def test_out_of_range_query_params_are_rejected(client, path):
    assert client.get(path).status_code == 422


def test_analytics_does_not_require_the_model(client):
    """Analytics must not drag in torch - it's independent of the inference path."""
    assert client.get("/api/analytics/summary").status_code == 200


# ---------- Privacy invariant ----------


def test_detection_document_has_no_field_for_image_data():
    """Detection history stores model output only; the image itself is never persisted."""
    fields = set(DetectionDocument.model_fields)
    for forbidden in ("image", "image_bytes", "image_data", "thumbnail", "file", "payload"):
        assert forbidden not in fields
