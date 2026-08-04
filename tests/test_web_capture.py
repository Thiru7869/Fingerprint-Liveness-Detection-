"""Unit + HTTP tests for capture_utils.py, web/backend/pairing_sessions.py, and web/backend/capture.py.

Filesystem writes are isolated into tmp_path via monkeypatching
web.backend.capture.DEFAULT_STAGING_ROOT - never the real project's
data/raw_staging/. Mirrors tests/test_web_api.py's conventions (fake/reset
module-level singletons per test via monkeypatch, TestClient for HTTP
behavior) plus direct unit tests for the pure logic, matching this
project's existing "hand-verifiable synthetic cases" testing philosophy
(TESTING_STRATEGY.md section 3).
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import web.backend.capture as capture_module
import web.backend.main as main_module
from capture_utils import next_capture_index, save_captured_image
from web.backend.pairing_sessions import SessionError, SessionStore


def _make_jpeg_bytes(color=(120, 60, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


# ---------- capture_utils.py: pure logic, no HTTP ----------


def test_next_capture_index_starts_at_one_for_empty_dir(tmp_path: Path):
    assert next_capture_index(tmp_path, "live") == 1


def test_next_capture_index_ignores_other_prefixes(tmp_path: Path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "spoof_print_005.jpg").touch()
    (tmp_path / "unrelated.jpg").touch()
    assert next_capture_index(tmp_path, "live") == 1


def test_save_captured_image_sequential_naming(tmp_path: Path):
    p1 = save_captured_image(b"a", "live", tmp_path)
    p2 = save_captured_image(b"b", "live", tmp_path)
    assert p1.name == "live_001.jpg"
    assert p2.name == "live_002.jpg"
    assert p1.read_bytes() == b"a"
    assert p2.read_bytes() == b"b"


def test_save_captured_image_never_overwrites_under_concurrency(tmp_path: Path):
    results = []
    lock = threading.Lock()

    def worker(i):
        path = save_captured_image(f"payload-{i}".encode(), "live", tmp_path)
        with lock:
            results.append(path)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    names = [p.name for p in results]
    assert len(set(names)) == 20, "collision: two concurrent saves produced the same filename"
    for path in results:
        assert path.read_text().startswith("payload-")


# ---------- pairing_sessions.py: pure logic, no HTTP ----------


def test_session_store_create_returns_pending_session():
    store = SessionStore()
    session = store.create("live")
    assert session.status == "pending"
    assert session.label == "live"
    assert len(session.session_id) > 20  # unguessable, not sequential


def test_session_store_get_unknown_id_raises():
    store = SessionStore()
    with pytest.raises(SessionError):
        store.get("does-not-exist")


def test_session_store_expires_after_ttl():
    fake_time = [0.0]
    store = SessionStore(ttl_seconds=60, clock=lambda: fake_time[0])
    session = store.create("live")

    fake_time[0] = 30.0
    store.get(session.session_id)  # still valid at 30s

    fake_time[0] = 61.0
    with pytest.raises(SessionError):
        store.get(session.session_id)


def test_session_store_consume_marks_captured():
    store = SessionStore()
    session = store.create("live")
    consumed = store.consume(session.session_id, "live_001.jpg")
    assert consumed.status == "captured"
    assert consumed.saved_filename == "live_001.jpg"


def test_session_store_consume_twice_raises():
    store = SessionStore()
    session = store.create("live")
    store.consume(session.session_id, "live_001.jpg")
    with pytest.raises(SessionError):
        store.consume(session.session_id, "live_002.jpg")


# ---------- HTTP layer: web/backend/capture.py via TestClient ----------


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    """Isolates filesystem writes into tmp_path and gives each test a fresh session store."""
    monkeypatch.setattr(capture_module, "DEFAULT_STAGING_ROOT", tmp_path)
    monkeypatch.setattr(capture_module, "_session_store", SessionStore())
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    return TestClient(main_module.app)


def test_local_capture_rejects_invalid_label(client):
    response = client.post(
        "/api/collect/local",
        data={"label": "not_a_real_label"},
        files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 400


def test_local_capture_rejects_unsupported_content_type(client):
    response = client.post(
        "/api/collect/local", data={"label": "live"}, files={"file": ("x.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 415


def test_local_capture_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr("web.backend.uploads.MAX_UPLOAD_BYTES", 10)
    response = client.post(
        "/api/collect/local", data={"label": "live"}, files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    assert response.status_code == 413


def test_local_capture_saves_correctly_named_file(client, tmp_path: Path):
    response = client.post(
        "/api/collect/local", data={"label": "live"}, files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "live_001.jpg"
    assert (tmp_path / "live" / "live_001.jpg").is_file()


def test_local_capture_spoof_print_saves_under_spoof_subdir(client, tmp_path: Path):
    response = client.post(
        "/api/collect/local",
        data={"label": "spoof_print"},
        files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "spoof_print_001.jpg"
    assert (tmp_path / "spoof" / "spoof_print_001.jpg").is_file()


def test_create_session_fails_without_public_url(client):
    response = client.post("/api/collect/sessions", json={"label": "live"})
    assert response.status_code == 503


def test_create_session_succeeds_with_public_base_url_override(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    response = client.post("/api/collect/sessions", json={"label": "live"})
    assert response.status_code == 200
    body = response.json()
    assert body["mobile_url"] == f"https://example.test/collect-mobile.html?session={body['session_id']}"
    assert body["qr_data_uri"].startswith("data:image/png;base64,")


def test_create_session_prefers_public_base_url_over_render_external_url(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://override.test")
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://should-be-ignored.onrender.com")
    response = client.post("/api/collect/sessions", json={"label": "live"})
    assert "override.test" in response.json()["mobile_url"]


def test_create_session_rejects_invalid_label(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    response = client.post("/api/collect/sessions", json={"label": "bogus"})
    assert response.status_code == 400


def test_session_status_unknown_id_returns_404(client):
    response = client.get("/api/collect/sessions/does-not-exist/status")
    assert response.status_code == 404


def test_session_status_reflects_pending_then_captured(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    create_response = client.post("/api/collect/sessions", json={"label": "live"})
    session_id = create_response.json()["session_id"]

    status_response = client.get(f"/api/collect/sessions/{session_id}/status")
    assert status_response.json() == {
        "status": "pending",
        "label": "live",
        "filename": None,
        # Present but null until a phone actually uploads something, so the
        # desktop page can key its preview off one field.
        "image_url": None,
    }

    upload_response = client.post(
        f"/api/collect/sessions/{session_id}/upload",
        files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert upload_response.status_code == 200
    assert upload_response.json()["filename"] == "live_001.jpg"

    status_after = client.get(f"/api/collect/sessions/{session_id}/status")
    assert status_after.json()["status"] == "captured"
    assert status_after.json()["filename"] == "live_001.jpg"


def test_upload_to_unknown_session_returns_404(client):
    response = client.post(
        "/api/collect/sessions/does-not-exist/upload",
        files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 404


def test_upload_to_already_captured_session_returns_409(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    session_id = client.post("/api/collect/sessions", json={"label": "live"}).json()["session_id"]
    client.post(
        f"/api/collect/sessions/{session_id}/upload", files={"file": ("x.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    second_response = client.post(
        f"/api/collect/sessions/{session_id}/upload", files={"file": ("y.jpg", _make_jpeg_bytes(), "image/jpeg")}
    )
    assert second_response.status_code == 409


def test_predict_endpoint_still_works_with_shared_upload_validator(client):
    """Regression check: switching /api/predict to the shared uploads.py validator must not break it."""
    response = client.post("/api/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert response.status_code == 415


# ---------------------------------------------------------------------------
# Serving a paired capture back to the desktop page
# ---------------------------------------------------------------------------


def _jpeg_bytes(size=(64, 64)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 130, 140)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _create_session(client, monkeypatch, label="live"):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    response = client.post("/api/collect/sessions", json={"label": label})
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def test_session_image_404_before_any_upload(client, monkeypatch):
    """Nothing captured yet is a normal state, not an error to page someone about."""
    session_id = _create_session(client, monkeypatch)
    response = client.get(f"/api/collect/sessions/{session_id}/image")
    assert response.status_code == 404


def test_session_image_served_after_upload(client, monkeypatch):
    """The desktop must be able to show what arrived, not just its filename."""
    session_id = _create_session(client, monkeypatch)

    upload = client.post(
        f"/api/collect/sessions/{session_id}/upload",
        files={"file": ("shot.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert upload.status_code == 200, upload.text

    response = client.get(f"/api/collect/sessions/{session_id}/image")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")
    assert len(response.content) > 0


def test_status_exposes_image_url_only_once_captured(client, monkeypatch):
    session_id = _create_session(client, monkeypatch)

    before = client.get(f"/api/collect/sessions/{session_id}/status").json()
    assert before["status"] == "pending"
    assert before["image_url"] is None

    client.post(
        f"/api/collect/sessions/{session_id}/upload",
        files={"file": ("shot.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    after = client.get(f"/api/collect/sessions/{session_id}/status").json()
    assert after["status"] == "captured"
    assert after["image_url"] == f"/api/collect/sessions/{session_id}/image"
    assert client.get(after["image_url"]).status_code == 200


def test_session_image_rejects_unknown_session(client):
    assert client.get("/api/collect/sessions/not-a-real-session/image").status_code == 404


def test_session_image_filename_comes_from_the_server_not_the_request(client, monkeypatch):
    """Path traversal guard.

    The served path is built from the session's own recorded filename and the
    label's staging directory - never from anything a caller supplies - so a
    crafted session id cannot walk out of the staging tree.
    """
    for crafted in ("../../etc/passwd", "..%2f..%2fsecret", "a/../../b"):
        response = client.get(f"/api/collect/sessions/{crafted}/image")
        assert response.status_code in (404, 400), f"{crafted} -> {response.status_code}"
