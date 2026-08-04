"""Tests for capture history.

The security properties get the most attention here, because this is the
only place in the project that stores captured fingerprint images. An
unauthenticated read, or a read of someone else's session, is not a
degraded experience to recover from - it is the failure that must never
happen, so each is asserted directly rather than inferred from the code.
"""

from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import web.backend.history as history_module
import web.backend.main as main_module
from web.backend.auth import sessions
from web.backend.db.models import MAX_IMAGES_PER_SESSION, CaptureSessionDocument


class _FakeCaptureSessionRepo:
    """In-memory stand-in with the same ownership semantics as the real one.

    Ownership is enforced by the lookup key, exactly as the Mongo repository
    enforces it with a query condition - so a test passing here means the
    contract holds, not merely that a branch was taken.
    """

    def __init__(self):
        self.docs: dict[tuple[str, str], dict] = {}

    def create(self, session: CaptureSessionDocument) -> bool:
        self.docs[(session.session_id, session.user_id)] = session.model_dump()
        return True

    def add_image(self, session_id, user_id, image):
        doc = self.docs.get((session_id, user_id))
        if doc is None:
            return {"ok": False, "stored": 0, "limit": MAX_IMAGES_PER_SESSION, "reason": "not_found"}
        if len(doc["images"]) >= MAX_IMAGES_PER_SESSION:
            return {
                "ok": False,
                "stored": len(doc["images"]),
                "limit": MAX_IMAGES_PER_SESSION,
                "reason": "limit_reached",
            }
        doc["images"].append(image.model_dump())
        return {"ok": True, "stored": len(doc["images"]), "limit": MAX_IMAGES_PER_SESSION, "reason": None}

    def list_for_user(self, user_id, limit=25):
        items = [d for (_sid, uid), d in self.docs.items() if uid == user_id]
        return {"is_demo": False, "items": items[:limit]}

    def get(self, session_id, user_id):
        return self.docs.get((session_id, user_id))

    def delete(self, session_id, user_id) -> bool:
        return self.docs.pop((session_id, user_id), None) is not None

    def delete_all_for_user(self, user_id) -> int:
        keys = [k for k in self.docs if k[1] == user_id]
        for k in keys:
            del self.docs[k]
        return len(keys)


@pytest.fixture
def repo(monkeypatch):
    fake = _FakeCaptureSessionRepo()
    monkeypatch.setattr(history_module, "capture_sessions", fake)
    return fake


@pytest.fixture
def client():
    return TestClient(main_module.app)


def _sign_in(client, user_id="user-a", name="Ada"):
    token = sessions.issue_session({"sub": user_id, "name": name})
    client.cookies.set(sessions.SESSION_COOKIE_NAME, token)
    return client


def _png_data_url(size=(80, 80), colour=(140, 120, 100)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------------------------
# Authentication is mandatory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/history/sessions"),
        ("post", "/api/history/sessions"),
        ("get", "/api/history/sessions/abc"),
        ("post", "/api/history/sessions/abc/images"),
        ("delete", "/api/history/sessions/abc"),
        ("delete", "/api/history/sessions"),
    ],
)
def test_every_history_route_requires_authentication(client, repo, method, path):
    # Only POST carries a body; TestClient.get/delete take no json kwarg.
    kwargs = {"json": {}} if method == "post" else {}
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401, f"{method.upper()} {path} was reachable anonymously"


# ---------------------------------------------------------------------------
# Cross-user isolation
# ---------------------------------------------------------------------------


def test_a_user_cannot_read_another_users_session(client, repo):
    _sign_in(client, "user-a")
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]
    client.post(f"/api/history/sessions/{session_id}/images", json={"image": _png_data_url()})

    # Same session id, different signed-in user.
    _sign_in(client, "user-b")
    assert client.get(f"/api/history/sessions/{session_id}").status_code == 404
    assert client.get("/api/history/sessions").json()["entries"] == []


def test_a_user_cannot_write_into_another_users_session(client, repo):
    _sign_in(client, "user-a")
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]

    _sign_in(client, "user-b")
    response = client.post(f"/api/history/sessions/{session_id}/images", json={"image": _png_data_url()})
    assert response.status_code == 404

    _sign_in(client, "user-a")
    assert client.get(f"/api/history/sessions/{session_id}").json()["image_count"] == 0


def test_a_user_cannot_delete_another_users_session(client, repo):
    _sign_in(client, "user-a")
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]

    _sign_in(client, "user-b")
    assert client.delete(f"/api/history/sessions/{session_id}").status_code == 404

    _sign_in(client, "user-a")
    assert client.get(f"/api/history/sessions/{session_id}").status_code == 200


def test_clear_history_only_clears_the_callers_own_entries(client, repo):
    _sign_in(client, "user-a")
    client.post("/api/history/sessions", json={})
    client.post("/api/history/sessions", json={})

    _sign_in(client, "user-b")
    client.post("/api/history/sessions", json={})

    assert client.delete("/api/history/sessions").json()["deleted"] == 1

    _sign_in(client, "user-a")
    assert len(client.get("/api/history/sessions").json()["entries"]) == 2


def test_unknown_and_unowned_sessions_are_indistinguishable(client, repo):
    """Both must 404, or the endpoint becomes a session-id oracle."""
    _sign_in(client, "user-a")
    owned = client.post("/api/history/sessions", json={}).json()["session_id"]

    _sign_in(client, "user-b")
    unowned = client.get(f"/api/history/sessions/{owned}")
    nonexistent = client.get("/api/history/sessions/definitely-not-a-real-id")

    assert unowned.status_code == nonexistent.status_code == 404
    assert unowned.json()["detail"] == nonexistent.json()["detail"]


# ---------------------------------------------------------------------------
# Session identifiers
# ---------------------------------------------------------------------------


def test_session_ids_are_unguessable_and_unique(client, repo):
    _sign_in(client)
    ids = {client.post("/api/history/sessions", json={}).json()["session_id"] for _ in range(25)}
    assert len(ids) == 25
    # 32 bytes url-safe base64 is ~43 chars; anything short enough to guess fails here.
    assert all(len(i) >= 40 for i in ids)


def test_sessions_carry_an_expiry(client, repo):
    _sign_in(client)
    body = client.post("/api/history/sessions", json={}).json()
    assert body["expires_at"] is not None


# ---------------------------------------------------------------------------
# The five-image limit
# ---------------------------------------------------------------------------


def test_five_images_are_accepted_and_counted(client, repo):
    _sign_in(client)
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]

    for expected in range(1, MAX_IMAGES_PER_SESSION + 1):
        response = client.post(
            f"/api/history/sessions/{session_id}/images", json={"image": _png_data_url()}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["stored"] == expected
        assert body["limit"] == MAX_IMAGES_PER_SESSION
        assert body["detail"] == f"{expected} of {MAX_IMAGES_PER_SESSION} images stored"


def test_the_sixth_image_is_refused_with_an_explanation(client, repo):
    """Refuse rather than silently evict: these are the user's own captures."""
    _sign_in(client)
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]
    for _ in range(MAX_IMAGES_PER_SESSION):
        client.post(f"/api/history/sessions/{session_id}/images", json={"image": _png_data_url()})

    response = client.post(f"/api/history/sessions/{session_id}/images", json={"image": _png_data_url()})
    assert response.status_code == 409
    assert str(MAX_IMAGES_PER_SESSION) in response.json()["detail"]

    # And nothing was evicted to make room.
    assert client.get(f"/api/history/sessions/{session_id}").json()["image_count"] == MAX_IMAGES_PER_SESSION


# ---------------------------------------------------------------------------
# Stored payloads
# ---------------------------------------------------------------------------


def test_stored_image_is_downscaled_to_a_thumbnail():
    """The bound is applied server-side, so a large upload cannot bypass it."""
    buffer = io.BytesIO()
    Image.new("RGB", (2000, 1500), (200, 180, 160)).save(buffer, format="JPEG")

    encoded = history_module.make_thumbnail(buffer.getvalue())
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as thumb:
        assert max(thumb.size) <= history_module.MAX_THUMBNAIL_EDGE


def test_list_view_omits_thumbnail_payloads_but_detail_includes_them(client, repo):
    _sign_in(client)
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]
    client.post(
        f"/api/history/sessions/{session_id}/images",
        json={"image": _png_data_url(), "prediction": "LIVE", "score": 0.91},
    )

    listed = client.get("/api/history/sessions").json()["entries"][0]
    assert listed["image_count"] == 1
    assert all(img["thumbnail"] is None for img in listed["images"])

    detail = client.get(f"/api/history/sessions/{session_id}").json()
    assert detail["images"][0]["thumbnail"].startswith("data:image/jpeg;base64,")
    assert detail["images"][0]["prediction"] == "LIVE"
    assert detail["images"][0]["score"] == 0.91


def test_capture_source_is_recorded(client, repo):
    _sign_in(client)
    body = client.post("/api/history/sessions", json={"source": "mobile_qr"}).json()
    assert body["source"] == "mobile_qr"
    entry = client.get(f"/api/history/sessions/{body['session_id']}").json()
    assert entry["source"] == "mobile_qr"


def test_malformed_image_payloads_are_rejected(client, repo):
    _sign_in(client)
    session_id = client.post("/api/history/sessions", json={}).json()["session_id"]

    for payload in ({"image": ""}, {"image": "data:image/png;base64,!!!!"}, {"image": "notbase64!"}):
        response = client.post(f"/api/history/sessions/{session_id}/images", json=payload)
        assert response.status_code == 400, payload


# ---------------------------------------------------------------------------
# The real repository, against a MongoDB-compatible backend
#
# The tests above exercise the routes through an in-memory double. These
# exercise CaptureSessionRepository itself - the actual queries, the actual
# $push/$slice cap - because a fake that agrees with my assumptions proves
# nothing about whether the Mongo code is right.
# ---------------------------------------------------------------------------

mongomock = pytest.importorskip("mongomock")


@pytest.fixture
def mongo_repo(monkeypatch):
    from web.backend.db import repositories as repo_module
    from web.backend.db.models import COLLECTION_CAPTURE_SESSIONS

    client = mongomock.MongoClient()
    db = client["pad_test"]

    monkeypatch.setattr(
        repo_module.database,
        "collection",
        lambda name: db[name] if name == COLLECTION_CAPTURE_SESSIONS else None,
    )
    return repo_module.CaptureSessionRepository()


def _doc(session_id="s1", user_id="u1"):
    return CaptureSessionDocument(session_id=session_id, user_id=user_id)


def _image():
    from web.backend.db.models import CaptureImage

    return CaptureImage(thumbnail_b64="Zm9v", prediction="LIVE", score=0.9)


def test_repository_enforces_the_cap(mongo_repo):
    mongo_repo.create(_doc())
    for expected in range(1, MAX_IMAGES_PER_SESSION + 1):
        result = mongo_repo.add_image("s1", "u1", _image())
        assert result["ok"] is True
        assert result["stored"] == expected

    refused = mongo_repo.add_image("s1", "u1", _image())
    assert refused["ok"] is False
    assert refused["reason"] == "limit_reached"

    stored = mongo_repo.get("s1", "u1")
    assert len(stored["images"]) == MAX_IMAGES_PER_SESSION


def test_repository_slice_holds_even_if_the_count_check_is_bypassed(mongo_repo):
    """$slice is the second line of defence behind the count check.

    Two concurrent uploads could both read a count of 4 and both proceed.
    Pushing directly - skipping add_image's guard entirely - simulates that
    race and asserts the array still cannot exceed the cap.
    """
    from web.backend.db.models import COLLECTION_CAPTURE_SESSIONS

    from web.backend.db import repositories as repo_module

    mongo_repo.create(_doc())
    collection = repo_module.database.collection(COLLECTION_CAPTURE_SESSIONS)

    for _ in range(MAX_IMAGES_PER_SESSION + 4):
        collection.update_one(
            {"session_id": "s1", "user_id": "u1"},
            {"$push": {"images": {"$each": [_image().model_dump()], "$slice": MAX_IMAGES_PER_SESSION}}},
        )

    assert len(mongo_repo.get("s1", "u1")["images"]) == MAX_IMAGES_PER_SESSION


def test_repository_scopes_every_operation_to_the_owner(mongo_repo):
    mongo_repo.create(_doc("s1", "owner"))
    mongo_repo.add_image("s1", "owner", _image())

    assert mongo_repo.get("s1", "intruder") is None
    assert mongo_repo.delete("s1", "intruder") is False
    assert mongo_repo.add_image("s1", "intruder", _image())["reason"] == "not_found"
    assert mongo_repo.list_for_user("intruder")["items"] == []

    # The owner's data is untouched by any of that.
    assert len(mongo_repo.get("s1", "owner")["images"]) == 1


def test_repository_list_excludes_thumbnail_payloads(mongo_repo):
    mongo_repo.create(_doc())
    mongo_repo.add_image("s1", "u1", _image())

    listed = mongo_repo.list_for_user("u1")["items"][0]
    assert "thumbnail_b64" not in listed["images"][0]

    # But the detail read still has them.
    assert mongo_repo.get("s1", "u1")["images"][0]["thumbnail_b64"] == "Zm9v"


def test_repository_delete_all_is_per_user(mongo_repo):
    mongo_repo.create(_doc("a", "u1"))
    mongo_repo.create(_doc("b", "u1"))
    mongo_repo.create(_doc("c", "u2"))

    assert mongo_repo.delete_all_for_user("u1") == 2
    assert mongo_repo.list_for_user("u1")["items"] == []
    assert len(mongo_repo.list_for_user("u2")["items"]) == 1
