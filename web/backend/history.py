"""Capture-session history: create sessions, store captures, review them later.

Authentication is required on every route here without exception. These
records contain the user's own fingerprint captures, so an unauthenticated
or cross-user read is not a degraded experience to fall back from - it is
the one outcome that must never happen. Ownership is enforced as a query
condition inside the repository rather than a check after loading, so no
code path fetches a session belonging to someone else in the first place.

Session identifiers come from secrets.token_urlsafe: unguessable, and
carrying no user or timing information.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import logging
import secrets
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel

from web.backend.auth.router import current_session
from web.backend.db.models import (
    MAX_IMAGES_PER_SESSION,
    MAX_THUMBNAIL_EDGE,
    CaptureImage,
    CaptureSessionDocument,
    CaptureSource,
)
from web.backend.db.repositories import capture_sessions

logger = logging.getLogger("liveness_pad")

router = APIRouter(prefix="/api/history", tags=["history"])

# Long enough that an unguessable id stays unguessable: 32 bytes of entropy.
SESSION_ID_BYTES = 32


def _require_user(request: Request) -> str:
    """Resolve the signed-in user's id, or refuse.

    Returns the stable Google subject claim, which is what user_id means
    everywhere else in this codebase.
    """
    session = current_session(request)
    if not session:
        raise HTTPException(
            status_code=401,
            detail="Sign in to use capture history. Captures are stored per user and are never shared.",
        )
    user_id = session.get("sub") or session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Session is missing a user identifier; sign in again.")
    return str(user_id)


def make_thumbnail(image_bytes: bytes) -> str:
    """Downscale to a base64 JPEG thumbnail.

    History displays thumbnails, so storing the original would keep far more
    biometric detail than the feature needs. Downscaling here - not in the
    browser - means the bound holds regardless of what a client uploads.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_THUMBNAIL_EDGE, MAX_THUMBNAIL_EDGE), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class CreateSessionRequest(BaseModel):
    source: CaptureSource = CaptureSource.DESKTOP_WEBCAM


class CreateSessionResponse(BaseModel):
    session_id: str
    source: CaptureSource
    stored: int
    limit: int
    expires_at: dt.datetime


class StoreImageResponse(BaseModel):
    ok: bool
    stored: int
    limit: int
    detail: str


class HistoryImage(BaseModel):
    index: int
    prediction: Optional[str] = None
    score: Optional[float] = None
    confidence: Optional[float] = None
    latency_ms: Optional[float] = None
    model_version: Optional[str] = None
    captured_at: Optional[dt.datetime] = None
    # Populated only on the detail endpoint; the list view omits payloads.
    thumbnail: Optional[str] = None


class HistoryEntry(BaseModel):
    session_id: str
    source: str
    image_count: int
    limit: int = MAX_IMAGES_PER_SESSION
    created_at: Optional[dt.datetime] = None
    updated_at: Optional[dt.datetime] = None
    expires_at: Optional[dt.datetime] = None
    images: list[HistoryImage] = []


class HistoryListResponse(BaseModel):
    authenticated: bool = True
    storage_available: bool
    entries: list[HistoryEntry]
    limit: int = MAX_IMAGES_PER_SESSION
    detail: str = ""


def _to_entry(doc: dict, include_thumbnails: bool) -> HistoryEntry:
    raw_images = doc.get("images") or []
    images = []
    for index, item in enumerate(raw_images):
        images.append(
            HistoryImage(
                index=index,
                prediction=item.get("prediction"),
                score=item.get("score"),
                confidence=item.get("confidence"),
                latency_ms=item.get("latency_ms"),
                model_version=item.get("model_version"),
                captured_at=item.get("captured_at"),
                thumbnail=(
                    f"data:{item.get('content_type', 'image/jpeg')};base64,{item['thumbnail_b64']}"
                    if include_thumbnails and item.get("thumbnail_b64")
                    else None
                ),
            )
        )
    return HistoryEntry(
        session_id=doc.get("session_id", ""),
        source=doc.get("source", "unknown"),
        image_count=len(raw_images),
        created_at=doc.get("created_at"),
        updated_at=doc.get("updated_at"),
        expires_at=doc.get("expires_at"),
        images=images,
    )


@router.post("/sessions", response_model=CreateSessionResponse)
def create_session(request: Request, body: CreateSessionRequest) -> CreateSessionResponse:
    """Open a new capture-history session for the signed-in user."""
    user_id = _require_user(request)

    document = CaptureSessionDocument(
        session_id=secrets.token_urlsafe(SESSION_ID_BYTES),
        user_id=user_id,
        source=body.source,
    )
    if not capture_sessions.create(document):
        raise HTTPException(
            status_code=503,
            detail="History storage is unavailable (no database configured), so captures cannot be saved.",
        )

    return CreateSessionResponse(
        session_id=document.session_id,
        source=document.source,
        stored=0,
        limit=MAX_IMAGES_PER_SESSION,
        expires_at=document.expires_at,
    )


@router.post("/sessions/{session_id}/images", response_model=StoreImageResponse)
async def store_image(session_id: str, request: Request) -> StoreImageResponse:
    """Attach one capture (plus its prediction) to a session.

    Takes JSON rather than multipart because the caller already holds the
    image as a data URL from the canvas, and the prediction it produced.
    """
    user_id = _require_user(request)
    payload = await request.json()

    data_url = payload.get("image") or ""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_url, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Image payload is not valid base64.") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="Image payload is empty.")

    try:
        thumbnail = make_thumbnail(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read the image: {exc}") from exc

    image = CaptureImage(
        thumbnail_b64=thumbnail,
        prediction=payload.get("prediction"),
        score=payload.get("score"),
        confidence=payload.get("confidence"),
        latency_ms=payload.get("latency_ms"),
        model_version=payload.get("model_version"),
    )

    result = capture_sessions.add_image(session_id, user_id, image)

    if result["reason"] == "not_found":
        # Deliberately the same response an unowned session gets, so this
        # cannot be used to probe which session ids exist.
        raise HTTPException(status_code=404, detail="No such capture session.")
    if result["reason"] == "limit_reached":
        raise HTTPException(
            status_code=409,
            detail=(
                f"This session already holds the maximum of {result['limit']} images. "
                f"Start a new session, or delete this one from your history."
            ),
        )
    if not result["ok"]:
        raise HTTPException(status_code=503, detail="History storage is unavailable.")

    return StoreImageResponse(
        ok=True,
        stored=result["stored"],
        limit=result["limit"],
        detail=f"{result['stored']} of {result['limit']} images stored",
    )


@router.get("/sessions", response_model=HistoryListResponse)
def list_sessions(request: Request, limit: int = 25) -> HistoryListResponse:
    """Newest-first history for the signed-in user. Thumbnails omitted."""
    user_id = _require_user(request)
    result = capture_sessions.list_for_user(user_id, limit=max(1, min(limit, 100)))

    entries = [_to_entry(doc, include_thumbnails=False) for doc in result["items"]]
    storage_available = not result["is_demo"]

    return HistoryListResponse(
        storage_available=storage_available,
        entries=entries,
        detail=(
            ""
            if storage_available
            else "History storage is unavailable on this deployment (no database configured)."
        ),
    )


@router.get("/sessions/{session_id}", response_model=HistoryEntry)
def session_detail(request: Request, session_id: str) -> HistoryEntry:
    """One session, with its thumbnails. Ownership is part of the query."""
    user_id = _require_user(request)
    doc = capture_sessions.get(session_id, user_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="No such capture session.")
    return _to_entry(doc, include_thumbnails=True)


@router.delete("/sessions/{session_id}")
def delete_session(request: Request, session_id: str) -> dict:
    user_id = _require_user(request)
    if not capture_sessions.delete(session_id, user_id):
        raise HTTPException(status_code=404, detail="No such capture session.")
    return {"deleted": 1}


@router.delete("/sessions")
def clear_history(request: Request) -> dict:
    user_id = _require_user(request)
    return {"deleted": capture_sessions.delete_all_for_user(user_id)}
