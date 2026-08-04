"""FastAPI routes for the /collect dataset-capture pages.

Thin orchestration only, mirroring web/backend/main.py's own stated
principle - no naming/save logic lives here (that's capture_utils.py), no
session-state logic lives here (that's pairing_sessions.py). This router
has no dependency on InferenceService/model-readiness: dataset collection
is a pre-training activity and must work even with no trained model at all.
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Optional

import qrcode
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from capture_utils import DEFAULT_STAGING_ROOT, count_captures, save_captured_image

# From src/constants.py rather than verify_dataset.py: identical value, but
# importing verify_dataset here would drag cv2 + torch into the FastAPI
# process at startup purely to read one integer.
from src.constants import TARGET_SAMPLES_PER_CLASS
from web.backend.pairing_sessions import SessionError, SessionStore
from web.backend.uploads import read_upload_as_image

router = APIRouter(prefix="/api/collect", tags=["collect"])

_session_store = SessionStore()

# Maps the fixed label choices the /collect UI offers to the exact filename
# prefix and destination subdirectory src/dataset.py's infer_attack_type()
# and verify_dataset.py expect. A web request only ever carries one of these
# three values, never free text, so an invalid filename can never reach
# disk - stricter than capture_dataset.py's CLI --prefix flag, which trusts
# a local operator's argv.
_LABEL_TO_PREFIX_AND_SUBDIR = {
    "live": ("live", "live"),
    "spoof_print": ("spoof_print", "spoof"),
    "spoof_screen": ("spoof_screen", "spoof"),
}


class LocalCaptureResponse(BaseModel):
    filename: str
    saved_path: str


class CreateSessionRequest(BaseModel):
    label: str


class CreateSessionResponse(BaseModel):
    session_id: str
    qr_data_uri: str
    mobile_url: str
    expires_at: float


class SessionStatusResponse(BaseModel):
    status: str
    label: str
    filename: Optional[str] = None
    image_url: Optional[str] = None


class ProgressResponse(BaseModel):
    live: int
    live_target: int
    spoof_print: int
    spoof_print_target: int
    spoof_screen: int
    spoof_screen_target: int


def _validate_label(label: str) -> tuple[str, Path]:
    """Return (prefix, output_dir) for a label, or raise HTTPException(400) if it isn't one of the fixed choices.

    output_dir is always computed here from the label, never accepted from
    a caller - a client can select which of the three fixed classes it's
    capturing, never an arbitrary filesystem path.
    """
    mapping = _LABEL_TO_PREFIX_AND_SUBDIR.get(label)
    if mapping is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown label '{label}'; must be one of {sorted(_LABEL_TO_PREFIX_AND_SUBDIR)}.",
        )
    prefix, subdir = mapping
    return prefix, DEFAULT_STAGING_ROOT / subdir


def _resolve_public_base_url() -> Optional[str]:
    """This deployment's public HTTPS base URL, or None if not configured.

    Checked in order: an explicit PUBLIC_BASE_URL override, then Render's
    own auto-provided RENDER_EXTERNAL_URL. Returns None - never an
    undocumented default like 'http://localhost:8000' - when neither is
    set, since local dev has no address a phone could actually reach; the
    QR flow fails loudly in that case (see create_session below) rather
    than generating a QR code pointing nowhere useful. The same "no
    undocumented default" discipline src/inference.py applies to an unset
    calibration threshold, extended here to an unset public URL.
    """
    from web.backend import config as deployment_config

    # Single resolver shared with the CORS/deployment config, so the QR code
    # and the allow-list can never disagree about what this API's public
    # origin is. On a split deployment the phone must be sent to the *API*
    # origin - that's where the upload endpoint lives, not the frontend.
    return deployment_config.public_base_url()


def _build_qr_data_uri(url: str) -> str:
    """Render a QR code encoding `url` as a base64 PNG data URI, embeddable directly in an <img src>."""
    image = qrcode.make(url)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@router.post("/local", response_model=LocalCaptureResponse)
async def capture_local(label: str = Form(...), file: UploadFile = File(...)) -> LocalCaptureResponse:
    """Save a capture from the same device that's viewing the page - no pairing session involved."""
    prefix, output_dir = _validate_label(label)
    contents = await file.read()
    read_upload_as_image(contents, file.content_type)  # validates size/content-type/decodability; result unused -
    # the original bytes are saved as-is, never re-encoded (see save_captured_image's docstring).

    destination = save_captured_image(contents, prefix, output_dir)
    return LocalCaptureResponse(filename=destination.name, saved_path=str(destination))


@router.get("/progress", response_model=ProgressResponse)
def capture_progress() -> ProgressResponse:
    """Real counts of staged captures per class/attack-type, against the same targets verify_dataset.py uses.

    Reads data/raw_staging/ directly (via capture_utils.count_captures, the
    same file-matching rule save_captured_image() itself uses) - never
    trusted from a client, never cached, so this always reflects what's
    actually on disk right now.
    """
    live_dir = DEFAULT_STAGING_ROOT / "live"
    spoof_dir = DEFAULT_STAGING_ROOT / "spoof"
    target = TARGET_SAMPLES_PER_CLASS
    return ProgressResponse(
        live=count_captures(live_dir, "live"),
        live_target=target,
        spoof_print=count_captures(spoof_dir, "spoof_print"),
        spoof_print_target=target // 2,
        spoof_screen=count_captures(spoof_dir, "spoof_screen"),
        spoof_screen_target=target // 2,
    )


@router.post("/sessions", response_model=CreateSessionResponse)
def create_session(request: CreateSessionRequest) -> CreateSessionResponse:
    """Start a phone-handoff pairing session and return a QR code pointing the phone at it."""
    _validate_label(request.label)  # raises 400 for an invalid label before any session is created

    public_base_url = _resolve_public_base_url()
    if public_base_url is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Phone capture requires a public URL, which isn't configured for this session "
                "(no PUBLIC_BASE_URL and no RENDER_EXTERNAL_URL). Use local device capture instead, "
                "or open this deployment's public (Render) URL to use phone handoff."
            ),
        )

    session = _session_store.create(request.label)
    mobile_url = f"{public_base_url.rstrip('/')}/collect-mobile.html?session={session.session_id}"

    return CreateSessionResponse(
        session_id=session.session_id,
        qr_data_uri=_build_qr_data_uri(mobile_url),
        mobile_url=mobile_url,
        expires_at=time.time() + _session_store.ttl_seconds,
    )


@router.get("/sessions/{session_id}/status", response_model=SessionStatusResponse)
def session_status(session_id: str) -> SessionStatusResponse:
    """Polled by the desktop page while waiting for a phone upload. 404 means unknown or expired - both are
    treated as an ordinary, expected outcome (e.g. after a server restart), not an error condition to log loudly."""
    try:
        session = _session_store.get(session_id)
    except SessionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    image_url = (
        f"/api/collect/sessions/{session_id}/image" if session.saved_filename else None
    )
    return SessionStatusResponse(
        status=session.status,
        label=session.label,
        filename=session.saved_filename,
        image_url=image_url,
    )


@router.get("/sessions/{session_id}/image")
def session_image(session_id: str) -> FileResponse:
    """Serve the image a phone uploaded for this session.

    Exists so the desktop page can show what was actually captured instead of
    only a filename - a preview the user can judge is the difference between
    "something was received" and "the right thing was received".

    Resolution goes through the session record and then the label's own
    staging directory, so a caller cannot use this to read an arbitrary path:
    the filename comes from save_captured_image(), never from the request.
    """
    try:
        session = _session_store.get(session_id)
    except SessionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not session.saved_filename:
        raise HTTPException(status_code=404, detail="No image has been captured for this session yet.")

    _prefix, output_dir = _validate_label(session.label)
    path = output_dir / session.saved_filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The captured file is no longer available.")

    return FileResponse(path)


@router.post("/sessions/{session_id}/upload", response_model=LocalCaptureResponse)
async def upload_to_session(session_id: str, file: UploadFile = File(...)) -> LocalCaptureResponse:
    """Called from the phone page after it captures a frame."""
    try:
        session = _session_store.get(session_id)
    except SessionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if session.status == "captured":
        raise HTTPException(status_code=409, detail=f"Session '{session_id}' has already been used.")

    prefix, output_dir = _validate_label(session.label)
    contents = await file.read()
    read_upload_as_image(contents, file.content_type)

    destination = save_captured_image(contents, prefix, output_dir)
    try:
        _session_store.consume(session_id, destination.name)
    except SessionError as exc:
        # Lost a race against a second concurrent upload to the same session.
        # The file this request just wrote is a harmless extra real capture,
        # not a correctness problem (verify_dataset.py will simply count one
        # more image under this prefix) - the session itself stays consumed
        # by whichever request won the race.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return LocalCaptureResponse(filename=destination.name, saved_path=str(destination))
