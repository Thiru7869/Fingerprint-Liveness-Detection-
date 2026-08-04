"""Document schemas for every MongoDB collection.

Pydantic models rather than raw dicts so the shape of what's written is
declared in one place and validated on the way in, matching how the rest
of this codebase types its boundaries (src/config.py's dataclasses,
web/backend/*'s response models).

Privacy note - read this before adding a field.

Two different rules apply here, and they are not the same rule:

1. **No biometric template is ever stored.** Unchanged and non-negotiable.
   WebAuthn records hold only the public key and credential id the browser
   returns; the fingerprint or face that unlocked the authenticator never
   leaves the user's device and is never transmitted.

2. **Captured images are stored only inside a CaptureSessionDocument, and
   only for a signed-in user who created them.** This is a deliberate
   reversal of the previous "no captured image is ever stored" rule,
   requested so that capture history can show what was actually captured.
   It is scoped as narrowly as the feature allows:

     - authenticated users only; anonymous capture stores nothing
     - thumbnails, not originals (MAX_THUMBNAIL_EDGE px, JPEG)
     - at most MAX_IMAGES_PER_SESSION per session
     - every read is ownership-checked against the caller's user_id
     - sessions carry an expiry and are deleted by a TTL index
     - the user can delete one entry or all of them at any time

   DetectionDocument still holds no image - only the model's output. If you
   are adding image data anywhere other than CaptureSessionDocument, stop:
   that is almost certainly the wrong place for it.

The project-wide rule that raw biometric captures stay out of version
control still stands; nothing here is ever written to the repo.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

# Collection names, referenced by repositories and index setup.
COLLECTION_USERS = "users"
COLLECTION_CREDENTIALS = "webauthn_credentials"
COLLECTION_DETECTIONS = "detections"
COLLECTION_AUDIT_LOGS = "audit_logs"
COLLECTION_DAILY_STATS = "analytics_daily"
COLLECTION_CAPTURE_SESSIONS = "capture_sessions"


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class DetectionSource(str, Enum):
    """Where the scored image came from. Kept as an enum so analytics can group on it safely."""

    UPLOAD = "upload"
    WEBCAM = "webcam"
    SAMPLE = "sample"
    PHONE = "phone"
    API = "api"


class Prediction(str, Enum):
    LIVE = "LIVE"
    SPOOF = "SPOOF"


class UserDocument(BaseModel):
    """A signed-in user. Populated from the Google OAuth ID token's verified claims."""

    google_sub: str = Field(..., description="Google's stable subject id - the primary identity key")
    email: Optional[str] = None
    email_verified: bool = False
    name: Optional[str] = None
    picture: Optional[str] = None
    created_at: dt.datetime = Field(default_factory=utcnow)
    last_login_at: dt.datetime = Field(default_factory=utcnow)
    login_count: int = 0
    webauthn_enrolled: bool = False


class WebAuthnCredentialDocument(BaseModel):
    """A registered platform authenticator.

    Stores only what the WebAuthn spec returns to a relying party: an opaque
    credential id and a public key. There is no biometric data here - the
    authenticator verifies the user locally (Windows Hello / Touch ID / Face
    ID) and only asserts *that* it succeeded.
    """

    user_id: str
    credential_id: str = Field(..., description="Base64url-encoded credential id from the authenticator")
    public_key: str = Field(..., description="Base64url-encoded COSE public key")
    sign_count: int = 0
    transports: list[str] = Field(default_factory=list)
    device_label: Optional[str] = None
    created_at: dt.datetime = Field(default_factory=utcnow)
    last_used_at: Optional[dt.datetime] = None


class DetectionDocument(BaseModel):
    """One scored image. Metadata only - the image itself is never persisted."""

    user_id: Optional[str] = Field(None, description="None for anonymous/demo usage")
    session_id: Optional[str] = Field(None, description="Anonymous browser session, for per-visitor grouping")
    prediction: Prediction
    score: float = Field(..., ge=0.0, le=1.0, description="P(LIVE)")
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0, description="Calibrated operating point used for this decision")
    latency_ms: float = Field(..., ge=0.0)
    source: DetectionSource = DetectionSource.UPLOAD
    model_backbone: Optional[str] = None
    model_version: Optional[str] = None
    created_at: dt.datetime = Field(default_factory=utcnow)


class CaptureSource(str, Enum):
    """Which device produced the capture. Shown verbatim in history."""

    DESKTOP_WEBCAM = "desktop_webcam"
    MOBILE_QR = "mobile_qr"
    UPLOAD = "upload"


# A history entry holds at most this many images. The cap is enforced in the
# repository, not just the UI, so a direct API call cannot exceed it either.
MAX_IMAGES_PER_SESSION = 5

# Stored images are downscaled to this longest edge before being written.
# History shows thumbnails, so keeping the original would store far more
# biometric detail than the feature actually needs.
MAX_THUMBNAIL_EDGE = 320

# Capture sessions are transient history, not an archive. A TTL index on
# expires_at removes them without anyone having to run a cleanup job.
CAPTURE_SESSION_TTL_DAYS = 30


class CaptureImage(BaseModel):
    """One stored thumbnail plus the prediction it produced."""

    # Base64 JPEG. Inline rather than GridFS because a capped set of five
    # ~20KB thumbnails fits comfortably inside the parent document.
    thumbnail_b64: str
    content_type: str = "image/jpeg"
    prediction: Optional[Prediction] = None
    score: Optional[float] = None
    confidence: Optional[float] = None
    latency_ms: Optional[float] = None
    model_version: Optional[str] = None
    captured_at: dt.datetime = Field(default_factory=utcnow)


class CaptureSessionDocument(BaseModel):
    """A history entry: up to MAX_IMAGES_PER_SESSION captures from one session.

    Always owned by a signed-in user. There is no anonymous variant on
    purpose - storing images for someone who cannot later find or delete
    them would be indefensible.
    """

    session_id: str = Field(..., description="Opaque, unguessable session identifier")
    user_id: str = Field(..., description="Owner. Every read is checked against this.")
    source: CaptureSource = CaptureSource.DESKTOP_WEBCAM
    images: list[CaptureImage] = Field(default_factory=list)
    created_at: dt.datetime = Field(default_factory=utcnow)
    updated_at: dt.datetime = Field(default_factory=utcnow)
    expires_at: dt.datetime = Field(
        default_factory=lambda: utcnow() + dt.timedelta(days=CAPTURE_SESSION_TTL_DAYS)
    )


class AuditLogDocument(BaseModel):
    """Security-relevant events (login, WebAuthn enrol/verify, logout). Expires via TTL index."""

    user_id: Optional[str] = None
    action: str
    outcome: str = Field(..., description="'success' or 'failure'")
    detail: Optional[str] = None
    ip_hash: Optional[str] = Field(None, description="Hashed, never the raw IP")
    user_agent: Optional[str] = None
    created_at: dt.datetime = Field(default_factory=utcnow)


class DailyStatsDocument(BaseModel):
    """Pre-aggregated per-day counters, so the dashboard doesn't scan the whole detections collection."""

    date: str = Field(..., description="UTC calendar day, YYYY-MM-DD")
    total: int = 0
    live_count: int = 0
    spoof_count: int = 0
    avg_confidence: float = 0.0
    avg_latency_ms: float = 0.0
