"""Document schemas for every MongoDB collection.

Pydantic models rather than raw dicts so the shape of what's written is
declared in one place and validated on the way in, matching how the rest
of this codebase types its boundaries (src/config.py's dataclasses,
web/backend/*'s response models).

Privacy note, and it's a deliberate design constraint rather than an
oversight: **no captured image is ever stored, and no biometric template
is ever stored.** A detection record holds only the model's output
(prediction, score, latency) and metadata. WebAuthn records hold only the
public key and credential id the browser returns - the fingerprint/face
that unlocked the authenticator never leaves the user's device and is
never transmitted. This mirrors the project-wide rule that raw biometric
captures stay out of version control and off any server.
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
