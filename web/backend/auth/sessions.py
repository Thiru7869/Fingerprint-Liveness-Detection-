"""Stateless signed session cookies.

Chosen over server-side session storage deliberately: this app runs as a
single Render free-tier worker that spins down when idle, so any in-memory
session table would be wiped on every cold start, and requiring MongoDB for
login would make auth unavailable in demo mode. A signed, expiring cookie
keeps sign-in working with no database at all.

The token is `base64url(payload_json).base64url(hmac_sha256(payload))`,
signed with SESSION_SECRET. It is signed, NOT encrypted - it carries only
non-sensitive identity claims (Google `sub`, display name, avatar URL) and
must never be used to carry anything secret. Tampering is detected via a
constant-time HMAC comparison; expiry is enforced server-side on every read.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from typing import Optional

logger = logging.getLogger("liveness_pad")

ENV_SESSION_SECRET = "SESSION_SECRET"
SESSION_COOKIE_NAME = "pad_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days ("remember me")

# Generated per-process when SESSION_SECRET is unset. Fine for local dev
# (sessions simply don't survive a restart); in production the secret must
# be set or every deploy silently logs everyone out.
_EPHEMERAL_SECRET = secrets.token_urlsafe(48)


def _secret() -> bytes:
    configured = os.environ.get(ENV_SESSION_SECRET, "").strip()
    return (configured or _EPHEMERAL_SECRET).encode("utf-8")


def secret_is_configured() -> bool:
    return bool(os.environ.get(ENV_SESSION_SECRET, "").strip())


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def issue_session(payload: dict, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Sign a payload into a session token, stamping issued-at and expiry."""
    body = dict(payload)
    body["iat"] = int(time.time())
    body["exp"] = int(time.time()) + ttl_seconds

    encoded = _b64url_encode(json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = hmac.new(_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded}.{_b64url_encode(signature)}"


def read_session(token: Optional[str]) -> Optional[dict]:
    """Verify and decode a session token, or return None if it's absent, forged, or expired."""
    if not token or "." not in token:
        return None

    encoded, _, provided_signature = token.partition(".")
    expected = hmac.new(_secret(), encoded.encode("ascii"), hashlib.sha256).digest()

    try:
        # Constant-time: a short-circuiting == here would leak signature
        # bytes through timing.
        if not hmac.compare_digest(_b64url_decode(provided_signature), expected):
            return None
        payload = json.loads(_b64url_decode(encoded))
    except Exception:  # noqa: BLE001 - any malformed token is simply "not signed in"
        return None

    if not isinstance(payload, dict) or payload.get("exp", 0) < int(time.time()):
        return None
    return payload


def cookie_settings(secure: bool = True) -> dict:
    """Cookie flags for set_cookie().

    SameSite=Lax rather than Strict so returning from Google's consent
    screen still carries the cookie; httponly so JavaScript (and thus XSS)
    can't read the token.
    """
    return {
        "httponly": True,
        "secure": secure,
        "samesite": "lax",
        "max_age": SESSION_TTL_SECONDS,
        "path": "/",
    }
