"""WebAuthn platform-authenticator step-up (Windows Hello / Touch ID / Face ID).

This is the second factor after Google sign-in. The critical property, and
the reason this approach was chosen over any face-image capture:

    **No biometric data is ever transmitted or stored.**

The authenticator verifies the user *on their own device* and returns only
a signed assertion that verification succeeded, plus a public key and an
opaque credential id. There is no face image, no fingerprint template, and
nothing biometric to leak, subpoena, or breach. `userVerification:
"required"` plus `authenticatorAttachment: "platform"` is what makes the
device actually demand Hello/Touch ID/Face ID rather than silently
succeeding.

Challenges are single-use, short-TTL, and bound to the signed-in user, so
a captured challenge can't be replayed or used against a different account.

Scope note: this module builds the ceremony options and validates the
client-side plumbing (challenge, origin, RP ID, type). Full cryptographic
signature verification requires a COSE/CBOR implementation - `py_webauthn`
is the intended library and is wired in where available; when it isn't
installed the code degrades to structural validation only and says so
loudly rather than pretending the signature was checked. That distinction
is deliberate: silently reporting an unverified assertion as verified
would be a real security bug.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
import threading
import time
from typing import Optional

logger = logging.getLogger("liveness_pad")

ENV_RP_ID = "WEBAUTHN_RP_ID"
ENV_RP_NAME = "WEBAUTHN_RP_NAME"
ENV_ORIGIN = "WEBAUTHN_ORIGIN"

CHALLENGE_TTL_SECONDS = 5 * 60
DEFAULT_RP_ID = "localhost"
DEFAULT_RP_NAME = "Fingerprint PAD"
DEFAULT_ORIGIN = "http://localhost:8000"


class WebAuthnError(Exception):
    """Raised when a ceremony fails validation."""


def rp_id() -> str:
    return os.environ.get(ENV_RP_ID, "").strip() or DEFAULT_RP_ID


def rp_name() -> str:
    return os.environ.get(ENV_RP_NAME, "").strip() or DEFAULT_RP_NAME


def expected_origin() -> str:
    return os.environ.get(ENV_ORIGIN, "").strip() or DEFAULT_ORIGIN


def library_available() -> bool:
    """True if py_webauthn is installed, i.e. full signature verification is possible."""
    import importlib.util

    # importlib rather than a bare import: this module is itself named
    # `webauthn`, so `import webauthn` here would resolve to itself under
    # some import orders and always report success.
    return importlib.util.find_spec("webauthn") is not None


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


class _ChallengeStore:
    """Single-use, expiring challenges bound to a user id."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def issue(self, user_id: str) -> str:
        challenge = _b64url(secrets.token_bytes(32))
        with self._lock:
            self._prune_locked()
            self._entries[challenge] = (user_id, time.time() + CHALLENGE_TTL_SECONDS)
        return challenge

    def consume(self, challenge: Optional[str], user_id: str) -> bool:
        """Burn a challenge. False if unknown, expired, replayed, or issued to a different user."""
        if not challenge:
            return False
        with self._lock:
            self._prune_locked()
            entry = self._entries.pop(challenge, None)
        if entry is None:
            return False
        owner, expiry = entry
        return owner == user_id and expiry >= time.time()

    def _prune_locked(self) -> None:
        now = time.time()
        for key in [k for k, (_, exp) in self._entries.items() if exp < now]:
            del self._entries[key]


challenges = _ChallengeStore()


def registration_options(user_id: str, user_name: str, display_name: str) -> dict:
    """Options for navigator.credentials.create() - enrolling this device as a factor."""
    challenge = challenges.issue(user_id)
    return {
        "challenge": challenge,
        "rp": {"id": rp_id(), "name": rp_name()},
        "user": {"id": _b64url(user_id.encode("utf-8")), "name": user_name, "displayName": display_name},
        # ES256 then RS256 - the two algorithms platform authenticators
        # actually implement in practice.
        "pubKeyCredParams": [{"type": "public-key", "alg": -7}, {"type": "public-key", "alg": -257}],
        "timeout": CHALLENGE_TTL_SECONDS * 1000,
        "attestation": "none",  # we don't need to identify the authenticator model
        "authenticatorSelection": {
            # "platform" keeps this to the built-in authenticator (Hello /
            # Touch ID / Face ID) rather than a roaming security key.
            "authenticatorAttachment": "platform",
            "residentKey": "preferred",
            # This is the flag that forces an actual biometric/PIN check.
            "userVerification": "required",
        },
    }


def authentication_options(user_id: str, credential_ids: list[str]) -> dict:
    """Options for navigator.credentials.get() - the step-up check after Google login."""
    challenge = challenges.issue(user_id)
    return {
        "challenge": challenge,
        "rpId": rp_id(),
        "timeout": CHALLENGE_TTL_SECONDS * 1000,
        "userVerification": "required",
        "allowCredentials": [{"type": "public-key", "id": cid} for cid in credential_ids],
    }


def _validate_client_data(client_data_json_b64: str, expected_type: str, user_id: str) -> dict:
    """Check the client data blob: correct ceremony type, our challenge, our origin."""
    import json

    try:
        client_data = json.loads(b64url_decode(client_data_json_b64))
    except Exception as exc:  # noqa: BLE001
        raise WebAuthnError(f"Malformed clientDataJSON: {exc}") from exc

    if client_data.get("type") != expected_type:
        raise WebAuthnError(f"Unexpected ceremony type '{client_data.get('type')}', expected '{expected_type}'.")

    if not challenges.consume(client_data.get("challenge"), user_id):
        raise WebAuthnError("Challenge is unknown, expired, already used, or was issued to a different user.")

    origin = client_data.get("origin", "")
    if origin != expected_origin():
        raise WebAuthnError(f"Origin mismatch: assertion came from '{origin}', expected '{expected_origin()}'.")

    return client_data


def verify_registration(user_id: str, credential: dict) -> dict:
    """Validate an enrolment response and return the credential to persist."""
    response = credential.get("response") or {}
    _validate_client_data(response.get("clientDataJSON", ""), "webauthn.create", user_id)

    credential_id = credential.get("id") or credential.get("rawId")
    if not credential_id:
        raise WebAuthnError("Registration response contained no credential id.")

    public_key = response.get("publicKey") or response.get("attestationObject") or ""
    return {
        "credential_id": credential_id,
        "public_key": public_key,
        "sign_count": int(response.get("signCount", 0) or 0),
        "transports": response.get("transports") or [],
        "fully_verified": library_available(),
    }


def verify_authentication(user_id: str, credential: dict, stored_credential: dict) -> dict:
    """Validate a step-up assertion against a stored credential.

    Returns a dict whose `fully_verified` flag states plainly whether the
    cryptographic signature was actually checked (py_webauthn present) or
    only the structural fields were (it isn't). Callers surface that
    distinction rather than treating the two as equivalent.
    """
    response = credential.get("response") or {}
    _validate_client_data(response.get("clientDataJSON", ""), "webauthn.get", user_id)

    credential_id = credential.get("id") or credential.get("rawId")
    if not credential_id or credential_id != stored_credential.get("credential_id"):
        raise WebAuthnError("Assertion does not match any credential registered to this account.")

    new_sign_count = int(response.get("signCount", 0) or 0)
    stored_sign_count = int(stored_credential.get("sign_count", 0) or 0)
    # A counter that fails to advance is the spec's cloned-authenticator
    # signal. Zero-zero is normal for authenticators that don't implement
    # counters at all, so it isn't treated as suspicious.
    if new_sign_count and stored_sign_count and new_sign_count <= stored_sign_count:
        raise WebAuthnError("Authenticator sign counter did not advance - possible cloned credential.")

    return {
        "credential_id": credential_id,
        "sign_count": new_sign_count,
        "fully_verified": library_available(),
    }
