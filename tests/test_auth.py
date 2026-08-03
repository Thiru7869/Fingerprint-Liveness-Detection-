"""Tests for sessions, Google OAuth plumbing, and WebAuthn step-up.

Security properties are asserted directly rather than assumed: forged and
expired session tokens are rejected, OAuth `state` is single-use, WebAuthn
challenges are single-use and bound to the issuing user, origin mismatches
are refused, and a non-advancing sign counter is treated as a possible
cloned authenticator.

Nothing here contacts Google or a database, and no test requires
credentials to be configured.
"""

from __future__ import annotations

import base64
import json
import time

import pytest
from fastapi.testclient import TestClient

import web.backend.main as main_module
from web.backend.auth import google_oauth, sessions, webauthn


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("MONGODB_URI", raising=False)
    return TestClient(main_module.app)


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


# ---------- Sessions ----------


def test_session_roundtrip_preserves_claims():
    token = sessions.issue_session({"sub": "user-1", "name": "Ada"})
    payload = sessions.read_session(token)
    assert payload["sub"] == "user-1"
    assert payload["name"] == "Ada"


def test_forged_session_is_rejected():
    """Re-signing a tampered payload with the wrong key must not validate."""
    token = sessions.issue_session({"sub": "user-1"})
    encoded, _, signature = token.partition(".")
    tampered_payload = _b64url(json.dumps({"sub": "attacker", "exp": int(time.time()) + 999}).encode())
    assert sessions.read_session(f"{tampered_payload}.{signature}") is None


def test_expired_session_is_rejected():
    assert sessions.read_session(sessions.issue_session({"sub": "u"}, ttl_seconds=-1)) is None


@pytest.mark.parametrize("bad", [None, "", "garbage", "no-dot-separator", "a.b", "...."])
def test_malformed_session_tokens_are_rejected(bad):
    assert sessions.read_session(bad) is None


def test_session_cookie_is_httponly_and_samesite_lax():
    settings = sessions.cookie_settings(secure=True)
    assert settings["httponly"] is True
    assert settings["secure"] is True
    assert settings["samesite"] == "lax"


# ---------- Google OAuth ----------


def test_oauth_reports_unconfigured_without_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)
    assert google_oauth.is_configured() is False


def test_login_returns_clear_503_when_unconfigured(client):
    response = client.get("/api/auth/login", follow_redirects=False)
    assert response.status_code == 503
    assert "GOOGLE_CLIENT_ID" in response.json()["detail"]


def test_oauth_state_is_single_use():
    """Replaying a state must fail - it's the CSRF defence for the redirect."""
    state = google_oauth.states.issue()
    assert google_oauth.states.consume(state) is True
    assert google_oauth.states.consume(state) is False


@pytest.mark.parametrize("bad", [None, "", "never-issued"])
def test_unknown_oauth_state_is_rejected(bad):
    assert google_oauth.states.consume(bad) is False


def test_callback_with_bad_state_does_not_set_a_session(client):
    response = client.get(
        "/api/auth/google/callback?code=x&state=forged", follow_redirects=False
    )
    assert response.status_code in (302, 307)
    assert "invalid_state" in response.headers["location"]
    assert sessions.SESSION_COOKIE_NAME not in response.cookies


# ---------- WebAuthn ----------


def test_registration_options_force_platform_authenticator_and_user_verification():
    """These two flags are what make the device actually demand Hello/Touch ID/Face ID."""
    options = webauthn.registration_options("user-1", "a@example.com", "Ada")
    selection = options["authenticatorSelection"]
    assert selection["authenticatorAttachment"] == "platform"
    assert selection["userVerification"] == "required"


def test_authentication_options_require_user_verification():
    options = webauthn.authentication_options("user-1", ["cred-1"])
    assert options["userVerification"] == "required"
    assert options["allowCredentials"] == [{"type": "public-key", "id": "cred-1"}]


def test_challenge_is_single_use():
    challenge = webauthn.challenges.issue("user-1")
    assert webauthn.challenges.consume(challenge, "user-1") is True
    assert webauthn.challenges.consume(challenge, "user-1") is False


def test_challenge_is_bound_to_the_issuing_user():
    """A challenge minted for one account must not be usable by another."""
    challenge = webauthn.challenges.issue("user-1")
    assert webauthn.challenges.consume(challenge, "user-2") is False


def _client_data(challenge: str, origin: str, ceremony: str) -> str:
    return _b64url(json.dumps({"type": ceremony, "challenge": challenge, "origin": origin}).encode())


def test_registration_rejects_origin_mismatch(monkeypatch):
    monkeypatch.setenv("WEBAUTHN_ORIGIN", "https://real.example.com")
    challenge = webauthn.challenges.issue("user-1")
    credential = {
        "id": "cred-1",
        "response": {"clientDataJSON": _client_data(challenge, "https://evil.example.com", "webauthn.create")},
    }
    with pytest.raises(webauthn.WebAuthnError, match="Origin mismatch"):
        webauthn.verify_registration("user-1", credential)


def test_registration_rejects_wrong_ceremony_type(monkeypatch):
    monkeypatch.setenv("WEBAUTHN_ORIGIN", "https://real.example.com")
    challenge = webauthn.challenges.issue("user-1")
    credential = {
        "id": "cred-1",
        # A .get assertion replayed into the .create endpoint.
        "response": {"clientDataJSON": _client_data(challenge, "https://real.example.com", "webauthn.get")},
    }
    with pytest.raises(webauthn.WebAuthnError, match="ceremony type"):
        webauthn.verify_registration("user-1", credential)


def test_registration_succeeds_with_matching_origin_and_challenge(monkeypatch):
    monkeypatch.setenv("WEBAUTHN_ORIGIN", "https://real.example.com")
    challenge = webauthn.challenges.issue("user-1")
    credential = {
        "id": "cred-1",
        "response": {
            "clientDataJSON": _client_data(challenge, "https://real.example.com", "webauthn.create"),
            "publicKey": "cG91bmQ",
            "signCount": 1,
        },
    }
    result = webauthn.verify_registration("user-1", credential)
    assert result["credential_id"] == "cred-1"
    # Honest about whether the signature was actually checked.
    assert result["fully_verified"] == webauthn.library_available()


def test_authentication_rejects_non_advancing_sign_counter(monkeypatch):
    """A counter that fails to advance is the spec's cloned-authenticator signal."""
    monkeypatch.setenv("WEBAUTHN_ORIGIN", "https://real.example.com")
    challenge = webauthn.challenges.issue("user-1")
    credential = {
        "id": "cred-1",
        "response": {
            "clientDataJSON": _client_data(challenge, "https://real.example.com", "webauthn.get"),
            "signCount": 5,
        },
    }
    with pytest.raises(webauthn.WebAuthnError, match="sign counter"):
        webauthn.verify_authentication("user-1", credential, {"credential_id": "cred-1", "sign_count": 9})


def test_authentication_rejects_credential_not_registered_to_user(monkeypatch):
    monkeypatch.setenv("WEBAUTHN_ORIGIN", "https://real.example.com")
    challenge = webauthn.challenges.issue("user-1")
    credential = {
        "id": "attacker-cred",
        "response": {"clientDataJSON": _client_data(challenge, "https://real.example.com", "webauthn.get")},
    }
    with pytest.raises(webauthn.WebAuthnError, match="does not match"):
        webauthn.verify_authentication("user-1", credential, {"credential_id": "cred-1", "sign_count": 0})


# ---------- Route protection ----------


@pytest.mark.parametrize(
    "path",
    [
        "/api/auth/webauthn/register/options",
        "/api/auth/webauthn/authenticate/options",
    ],
)
def test_webauthn_endpoints_require_a_session(client, path):
    assert client.post(path).status_code == 401


def test_status_endpoint_works_anonymously(client):
    body = client.get("/api/auth/status").json()
    assert body["authenticated"] is False
    assert body["google_configured"] is False
    assert "anonymous" in body["detail"].lower()


def test_logout_is_safe_when_not_signed_in(client):
    assert client.post("/api/auth/logout").status_code == 200


def test_anonymous_browsing_still_works_with_auth_present(client):
    """Sign-in is strictly additive - nothing should start requiring it."""
    assert client.get("/index.html").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/analytics/summary").status_code == 200


# ---------- Privacy invariant ----------


def test_no_biometric_fields_are_stored():
    """WebAuthn keeps a public key and credential id - never a face or fingerprint template."""
    from web.backend.db.models import WebAuthnCredentialDocument

    fields = set(WebAuthnCredentialDocument.model_fields)
    for forbidden in ("face", "face_image", "biometric", "template", "fingerprint", "image"):
        assert forbidden not in fields
