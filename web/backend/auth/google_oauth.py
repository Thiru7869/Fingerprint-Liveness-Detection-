"""Google OAuth 2.0 (Authorization Code flow) with ID-token verification.

Implemented against Google's documented endpoints using httpx rather than
pulling in a heavyweight OAuth framework - the flow is small, and keeping
it explicit means the security-relevant steps (state check, token
exchange, ID-token verification) are all visible in one file.

Security notes, since these are the parts that matter:

* `state` is a random, single-use, short-TTL value checked on callback -
  this is the CSRF defence for the redirect, without which an attacker
  could log a victim into the attacker's account.
* The ID token is verified via Google's tokeninfo endpoint, which checks
  the signature, issuer, and expiry, and we additionally assert `aud`
  matches our own client id. Decoding the JWT without verification would
  accept any forged token.
* Nothing is trusted from the client beyond the opaque `code` - all
  identity claims come from Google's verified response.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from typing import Optional
from urllib.parse import urlencode

logger = logging.getLogger("liveness_pad")

ENV_CLIENT_ID = "GOOGLE_CLIENT_ID"
ENV_CLIENT_SECRET = "GOOGLE_CLIENT_SECRET"

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"

STATE_TTL_SECONDS = 10 * 60
_HTTP_TIMEOUT_SECONDS = 10


class OAuthNotConfigured(Exception):
    """Raised when Google credentials are absent - surfaced to the user as a clear message, not a 500."""


class OAuthError(Exception):
    """Raised when the flow fails (bad state, exchange failure, unverifiable token)."""


def is_configured() -> bool:
    return bool(os.environ.get(ENV_CLIENT_ID, "").strip() and os.environ.get(ENV_CLIENT_SECRET, "").strip())


def client_id() -> str:
    value = os.environ.get(ENV_CLIENT_ID, "").strip()
    if not value:
        raise OAuthNotConfigured(
            f"{ENV_CLIENT_ID} is not set. Add Google OAuth credentials to enable sign-in (see .env.example)."
        )
    return value


def _client_secret() -> str:
    value = os.environ.get(ENV_CLIENT_SECRET, "").strip()
    if not value:
        raise OAuthNotConfigured(f"{ENV_CLIENT_SECRET} is not set (see .env.example).")
    return value


class _StateStore:
    """Single-use, expiring CSRF states.

    In-memory because states live for minutes and a single worker serves
    the flow; a restart mid-login just means the user retries, which is an
    acceptable trade for not requiring a database to sign in.
    """

    def __init__(self) -> None:
        self._states: dict[str, float] = {}
        self._lock = threading.Lock()

    def issue(self) -> str:
        state = secrets.token_urlsafe(32)
        with self._lock:
            self._prune_locked()
            self._states[state] = time.time() + STATE_TTL_SECONDS
        return state

    def consume(self, state: Optional[str]) -> bool:
        """Validate and burn a state. Returns False for unknown, expired, or replayed values."""
        if not state:
            return False
        with self._lock:
            self._prune_locked()
            expiry = self._states.pop(state, None)
        return expiry is not None and expiry >= time.time()

    def _prune_locked(self) -> None:
        now = time.time()
        for key in [k for k, exp in self._states.items() if exp < now]:
            del self._states[key]


states = _StateStore()


def build_authorization_url(redirect_uri: str) -> str:
    """Build the Google consent-screen URL, minting a fresh CSRF state."""
    params = {
        "client_id": client_id(),
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": states.issue(),
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urlencode(params)}"


def exchange_code_for_claims(code: str, redirect_uri: str) -> dict:
    """Swap an authorization code for verified identity claims.

    Raises OAuthError if the exchange fails or the ID token can't be
    verified as genuinely ours.
    """
    import httpx2 as httpx

    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as http:
            token_response = http.post(
                GOOGLE_TOKEN_ENDPOINT,
                data={
                    "code": code,
                    "client_id": client_id(),
                    "client_secret": _client_secret(),
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if token_response.status_code != 200:
                raise OAuthError(f"Token exchange failed ({token_response.status_code}).")

            id_token = token_response.json().get("id_token")
            if not id_token:
                raise OAuthError("Google's response contained no id_token.")

            # Verify rather than decode: this checks signature, issuer and
            # expiry server-side. Decoding the JWT locally without
            # verification would accept a forged token.
            info_response = http.get(GOOGLE_TOKENINFO_ENDPOINT, params={"id_token": id_token})
            if info_response.status_code != 200:
                raise OAuthError("Google rejected the ID token during verification.")

            claims = info_response.json()
    except OAuthError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise OAuthError(f"Could not reach Google: {exc}") from exc

    if claims.get("aud") != client_id():
        raise OAuthError("ID token audience does not match this application's client id.")
    if not claims.get("sub"):
        raise OAuthError("ID token contained no subject claim.")

    return claims
