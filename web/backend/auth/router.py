"""Authentication endpoints: Google OAuth sign-in with WebAuthn step-up.

Flow:
    1. GET  /api/auth/login          -> redirect to Google's consent screen
    2. GET  /api/auth/google/callback-> verify, create a session, redirect home
    3. POST /api/auth/webauthn/*     -> enrol / verify a platform authenticator
    4. POST /api/auth/logout         -> clear the session cookie

Anonymous browsing is unaffected throughout: every page and the whole
prediction path work signed-out, and sign-in is strictly additive. When
Google credentials aren't configured the endpoints return a clear
explanation rather than a 500, so the deployed app stays usable and
self-describing before any secrets exist.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from web.backend.auth import google_oauth, sessions, webauthn
from web.backend.db.models import AuditLogDocument, WebAuthnCredentialDocument
from web.backend.db.repositories import audit, credentials as credential_repo, users as user_repo

logger = logging.getLogger("liveness_pad")

router = APIRouter(prefix="/api/auth", tags=["auth"])

CALLBACK_PATH = "/api/auth/google/callback"


class AuthStatusResponse(BaseModel):
    authenticated: bool
    google_configured: bool
    webauthn_available: bool
    webauthn_fully_verified: bool
    step_up_required: bool
    step_up_complete: bool
    user: Optional[dict] = None
    detail: str


class WebAuthnOptionsResponse(BaseModel):
    options: dict


class WebAuthnResultResponse(BaseModel):
    verified: bool
    fully_verified: bool
    detail: str


def _hash_ip(request: Request) -> Optional[str]:
    """Hash the client IP for audit records - the raw address is never stored."""
    client = request.client
    if client is None or not client.host:
        return None
    return hashlib.sha256(client.host.encode("utf-8")).hexdigest()[:32]


def _redirect_uri(request: Request) -> str:
    """Build the OAuth redirect URI from the incoming request's own origin.

    Derived per-request rather than hardcoded so the same build works on
    localhost, Render, and a custom domain without reconfiguration - the
    value just has to match one of the URIs registered in Google Cloud.
    """
    base = str(request.base_url).rstrip("/")
    return f"{base}{CALLBACK_PATH}"


def current_session(request: Request) -> Optional[dict]:
    """Decode the session cookie, or None when signed out. Safe for anonymous callers."""
    return sessions.read_session(request.cookies.get(sessions.SESSION_COOKIE_NAME))


@router.get("/status", response_model=AuthStatusResponse)
def auth_status(request: Request) -> AuthStatusResponse:
    """What the frontend polls to decide whether to show Sign in, or the user's avatar."""
    session = current_session(request)
    google_ready = google_oauth.is_configured()

    if not google_ready:
        detail = "Google sign-in is not configured on this deployment. Browsing anonymously is fully supported."
    elif session:
        detail = "Signed in."
    else:
        detail = "Not signed in."

    return AuthStatusResponse(
        authenticated=session is not None,
        google_configured=google_ready,
        webauthn_available=True,  # the browser decides; the client reports back
        webauthn_fully_verified=webauthn.library_available(),
        step_up_required=bool(session and not session.get("step_up")),
        step_up_complete=bool(session and session.get("step_up")),
        user=(
            {
                "name": session.get("name"),
                "email": session.get("email"),
                "picture": session.get("picture"),
            }
            if session
            else None
        ),
        detail=detail,
    )


@router.get("/login")
def login(request: Request) -> Response:
    """Kick off the OAuth flow by redirecting to Google."""
    if not google_oauth.is_configured():
        raise HTTPException(
            status_code=503,
            detail=(
                "Google sign-in is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET "
                "(see .env.example). The rest of the app works without signing in."
            ),
        )
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url=google_oauth.build_authorization_url(_redirect_uri(request)))


@router.get(CALLBACK_PATH.replace("/api/auth", ""))
def google_callback(request: Request, code: str = "", state: str = "", error: str = "") -> Response:
    """Handle Google's redirect: validate state, exchange the code, start a session."""
    from fastapi.responses import RedirectResponse

    if error:
        audit.log(AuditLogDocument(action="google_login", outcome="failure", detail=error, ip_hash=_hash_ip(request)))
        return RedirectResponse(url="/index.html?auth=denied")

    # CSRF check first - before spending a network round-trip on the code.
    if not google_oauth.states.consume(state):
        audit.log(
            AuditLogDocument(
                action="google_login", outcome="failure", detail="invalid_state", ip_hash=_hash_ip(request)
            )
        )
        return RedirectResponse(url="/index.html?auth=invalid_state")

    try:
        claims = google_oauth.exchange_code_for_claims(code, _redirect_uri(request))
    except (google_oauth.OAuthError, google_oauth.OAuthNotConfigured) as exc:
        logger.error("Google callback failed: %s", exc)
        audit.log(
            AuditLogDocument(action="google_login", outcome="failure", detail=str(exc), ip_hash=_hash_ip(request))
        )
        return RedirectResponse(url="/index.html?auth=failed")

    user_repo.upsert_from_google(claims)

    token = sessions.issue_session(
        {
            "sub": claims["sub"],
            "email": claims.get("email"),
            "name": claims.get("name"),
            "picture": claims.get("picture"),
            # Step-up hasn't happened yet - the client is expected to run
            # the WebAuthn ceremony next.
            "step_up": False,
        }
    )

    audit.log(
        AuditLogDocument(
            user_id=claims["sub"], action="google_login", outcome="success", ip_hash=_hash_ip(request)
        )
    )

    response = RedirectResponse(url="/index.html?auth=success")
    response.set_cookie(
        sessions.SESSION_COOKIE_NAME,
        token,
        **sessions.cookie_settings(secure=request.url.scheme == "https"),
    )
    return response


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    """Clear the session cookie."""
    session = current_session(request)
    if session:
        audit.log(
            AuditLogDocument(user_id=session.get("sub"), action="logout", outcome="success", ip_hash=_hash_ip(request))
        )
    response.delete_cookie(sessions.SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@router.post("/webauthn/register/options", response_model=WebAuthnOptionsResponse)
def webauthn_register_options(request: Request) -> WebAuthnOptionsResponse:
    """Options for enrolling this device's platform authenticator."""
    session = current_session(request)
    if not session:
        raise HTTPException(status_code=401, detail="Sign in with Google first.")
    return WebAuthnOptionsResponse(
        options=webauthn.registration_options(
            user_id=session["sub"],
            user_name=session.get("email") or session["sub"],
            display_name=session.get("name") or "PAD user",
        )
    )


@router.post("/webauthn/register/verify", response_model=WebAuthnResultResponse)
def webauthn_register_verify(request: Request, credential: dict) -> WebAuthnResultResponse:
    """Store a newly enrolled authenticator (public key only - never biometrics)."""
    session = current_session(request)
    if not session:
        raise HTTPException(status_code=401, detail="Sign in with Google first.")

    try:
        result = webauthn.verify_registration(session["sub"], credential)
    except webauthn.WebAuthnError as exc:
        audit.log(
            AuditLogDocument(
                user_id=session["sub"], action="webauthn_register", outcome="failure",
                detail=str(exc), ip_hash=_hash_ip(request),
            )
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    credential_repo.add(
        WebAuthnCredentialDocument(
            user_id=session["sub"],
            credential_id=result["credential_id"],
            public_key=result["public_key"],
            sign_count=result["sign_count"],
            transports=result["transports"],
        )
    )
    user_repo.mark_webauthn_enrolled(session["sub"])
    audit.log(
        AuditLogDocument(
            user_id=session["sub"], action="webauthn_register", outcome="success", ip_hash=_hash_ip(request)
        )
    )

    return WebAuthnResultResponse(
        verified=True,
        fully_verified=result["fully_verified"],
        detail="Device enrolled." if result["fully_verified"] else
        "Device enrolled, but signature verification is unavailable (py_webauthn not installed).",
    )


@router.post("/webauthn/authenticate/options", response_model=WebAuthnOptionsResponse)
def webauthn_authenticate_options(request: Request) -> WebAuthnOptionsResponse:
    """Options for the step-up check after Google sign-in."""
    session = current_session(request)
    if not session:
        raise HTTPException(status_code=401, detail="Sign in with Google first.")

    stored = credential_repo.list_for_user(session["sub"])
    return WebAuthnOptionsResponse(
        options=webauthn.authentication_options(
            user_id=session["sub"],
            credential_ids=[c["credential_id"] for c in stored if c.get("credential_id")],
        )
    )


@router.post("/webauthn/authenticate/verify", response_model=WebAuthnResultResponse)
def webauthn_authenticate_verify(request: Request, response: Response, credential: dict) -> WebAuthnResultResponse:
    """Complete step-up and upgrade the session."""
    session = current_session(request)
    if not session:
        raise HTTPException(status_code=401, detail="Sign in with Google first.")

    credential_id = credential.get("id") or credential.get("rawId") or ""
    stored = credential_repo.get(credential_id)
    if stored is None:
        raise HTTPException(status_code=400, detail="This device is not enrolled for your account.")

    try:
        result = webauthn.verify_authentication(session["sub"], credential, stored)
    except webauthn.WebAuthnError as exc:
        audit.log(
            AuditLogDocument(
                user_id=session["sub"], action="webauthn_verify", outcome="failure",
                detail=str(exc), ip_hash=_hash_ip(request),
            )
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    credential_repo.update_sign_count(result["credential_id"], result["sign_count"])
    audit.log(
        AuditLogDocument(
            user_id=session["sub"], action="webauthn_verify", outcome="success", ip_hash=_hash_ip(request)
        )
    )

    upgraded = dict(session)
    upgraded["step_up"] = True
    upgraded.pop("iat", None)
    upgraded.pop("exp", None)
    response.set_cookie(
        sessions.SESSION_COOKIE_NAME,
        sessions.issue_session(upgraded),
        **sessions.cookie_settings(secure=request.url.scheme == "https"),
    )

    return WebAuthnResultResponse(
        verified=True,
        fully_verified=result["fully_verified"],
        detail="Verified." if result["fully_verified"] else
        "Structurally verified, but signature checking is unavailable (py_webauthn not installed).",
    )
