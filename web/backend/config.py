"""Deployment-shape configuration: origins, CORS, and the public base URL.

Split-deployment (frontend on Vercel, API on Render) changes two things
that same-origin hosting let us ignore:

1. **CORS stops being optional.** A cross-origin request that carries
   credentials (our session cookie) cannot use `allow_origins=["*"]` -
   browsers reject the wildcard outright when `allow_credentials` is on.
   So an explicit allow-list is required, and it has to come from the
   environment because the frontend's domain isn't known at build time.

2. **The QR phone-handoff needs an explicit backend origin.** It used to
   derive the mobile URL from the request, which worked when one origin
   served both the page and the API. Once they're split, the phone must be
   sent to the *API* origin (that's where the upload endpoint lives), so
   PUBLIC_BASE_URL/RENDER_EXTERNAL_URL becomes load-bearing rather than a
   convenience.

Everything degrades to the current same-origin behaviour when unset, so
the existing Render deployment keeps working untouched.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("liveness_pad")

ENV_CORS_ALLOW_ORIGINS = "CORS_ALLOW_ORIGINS"
ENV_PUBLIC_BASE_URL = "PUBLIC_BASE_URL"
ENV_RENDER_EXTERNAL_URL = "RENDER_EXTERNAL_URL"

# Always allowed so `uvicorn --reload` plus a separately-served frontend
# works locally without anyone having to set an env var first.
LOCAL_DEV_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
]


def cors_allow_origins() -> list[str]:
    """Explicit origin allow-list, parsed from CORS_ALLOW_ORIGINS."""
    raw = os.environ.get(ENV_CORS_ALLOW_ORIGINS, "").strip()
    configured = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]

    # Deduplicate while preserving order so the effective config is
    # readable in logs.
    seen: set[str] = set()
    origins: list[str] = []
    for origin in configured + LOCAL_DEV_ORIGINS:
        if origin not in seen:
            seen.add(origin)
            origins.append(origin)
    return origins


def cors_is_explicitly_configured() -> bool:
    """True when a real cross-origin frontend has been declared."""
    return bool(os.environ.get(ENV_CORS_ALLOW_ORIGINS, "").strip())


def public_base_url() -> str | None:
    """The externally-reachable origin of *this API*, or None if unknown.

    Order matters: an explicit PUBLIC_BASE_URL always wins, because on a
    split deployment Render still injects RENDER_EXTERNAL_URL and we may
    need to override it (e.g. a custom domain in front of the API).
    """
    explicit = os.environ.get(ENV_PUBLIC_BASE_URL, "").strip()
    if explicit:
        return explicit.rstrip("/")
    render_url = os.environ.get(ENV_RENDER_EXTERNAL_URL, "").strip()
    return render_url.rstrip("/") if render_url else None


def describe() -> dict:
    """Effective deployment config, surfaced by /api/health for debugging a live deploy."""
    return {
        "cors_explicitly_configured": cors_is_explicitly_configured(),
        "cors_allow_origins": cors_allow_origins(),
        "public_base_url": public_base_url(),
    }
