"""In-memory pairing-session store for the QR phone-handoff capture flow.

A "session" pairs a QR code shown on the desktop with a single upload from
whatever device scans it. Single-process, in-memory by design - matches
render.yaml's `--workers 1`, so there is exactly one process ever holding
this state; no external store (Redis etc.) is needed for it. State is lost
on a process restart (a Render redeploy, or a free-tier OOM restart -
README.md already documents PyTorch's non-trivial RAM footprint as a known
free-tier risk). Callers (web/backend/capture.py) must treat an unknown
session id as an ordinary, expected case - "session lost, generate a new
code" - not a bug to work around here.
"""

from __future__ import annotations

import dataclasses
import secrets
import threading
import time
from typing import Callable, Optional

SESSION_TTL_SECONDS = 10 * 60  # 10 minutes


class SessionError(Exception):
    """Raised for any session lookup/state problem: unknown, expired, or already consumed."""


@dataclasses.dataclass
class CaptureSession:
    """One pairing session's state. `status` is 'pending' until a matching upload arrives."""

    session_id: str
    label: str
    created_at: float
    status: str = "pending"  # "pending" | "captured"
    saved_filename: Optional[str] = None


class SessionStore:
    """Thread-safe, TTL-bounded store of in-flight pairing sessions.

    TTL is checked lazily on every lookup rather than via a background sweep
    task - simpler, and avoids adding FastAPI lifespan-task plumbing to what
    is otherwise a stateless request/response app. `clock` is injectable so
    tests can simulate expiry without sleeping; defaults to time.monotonic()
    since TTL math must be immune to wall-clock adjustments, not tied to
    real elapsed time.
    """

    def __init__(self, ttl_seconds: float = SESSION_TTL_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, CaptureSession] = {}

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def create(self, label: str) -> CaptureSession:
        """Create a new pending session with an unguessable id."""
        session = CaptureSession(session_id=secrets.token_urlsafe(24), label=label, created_at=self._clock())
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def _get_locked(self, session_id: str) -> CaptureSession:
        """Must be called with self._lock held. Evicts and raises SessionError if missing/expired."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionError(f"Unknown session '{session_id}'.")
        if self._clock() - session.created_at > self._ttl_seconds:
            del self._sessions[session_id]
            raise SessionError(f"Session '{session_id}' has expired.")
        return session

    def get(self, session_id: str) -> CaptureSession:
        """Look up a session, raising SessionError if unknown or expired."""
        with self._lock:
            return self._get_locked(session_id)

    def consume(self, session_id: str, saved_filename: str) -> CaptureSession:
        """Mark a pending session as captured. Raises SessionError if unknown, expired, or already captured.

        A session can only ever be consumed once - a second upload attempt
        against an already-captured session is rejected rather than
        silently overwriting which file it points to.
        """
        with self._lock:
            session = self._get_locked(session_id)
            if session.status == "captured":
                raise SessionError(f"Session '{session_id}' has already been used.")
            session.status = "captured"
            session.saved_filename = saved_filename
            return session
