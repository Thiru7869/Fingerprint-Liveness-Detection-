"""MongoDB Atlas connection management with graceful degradation.

Two things drive this module's design:

1. **The app must run with no database at all.** No connection string is
   configured yet, and the site still has to serve pages, run predictions,
   and show an analytics dashboard. So a missing/invalid MONGODB_URI is a
   normal operating state ("not configured"), not an error - callers ask
   `is_available()` and fall back to demo data rather than 500ing. This is
   the same "degrade honestly, never fake it silently" discipline the
   InferenceService already applies to a missing checkpoint.

2. **Connecting must never block startup.** The cold-start work in
   web/backend/inference_service.py would be undone if this module dialled
   Atlas at import time, so the client is created lazily on first use with
   a short server-selection timeout.

Uses the synchronous pymongo driver deliberately. FastAPI runs plain `def`
endpoints in a threadpool, which is what the existing routes already are,
so sync calls here are correct and avoid pulling an async driver and its
event-loop caveats into a codebase that otherwise has none.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

logger = logging.getLogger("liveness_pad")

ENV_MONGODB_URI = "MONGODB_URI"
ENV_MONGODB_DB = "MONGODB_DB"
DEFAULT_DB_NAME = "fingerprint_pad"

# Short on purpose: if Atlas is unreachable we want to fall back to demo
# data quickly rather than hanging a user request for the driver default.
_SERVER_SELECTION_TIMEOUT_MS = 3000


class DatabaseClient:
    """Lazily-connected MongoDB handle that reports availability instead of raising."""

    def __init__(self) -> None:
        self._client = None
        self._db = None
        self._lock = threading.Lock()
        self._attempted = False
        self._error: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        """True if a connection string is present in the environment at all."""
        return bool(os.environ.get(ENV_MONGODB_URI, "").strip())

    def _connect(self) -> None:
        """Create the client and ping once. Called at most once per process unless reset."""
        uri = os.environ.get(ENV_MONGODB_URI, "").strip()
        if not uri:
            self._error = (
                f"{ENV_MONGODB_URI} is not set. The app is running in demo mode: analytics and history "
                "show illustrative sample data and nothing is persisted."
            )
            logger.info("Database: %s", self._error)
            return

        try:
            from pymongo import MongoClient
            from pymongo.errors import PyMongoError

            client = MongoClient(
                uri,
                serverSelectionTimeoutMS=_SERVER_SELECTION_TIMEOUT_MS,
                appname="fingerprint-pad",
                retryWrites=True,
            )
            client.admin.command("ping")  # fail fast if unreachable/bad creds
            self._client = client
            self._db = client[os.environ.get(ENV_MONGODB_DB, DEFAULT_DB_NAME)]
            logger.info("Database: connected to MongoDB (db=%s)", self._db.name)

            from web.backend.db.indexes import ensure_indexes

            ensure_indexes(self._db)
        except ImportError as exc:
            self._error = f"pymongo is not installed ({exc}). Run: pip install -r requirements-web.txt"
            logger.error("Database: %s", self._error)
        except PyMongoError as exc:
            self._error = f"Could not reach MongoDB: {exc}"
            logger.error("Database: %s", self._error)
        except Exception as exc:  # noqa: BLE001 - never let a DB problem take the app down
            self._error = f"Unexpected database error: {exc}"
            logger.error("Database: %s", self._error)

    def _ensure_attempted(self) -> None:
        if self._attempted:
            return
        with self._lock:
            if self._attempted:
                return
            self._connect()
            self._attempted = True

    def is_available(self) -> bool:
        """True only if a real, pinged connection exists. Callers fall back to demo data when False."""
        self._ensure_attempted()
        return self._db is not None

    @property
    def status_message(self) -> str:
        self._ensure_attempted()
        return self._error or "connected"

    def get_db(self):
        """Return the Database handle, or None when unavailable."""
        self._ensure_attempted()
        return self._db

    def collection(self, name: str):
        """Return a collection handle, or None when the database is unavailable."""
        db = self.get_db()
        return db[name] if db is not None else None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None
        self._db = None
        self._attempted = False
        self._error = None


# One shared handle for the process. Constructing it is free - no I/O happens
# until the first is_available()/get_db() call.
database = DatabaseClient()
