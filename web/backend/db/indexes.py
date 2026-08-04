"""Index definitions, applied once on first successful connection.

Declared in code rather than left to a migration tool: the schema here is
small enough that a separate migration framework would be more moving
parts than it's worth, and `create_index` is idempotent, so running this
on every process start is safe and keeps a fresh Atlas cluster
self-provisioning with no manual setup step.
"""

from __future__ import annotations

import logging

from web.backend.db.models import (
    COLLECTION_AUDIT_LOGS,
    COLLECTION_CREDENTIALS,
    COLLECTION_DAILY_STATS,
    COLLECTION_CAPTURE_SESSIONS,
    COLLECTION_DETECTIONS,
    COLLECTION_USERS,
)

logger = logging.getLogger("liveness_pad")

# Audit entries are security telemetry, not permanent records - MongoDB
# expires them automatically so the collection can't grow without bound.
AUDIT_LOG_TTL_SECONDS = 90 * 24 * 60 * 60  # 90 days


def ensure_indexes(db) -> None:
    """Create every index the app relies on. Idempotent; logs and continues on failure."""
    try:
        from pymongo import ASCENDING, DESCENDING

        # Identity: google_sub is the primary key we look users up by on login.
        db[COLLECTION_USERS].create_index([("google_sub", ASCENDING)], unique=True, name="uniq_google_sub")
        db[COLLECTION_USERS].create_index([("email", ASCENDING)], name="idx_email")

        # WebAuthn: credential_id must be globally unique; list-by-user is the hot read.
        db[COLLECTION_CREDENTIALS].create_index(
            [("credential_id", ASCENDING)], unique=True, name="uniq_credential_id"
        )
        db[COLLECTION_CREDENTIALS].create_index([("user_id", ASCENDING)], name="idx_cred_user")

        # Detections: "my history, newest first" and "recent activity, newest
        # first" are the two dashboard queries; prediction+date backs the
        # attack-distribution chart.
        db[COLLECTION_DETECTIONS].create_index(
            [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_user_recent"
        )
        db[COLLECTION_DETECTIONS].create_index([("created_at", DESCENDING)], name="idx_recent")
        db[COLLECTION_DETECTIONS].create_index(
            [("prediction", ASCENDING), ("created_at", DESCENDING)], name="idx_prediction_recent"
        )

        # Audit: per-user lookup plus automatic expiry.
        db[COLLECTION_AUDIT_LOGS].create_index(
            [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_audit_user"
        )
        db[COLLECTION_AUDIT_LOGS].create_index(
            [("created_at", ASCENDING)], expireAfterSeconds=AUDIT_LOG_TTL_SECONDS, name="ttl_audit"
        )

        # Daily rollups: one document per calendar day.
        # Capture history. The compound index matches the exact shape of every
        # repository query (always session_id + user_id), and the TTL index on
        # expires_at is what actually deletes stored images - history is
        # transient by design, not an archive.
        db[COLLECTION_CAPTURE_SESSIONS].create_index(
            [("session_id", ASCENDING), ("user_id", ASCENDING)],
            unique=True,
            name="uniq_capture_session",
        )
        db[COLLECTION_CAPTURE_SESSIONS].create_index(
            [("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_user_history"
        )
        db[COLLECTION_CAPTURE_SESSIONS].create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0, name="ttl_capture_sessions"
        )

        db[COLLECTION_DAILY_STATS].create_index([("date", ASCENDING)], unique=True, name="uniq_day")

        logger.info("Database: indexes ensured")
    except Exception as exc:  # noqa: BLE001 - index setup must never break startup
        logger.error("Database: could not ensure indexes - %s", exc)
