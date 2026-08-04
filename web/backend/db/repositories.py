"""Data access for every collection.

Each repository degrades to a no-op (writes) or demo data (reads) when the
database is unavailable, so the API surface behaves identically whether or
not MONGODB_URI is configured. Callers never branch on connectivity - they
just get a `is_demo` flag back on read paths and can label the UI honestly.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Optional

from web.backend.db import demo_data
from web.backend.db.client import database
from web.backend.db.models import (
    COLLECTION_AUDIT_LOGS,
    COLLECTION_CAPTURE_SESSIONS,
    COLLECTION_CREDENTIALS,
    COLLECTION_DETECTIONS,
    COLLECTION_USERS,
    MAX_IMAGES_PER_SESSION,
    AuditLogDocument,
    CaptureImage,
    CaptureSessionDocument,
    DetectionDocument,
    WebAuthnCredentialDocument,
    utcnow,
)

logger = logging.getLogger("liveness_pad")


def _strip_id(doc: Optional[dict]) -> Optional[dict]:
    """Drop Mongo's ObjectId, which isn't JSON-serialisable and isn't useful to clients."""
    if doc is None:
        return None
    doc.pop("_id", None)
    return doc


class UserRepository:
    """Users, keyed by Google's stable `sub` claim."""

    def upsert_from_google(self, claims: dict) -> Optional[dict]:
        """Create or refresh a user from verified Google ID-token claims.

        Returns None when the database is unavailable - the caller can still
        issue a session, it just won't be persisted across restarts.
        """
        collection = database.collection(COLLECTION_USERS)
        if collection is None:
            return None

        google_sub = claims.get("sub")
        if not google_sub:
            return None

        now = utcnow()
        try:
            collection.update_one(
                {"google_sub": google_sub},
                {
                    "$set": {
                        "email": claims.get("email"),
                        "email_verified": bool(claims.get("email_verified", False)),
                        "name": claims.get("name"),
                        "picture": claims.get("picture"),
                        "last_login_at": now,
                    },
                    "$setOnInsert": {
                        "google_sub": google_sub,
                        "created_at": now,
                        "webauthn_enrolled": False,
                    },
                    "$inc": {"login_count": 1},
                },
                upsert=True,
            )
            return _strip_id(collection.find_one({"google_sub": google_sub}))
        except Exception as exc:  # noqa: BLE001
            logger.error("UserRepository.upsert_from_google failed: %s", exc)
            return None

    def get_by_google_sub(self, google_sub: str) -> Optional[dict]:
        collection = database.collection(COLLECTION_USERS)
        if collection is None:
            return None
        try:
            return _strip_id(collection.find_one({"google_sub": google_sub}))
        except Exception as exc:  # noqa: BLE001
            logger.error("UserRepository.get_by_google_sub failed: %s", exc)
            return None

    def mark_webauthn_enrolled(self, google_sub: str) -> None:
        collection = database.collection(COLLECTION_USERS)
        if collection is None:
            return
        try:
            collection.update_one({"google_sub": google_sub}, {"$set": {"webauthn_enrolled": True}})
        except Exception as exc:  # noqa: BLE001
            logger.error("UserRepository.mark_webauthn_enrolled failed: %s", exc)


class CredentialRepository:
    """Registered WebAuthn platform authenticators (public keys only - never biometrics)."""

    def add(self, credential: WebAuthnCredentialDocument) -> bool:
        collection = database.collection(COLLECTION_CREDENTIALS)
        if collection is None:
            return False
        try:
            collection.insert_one(credential.model_dump())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("CredentialRepository.add failed: %s", exc)
            return False

    def list_for_user(self, user_id: str) -> list[dict]:
        collection = database.collection(COLLECTION_CREDENTIALS)
        if collection is None:
            return []
        try:
            return [_strip_id(doc) for doc in collection.find({"user_id": user_id})]
        except Exception as exc:  # noqa: BLE001
            logger.error("CredentialRepository.list_for_user failed: %s", exc)
            return []

    def get(self, credential_id: str) -> Optional[dict]:
        collection = database.collection(COLLECTION_CREDENTIALS)
        if collection is None:
            return None
        try:
            return _strip_id(collection.find_one({"credential_id": credential_id}))
        except Exception as exc:  # noqa: BLE001
            logger.error("CredentialRepository.get failed: %s", exc)
            return None

    def update_sign_count(self, credential_id: str, sign_count: int) -> None:
        """Persist the authenticator's monotonic counter - the standard clone-detection signal."""
        collection = database.collection(COLLECTION_CREDENTIALS)
        if collection is None:
            return
        try:
            collection.update_one(
                {"credential_id": credential_id},
                {"$set": {"sign_count": sign_count, "last_used_at": utcnow()}},
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("CredentialRepository.update_sign_count failed: %s", exc)


class DetectionRepository:
    """Detection history. Stores model output and metadata only - never the image."""

    def record(self, detection: DetectionDocument) -> bool:
        collection = database.collection(COLLECTION_DETECTIONS)
        if collection is None:
            return False
        try:
            collection.insert_one(detection.model_dump())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("DetectionRepository.record failed: %s", exc)
            return False

    def recent(self, limit: int = 20, user_id: Optional[str] = None) -> dict:
        """Newest-first activity feed. Falls back to demo rows when unavailable."""
        collection = database.collection(COLLECTION_DETECTIONS)
        if collection is None:
            return {"is_demo": True, "items": demo_data.demo_recent_detections(limit)}
        try:
            query = {"user_id": user_id} if user_id else {}
            cursor = collection.find(query).sort("created_at", -1).limit(limit)
            items = []
            for doc in cursor:
                doc = _strip_id(doc)
                created = doc.get("created_at")
                if isinstance(created, dt.datetime):
                    doc["created_at"] = created.isoformat()
                items.append(doc)
            return {"is_demo": False, "items": items}
        except Exception as exc:  # noqa: BLE001
            logger.error("DetectionRepository.recent failed: %s", exc)
            return {"is_demo": True, "items": demo_data.demo_recent_detections(limit)}

    def daily_series(self, days: int = 30) -> dict:
        """Per-day counts for the trend chart, aggregated server-side."""
        collection = database.collection(COLLECTION_DETECTIONS)
        if collection is None:
            return {"is_demo": True, "series": demo_data.demo_daily_series(days)}
        try:
            since = utcnow() - dt.timedelta(days=days)
            pipeline = [
                {"$match": {"created_at": {"$gte": since}}},
                {
                    "$group": {
                        "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}},
                        "total": {"$sum": 1},
                        "live_count": {"$sum": {"$cond": [{"$eq": ["$prediction", "LIVE"]}, 1, 0]}},
                        "spoof_count": {"$sum": {"$cond": [{"$eq": ["$prediction", "SPOOF"]}, 1, 0]}},
                        "avg_confidence": {"$avg": "$confidence"},
                        "avg_latency_ms": {"$avg": "$latency_ms"},
                    }
                },
                {"$sort": {"_id": 1}},
            ]
            series = [
                {
                    "date": row["_id"],
                    "total": row["total"],
                    "live_count": row["live_count"],
                    "spoof_count": row["spoof_count"],
                    "avg_confidence": round(row.get("avg_confidence") or 0.0, 4),
                    "avg_latency_ms": round(row.get("avg_latency_ms") or 0.0, 2),
                }
                for row in collection.aggregate(pipeline)
            ]
            return {"is_demo": False, "series": series}
        except Exception as exc:  # noqa: BLE001
            logger.error("DetectionRepository.daily_series failed: %s", exc)
            return {"is_demo": True, "series": demo_data.demo_daily_series(days)}

    def summary(self, days: int = 30) -> dict:
        """Headline counters for the dashboard's stat tiles."""
        collection = database.collection(COLLECTION_DETECTIONS)
        if collection is None:
            return {"is_demo": True, **demo_data.demo_summary(days)}
        try:
            since = utcnow() - dt.timedelta(days=days)
            pipeline = [
                {"$match": {"created_at": {"$gte": since}}},
                {
                    "$group": {
                        "_id": None,
                        "total": {"$sum": 1},
                        "live_count": {"$sum": {"$cond": [{"$eq": ["$prediction", "LIVE"]}, 1, 0]}},
                        "spoof_count": {"$sum": {"$cond": [{"$eq": ["$prediction", "SPOOF"]}, 1, 0]}},
                        "avg_confidence": {"$avg": "$confidence"},
                        "avg_latency_ms": {"$avg": "$latency_ms"},
                    }
                },
            ]
            rows = list(collection.aggregate(pipeline))
            if not rows:
                return {
                    "is_demo": False,
                    "total_detections": 0,
                    "live_count": 0,
                    "spoof_count": 0,
                    "live_rate": 0.0,
                    "spoof_rate": 0.0,
                    "avg_confidence": 0.0,
                    "avg_latency_ms": 0.0,
                    "window_days": days,
                }
            row = rows[0]
            total = row["total"]
            return {
                "is_demo": False,
                "total_detections": total,
                "live_count": row["live_count"],
                "spoof_count": row["spoof_count"],
                "live_rate": round(row["live_count"] / total, 4) if total else 0.0,
                "spoof_rate": round(row["spoof_count"] / total, 4) if total else 0.0,
                "avg_confidence": round(row.get("avg_confidence") or 0.0, 4),
                "avg_latency_ms": round(row.get("avg_latency_ms") or 0.0, 2),
                "window_days": days,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("DetectionRepository.summary failed: %s", exc)
            return {"is_demo": True, **demo_data.demo_summary(days)}


class CaptureSessionRepository:
    """Capture history, including stored thumbnails.

    Every method that reads or mutates a session takes user_id and filters on
    it. Ownership is a query condition, never an if-statement after the fetch,
    so there is no code path that loads someone else's session at all.
    """

    def create(self, session: CaptureSessionDocument) -> bool:
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return False
        try:
            collection.insert_one(session.model_dump())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.create failed: %s", exc)
            return False

    def add_image(self, session_id: str, user_id: str, image: CaptureImage) -> dict:
        """Append one image, enforcing the per-session cap.

        The cap is applied here rather than in the route because this is the
        only place every caller (desktop capture, mobile upload, any future
        one) necessarily passes through.

        Returns {"ok", "stored", "limit", "reason"}. Rejecting the sixth image
        with a clear message beats silently dropping the oldest: these are the
        user's own captures, and deleting one without being asked is the more
        surprising behaviour of the two.
        """
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return {"ok": False, "stored": 0, "limit": MAX_IMAGES_PER_SESSION, "reason": "unavailable"}

        try:
            existing = collection.find_one(
                {"session_id": session_id, "user_id": user_id}, {"images": 1}
            )
            if existing is None:
                return {"ok": False, "stored": 0, "limit": MAX_IMAGES_PER_SESSION, "reason": "not_found"}

            stored = len(existing.get("images", []))
            if stored >= MAX_IMAGES_PER_SESSION:
                return {
                    "ok": False,
                    "stored": stored,
                    "limit": MAX_IMAGES_PER_SESSION,
                    "reason": "limit_reached",
                }

            # $push with $slice as a second line of defence: even if two
            # uploads race past the count check above, the array cannot grow
            # beyond the cap.
            collection.update_one(
                {"session_id": session_id, "user_id": user_id},
                {
                    "$push": {
                        "images": {"$each": [image.model_dump()], "$slice": MAX_IMAGES_PER_SESSION}
                    },
                    "$set": {"updated_at": utcnow()},
                },
            )
            return {
                "ok": True,
                "stored": stored + 1,
                "limit": MAX_IMAGES_PER_SESSION,
                "reason": None,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.add_image failed: %s", exc)
            return {"ok": False, "stored": 0, "limit": MAX_IMAGES_PER_SESSION, "reason": "error"}

    def list_for_user(self, user_id: str, limit: int = 25) -> dict:
        """Newest-first history for one user, without the image payloads.

        Thumbnails are excluded here so the list request stays small; the
        detail endpoint fetches them for one session at a time.
        """
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return {"is_demo": True, "items": []}
        try:
            cursor = (
                collection.find({"user_id": user_id}, {"images.thumbnail_b64": 0})
                .sort("created_at", -1)
                .limit(limit)
            )
            return {"is_demo": False, "items": [_strip_id(doc) for doc in cursor]}
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.list_for_user failed: %s", exc)
            return {"is_demo": True, "items": []}

    def get(self, session_id: str, user_id: str) -> Optional[dict]:
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return None
        try:
            return _strip_id(collection.find_one({"session_id": session_id, "user_id": user_id}))
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.get failed: %s", exc)
            return None

    def delete(self, session_id: str, user_id: str) -> bool:
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return False
        try:
            result = collection.delete_one({"session_id": session_id, "user_id": user_id})
            return result.deleted_count > 0
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.delete failed: %s", exc)
            return False

    def delete_all_for_user(self, user_id: str) -> int:
        collection = database.collection(COLLECTION_CAPTURE_SESSIONS)
        if collection is None:
            return 0
        try:
            return collection.delete_many({"user_id": user_id}).deleted_count
        except Exception as exc:  # noqa: BLE001
            logger.error("CaptureSessionRepository.delete_all_for_user failed: %s", exc)
            return 0


class AuditRepository:
    """Security event trail. Expires automatically via the TTL index."""

    def log(self, entry: AuditLogDocument) -> None:
        collection = database.collection(COLLECTION_AUDIT_LOGS)
        if collection is None:
            # Still emit to the app log so the event isn't lost entirely
            # when running without a database.
            logger.info("Audit (not persisted): %s %s %s", entry.action, entry.outcome, entry.detail or "")
            return
        try:
            collection.insert_one(entry.model_dump())
        except Exception as exc:  # noqa: BLE001
            logger.error("AuditRepository.log failed: %s", exc)


users = UserRepository()
credentials = CredentialRepository()
detections = DetectionRepository()
audit = AuditRepository()
capture_sessions = CaptureSessionRepository()
