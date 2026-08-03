"""Analytics and detection-history API.

Read endpoints always answer, database or not: with a live connection they
return real aggregates, and without one they return clearly-flagged demo
data (`is_demo: true`) so the dashboard is demonstrable before Atlas
credentials exist. Every response carries that flag so the UI can label
illustrative numbers as illustrative rather than passing them off as
measurements.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from web.backend.db import demo_data
from web.backend.db.client import database
from web.backend.db.repositories import detections

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

MAX_WINDOW_DAYS = 365
MAX_RECENT_ITEMS = 100


class SummaryResponse(BaseModel):
    is_demo: bool
    total_detections: int
    live_count: int
    spoof_count: int
    live_rate: float
    spoof_rate: float
    avg_confidence: float
    avg_latency_ms: float
    window_days: int


class DailyPoint(BaseModel):
    date: str
    total: int
    live_count: int
    spoof_count: int
    avg_confidence: float
    avg_latency_ms: float


class TrendResponse(BaseModel):
    is_demo: bool
    series: List[DailyPoint]


class AttackSlice(BaseModel):
    attack_type: str
    label: str
    share_pct: int


class AttackDistributionResponse(BaseModel):
    is_demo: bool
    distribution: List[AttackSlice]


class DetectionItem(BaseModel):
    created_at: Optional[str] = None
    prediction: str
    score: float
    confidence: float
    latency_ms: float
    source: Optional[str] = None


class RecentResponse(BaseModel):
    is_demo: bool
    items: List[DetectionItem]


class DatabaseStatusResponse(BaseModel):
    configured: bool
    connected: bool
    detail: str


@router.get("/status", response_model=DatabaseStatusResponse)
def database_status() -> DatabaseStatusResponse:
    """Whether persistence is live. Drives the dashboard's "demo data" banner."""
    return DatabaseStatusResponse(
        configured=database.is_configured,
        connected=database.is_available(),
        detail=database.status_message,
    )


@router.get("/summary", response_model=SummaryResponse)
def summary(days: int = Query(30, ge=1, le=MAX_WINDOW_DAYS)) -> SummaryResponse:
    """Headline counters for the dashboard stat tiles."""
    return SummaryResponse(**detections.summary(days))


@router.get("/trend", response_model=TrendResponse)
def trend(days: int = Query(30, ge=1, le=MAX_WINDOW_DAYS)) -> TrendResponse:
    """Per-day detection counts for the trend chart."""
    result = detections.daily_series(days)
    return TrendResponse(is_demo=result["is_demo"], series=result["series"])


@router.get("/attacks", response_model=AttackDistributionResponse)
def attack_distribution() -> AttackDistributionResponse:
    """Share of rejected samples by attack type.

    Only the two attack types this project's dataset actually covers
    (printed photo, screen replay) are reported - 3D moulds and latex
    fingers are out of scope and are not invented here.
    """
    # Attack sub-type isn't recorded per detection at inference time (the
    # model outputs LIVE/SPOOF, not which spoof), so this stays demo-shaped
    # until a labelled feedback loop exists. Flagged honestly rather than
    # fabricated from the LIVE/SPOOF split.
    return AttackDistributionResponse(is_demo=True, distribution=demo_data.demo_attack_distribution())


@router.get("/recent", response_model=RecentResponse)
def recent(limit: int = Query(10, ge=1, le=MAX_RECENT_ITEMS)) -> RecentResponse:
    """Newest-first detection feed."""
    result = detections.recent(limit)
    return RecentResponse(is_demo=result["is_demo"], items=result["items"])
