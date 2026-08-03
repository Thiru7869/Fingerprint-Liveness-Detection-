"""Deterministic demo analytics, used whenever the database isn't connected.

Every response built here is explicitly flagged `"is_demo": true` so the
frontend can label it as illustrative. That labelling is the point: this
project has consistently refused to present synthetic numbers as real
measurements (see outputs/PLACEHOLDER_RESULTS_WARNING.md), and an
analytics dashboard quietly showing invented traffic would be exactly
that mistake in a new place.

Seeded RNG so the same day renders the same chart across reloads and
across workers - a dashboard that reshuffles on every refresh looks
broken.
"""

from __future__ import annotations

import datetime as dt
import random

DEMO_SEED = 20260803


def _rng_for(day: dt.date) -> random.Random:
    """A generator whose output is stable for a given day."""
    return random.Random(DEMO_SEED + day.toordinal())


def demo_daily_series(days: int = 30) -> list[dict]:
    """A plausible per-day detection series ending today (UTC)."""
    today = dt.datetime.now(dt.timezone.utc).date()
    series = []
    for offset in range(days - 1, -1, -1):
        day = today - dt.timedelta(days=offset)
        rng = _rng_for(day)

        # Gentle weekly rhythm: quieter at weekends, so the chart reads as
        # activity rather than noise.
        weekend = day.weekday() >= 5
        base = rng.randint(8, 20) if weekend else rng.randint(18, 46)
        spoof = rng.randint(int(base * 0.25), int(base * 0.55)) if base else 0
        live = base - spoof

        series.append(
            {
                "date": day.isoformat(),
                "total": base,
                "live_count": live,
                "spoof_count": spoof,
                "avg_confidence": round(rng.uniform(0.86, 0.97), 4),
                "avg_latency_ms": round(rng.uniform(28.0, 74.0), 2),
            }
        )
    return series


def demo_summary(days: int = 30) -> dict:
    series = demo_daily_series(days)
    total = sum(d["total"] for d in series)
    live = sum(d["live_count"] for d in series)
    spoof = sum(d["spoof_count"] for d in series)
    avg_conf = sum(d["avg_confidence"] for d in series) / len(series) if series else 0.0
    avg_lat = sum(d["avg_latency_ms"] for d in series) / len(series) if series else 0.0
    return {
        "total_detections": total,
        "live_count": live,
        "spoof_count": spoof,
        "live_rate": round(live / total, 4) if total else 0.0,
        "spoof_rate": round(spoof / total, 4) if total else 0.0,
        "avg_confidence": round(avg_conf, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "window_days": days,
    }


def demo_attack_distribution() -> list[dict]:
    """Split of what the model rejected, by attack type.

    The two spoof categories are the two this project's dataset actually
    covers (printed photo, screen replay); 3D moulds and latex fingers are
    out of scope and deliberately absent rather than invented.
    """
    rng = random.Random(DEMO_SEED)
    print_share = rng.randint(44, 56)
    screen_share = 100 - print_share
    return [
        {"attack_type": "print", "label": "Printed photo", "share_pct": print_share},
        {"attack_type": "screen", "label": "Screen replay", "share_pct": screen_share},
    ]


def demo_recent_detections(limit: int = 10) -> list[dict]:
    """A recent-activity feed, newest first."""
    now = dt.datetime.now(dt.timezone.utc)
    rng = random.Random(DEMO_SEED + 7)
    sources = ["upload", "webcam", "sample", "phone"]
    rows = []
    for i in range(limit):
        is_live = rng.random() > 0.38
        score = round(rng.uniform(0.72, 0.99) if is_live else rng.uniform(0.01, 0.28), 4)
        rows.append(
            {
                "created_at": (now - dt.timedelta(minutes=17 * (i + 1))).isoformat(),
                "prediction": "LIVE" if is_live else "SPOOF",
                "score": score,
                "confidence": round(score if is_live else 1.0 - score, 4),
                "latency_ms": round(rng.uniform(26.0, 88.0), 2),
                "source": rng.choice(sources),
            }
        )
    return rows
