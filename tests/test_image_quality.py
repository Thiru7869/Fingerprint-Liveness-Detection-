"""Tests for measurable image-quality analysis.

These assert two things: that the measurements respond correctly to images
with known defects, and - just as importantly - that the module stays a
*measurement* module. It must never grow a claim about what the model
looked at, because the model provides no such information.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.image_quality import (
    MIN_USEFUL_EDGE,
    analyse_image,
    interpret_confidence,
)


def _noise_image(size=(600, 600), seed=0, scale=60, offset=128):
    """An in-focus image: ridge-scale structure plus a little grain.

    Deliberately not pure per-pixel noise. Noise averages away under the
    downsample the sharpness metric applies, whereas real ridge structure -
    detail at a coarser scale - survives it. Testing with grain alone would
    assert the opposite of what a fingerprint actually looks like.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float64)
    ridges = np.sin(np.sqrt((xx - size[0] / 2) ** 2 + (yy - size[1] / 2) ** 2) / 3.0)
    arr = offset + ridges * scale + rng.normal(0, scale * 0.15, (size[1], size[0]))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([arr] * 3))


def _flat_image(size=(600, 600), value=128):
    return Image.new("RGB", size, (value, value, value))


# ---------------------------------------------------------------- focus


def test_flat_image_is_reported_out_of_focus():
    report = analyse_image(_flat_image())
    focus = next(m for m in report.metrics if m.key == "focus")
    assert focus.status == "poor"
    assert focus.value < 1.0


def test_noisy_image_is_reported_sharp():
    report = analyse_image(_noise_image())
    focus = next(m for m in report.metrics if m.key == "focus")
    assert focus.status == "good"


def test_sharpness_is_resolution_independent():
    """A 2x upscale adds pixels, not detail, and must not read as sharper."""
    base = _noise_image(size=(300, 300))
    upscaled = base.resize((600, 600), Image.BICUBIC)

    small = next(m for m in analyse_image(base).metrics if m.key == "focus").value
    large = next(m for m in analyse_image(upscaled).metrics if m.key == "focus").value

    # Upscaling actually smooths, so it must never come out *higher*.
    assert large <= small


# ------------------------------------------------------------- exposure


@pytest.mark.parametrize(
    "value,expected",
    [(10, "poor"), (128, "good"), (245, "poor")],
)
def test_exposure_bands(value, expected):
    report = analyse_image(_flat_image(value=value))
    exposure = next(m for m in report.metrics if m.key == "exposure")
    assert exposure.status == expected


def test_blown_highlights_are_detected():
    arr = np.full((400, 400, 3), 255, dtype=np.uint8)
    arr[:100] = 120  # a strip of normal exposure
    report = analyse_image(Image.fromarray(arr))
    clipping = next(m for m in report.metrics if m.key == "clipping")
    assert clipping.status == "poor"
    assert clipping.value > 50


# ----------------------------------------------------------- resolution


def test_below_model_input_resolution_is_flagged():
    report = analyse_image(_noise_image(size=(120, 120)))
    res = next(m for m in report.metrics if m.key == "resolution")
    assert res.status == "poor"
    assert str(MIN_USEFUL_EDGE) in res.detail


def test_large_image_resolution_is_good():
    report = analyse_image(_noise_image(size=(1200, 1200)))
    res = next(m for m in report.metrics if m.key == "resolution")
    assert res.status == "good"


# -------------------------------------------------------------- overall


def test_overall_score_never_contradicts_overall_status():
    """A '70 / 100' next to the word 'poor' reads as a bug. It must not happen."""
    for img in (
        _flat_image(value=5),
        _flat_image(value=250),
        _noise_image(size=(100, 100)),
        _noise_image(size=(1200, 1200)),
        _flat_image(),
    ):
        report = analyse_image(img)
        if report.overall_status == "poor":
            assert report.overall_score <= 55
        elif report.overall_status == "warn":
            assert report.overall_score <= 80
        else:
            assert report.overall_score > 80


def test_poor_quality_summary_warns_against_over_trusting_the_prediction():
    report = analyse_image(_flat_image(value=252))
    assert report.overall_status == "poor"
    assert "caution" in report.summary.lower()


def test_report_is_json_serialisable():
    import json

    payload = analyse_image(_noise_image()).as_dict()
    json.loads(json.dumps(payload))
    assert set(payload) >= {"overall_score", "overall_status", "summary", "metrics"}


def test_large_image_analysis_is_bounded():
    """Global stats are capped so a 12MP upload doesn't dominate the request."""
    import time

    big = _noise_image(size=(4000, 3000))
    start = time.perf_counter()
    analyse_image(big)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < 900, f"quality analysis took {elapsed_ms:.0f}ms on a 12MP image"


# -------------------------------------------- confidence interpretation


def test_borderline_prediction_is_called_borderline():
    out = interpret_confidence(score=0.51, threshold=0.50, label="live")
    assert out["band"] == "borderline"
    assert out["margin"] == pytest.approx(0.01, abs=1e-6)
    assert "flip" in out["detail"]


def test_clear_prediction_is_called_clear():
    out = interpret_confidence(score=0.95, threshold=0.50, label="live")
    assert out["band"] == "clear"


def test_missing_threshold_refuses_to_interpret():
    out = interpret_confidence(score=0.9, threshold=None, label="live")
    assert out["band"] == "unavailable"
    assert out["margin"] is None


def test_interpretation_reports_the_real_margin_not_the_confidence():
    """A high-sounding confidence next to a razor-thin margin is the trap."""
    out = interpret_confidence(score=0.9901, threshold=0.99, label="live")
    assert out["band"] == "borderline"


def test_user_facing_text_never_claims_model_attribution():
    """Guard against this module drifting into invented model reasoning.

    Every string here is shown to a user next to a prediction, so a phrase
    like "the model detected glare" would read as feature attribution the
    classifier cannot produce. Checks the strings actually emitted, across a
    range of inputs, rather than the source.
    """
    forbidden = (
        "the model detected",
        "the model saw",
        "the model found",
        "the model identified",
        "the model looked",
        "because the model",
    )

    for img in (
        _flat_image(value=5),
        _flat_image(value=250),
        _noise_image(size=(100, 100)),
        _noise_image(size=(1200, 1200)),
    ):
        report = analyse_image(img)
        emitted = (" ".join(m.detail for m in report.metrics) + " " + report.summary).lower()
        for phrase in forbidden:
            assert phrase not in emitted, f"quality text claims model attribution: {phrase!r}"

    for score, threshold in ((0.51, 0.5), (0.95, 0.5), (0.2, 0.99)):
        out = interpret_confidence(score, threshold, "live")
        text = (out["headline"] + " " + out["detail"]).lower()
        for phrase in forbidden:
            assert phrase not in text, f"interpretation claims attribution: {phrase!r}"


def test_contrast_is_stable_across_resolution():
    """Guards the NEAREST-vs-BILINEAR choice in _to_grayscale_array.

    Global stats are estimated from a subsample. Resampling with averaging
    (BILINEAR) smooths away the very variation std measures, which depressed
    the contrast reading by up to 5.5 units on a large image - enough to move
    it between bands, since the bands are only 14 units wide. Subsampling
    (NEAREST) keeps the distribution intact.

    So the same scene must measure the same contrast whether it arrives
    small or large.
    """
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:2400, 0:2400].astype(np.float64)
    scene = 150 + np.sin(np.sqrt((xx - 1200) ** 2 + (yy - 1200) ** 2) / 4.0) * 55
    scene = scene + rng.normal(0, 9, scene.shape)
    big = Image.fromarray(np.dstack([np.clip(scene, 0, 255).astype(np.uint8)] * 3))

    # Well under the subsample cap, so it is measured at full resolution.
    small = big.resize((400, 400), Image.NEAREST)

    c_big = next(m for m in analyse_image(big).metrics if m.key == "contrast").value
    c_small = next(m for m in analyse_image(small).metrics if m.key == "contrast").value

    assert abs(c_big - c_small) < 2.0, (
        f"contrast drifted with resolution ({c_big} vs {c_small}) - the stats "
        f"downsample is probably averaging instead of subsampling"
    )
