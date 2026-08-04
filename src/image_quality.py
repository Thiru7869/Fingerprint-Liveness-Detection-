"""Measurable quality analysis of an input image.

WHAT THIS IS
------------
Objective measurements computed directly from the pixels of the submitted
image: focus, exposure, contrast, resolution, clipping and usable area.
Every number here is arithmetic on the input, reproducible without a model.

WHAT THIS IS NOT
----------------
This is *not* an explanation of the model's decision, and nothing in this
module should ever be presented as one.

The PAD model is a MobileNetV3-Small binary classifier. It emits two logits
and nothing else - no attention map, no per-feature attribution, no ranked
reasons. There is no honest way to turn that into "the model rejected this
because it saw halftone dots". Claiming otherwise would be inventing
reasoning the model never produced.

So the split this module exists to enforce is:

  measured   - facts about the input image (this module)
  model      - the score, the calibrated threshold, and the margin between
               them (src/inference.py)
  guidance   - general domain knowledge about what usually matters, true
               independently of this image (labelled as such in the UI)

Quality metrics are genuinely useful next to a prediction, because a
confident score computed from a blurred or blown-out frame deserves less
trust than the same score from a clean one. That is a statement about
evidence quality, not about model internals, and it is the only claim made
here.

Deliberately torch-free (numpy + Pillow only) so importing it never drags in
the ~37s torch import that web/backend/inference_service.py works to defer.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Optional

import numpy as np
from PIL import Image

Status = Literal["good", "warn", "poor"]

# Thresholds are kept in step with web/frontend/capture-guide.js, which runs
# the same checks live during capture. If the live guide says the frame is
# well lit, the report must not then call the same frame underexposed.
BRIGHTNESS_MIN = 50.0
BRIGHTNESS_MAX = 210.0
BRIGHTNESS_IDEAL = (90.0, 175.0)

# Mean adjacent-pixel gradient, measured on a 96px normalised crop so the
# number is comparable regardless of the source resolution. Matches
# capture-guide.js's computeSharpness().
SHARPNESS_MIN = 4.0
SHARPNESS_GOOD = 7.0
ANALYSIS_SIZE = 96

CONTRAST_MIN = 18.0
CONTRAST_GOOD = 32.0

CLIPPING_WARN_PCT = 5.0
CLIPPING_POOR_PCT = 15.0

# Below the model's own input size, the pipeline is upscaling invented pixels.
MIN_USEFUL_EDGE = 224


@dataclasses.dataclass(frozen=True)
class QualityMetric:
    """One measured property of the image."""

    key: str
    label: str
    value: float
    display: str
    status: Status
    detail: str


@dataclasses.dataclass(frozen=True)
class QualityReport:
    """The full set of measurements, plus a composite heuristic score."""

    metrics: list[QualityMetric]
    overall_score: int
    overall_status: Status
    summary: str
    width: int
    height: int
    megapixels: float

    def as_dict(self) -> dict:
        return {
            "overall_score": self.overall_score,
            "overall_status": self.overall_status,
            "summary": self.summary,
            "width": self.width,
            "height": self.height,
            "megapixels": round(self.megapixels, 2),
            "metrics": [dataclasses.asdict(m) for m in self.metrics],
        }


# Global statistics (mean, std, clipping share) are distribution properties.
# Measuring them on every pixel of a 12-megapixel phone photo costs real time
# and changes the answer only in the noise, so the image is capped first.
STATS_MAX_EDGE = 1024


def _to_grayscale_array(image: Image.Image) -> np.ndarray:
    gray = image.convert("L")
    longest = max(gray.size)
    if longest > STATS_MAX_EDGE:
        scale = STATS_MAX_EDGE / longest
        gray = gray.resize(
            (max(1, int(gray.width * scale)), max(1, int(gray.height * scale))),
            Image.BILINEAR,
        )
    return np.asarray(gray, dtype=np.float64)


def _normalised_crop(image: Image.Image) -> np.ndarray:
    """Centre crop resized to a fixed size, so sharpness is resolution-independent.

    Without this a 4000px photo would always look 'sharper' than a 600px one
    purely because it has more pixels per unit of scene, which would make the
    metric a proxy for resolution rather than focus.
    """
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    crop = image.convert("L").crop((left, top, left + side, top + side))
    crop = crop.resize((ANALYSIS_SIZE, ANALYSIS_SIZE), Image.BILINEAR)
    return np.asarray(crop, dtype=np.float64)


def _sharpness(image: Image.Image) -> float:
    """Mean absolute adjacent-pixel gradient. Higher means more in-focus detail."""
    gray = _normalised_crop(image)
    dx = np.abs(np.diff(gray, axis=1)).mean()
    dy = np.abs(np.diff(gray, axis=0)).mean()
    return float((dx + dy) / 2.0)


def _status_from_bands(value: float, poor_below: float, good_above: float) -> Status:
    if value < poor_below:
        return "poor"
    if value < good_above:
        return "warn"
    return "good"


def _analyse_focus(image: Image.Image) -> QualityMetric:
    value = _sharpness(image)
    status = _status_from_bands(value, SHARPNESS_MIN, SHARPNESS_GOOD)
    if status == "poor":
        detail = (
            "The image has little fine detail, which usually means it is out of focus or "
            "was captured while moving. Ridge texture is the main signal here, so a soft "
            "image gives the model less to work with."
        )
    elif status == "warn":
        detail = (
            "Detail is usable but not crisp. Holding steadier or moving slightly closer "
            "would sharpen the ridge texture."
        )
    else:
        detail = "Fine detail is well resolved, so ridge texture is clearly present."
    return QualityMetric(
        key="focus",
        label="Focus / sharpness",
        value=round(value, 2),
        display=f"{value:.1f}",
        status=status,
        detail=detail,
    )


def _analyse_exposure(gray: np.ndarray) -> QualityMetric:
    mean = float(gray.mean())
    if mean < BRIGHTNESS_MIN:
        status: Status = "poor"
        detail = "The image is underexposed. Dark frames hide ridge detail in shadow noise."
    elif mean > BRIGHTNESS_MAX:
        status = "poor"
        detail = "The image is overexposed. Bright frames wash ridge detail out entirely."
    elif BRIGHTNESS_IDEAL[0] <= mean <= BRIGHTNESS_IDEAL[1]:
        status = "good"
        detail = "Exposure sits in the range where ridge detail is most visible."
    else:
        status = "warn"
        detail = "Exposure is usable but off-centre; more even lighting would help."
    return QualityMetric(
        key="exposure",
        label="Brightness / exposure",
        value=round(mean, 1),
        display=f"{mean:.0f} / 255",
        status=status,
        detail=detail,
    )


def _analyse_contrast(gray: np.ndarray) -> QualityMetric:
    value = float(gray.std())
    status = _status_from_bands(value, CONTRAST_MIN, CONTRAST_GOOD)
    if status == "poor":
        detail = (
            "Very little tonal variation. This happens with flat lighting, a heavily "
            "compressed image, or a frame that contains no fingerprint at all."
        )
    elif status == "warn":
        detail = "Moderate contrast. Side lighting usually separates ridges from valleys better."
    else:
        detail = "Good tonal separation between ridges and valleys."
    return QualityMetric(
        key="contrast",
        label="Contrast",
        value=round(value, 1),
        display=f"{value:.0f}",
        status=status,
        detail=detail,
    )


def _analyse_clipping(gray: np.ndarray) -> QualityMetric:
    total = gray.size
    blown = float((gray >= 250).sum()) / total * 100.0
    crushed = float((gray <= 5).sum()) / total * 100.0
    worst = max(blown, crushed)

    if worst >= CLIPPING_POOR_PCT:
        status: Status = "poor"
    elif worst >= CLIPPING_WARN_PCT:
        status = "warn"
    else:
        status = "good"

    if blown >= crushed:
        detail = (
            f"{blown:.1f}% of pixels are pure white. Blown-out areas carry no recoverable "
            "detail - usually glare from a direct light source or a screen."
        )
    else:
        detail = (
            f"{crushed:.1f}% of pixels are pure black. Crushed shadows carry no recoverable "
            "detail."
        )
    if status == "good":
        detail = "Highlights and shadows are within range, so little detail has been clipped away."

    return QualityMetric(
        key="clipping",
        label="Highlight / shadow clipping",
        value=round(worst, 2),
        display=f"{worst:.1f}%",
        status=status,
        detail=detail,
    )


def _analyse_resolution(width: int, height: int) -> QualityMetric:
    shortest = min(width, height)
    if shortest < MIN_USEFUL_EDGE:
        status: Status = "poor"
        detail = (
            f"The shortest edge is {shortest}px, below the model's {MIN_USEFUL_EDGE}px input. "
            "The image is upscaled before scoring, which invents pixels rather than adding detail."
        )
    elif shortest < MIN_USEFUL_EDGE * 2:
        status = "warn"
        detail = (
            f"At {shortest}px on the shortest edge there is enough resolution to score, but "
            "little margin once the centre region is cropped."
        )
    else:
        status = "good"
        detail = (
            f"{width}x{height} gives ample resolution; the image is downscaled to "
            f"{MIN_USEFUL_EDGE}px for the model, which preserves detail rather than inventing it."
        )
    return QualityMetric(
        key="resolution",
        label="Resolution",
        value=float(shortest),
        display=f"{width} x {height}",
        status=status,
        detail=detail,
    )


_WEIGHTS = {"focus": 0.35, "exposure": 0.2, "contrast": 0.2, "clipping": 0.1, "resolution": 0.15}
_STATUS_POINTS = {"good": 100.0, "warn": 60.0, "poor": 20.0}


def analyse_image(image: Image.Image) -> QualityReport:
    """Measure input quality. Involves no model and makes no claim about one."""
    width, height = image.size
    gray = _to_grayscale_array(image)

    metrics = [
        _analyse_focus(image),
        _analyse_exposure(gray),
        _analyse_contrast(gray),
        _analyse_clipping(gray),
        _analyse_resolution(width, height),
    ]

    # A weighted average of per-check statuses. This is a presentation
    # convenience for ranking one capture against another - it is not a
    # calibrated probability and is never used in the decision.
    score = sum(_STATUS_POINTS[m.status] * _WEIGHTS[m.key] for m in metrics)

    poor = [m for m in metrics if m.status == "poor"]
    warn = [m for m in metrics if m.status == "warn"]

    # The headline status is worst-case, not average: one blown-out image is
    # a bad capture even if four other checks pass. Cap the score to match, so
    # the badge and the number cannot tell the user different things - a "70 /
    # 100" sitting next to the word "poor" just reads as a bug.
    if poor:
        score = min(score, 55.0)
    elif warn:
        score = min(score, 80.0)
    overall_score = int(round(score))

    if poor:
        overall_status: Status = "poor"
        names = ", ".join(m.label.split(" /")[0].lower() for m in poor)
        summary = (
            f"Capture quality is poor ({names}). Treat the prediction below with caution: "
            f"the model still returns a confident-looking number, but it was computed from "
            f"weak evidence."
        )
    elif warn:
        overall_status = "warn"
        names = ", ".join(m.label.split(" /")[0].lower() for m in warn)
        summary = f"Capture quality is acceptable, with room to improve ({names})."
    else:
        overall_status = "good"
        summary = "Capture quality is good on every measured check."

    return QualityReport(
        metrics=metrics,
        overall_score=overall_score,
        overall_status=overall_status,
        summary=summary,
        width=width,
        height=height,
        megapixels=(width * height) / 1_000_000.0,
    )


def interpret_confidence(
    score: float, threshold: Optional[float], label: str
) -> dict:
    """Turn the model's raw numbers into an honest reading of its certainty.

    Everything here derives from values the model actually produced: the
    softmax probability, the calibrated threshold, and the distance between
    them. No feature-level claim is made, because the model provides none.

    The margin matters more than the confidence: a score of 0.52 against a
    threshold of 0.50 is a decision that would flip under trivial noise, even
    though "52% confident" sounds reassuring.
    """
    if threshold is None:
        return {
            "band": "unavailable",
            "margin": None,
            "headline": "No calibrated threshold is available, so no decision can be made.",
            "detail": (
                "The operating point is set by calibration on validation data. Without it "
                "the model's raw score cannot be turned into a LIVE/SPOOF verdict."
            ),
        }

    margin = abs(score - threshold)

    if margin < 0.05:
        band = "borderline"
        headline = "This prediction is borderline."
        detail = (
            f"The score ({score:.4f}) sits {margin:.4f} from the decision threshold "
            f"({threshold:.4f}). A decision this close to the boundary could flip on "
            f"lighting or framing noise alone, so it should not be treated as settled."
        )
    elif margin < 0.20:
        band = "moderate"
        headline = "This prediction is moderately clear of the threshold."
        detail = (
            f"The score ({score:.4f}) is {margin:.4f} from the threshold ({threshold:.4f}). "
            f"That is a real separation, but not a wide one."
        )
    else:
        band = "clear"
        headline = "This prediction is well clear of the threshold."
        detail = (
            f"The score ({score:.4f}) is {margin:.4f} from the threshold ({threshold:.4f}), "
            f"so small changes in capture conditions would not change the verdict."
        )

    return {
        "band": band,
        "margin": round(margin, 4),
        "headline": headline,
        "detail": detail,
        "label": label,
    }
