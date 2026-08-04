"""FastAPI web backend wrapping the existing src/ inference pipeline.

Every prediction in this file goes through src.inference.predict_image() -
no inference, preprocessing, or decision logic is duplicated here. This
module is orchestration only (HTTP routing, request validation, JSON
shaping), exactly like liveness_infer.py is orchestration only around the
same src.inference functions (SYSTEM_ARCHITECTURE.md's "entry points
contain no business logic" principle, extended to this deployment layer).

Run locally:
    uvicorn web.backend.main:app --reload --port 8000

See README.md's "Web Application" section for full usage and deployment
instructions.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

# NOTE: src.inference is imported lazily inside _run_prediction(), not here -
# it pulls in torch (~37s), and importing it at module scope meant uvicorn
# could not serve even a static page until that finished. See
# web/backend/inference_service.py's module docstring.
from web.backend import analytics, capture, history
from web.backend import config as deployment_config
from web.backend.auth import router as auth_router
from web.backend.inference_service import InferenceService
from web.backend.uploads import read_upload_as_image

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start loading the model in the background as soon as the app is serving.

    Non-blocking on purpose: uvicorn finishes startup and begins answering
    requests immediately, while the expensive torch import happens on a
    daemon thread. On Render's free tier this is the difference between a
    cold start that serves the site in ~1s and one that serves nothing for
    ~40s.
    """
    service.start_background_load()
    yield


app = FastAPI(title="Fingerprint Liveness Detection API", version="1.0.0", lifespan=lifespan)
# An explicit allow-list rather than "*": the session cookie makes these
# credentialed requests, and browsers reject a wildcard origin when
# credentials are allowed. deployment_config falls back to local-dev
# origins so same-origin hosting keeps working with nothing configured.
app.add_middleware(
    CORSMiddleware,
    allow_origins=deployment_config.cors_allow_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

service = InferenceService()


class PredictionResponse(BaseModel):
    """The model's decision plus everything that can honestly be said around it.

    Three kinds of information live here and the field names keep them apart
    on purpose, because conflating them would amount to inventing model
    reasoning:

    - the model's own outputs: prediction, score, confidence, threshold
    - measurements of the submitted image: `quality`
    - an interpretation of the model's certainty derived only from its score
      and the calibrated threshold: `confidence_interpretation`

    The model is a binary classifier. It exposes no feature attribution, so
    nothing in this response claims to know *what the model looked at*.
    """

    prediction: str
    confidence: float
    score: float
    inference_time_ms: float

    # The calibrated operating point the decision was made against. Returned
    # so a caller can see the decision rule rather than take the verdict on
    # trust.
    threshold: float | None = None

    model_name: str = "mobilenet_v3_small"
    model_version: str = "1.0.0"

    # Per-stage server timings, so the client can attribute latency instead of
    # showing one opaque total.
    timings_ms: dict = {}

    # Objective measurements of the input image (src/image_quality.py).
    quality: dict = {}

    # Reading of the model's certainty, derived from score vs threshold only.
    confidence_interpretation: dict = {}

    # Set when the input was a generated demo tile. Callers must not read such
    # a result as evidence of biometric accuracy; it only shows the pipeline
    # runs end to end.
    synthetic_input: bool = False


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model_state: str
    detail: str
    deployment: dict = {}


class SampleInfo(BaseModel):
    id: str
    label_hint: str
    filename: str
    # True for the generated tiles in web/demo_samples/. The client uses this
    # to label the result as illustrative - a score on a procedural texture is
    # a real number about a fake input, and saying so is the whole point.
    synthetic: bool = False


def _run_prediction(image: Image.Image, source: str = "upload") -> PredictionResponse:
    # Blocks on the first call if the background warm-up hasn't finished -
    # correct behaviour: a prediction genuinely cannot proceed without the model.
    service.ensure_loaded()
    if not service.is_ready:
        raise HTTPException(status_code=503, detail=service.status_message)

    from src.image_quality import analyse_image, interpret_confidence
    from src.inference import InferenceError, predict_image

    # Measured before inference and independently of it. These numbers
    # describe the image, not the model's reasoning.
    quality_start = time.perf_counter()
    quality = analyse_image(image)
    quality_ms = (time.perf_counter() - quality_start) * 1000.0

    try:
        result = predict_image(
            service.model,
            image,
            threshold=service.threshold,
            image_size=service.image_size,
            device=service.device,
        )
    except InferenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _record_detection(result, source)

    return PredictionResponse(
        prediction=result.label.upper(),
        # Not rounded harder than the model's own precision warrants: these
        # are the values it produced, to 4dp.
        confidence=round(result.confidence, 4),
        score=round(result.score, 4),
        inference_time_ms=round(result.latency_ms, 2),
        threshold=service.threshold,
        model_version=app.version,
        timings_ms={
            "quality_analysis": round(quality_ms, 2),
            "preprocess_and_inference": round(result.latency_ms, 2),
        },
        quality=quality.as_dict(),
        confidence_interpretation=interpret_confidence(
            result.score, service.threshold, result.label
        ),
    )


def _record_detection(result, source: str) -> None:
    """Persist detection metadata for the analytics dashboard.

    Deliberately best-effort: history is a supporting feature, so a
    database problem must never turn a successful prediction into a failed
    request. Only the model's output is stored - the image itself is never
    persisted (see web/backend/db/models.py).
    """
    try:
        from web.backend.db.models import DetectionDocument
        from web.backend.db.repositories import detections as detection_repo

        detection_repo.record(
            DetectionDocument(
                prediction=result.label.upper(),
                score=result.score,
                confidence=result.confidence,
                threshold=service.threshold or 0.0,
                latency_ms=result.latency_ms,
                source=source,
                model_backbone="mobilenet_v3_small",
                model_version=app.version,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("liveness_pad").debug("Detection not recorded: %s", exc)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check - also reports whether a calibrated model is ready for predictions."""
    return HealthResponse(
        status="ok" if service.is_ready else "not_ready",
        model_ready=service.is_ready,
        model_state=service.state,
        detail=service.status_message,
        deployment=deployment_config.describe(),
    )


@app.post("/api/warmup", response_model=HealthResponse)
def warmup() -> HealthResponse:
    """Block until the model is loaded (or has failed), then report status.

    Useful as a post-deploy or pre-demo ping so the first real user request
    doesn't absorb the cold-start cost, and as a keep-alive target on hosts
    that spin idle instances down.
    """
    service.ensure_loaded()
    return health()


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """Predict from an uploaded image file. Used by both the upload tab and the webcam capture

    (a captured webcam frame is sent as the same multipart file upload - it
    is byte-for-byte the same operation on the backend, so no separate
    webcam-specific endpoint or logic exists).
    """
    contents = await file.read()
    image = read_upload_as_image(contents, file.content_type)
    return _run_prediction(image)


@app.get("/api/samples", response_model=List[SampleInfo])
def list_samples() -> List[SampleInfo]:
    """List gallery tiles: real samples from web/samples/ first, then synthetic demos.

    Real rights-cleared images dropped into web/samples/ appear automatically
    and sort ahead of the generated tiles - no code change needed.
    """
    return [SampleInfo(**sample) for sample in service.list_samples()]


@app.post("/api/samples/{sample_id}/predict", response_model=PredictionResponse)
def predict_sample(sample_id: str) -> PredictionResponse:
    """Run the exact same prediction path on a bundled sample image (server-side, no re-upload needed)."""
    sample_path = service.resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample id '{sample_id}'.")
    with Image.open(sample_path) as image:
        image.load()
        result = _run_prediction(image, source="sample")
    result.synthetic_input = service.is_synthetic_sample(sample_id)
    return result


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: str) -> FileResponse:
    """Serve a bundled sample's raw image bytes for the gallery thumbnail."""
    sample_path = service.resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample id '{sample_id}'.")
    return FileResponse(sample_path)


@app.get("/collect")
def collect_page_redirect() -> RedirectResponse:
    """Convenience redirect so the prettier /collect URL works, not just /collect.html directly."""
    return RedirectResponse(url="/collect.html")


@app.middleware("http")
async def add_cache_headers(request, call_next):
    """Make caching explicit instead of leaving it to browser heuristics.

    StaticFiles sends ETag and Last-Modified but no Cache-Control. With no
    directive, a browser is free to apply heuristic freshness and serve a
    stale asset without revalidating - which means a deploy can leave a user
    running last week's JavaScript against this week's API.

    - HTML/CSS/JS: must-revalidate. The conditional request still 304s on the
      existing ETag, so this costs a round trip, not a re-download.
    - Generated demo images: immutable for a year. Their content is fixed by
      the filename, so revalidating them is pure waste.
    """
    response = await call_next(request)

    path = request.url.path
    if path.startswith("/api/samples/") and path.endswith("/image"):
        response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    elif path.endswith((".html", ".css", ".js")) or path == "/" or "." not in path.rsplit("/", 1)[-1]:
        response.headers.setdefault("Cache-Control", "no-cache, must-revalidate")

    return response


app.include_router(capture.router)
app.include_router(analytics.router)
app.include_router(history.router)
app.include_router(auth_router.router)

# Mounted last so the /api/* routes above always take precedence over static file serving.
app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
