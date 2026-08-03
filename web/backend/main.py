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

import io
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.inference import InferenceError, predict_image
from web.backend.inference_service import InferenceService

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}

app = FastAPI(title="Fingerprint Liveness Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = InferenceService()


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    score: float
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    detail: str


class SampleInfo(BaseModel):
    id: str
    label_hint: str
    filename: str


def _read_upload_as_image(contents: bytes, content_type: "str | None") -> Image.Image:
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415, detail=f"Unsupported content type '{content_type}'. Upload a JPG or PNG image."
        )
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        return image
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


def _run_prediction(image: Image.Image) -> PredictionResponse:
    if not service.is_ready:
        raise HTTPException(status_code=503, detail=service.status_message)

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

    return PredictionResponse(
        prediction=result.label.upper(),
        confidence=round(result.confidence, 4),
        score=round(result.score, 4),
        inference_time_ms=round(result.latency_ms, 2),
    )


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check - also reports whether a calibrated model is ready for predictions."""
    return HealthResponse(
        status="ok" if service.is_ready else "not_ready",
        model_ready=service.is_ready,
        detail=service.status_message,
    )


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """Predict from an uploaded image file. Used by both the upload tab and the webcam capture

    (a captured webcam frame is sent as the same multipart file upload - it
    is byte-for-byte the same operation on the backend, so no separate
    webcam-specific endpoint or logic exists).
    """
    contents = await file.read()
    image = _read_upload_as_image(contents, file.content_type)
    return _run_prediction(image)


@app.get("/api/samples", response_model=List[SampleInfo])
def list_samples() -> List[SampleInfo]:
    """List bundled demo images (empty until real fingerprint samples are added - see web/samples/README.md)."""
    return [SampleInfo(**sample) for sample in service.list_samples()]


@app.post("/api/samples/{sample_id}/predict", response_model=PredictionResponse)
def predict_sample(sample_id: str) -> PredictionResponse:
    """Run the exact same prediction path on a bundled sample image (server-side, no re-upload needed)."""
    sample_path = service.resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample id '{sample_id}'.")
    with Image.open(sample_path) as image:
        image.load()
        return _run_prediction(image)


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: str) -> FileResponse:
    """Serve a bundled sample's raw image bytes for the gallery thumbnail."""
    sample_path = service.resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample id '{sample_id}'.")
    return FileResponse(sample_path)


# Mounted last so the /api/* routes above always take precedence over static file serving.
app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
