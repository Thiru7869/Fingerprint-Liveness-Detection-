"""Shared upload validation for every endpoint that accepts an image file.

Used by both the prediction endpoint (web/backend/main.py) and the dataset
capture endpoints (web/backend/capture.py) so content-type and size limits
are enforced identically everywhere, rather than each route reimplementing
its own check - the same "one implementation" principle this codebase
applies throughout (src/inference.py's score_image(), src/dataset.py's
infer_attack_type()), extended to this deployment layer.
"""

from __future__ import annotations

import io

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}

# Generous enough for a real phone photo (which can run 10-20MB at full
# resolution) while still bounding worst-case per-request memory use. This
# was previously unbounded on /api/predict - see RISKS_AND_LIMITATIONS.md's
# production-readiness notes for why that gap mattered.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def validate_upload_size(contents: bytes) -> None:
    """Raise HTTPException(413) if the upload exceeds MAX_UPLOAD_BYTES."""
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file is too large ({len(contents)} bytes); the limit is {MAX_UPLOAD_BYTES} bytes.",
        )


def read_upload_as_image(contents: bytes, content_type: "str | None") -> Image.Image:
    """Validate size + content-type, then decode into a PIL Image.

    Raises HTTPException(413) if oversized, 415 for an unsupported/missing
    content type, or 400 if the bytes don't actually decode as an image
    despite a valid-looking content type.
    """
    validate_upload_size(contents)

    if content_type not in ALLOWED_IMAGE_CONTENT_TYPES:
        raise HTTPException(
            status_code=415, detail=f"Unsupported content type '{content_type}'. Upload a JPG or PNG image."
        )
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        return image
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
