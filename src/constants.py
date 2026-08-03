"""Dataset constants shared by the ML pipeline and the pre-pipeline tooling.

Deliberately dependency-free - this module imports nothing beyond the
standard library, and in particular never imports torch. That matters
because the web layer (web/backend/capture.py -> capture_utils.py) needs
these same values, and pulling them from src/dataset.py used to drag
torch into the FastAPI process at import time, adding ~37s to cold start
before a single request could be served.

src/dataset.py and verify_dataset.py both re-export the names they
previously defined, so every existing import path keeps working unchanged
and the assessment pipeline is unaffected.
"""

from __future__ import annotations

# Class labels. LIVE is the positive class throughout (METRICS.md section 3).
LIVE_LABEL = 0
SPOOF_LABEL = 1

# Directory names under data/raw/ and data/raw_staging/.
LIVE_DIR_NAME = "live"
SPOOF_DIR_NAME = "spoof"

# The assignment's hard floor per class (DATASET_STRATEGY.md section 4).
MIN_SAMPLES_PER_CLASS = 30

# This project's own target per class, above the assignment floor, so the
# 15% test split holds enough images to be worth reporting on.
TARGET_SAMPLES_PER_CLASS = 40

MANIFEST_COLUMNS = ["filepath", "label", "attack_type", "split"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
