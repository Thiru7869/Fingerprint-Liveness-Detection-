# Fingerprint Liveness Detection (PAD Module)

Presentation Attack Detection for fingerprint images — classifies a captured image as **LIVE** or **SPOOF** before it is allowed into a biometric matching pipeline. Built for the YellowSense Technologies Technical Assessment, Assignment 3.

## Design documentation

The complete, frozen design specification lives in the Markdown files at the repository root:

- `PROJECT_PLAN.md`, `REQUIREMENTS.md`, `SYSTEM_ARCHITECTURE.md`, `PIPELINE_DESIGN.md`, `MODEL_SELECTION.md`, `DATASET_STRATEGY.md`, `IMPLEMENTATION_ROADMAP.md`, `PROJECT_STRUCTURE.md` (Phase 1)
- `TRAINING_PIPELINE.md`, `THRESHOLD_CALIBRATION.md`, `EVALUATION_PLAN.md`, `METRICS.md`, `TESTING_STRATEGY.md`, `RISKS_AND_LIMITATIONS.md` (Phase 2)

Implementation follows these documents exactly; consult them before changing any behavior.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python liveness_train.py --config configs/config.yaml
python liveness_eval.py --config configs/config.yaml
python liveness_infer.py --config configs/config.yaml --image path/to/image.jpg
python webcam_demo.py --config configs/config.yaml
```

## Data

Place self-collected images under `data/raw/live/` and `data/raw/spoof/` (see `DATASET_STRATEGY.md`) before running `liveness_train.py`.

## Report

`report.pdf` answers the assignment's 7 report questions using the numbers in `outputs/metrics/metrics.json`.

## Web Application

A lightweight web demo (`web/`) sits on top of the CLI pipeline as a pure deployment layer — it adds no new inference, preprocessing, training, calibration, or metrics logic. Every prediction the web app makes goes through `src/inference.py`'s `predict_image()`, the exact same scoring/decision code `liveness_infer.py` and `webcam_demo.py` use (see `web/backend/main.py`'s module docstring). The CLI scripts and the ML pipeline are unaffected by this layer and continue to work exactly as before.

**Architecture:** one FastAPI backend (`web/backend/main.py`) that both serves the JSON API and hosts the static frontend (`web/frontend/`) as files — a single deployable service, no separate frontend host required.

### Local development

```bash
pip install -r requirements-web.txt   # adds fastapi/uvicorn/python-multipart on top of requirements.txt
uvicorn web.backend.main:app --reload --port 8000
```

Open `http://localhost:8000` in a browser. `requirements-web.txt` is additive — it installs everything in `requirements.txt` first, so it also fully supports the CLI workflow.

### Using Upload mode

Open the **Upload Image** tab, choose a JPG/JPEG/PNG file, preview it, and click **Run Prediction**. The image is sent to `POST /api/predict` and scored by the trained model.

### Using Webcam mode

Open the **Use Webcam** tab and click **Enable Camera** — the browser will prompt for camera permission. Click **Capture & Predict** to grab the current frame and score it via the same `/api/predict` endpoint (a captured frame is just another image upload on the backend — no separate webcam-specific inference path exists). If the browser/device doesn't support `getUserMedia`, a clear message appears with a button to switch to Upload mode instead.

### Using Sample Images

Open the **Try Sample Images** tab to try the demo without your own files. **This repository ships with an empty `web/samples/` directory** — no fabricated fingerprint images are included, consistent with this project's data-integrity discipline (`RISKS_AND_LIMITATIONS.md` §3.11). The tab will show a "no samples yet" message until real images are added; see `web/samples/README.md` for the exact naming convention (`live_1.jpg`, `spoof_1.jpg`, …) — once added, no code changes are needed for them to appear.

### Model readiness

The web app reads the same `configs/config.yaml` and `outputs/checkpoints/liveness_model.pth` the CLI produces. Until you've run `liveness_train.py` then `liveness_eval.py` for real, `GET /api/health` reports `model_ready: false` and `/api/predict` returns HTTP 503 with a clear explanation — the frontend surfaces this as a banner rather than silently failing.

### API summary

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Reports whether a calibrated model is loaded and ready |
| `/api/predict` | POST | Predict from an uploaded/captured image (`multipart/form-data`, field `file`) |
| `/api/samples` | GET | List bundled sample images (empty until real samples are added) |
| `/api/samples/{id}/predict` | POST | Run prediction on a specific bundled sample |
| `/api/samples/{id}/image` | GET | Serve a bundled sample's raw image bytes |

All responses are JSON with `prediction`, `confidence`, `score`, and `inference_time_ms` (health/samples responses differ accordingly).

### Deployment (Render, free tier)

1. Push this repository to GitHub (already done).
2. On [Render](https://render.com), choose **New → Blueprint** and point it at this repo — `render.yaml` at the repo root configures the service automatically. Or configure manually:
   - **Build command:** `pip install -r requirements-web.txt`
   - **Start command:** `uvicorn web.backend.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Health check path:** `/api/health`
3. No environment variables are required for a basic deployment (`configs/config.yaml` and `outputs/checkpoints/liveness_model.pth` ship in the repo once you've trained for real).

**Known free-tier caveats (documented honestly, not hidden):**
- Render's free web service tier has a limited RAM budget; PyTorch + torchvision's runtime footprint is non-trivial for a CPU-only free instance. If the service fails to start or is slow on first request, this is the likely cause — consider a paid instance size if it becomes a problem.
- Free-tier services spin down after inactivity; the first request after idling will be slow (cold start, including re-loading the model).
- `outputs/checkpoints/liveness_model.pth` must exist in the deployed repo for predictions to work — deploy only after running the real training/evaluation pipeline locally and committing the resulting checkpoint.
