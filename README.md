# Fingerprint Liveness Detection (PAD Module)

[![Tests](https://img.shields.io/badge/tests-128%20passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A Presentation Attack Detection (PAD) module for fingerprint liveness — it classifies a captured
fingerprint image as **LIVE** or **SPOOF** (printed-photo or screen-replay attack) *before* the image
is allowed anywhere near a biometric matching pipeline. Built for the YellowSense Technologies
Technical Assessment (Assignment 3 — FP-02 Basic Liveness).

The project covers the full lifecycle end to end: device-native + QR phone-handoff dataset capture,
automated dataset verification, transfer-learning training, threshold calibration, evaluation, CLI
inference, a real-time webcam demo, and a small FastAPI web layer — all driven by one YAML config file.

## Table of Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Local Setup](#local-setup)
- [Dataset Collection](#dataset-collection)
- [Training](#training)
- [Evaluation](#evaluation)
- [Web Interface](#web-interface)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [License](#license)
- [Credits](#credits)

## Features

- **Transfer-learned PAD model** — MobileNetV3-Small, ImageNet-pretrained, fully fine-tuned (not a
  frozen-feature linear probe).
- **Calibrated threshold, never 0.5** — the operating point is swept and fixed at the threshold where
  BPCER ≤ 3% on a held-out validation split; `EER`, `APCER`, `AUC`, a per-attack-type breakdown, and
  bootstrap confidence intervals are reported on the test split.
- **Device-native dataset capture** — a web page that defaults to whatever camera is on the device
  it's opened on (laptop webcam, phone camera), with an optional QR code hand-off to a phone for
  users who prefer a phone camera.
- **Automated dataset verification** — blur, near-duplicate, resolution, naming, and class-balance
  checks run before any image reaches the training pipeline, reusing the exact same naming rules
  training itself enforces.
- **CLI-first ML pipeline** — `liveness_train.py`, `liveness_eval.py`, `liveness_infer.py`, all
  config-driven, no hardcoded hyperparameters.
- **Bonus web layer** — a FastAPI backend serving a prediction demo, the dataset-capture pages, and
  an About page, entirely on top of the same `src/` pipeline (no duplicated inference logic).
- **105+ unit/integration tests**, all synthetic/mocked where real data would be needed — no
  fabricated or downloaded fingerprint images anywhere in the test suite or the shipped repo.

## Screenshots

> Screenshots aren't committed to this repo yet — run the app locally (see [Local Setup](#local-setup))
> and open `http://localhost:8000` to see the home page, `/collect.html` for dataset capture, and
> `/about.html` for the project overview page.

| Page | What you'll see |
|---|---|
| Home (`/index.html`) | Hero section, feature cards, Upload / Webcam / Sample-image prediction tabs |
| Collect (`/collect.html`) | Dataset progress bars, device-native capture with a live quality-guide overlay, QR phone hand-off |
| About (`/about.html`) | Project overview, dataset strategy, architecture, security notes |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Data collection (pre-pipeline)                                 │
│  capture_dataset.py (CLI)   /collect.html + QR phone hand-off    │
│  verify_dataset.py (quality gate before anything trains on it)  │
└───────────────────────────────┬───────────────────────────────────┘
                                 │  data/raw/{live,spoof}/
┌────────────────────────────────▼──────────────────────────────────┐
│  src/  (the ML pipeline — single implementation per concern)      │
│  config.py · dataset.py · transforms.py · model.py · engine.py    │
│  metrics.py · calibration.py · inference.py · visualization.py    │
└───────────────────────────────┬───────────────────────────────────┘
                                 │
┌────────────────────────────────▼──────────────────────────────────┐
│  CLI entry points (thin orchestration, no business logic)         │
│  liveness_train.py · liveness_eval.py · liveness_infer.py         │
│  webcam_demo.py                                                   │
└───────────────────────────────┬───────────────────────────────────┘
                                 │  outputs/checkpoints/liveness_model.pth
┌────────────────────────────────▼──────────────────────────────────┐
│  web/  (FastAPI, wraps src/inference.py — no duplicated logic)    │
│  Prediction demo · /collect + /collect-mobile · /about            │
└─────────────────────────────────────────────────────────────────┘
```

Every consumer of "what does this image score / how do we decide LIVE-vs-SPOOF" — the CLI, the
webcam demo, calibration, evaluation, and the web backend — calls into the same `src/inference.py`
functions. Metrics (`APCER`/`BPCER`/`EER`/`AUC`) similarly have exactly one implementation in
`src/metrics.py`, reused everywhere they're reported.

## Folder Structure

```
YellowSense/
├── src/                        # ML pipeline (config, dataset, transforms, model, engine,
│                                #   metrics, calibration, inference, visualization)
├── tests/                      # pytest suite (105+ tests, no real/fabricated fingerprint images)
├── configs/
│   └── config.yaml             # single source of truth for every hyperparameter/path
├── web/
│   ├── backend/                # FastAPI: main.py, capture.py, pairing_sessions.py, uploads.py,
│   │                           #   inference_service.py
│   ├── frontend/               # index.html, collect.html, collect-mobile.html, about.html,
│   │                           #   app.js, collect.js, collect-mobile.js, capture-guide.js,
│   │                           #   partials.js, styles.css
│   └── samples/                # bundled demo images (ships empty by design — see its README)
├── data/                        # gitignored — raw/, raw_staging/, processed/
├── outputs/                     # gitignored — checkpoints/, metrics/, plots/, logs/
├── liveness_train.py            # CLI: train
├── liveness_eval.py             # CLI: calibrate + evaluate + plots
├── liveness_infer.py            # CLI: single-image inference
├── webcam_demo.py               # CLI: real-time webcam demo (Part F bonus)
├── capture_dataset.py           # CLI: native webcam dataset capture
├── capture_utils.py             # shared naming/save logic (CLI + web capture both use this)
├── verify_dataset.py            # CLI: pre-training dataset quality gate
├── requirements.txt             # core ML pipeline dependencies
├── requirements-web.txt         # adds FastAPI/uvicorn/qrcode on top of requirements.txt
└── render.yaml                  # Render Blueprint for the web deployment
```

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Thiru7869/Fingerprint-Liveness-Detection.git
cd Fingerprint-Liveness-Detection
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

## Local Setup

Run the test suite to confirm everything is working:

```bash
pytest tests/ -q
```

Run the CLI pipeline end to end once you have a real dataset (see below):

```bash
python liveness_train.py --config configs/config.yaml
python liveness_eval.py --config configs/config.yaml
python liveness_infer.py --config configs/config.yaml --image path/to/image.jpg
python webcam_demo.py --config configs/config.yaml    # optional, Part F bonus
```

To also run the web interface locally:

```bash
pip install -r requirements-web.txt
uvicorn web.backend.main:app --reload --port 8000
```

Then open `http://localhost:8000` (prediction demo), `http://localhost:8000/collect.html`
(dataset capture), or `http://localhost:8000/about.html`.

## Dataset Collection

**No synthetic, downloaded, or AI-generated fingerprint images are used anywhere in this project.**
Real images only, captured by you.

Three ways to collect LIVE/SPOOF images, in increasing order of convenience:

1. **`/collect.html` (recommended)** — open it on whatever device you want to capture with. It
   defaults to that device's own camera; an optional "Capture with Phone" tab generates a QR code
   that hands the capture session to your phone if you'd rather use its camera. Requires
   `requirements-web.txt` and a running server (see [Local Setup](#local-setup)); the QR hand-off
   specifically requires a public HTTPS URL (`PUBLIC_BASE_URL` env var, or Render's own
   `RENDER_EXTERNAL_URL` when deployed) — local-device capture works with no extra setup.
2. **`capture_dataset.py` (CLI)** — a native OpenCV webcam tool with the same auto-resolution and
   focus-property reporting, no browser required:
   ```bash
   python capture_dataset.py --output-dir data/raw_staging/live --prefix live --count 40
   python capture_dataset.py --output-dir data/raw_staging/spoof --prefix spoof_print --count 20
   python capture_dataset.py --output-dir data/raw_staging/spoof --prefix spoof_screen --count 20
   ```
3. **Manual** — a phone camera photo, transferred over yourself, following the naming convention below.

**Targets:** 40 LIVE, 20 `spoof_print_*`, 20 `spoof_screen_*` (30/30 total is the assignment's hard
floor if 40/40 isn't achievable). Filenames must be `live_NNN.jpg`, `spoof_print_NNN.jpg`, or
`spoof_screen_NNN.jpg` — `src/dataset.py` enforces the `spoof_print`/`spoof_screen` prefix rule.

**Verify before training:**

```bash
python verify_dataset.py --config configs/config.yaml
```

Checks folder structure, minimum/target counts, naming, blur, near-duplicates, resolution, and class
balance. Use `--raw-dir data/raw_staging` to verify a staging copy before it ever touches `data/raw/`.

## Training

```bash
python liveness_train.py --config configs/config.yaml
```

MobileNetV3-Small, ImageNet-pretrained, fully fine-tuned, minimum 20 epochs, Adam at a fixed
`lr=0.001` (per the assignment's own requirement) — plus light weight decay, label smoothing, an
automatic class-weight safety net for an off-balance real collection, and train-only augmentation
chosen to preserve the ridge/print-dot/screen-moiré texture cues the model needs. All hyperparameters
live in `configs/config.yaml`, not hardcoded. Writes `outputs/checkpoints/liveness_model.pth` and
mirrors it to the repo root as `liveness_model.pth`.

## Evaluation

```bash
python liveness_eval.py --config configs/config.yaml
```

Calibrates the threshold on the **validation** split only (sweeping 0.00–1.00 in 0.01 steps, selecting
the point where BPCER ≤ 3%), writes the calibrated threshold back into `configs/config.yaml`, then
scores the held-out **test** split once at that threshold. Reports APCER, BPCER, EER, AUC, mean
inference latency, a per-attack-type APCER breakdown, and bootstrap 95% confidence intervals to
`outputs/metrics/metrics.json`, and generates `score_distribution.png`, `apcer_bpcer_curve.png`,
`roc_curve.png`, `det_curve.png`, and `confusion_matrix.png` under `outputs/plots/` (the first two
also mirrored to the repo root as deliverables).

## Web Interface

A FastAPI backend (`web/backend/main.py`) serves both the JSON API and the static frontend as one
deployable service — no separate frontend host required. Every prediction goes through
`src.inference.predict_image()`; no inference logic is duplicated in the web layer.

| Page | Purpose |
|---|---|
| `/index.html` | Prediction demo — upload a file, use this device's webcam, or try a bundled sample |
| `/collect.html` | Dataset capture — device-native by default, optional QR phone hand-off, live dataset-progress tracking |
| `/collect-mobile.html` | Opened via the QR code — phone-side capture for a paired desktop session |
| `/about.html` | Project overview, architecture, dataset strategy, security notes |

Key API routes: `GET /api/health`, `POST /api/predict`, `GET /api/samples`, `POST /api/collect/local`,
`POST /api/collect/sessions`, `GET /api/collect/sessions/{id}/status`,
`POST /api/collect/sessions/{id}/upload`, `GET /api/collect/progress`.

## Deployment

**Recommended: [Render](https://render.com).** It supports a FastAPI service, static asset serving,
and one-click deploy from GitHub with a free tier that's generous enough for a portfolio/demo project
— and this repo already ships a working `render.yaml` Blueprint for it.

1. Push this repository to GitHub.
2. On Render, **New → Blueprint**, point it at this repo. `render.yaml` configures the service
   automatically (build: `pip install -r requirements-web.txt`; start:
   `uvicorn web.backend.main:app --host 0.0.0.0 --port $PORT --workers 1`; health check: `/api/health`).
3. Render automatically provides `RENDER_EXTERNAL_URL`, which the QR phone-handoff feature uses —
   no manual configuration needed for that to work once deployed.
4. `outputs/checkpoints/liveness_model.pth` must exist in the deployed repo for predictions to
   work — train and evaluate locally on real data first, then commit it with
   `git add -f outputs/checkpoints/liveness_model.pth` (it's git-ignored by default since `outputs/`
   is normally a regenerable local artifact).

**If you instead create the service via "New → Web Service" (not Blueprint):** Render does **not**
read `render.yaml` for a plain Web Service — it auto-detects generic Python defaults
(`pip install -r requirements.txt` and `uvicorn app:app`), neither of which matches this project's
layout. Set these two fields manually under the service's **Settings** tab:
- **Build Command:** `pip install -r requirements-web.txt`
- **Start Command:** `uvicorn web.backend.main:app --host 0.0.0.0 --port $PORT --workers 1`

**Free-tier caveats (documented honestly):** the free instance has a limited RAM budget (PyTorch +
torchvision's footprint is non-trivial for CPU-only free tiers) and spins down after inactivity, so
the first request after idling will be slow (cold start).

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ConfigError: Config file not found` | Run scripts from the repo root, or pass `--config path/to/config.yaml` |
| `liveness_infer.py` raises "No calibrated threshold is available" | Run `liveness_eval.py` at least once first — the threshold is never defaulted to 0.5 |
| `verify_dataset.py` reports "Placeholder file still present" | Delete any file with "placeholder" in its name before proceeding — real captures should never be named that |
| Webcam won't open (`capture_dataset.py`) | Check no other app is using the camera; try `--camera-index 1` if you have multiple cameras |
| `/collect.html`'s "Capture with Phone" returns a 503 | No public URL is configured — set `PUBLIC_BASE_URL`, or use the deployed Render URL instead of localhost |
| Web app shows "Model Not Ready" | No trained checkpoint or calibrated threshold exists yet — run `liveness_train.py` then `liveness_eval.py` |
| `pip install` fails on `matplotlib` | `requirements.txt` pins `matplotlib==3.8.4` for a specific compatibility reason (see the comment in that file) — don't override it |

## Future Improvements

- 3D-mold and latex-finger presentation attacks aren't covered by this dataset's two attack types
  (printed photo, screen replay).
- The dataset is single/few-subject by construction — no claim of cross-subject or demographic
  generalization is made.
- Phone/webcam contactless capture differs from contact-scanner fingerprint hardware used in
  production biometric systems.
- A larger, multi-subject dataset and a non-demo deployment target would be the natural next steps
  beyond this assessment's scope.

## License

[MIT](LICENSE)

## Credits

Built for the YellowSense Technologies Technical Assessment (Assignment 3), with the ML pipeline,
data-collection tooling, and web layer developed collaboratively with Claude Code.
