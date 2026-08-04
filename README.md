# Fingerprint Liveness Detection (PAD Module)

[![Tests](https://img.shields.io/badge/tests-185%20passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A **Presentation Attack Detection (PAD)** module for fingerprint liveness. It classifies a captured
fingerprint image as **LIVE** or **SPOOF** — a printed-photo or screen-replay attack — *before* the
image reaches biometric matching. Built for the YellowSense Technologies Technical Assessment
(Assignment 3 — FP-02 Basic Liveness), then extended into a full production web application.

The repository covers the whole lifecycle: dataset capture tooling, automated dataset verification,
transfer-learning training, threshold calibration, evaluation, CLI inference, a real-time webcam demo,
and a FastAPI web app with analytics, authentication and a documentation site.

---

## Live Demo

| Service | URL |
|---------|-----|
| Web Application | https://fingerprint-liveness-detection-b4wv.onrender.com |

The deployed application includes:

- Prediction demo
- Live webcam detection
- Dataset collection
- Analytics dashboard
- Knowledge Center
- Authentication

## Table of Contents

- [Features](#features) · [Screenshots](#screenshots) · [Architecture](#architecture)
- [Technology Stack](#technology-stack) · [Project Structure](#project-structure)
- [Installation](#installation) · [Local Setup](#local-setup)
- [Dataset Collection](#dataset-collection) · [Training](#training) · [Evaluation](#evaluation)
- [Web Application](#web-application) · [API Overview](#api-overview)
- [Authentication](#authentication) · [Database](#database) · [Analytics](#analytics)
- [Environment Variables](#environment-variables) · [Deployment](#deployment)
- [Testing](#testing) · [Performance](#performance) · [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap) · [License](#license) · [Credits](#credits)

---

## Features

**Machine learning**
- MobileNetV3-Small, ImageNet-pretrained, **fully fine-tuned** (not a frozen-feature linear probe)
- **Calibrated threshold, never 0.5** — swept 0.00–1.00 on a held-out validation split, fixed where BPCER ≤ 3%
- APCER, BPCER, EER, AUC, per-attack-type breakdown, and **bootstrap 95% confidence intervals**
- Stratified 70/15/15 split by class *and* attack sub-type, persisted to a manifest for reproducibility
- Inference refuses to run without a calibrated threshold rather than silently defaulting

**Data collection**
- Device-native browser capture (laptop webcam or phone camera — whichever the page is opened on)
- Optional **QR phone hand-off**: scan, capture on your phone, result syncs back to the desktop session
- Native OpenCV CLI capture tool with automatic resolution negotiation
- Automated verification gate: blur, near-duplicates, resolution, naming, class balance, contamination

**Web application**
- Prediction demo (upload · webcam · samples), analytics dashboard, 9-page Knowledge Center
- Google OAuth sign-in with **WebAuthn step-up** (Windows Hello / Touch ID / Face ID)
- Light/dark theme with no flash-of-wrong-theme, persisted across sessions
- Zero external frontend dependencies — no CDN, no bundler, no build step

**Engineering**
- **185 tests**, none requiring credentials, network access, or a real database
- ~1s cold start (down from ~38s) via lazy model loading and background warm-up
- Runs completely without credentials — database, auth and analytics all degrade honestly

---

## Screenshots

> Not committed to the repo. Run locally (see [Local Setup](#local-setup)) and visit:

| Page | What you'll see |
|---|---|
| `/index.html` | Hero, feature cards, prediction demo (upload / webcam / samples) |
| `/collect.html` | Dataset progress, device-native capture with live quality guide, QR hand-off |
| `/dashboard.html` | Trend chart, verdict donut, confidence bands, recent detections, CSV export |
| `/learn/index.html` | Knowledge Center — 9 documentation pages with diagrams |
| `/about.html` | Architecture, dataset strategy, security posture |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  Data collection (pre-pipeline)                                  │
│  capture_dataset.py (CLI)   /collect + QR hand-off (browser)     │
│  verify_dataset.py — quality gate before anything trains         │
└────────────────────────────┬─────────────────────────────────────┘
                             │  data/raw/{live,spoof}/
┌────────────────────────────▼─────────────────────────────────────┐
│  src/ — ML pipeline (one implementation per concern)             │
│  config · constants · dataset · transforms · model · engine      │
│  metrics · calibration · inference · visualization               │
└────────────────────────────┬─────────────────────────────────────┘
                             │  outputs/checkpoints/liveness_model.pth
              ┌──────────────┴──────────────┐
┌─────────────▼─────────────┐  ┌────────────▼─────────────────────┐
│  CLI entry points         │  │  web/ — FastAPI                  │
│  train · eval · infer     │  │  predict · collect · analytics   │
│  webcam_demo              │  │  auth · static frontend          │
└───────────────────────────┘  └──────────────────────────────────┘
```

**Single-implementation rule.** Every consumer of "how an image becomes a decision" — CLI, webcam
demo, calibration, evaluation, web backend — calls the same `src/inference.py` functions. Metrics
(APCER/BPCER/EER/AUC) exist once in `src/metrics.py`. The web layer adds no ML logic.

---

## Technology Stack

| Layer | Technology |
|---|---|
| ML | PyTorch · torchvision · MobileNetV3-Small |
| Data | NumPy · Pillow · OpenCV · scikit-learn |
| Plotting | Matplotlib (CLI) · hand-rolled inline SVG (web) |
| Backend | FastAPI · Uvicorn · Pydantic |
| Database | MongoDB Atlas (pymongo) — optional |
| Auth | Google OAuth 2.0 · WebAuthn · HMAC-signed cookies |
| Frontend | Vanilla JS · HTML · CSS (no framework, no bundler, no CDN) |
| Config | PyYAML · environment variables |
| Testing | pytest |
| Deployment | Render (API) · Vercel (frontend) |

---

## Project Structure

```
├── src/                      # ML pipeline
│   ├── constants.py          # torch-free shared constants (keeps web cold start fast)
│   ├── config.py             # typed, validated config loader
│   ├── dataset.py            # discovery, stratified split, manifest, DataLoaders
│   ├── transforms.py         # preprocessing + train-only augmentation
│   ├── model.py              # backbone construction + checkpoint I/O
│   ├── engine.py             # training loop
│   ├── metrics.py            # APCER/BPCER/EER/AUC — single implementation
│   ├── calibration.py        # threshold sweep and selection
│   ├── inference.py          # single-image scoring and decision
│   └── visualization.py      # evaluation plots
├── web/
│   ├── backend/
│   │   ├── main.py           # FastAPI app, prediction routes
│   │   ├── capture.py        # dataset capture + QR pairing
│   │   ├── analytics.py      # dashboard API
│   │   ├── auth/             # sessions · google_oauth · webauthn · router
│   │   ├── db/               # client · models · indexes · repositories · demo_data
│   │   ├── config.py         # CORS + public-origin resolution
│   │   ├── uploads.py        # shared upload validation
│   │   └── inference_service.py  # lazy model loading
│   ├── frontend/             # static pages, learn/ docs, JS modules, styles.css
│   └── samples/              # bundled demo images (ships empty by design)
├── tools/                    # generate_learn_pages.py · generate_seo.py
├── tests/                    # 185 tests
├── configs/config.yaml       # single source of truth for hyperparameters
├── liveness_train.py · liveness_eval.py · liveness_infer.py · webcam_demo.py
├── capture_dataset.py · capture_utils.py · verify_dataset.py
├── requirements.txt · requirements-web.txt
├── render.yaml · vercel.json · .env.example
└── data/ · outputs/          # git-ignored
```

---

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Thiru7869/Fingerprint-Liveness-Detection-.git
cd Fingerprint-Liveness-Detection-
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements-web.txt   # includes requirements.txt
```

## Local Setup

```bash
pytest tests/ -q                                    # 185 tests
uvicorn web.backend.main:app --reload --port 8000   # then open http://localhost:8000
```

No configuration is required. The site serves immediately, analytics shows labelled demo data, and
sign-in reports that it isn't configured.

---

## Dataset Collection

> **No synthetic, downloaded, or AI-generated fingerprint images are used anywhere.** Real captures only.

**Targets:** 40 LIVE · 20 `spoof_print_*` · 20 `spoof_screen_*` (30/30 is the assignment floor).
Filenames must use the `live_`, `spoof_print_` or `spoof_screen_` prefix — the pipeline enforces it.

**Three ways to collect:**

1. **Browser** (recommended) — open `/collect.html` on any device; it uses that device's camera by
   default, with an optional QR hand-off to a phone.
2. **CLI**
   ```bash
   python capture_dataset.py --output-dir data/raw_staging/live  --prefix live         --count 40
   python capture_dataset.py --output-dir data/raw_staging/spoof --prefix spoof_print  --count 20
   python capture_dataset.py --output-dir data/raw_staging/spoof --prefix spoof_screen --count 20
   ```
3. **Manual** — phone photos transferred over, following the naming convention.

**Verify before training:**
```bash
python verify_dataset.py --raw-dir data/raw_staging   # check staging first
python verify_dataset.py --config configs/config.yaml # then the real dataset
```
Checks structure, counts, naming, blur, near-duplicates, resolution, balance and placeholder
contamination. Exit code 0 means training can proceed.

---

## Training

```bash
python liveness_train.py --config configs/config.yaml
```

MobileNetV3-Small, minimum 20 epochs, Adam at `lr=0.001` (fixed by the assignment), plus weight decay,
label smoothing, an automatic class-weight safety net, and texture-preserving augmentation. Writes
`outputs/checkpoints/liveness_model.pth`.

## Evaluation

```bash
python liveness_eval.py --config configs/config.yaml
```

Calibrates on **validation only**, writes the threshold back to `configs/config.yaml`, then scores the
held-out test split once. Produces `outputs/metrics/metrics.json` plus `score_distribution.png`,
`apcer_bpcer_curve.png`, `roc_curve.png`, `det_curve.png` and `confusion_matrix.png`.

```bash
python liveness_infer.py --config configs/config.yaml --image path/to/image.jpg
python webcam_demo.py --config configs/config.yaml    # Part F bonus
```

---

## Web Application

| Route | Purpose |
|---|---|
| `/index.html` | Prediction demo — upload, webcam, or bundled sample |
| `/collect.html` | Dataset capture, progress tracking, QR phone hand-off |
| `/collect-mobile.html` | Phone-side capture (opened via QR; `noindex`) |
| `/dashboard.html` | Analytics — trends, verdict split, confidence bands, CSV export |
| `/learn/index.html` | Knowledge Center — 9 documentation pages |
| `/about.html` | Architecture, dataset strategy, security posture |

Regenerate the generated pages after editing their sources:
```bash
python tools/generate_learn_pages.py
SITE_URL=https://your-domain python tools/generate_seo.py
```

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Model state (`idle`/`loading`/`ready`/`error`) + deployment config |
| `POST` | `/api/warmup` | Block until the model is loaded — post-deploy ping / keep-alive |
| `POST` | `/api/predict` | Score an uploaded image |
| `GET` | `/api/samples` | List bundled samples |
| `POST` | `/api/collect/local` | Save a capture from this device |
| `GET` | `/api/collect/progress` | Dataset counts vs targets |
| `POST` | `/api/collect/sessions` | Create a QR pairing session |
| `GET` | `/api/collect/sessions/{session_id}/status` | Poll for a phone upload |
| `POST` | `/api/collect/sessions/{session_id}/upload` | Phone-side upload |
| `GET` | `/api/analytics/{status,summary,trend,attacks,recent}` | Dashboard data |
| `GET` | `/api/auth/status` · `/login` · `/google/callback` | Sign-in |
| `POST` | `/api/auth/logout` · `/webauthn/*` | Session and step-up |

---

## Authentication

Google OAuth 2.0 → **WebAuthn step-up**. Anonymous browsing is fully supported; sign-in is additive.

- **Sessions** are stateless HMAC-signed cookies (httpOnly, SameSite=Lax) — they survive Render's idle
  spin-down and work with no database
- **OAuth** uses the Authorization Code flow with single-use CSRF `state`; the ID token is verified
  server-side via Google's tokeninfo endpoint with `aud` checked against our client id
- **WebAuthn** uses `authenticatorAttachment: platform` + `userVerification: required`, which is what
  makes the device actually demand Hello/Touch ID/Face ID. Challenges are single-use and bound to the
  issuing user; non-advancing sign counters are rejected as cloned-authenticator signals
- **Fallback**: devices without a platform authenticator keep their session — they just skip step-up

> **No biometric data is ever transmitted or stored.** The authenticator verifies the user on-device
> and returns only a public key and an opaque credential id. Asserted by test, not just documented.
>
> **Signature verification is incomplete and reports itself as such.** Full verification needs
> COSE/CBOR (`py_webauthn`). Without it, responses return `fully_verified: false` rather than implying
> a check that didn't happen.

## Database

MongoDB Atlas, optional. Collections: `users`, `webauthn_credentials`, `detections`, `audit_logs`,
`analytics_daily`. Indexes (including a 90-day TTL on audit logs) are created automatically on first
connect — no manual setup. Without `MONGODB_URI` the app runs in demo mode and persists nothing.

> **No captured image is ever stored** — detections hold model output and metadata only. The schema
> has no field capable of holding image data, and a test asserts it.

## Analytics

Trend chart, verdict split, confidence bands, recent detections, CSV export, 7/30/90-day windows.
Charts are hand-rolled inline SVG — no Chart.js or D3 — so they inherit theme variables and switch
light/dark for free.

Every response carries `is_demo`. Without a database the dashboard shows a persistent banner saying
the figures are illustrative. **The attack-type breakdown stays demo-flagged even with a live
database**, because the model outputs LIVE/SPOOF, not *which* spoof — deriving a print/screen split
from that would be fabrication.

---

## Environment Variables

Copy `.env.example` to `.env`. **Nothing is required to run.**

| Variable | Required | Unlocks |
|---|---|---|
| `MONGODB_URI` | No | Real persistence — analytics, history, accounts |
| `MONGODB_DB` | No | Database name (default `fingerprint_pad`) |
| `GOOGLE_CLIENT_ID` / `_SECRET` | No | Google sign-in |
| `SESSION_SECRET` | **In production** | Sessions surviving restarts — without it, every deploy logs everyone out |
| `WEBAUTHN_RP_ID` / `_ORIGIN` / `_RP_NAME` | For step-up | Domain binding (RP_ID has no scheme or port) |
| `PUBLIC_BASE_URL` | For QR | API origin the phone is sent to (Render sets `RENDER_EXTERNAL_URL` automatically) |
| `CORS_ALLOW_ORIGINS` | For split deploy | Comma-separated frontend origins |

---

## Deployment

**Backend → Render.** Use **New → Blueprint** and `render.yaml` configures everything. If you create a
plain **Web Service** instead, Render does *not* read `render.yaml` — set these manually under Settings:

- **Build Command:** `pip install -r requirements-web.txt`
- **Start Command:** `uvicorn web.backend.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health Check Path:** `/api/health`
- **Environment:** `PYTHON_VERSION=3.11.9`

The trained checkpoint must be committed for predictions to work (`outputs/` is git-ignored):
```bash
git add -f outputs/checkpoints/liveness_model.pth configs/config.yaml
```

**Frontend → Vercel.** `vercel.json` sets `outputDirectory` to `web/frontend` with security headers
and caching. For the split deployment you must set, on the backend:
```
CORS_ALLOW_ORIGINS=https://your-app.vercel.app
PUBLIC_BASE_URL=https://your-api.onrender.com
```
and tell the frontend where the API lives, via `<meta name="pad-api-base" content="https://your-api.onrender.com">`
or `window.PAD_API_BASE`. Then regenerate SEO files with the real domain:
```bash
SITE_URL=https://your-app.vercel.app python tools/generate_seo.py
```

**Free-tier caveats.** Render's free instance spins down when idle; the first request after that pays
a cold start. `POST /api/warmup` exists as a keep-alive/post-deploy target. PyTorch's memory footprint
is non-trivial for a 512MB instance.

---

## Testing

```bash
pytest tests/ -q                    # 185 tests
pytest tests/test_analytics.py -q   # database layer + analytics API
pytest tests/test_auth.py -q        # sessions, OAuth, WebAuthn
```

No test requires credentials, network access, or a real MongoDB. Notable invariants under test:
cold start doesn't import torch · `/api/health` never blocks on the model · forged/expired sessions
rejected · OAuth state and WebAuthn challenges are single-use and user-bound · cloned-authenticator
detection · concurrent captures never overwrite · no schema field can hold image or biometric data.

## Performance

| Metric | Before | After |
|---|---|---|
| App import | 37.7s | **~1.0s** |
| `/api/health` (cold) | blocked ~38s | **81ms** |
| Static page (model unloaded) | blocked | **279ms** |

Achieved by deferring `torch`/`torchvision` imports out of module scope and warming the model on a
background thread. Frontend is ~30KB gzipped with zero raster images.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uvicorn: command not found` on Render | Build Command must be `requirements-web.txt`, not `requirements.txt` |
| `Could not import module "app"` | Start Command must be `uvicorn web.backend.main:app`, not `app:app` |
| "Model Not Ready" / `/api/predict` 503 | Train and evaluate, then `git add -f outputs/checkpoints/liveness_model.pth` |
| `liveness_infer.py`: "No calibrated threshold" | Run `liveness_eval.py` once — the threshold is never defaulted to 0.5 |
| "Capture with Phone" returns 503 | Set `PUBLIC_BASE_URL`, or use the deployed URL — localhost is unreachable from a phone |
| Dashboard shows "Demo data" | Expected without `MONGODB_URI` |
| CORS errors after split deploy | Set `CORS_ALLOW_ORIGINS` on the backend — a wildcard can't be used with credentials |
| `verify_dataset.py`: "Placeholder file still present" | Delete any file with "placeholder" in its name |
| Webcam won't open | Check no other app holds the camera; try `--camera-index 1` |

---

## Roadmap

- Complete WebAuthn signature verification with `py_webauthn`
- Labelled feedback loop so attack-type breakdown can use real data
- Larger, multi-subject dataset; 3D-mould and latex attack types
- Model versioning and A/B evaluation; drift alerting on confidence distribution
- On-device inference via ONNX / TensorFlow.js

## Known Limitations

Two attack types only (printed photo, screen replay). Single/few-subject dataset — no claim of
cross-subject or demographic generalisation. Contactless capture differs from contact-scanner
hardware. **Demonstrative of methodology; not a certified biometric component.**

## License

[MIT](LICENSE)

## Credits

Built for the YellowSense Technologies Technical Assessment (Assignment 3). ML pipeline,
data-collection tooling and web application developed collaboratively with Claude Code.
Engineered by [P Thirumala Narasimha](https://personal-portfolio-three-sand-92.vercel.app/).
