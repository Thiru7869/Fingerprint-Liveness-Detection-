# REQUIREMENTS.md

## Fingerprint Liveness Detection (PAD Module) — Requirements Specification

---

### 1. Purpose

This document specifies the functional and non-functional requirements for the PAD module defined in `PROJECT_PLAN.md`. It is the contract implementation must satisfy — every requirement here maps to a testable, observable outcome.

### 2. Scope

Covers requirements for data handling, model behavior, calibration, evaluation, reproducibility, configuration, outputs, and documentation. Does not cover requirements for systems outside this repository (e.g., the upstream SDK that will eventually call this module).

---

### 3. Functional Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| FR-1 | The system shall load images from `data/raw/live/` and `data/raw/spoof/` and assign labels LIVE=0, SPOOF=1. | Assignment Part A |
| FR-2 | The system shall resize all images to 224×224 pixels before model input. | Assignment Part A |
| FR-3 | The system shall split data into 70% train / 15% validation / 15% test, stratified by class, using a fixed random seed. | Assignment Part A |
| FR-4 | The system shall train a binary classifier using transfer learning on a pretrained CNN backbone (MobileNetV3-Small selected — see `MODEL_SELECTION.md`). | Assignment Part B |
| FR-5 | The system shall replace the backbone's classification head with a 2-class output layer. | Assignment Part B |
| FR-6 | The system shall train for a minimum of 20 epochs using the Adam optimizer at learning rate 0.001. | Assignment Part B |
| FR-7 | The system shall save trained weights to `liveness_model.pth`. | Assignment Part B |
| FR-8 | The system shall produce a liveness score in `[0.0, 1.0]` for each image, where a higher score indicates higher confidence the sample is LIVE. | Assignment Part C |
| FR-9 | The system shall sweep candidate thresholds from 0.00 to 1.00 in steps of 0.01 and compute APCER and BPCER at each threshold on the validation set. | Assignment Part C |
| FR-10 | The system shall select the operating threshold as the value that yields BPCER ≤ 3%, choosing the highest such threshold (i.e., closest to exactly 3% from below), and shall report the corresponding APCER. | Assignment Part C |
| FR-11 | The system shall compute and report the Equal Error Rate (EER): the threshold (and rate) at which APCER and BPCER are equal or cross. | Assignment Part C |
| FR-12 | The system shall evaluate the calibrated threshold on the held-out test set and report APCER, BPCER, and EER. | Assignment Part D |
| FR-13 | The system shall measure and report mean single-image CPU inference time. | Assignment Part D |
| FR-14 | The system shall generate an overlaid histogram of LIVE (green) vs. SPOOF (red) scores with the calibrated threshold marked as a vertical dashed line, saved as `score_distribution.png`. | Assignment Part E |
| FR-15 | The system shall generate an APCER (Y-axis) vs. BPCER (X-axis) tradeoff curve across the threshold sweep, saved as `apcer_bpcer_curve.png`. | Assignment Part E |
| FR-16 | The system shall generate a supplementary ROC curve, DET curve, and confusion matrix at the calibrated threshold. | Project scope (Section 2) |
| FR-17 | The system shall expose a CLI inference entry point (`liveness_infer.py`) that accepts an image path and returns a LIVE/SPOOF label plus confidence score. | Assignment Deliverables |
| FR-18 | The system shall optionally support real-time webcam inference, overlaying LIVE ✅ / SPOOF ❌ and confidence on the video feed. | Assignment Part F (bonus) |

---

### 4. Non-Functional Requirements

| ID | Requirement | Rationale |
|----|-------------|-----------|
| NFR-1 | Single-image inference on CPU shall complete in under 500 ms. | Assignment Part D target |
| NFR-2 | All randomized operations (data split, weight init where applicable, augmentation) shall be seeded for reproducibility. | `PROJECT_PLAN.md` Engineering Principle 1 |
| NFR-3 | The full pipeline (train → calibrate → evaluate) shall be re-runnable end-to-end from a single config file without code edits. | Config-driven principle |
| NFR-4 | Code shall be organized into single-responsibility modules under `src/`, each independently testable. | `SYSTEM_ARCHITECTURE.md` |
| NFR-5 | No component shall require GPU, container orchestration, or network services to run. | Project scope constraint |
| NFR-6 | All metric computations (APCER, BPCER, EER) shall be implemented once in `src/metrics.py` and reused by calibration, evaluation, and reporting — never recomputed inline. | Avoid metric drift/duplication |

---

### 5. Software Requirements

| Component | Requirement |
|-----------|-------------|
| Language | Python 3.10+ |
| Deep learning framework | PyTorch ≥ 2.0, torchvision ≥ 0.15 (provides pretrained MobileNetV3-Small, EfficientNet-B0, ResNet-18) |
| Image handling | Pillow, OpenCV (OpenCV specifically for webcam capture in the bonus demo) |
| Numerical / data | NumPy (manifest and log tables are handled with the standard-library `csv`/`json` modules; pandas was evaluated and found unnecessary, so it is not a dependency) |
| Metrics / calibration | scikit-learn (`roc_curve`, confusion matrix utilities) |
| Plotting | Matplotlib |
| Config | PyYAML |
| Environment | `venv` or `conda`; dependencies pinned in `requirements.txt` |

### 6. Hardware Requirements

| Resource | Minimum | Notes |
|----------|---------|-------|
| CPU | Any modern x86_64/ARM64 CPU | Training and inference both validated on CPU; this is the binding latency constraint (NFR-1). |
| RAM | 4 GB free | Dataset and model are small (60–200 images, <10M parameter backbone). |
| GPU | None required | Optional CUDA GPU accelerates training only; inference latency target is CPU-measured regardless. |
| Camera | Phone camera (data collection), optional webcam (bonus demo) | No specialized fingerprint scanner required — this matches the assignment's contactless, phone-camera-based approach. |

---

### 7. Dataset Requirements

| ID | Requirement |
|----|-------------|
| DR-1 | Minimum 30 LIVE images and 30 SPOOF images (assignment floor). |
| DR-2 | LIVE images: phone-camera photographs of a real fingertip, varied in angle, lighting, and distance. |
| DR-3 | SPOOF images: (a) printed-photo attack — a printed A4 photo of a fingertip, re-photographed; (b) screen-replay attack — a fingertip photo displayed on a phone screen, re-photographed. Both attack types must be represented in the SPOOF set. |
| DR-4 | LivDet and any dataset requiring an access-request/agreement process are explicitly disallowed. |
| DR-5 | Images are organized under `data/raw/live/` and `data/raw/spoof/` prior to preprocessing. |
| DR-6 | Class balance is maintained close to 1:1 (LIVE:SPOOF) to avoid threshold calibration bias — see `DATASET_STRATEGY.md`. |

---

### 8. Reproducibility Requirements

| ID | Requirement |
|----|-------------|
| RR-1 | A single global seed (42) controls Python's `random`, NumPy, and PyTorch RNGs. |
| RR-2 | The train/val/test split is computed once from the seeded RNG and persisted (see `DATASET_STRATEGY.md`, split manifest) so re-running training does not reshuffle data. |
| RR-3 | All hyperparameters (epochs, learning rate, optimizer, batch size, image size) live in `configs/config.yaml`, not hardcoded in scripts. |
| RR-4 | The calibrated threshold, once computed, is written back into `configs/config.yaml` so inference and evaluation always reference the same value. |

---

### 9. Configuration Requirements

| ID | Requirement |
|----|-------------|
| CR-1 | One YAML config file (`configs/config.yaml`) is the single source of truth for: seed, data paths, image size, batch size, epochs, optimizer, learning rate, backbone name, device preference, checkpoint path, calibrated threshold, output paths. |
| CR-2 | All three entry-point scripts (`liveness_train.py`, `liveness_infer.py`, `liveness_eval.py`) accept `--config` (default `configs/config.yaml`) and read from it rather than accepting duplicate ad-hoc flags for the same values. |
| CR-3 | Only file paths and the input image (for inference) are accepted as command-line overrides beyond `--config`, to keep invocation simple. |

---

### 10. Output Requirements

| ID | Requirement |
|----|-------------|
| OR-1 | Trained weights: `outputs/checkpoints/liveness_model.pth`. |
| OR-2 | Plots: `outputs/plots/score_distribution.png`, `outputs/plots/apcer_bpcer_curve.png`, `outputs/plots/roc_curve.png`, `outputs/plots/det_curve.png`, `outputs/plots/confusion_matrix.png`. |
| OR-3 | Metrics: `outputs/metrics/metrics.json` containing APCER, BPCER, EER, threshold, and mean inference latency, keyed by split (validation/test). |
| OR-4 | Logs: plain-text or CSV per-epoch training log under `outputs/logs/`. |
| OR-5 | Deliverable copies of `liveness_model.pth`, `score_distribution.png`, and `apcer_bpcer_curve.png` are also placed at repository root to match the assignment's flat deliverable naming. |

---

### 11. Documentation Requirements

| ID | Requirement |
|----|-------------|
| DOC-1 | `report.pdf` answers all 7 assignment report questions using actual numbers from `metrics.json` — no placeholder values. |
| DOC-2 | Every planning document (this set of 7 files) remains internally consistent in terminology, module names, and metric definitions. |
| DOC-3 | `PROJECT_STRUCTURE.md` documents the purpose of every directory and file; no file exists without a documented purpose. |

---

### 12. Assumptions

- The assessment environment has no GPU guaranteed; all latency and epoch-count requirements are validated against CPU execution.
- "Real-time" in the bonus webcam demo means interactive frame rates on CPU (best-effort), not a hard latency SLA — the 500 ms budget applies specifically to the single-image inference path (FR-13/NFR-1).
- The self-collected dataset (Option A) is used; SOCOFing (Option B) is not required and is not part of the default pipeline (see `DATASET_STRATEGY.md`).

### 13. Limitations

- With ~30–60 images per class, validation and test splits are small (as few as 4–9 images per split per class); reported APCER/BPCER/EER carry wide confidence intervals. This is a known, accepted limitation of an assessment-scale dataset and is explicitly discussed in the report (report question 7).
- The self-collected dataset covers two attack types (printed photo, screen replay); it does not cover 3D mold or latex-finger presentation attacks, which is disclosed as a model limitation.
- Phone-camera contactless capture differs from contact-scanner fingerprint sensors used in production biometric hardware; findings are demonstrative of PAD methodology, not directly production-validated.

---

### 14. Interview Explanation

*"The requirements map one-to-one onto the assignment's parts A through F, plus a small set of non-functional requirements — reproducibility, CPU-only latency, and config-driven execution — that reflect how I'd want this to behave if it were a real SDK gate rather than a one-off script."*

### 15. Summary

Eighteen functional requirements trace directly to the assignment's six parts; six non-functional requirements enforce reproducibility, latency, and modularity. Dataset, config, and output requirements pin down exactly what artifacts implementation must produce and where, so no ambiguity remains before coding starts.
