# IMPLEMENTATION_ROADMAP.md

## Fingerprint Liveness Detection (PAD Module) — Implementation Roadmap

---

### 1. Purpose

This document breaks implementation into ordered, verifiable milestones. Each milestone has a single objective, a fixed set of modules, an expected output, and an explicit completion criterion — implementation can proceed milestone-by-milestone with no need to consult any other planning document mid-milestone.

### 2. Scope

Covers the build order for the entire repository, from environment setup through the final report. Does not restate *why* each design choice was made — see `MODEL_SELECTION.md`, `DATASET_STRATEGY.md`, `SYSTEM_ARCHITECTURE.md`, `PIPELINE_DESIGN.md` for rationale.

**Testing is delivered incrementally, not as a separate milestone.** `TESTING_STRATEGY.md` §4 specifies one unit-test file per `src/` module; each milestone below that introduces a new `src/` module is not considered complete until that module's corresponding test file (per `PROJECT_STRUCTURE.md` §3's `tests/` tree) passes: `test_config.py`/`test_utils.py` with M0, `test_transforms.py`/`test_dataset.py` with M2, `test_model.py` with M3, `test_engine.py` with M4, `test_metrics.py` with M5, `test_calibration.py` with M6, `test_visualization.py` with M7, `test_inference.py` with M8. There is no dedicated "testing milestone" — this mirrors the project's "no over-engineering" principle by keeping tests colocated with the module they verify rather than deferred to a final testing phase.

---

### 3. Milestone Overview

| # | Milestone | Depends On |
|---|-----------|-------------|
| M0 | Environment & Repository Scaffolding | — |
| M1 | Data Collection | M0 |
| M2 | Data Preparation Pipeline | M1 |
| M3 | Model Definition | M0 |
| M4 | Training Pipeline | M2, M3 |
| M5 | Metrics Library | M0 |
| M6 | Threshold Calibration | M4, M5 |
| M7 | Evaluation & Visualization | M6 |
| M8 | Inference Interface | M4 (build); M6 (meaningful run) |
| M9 | Bonus: Real-Time Webcam Demo | M8 |
| M10 | Report | M7, M8 |

---

### 4. M0 — Environment & Repository Scaffolding

- **Objective:** Establish the repository skeleton, config file, and dependency environment exactly as specified in `PROJECT_STRUCTURE.md`.
- **Modules involved:** `configs/config.yaml`, `requirements.txt`, `src/__init__.py`, `src/config.py`, `src/utils.py`.
- **Expected output:** A repository that imports cleanly (`import src`), a virtual environment with all `REQUIREMENTS.md` §5 packages installed, and a `config.yaml` populated with default values (seed=42, image_size=224, batch_size=8, epochs=20, lr=0.001, optimizer=adam, backbone=mobilenet_v3_small).
- **Completion criteria:**
  - [ ] `pip install -r requirements.txt` succeeds.
  - [ ] `src/config.py` loads `configs/config.yaml` into a typed object with no missing fields.
  - [ ] `src/utils.py`'s seeding function produces identical `torch.rand(3)` output across two separate process runs.

### 5. M1 — Data Collection

- **Objective:** Produce the raw LIVE and SPOOF image sets per `DATASET_STRATEGY.md`.
- **Modules involved:** none (manual capture process); output lands in `data/raw/`.
- **Expected output:** `data/raw/live/` with ≥30 (target 40) images; `data/raw/spoof/` with ≥30 (target 40, split ~1:1 between `spoof_print_*` and `spoof_screen_*` filenames).
- **Completion criteria:**
  - [ ] Live and spoof counts meet the assignment minimum (30/30).
  - [ ] Both spoof sub-types (printed-photo, screen-replay) are present.
  - [ ] Every file opens successfully as a valid image (manually spot-checked).

### 6. M2 — Data Preparation Pipeline

- **Objective:** Implement dataset discovery, stratified split, manifest persistence, preprocessing, and augmentation.
- **Modules involved:** `src/dataset.py`, `src/transforms.py`.
- **Expected output:** `data/processed/manifest.csv` and populated `data/processed/{train,val,test}/{live,spoof}/` directories; `Dataset`/`DataLoader` objects importable and iterable from `src/dataset.py`.
- **Completion criteria:**
  - [ ] Split ratios match 70/15/15 (±rounding) and are stratified by class and spoof sub-type (`DATASET_STRATEGY.md` §6).
  - [ ] Re-running the prep step with an existing `manifest.csv` does not reshuffle the split.
  - [ ] A batch pulled from the train `DataLoader` has shape `[batch_size, 3, 224, 224]` and labels in `{0, 1}`.
  - [ ] Validation/test loaders visibly bypass augmentation (verified by comparing a sample tensor against the base-transform-only output).

### 7. M3 — Model Definition

- **Objective:** Implement the MobileNetV3-Small backbone with a replaced 2-class head, plus save/load helpers.
- **Modules involved:** `src/model.py`.
- **Expected output:** `build_model()` returns an ImageNet-pretrained MobileNetV3-Small with a `Linear(*, 2)` head; `save_checkpoint()`/`load_checkpoint()` round-trip a model's `state_dict` plus metadata (backbone name, image size, class mapping).
- **Completion criteria:**
  - [ ] Forward pass on a `[1, 3, 224, 224]` tensor returns a `[1, 2]` logits tensor.
  - [ ] A saved-then-loaded checkpoint produces bit-identical output on the same input.

### 8. M4 — Training Pipeline

- **Objective:** Implement the full training loop and wire it into the `liveness_train.py` entry point.
- **Modules involved:** `src/engine.py`, `liveness_train.py`.
- **Expected output:** Running `python liveness_train.py --config configs/config.yaml` trains for ≥20 epochs, logs per-epoch train/val loss to `outputs/logs/`, and saves the best (lowest val-loss) checkpoint to `outputs/checkpoints/liveness_model.pth` (and root `liveness_model.pth`).
- **Completion criteria:**
  - [ ] Training runs to completion (≥20 epochs) without error on CPU.
  - [ ] Validation loss is logged every epoch and generally trends downward.
  - [ ] `liveness_model.pth` exists at both `outputs/checkpoints/` and repository root and loads successfully via `src/model.py`'s loader.

### 9. M5 — Metrics Library

- **Objective:** Implement APCER, BPCER, EER, and confusion-matrix computation as pure functions, independent of any model or dataset object.
- **Modules involved:** `src/metrics.py`.
- **Expected output:** `compute_apcer_bpcer(scores, labels, threshold)`, `sweep_thresholds(scores, labels, steps=0.01)`, `find_eer(sweep_results)`, `confusion_at_threshold(scores, labels, threshold)`.
- **Completion criteria:**
  - [ ] Unit-testable on synthetic score arrays (e.g., all-live scores of 1.0 and all-spoof scores of 0.0 yield APCER=0%, BPCER=0% at threshold 0.5).
  - [ ] `sweep_thresholds` returns exactly 101 threshold points (0.00 to 1.00 inclusive, step 0.01).
  - [ ] `find_eer` correctly identifies the crossing point on a synthetic monotonic sweep.

### 10. M6 — Threshold Calibration

- **Objective:** Score the validation set, sweep thresholds, locate the BPCER=3% operating point and the EER, and persist the calibrated threshold.
- **Modules involved:** `src/calibration.py`.
- **Expected output:** A calibration report (threshold, validation APCER at that threshold, EER rate and threshold) and an update to `configs/config.yaml`'s `calibration.threshold` field.
- **Completion criteria:**
  - [ ] The selected threshold satisfies `BPCER(t*) ≤ 0.03` and is the largest such `t` in the sweep.
  - [ ] The EER is reported as a distinct value/threshold from `t*` (unless they coincide by construction).
  - [ ] `configs/config.yaml` reflects the calibrated threshold after running calibration.

### 11. M7 — Evaluation & Visualization

- **Objective:** Evaluate the calibrated threshold on the test set and generate all required and supplementary plots.
- **Modules involved:** `src/visualization.py`, `liveness_eval.py`.
- **Expected output:** `outputs/metrics/metrics.json` (test APCER, BPCER, EER, mean latency) and `outputs/plots/{score_distribution,apcer_bpcer_curve,roc_curve,det_curve,confusion_matrix}.png`, with root-level copies of `score_distribution.png` and `apcer_bpcer_curve.png` per assignment deliverable naming.
- **Completion criteria:**
  - [ ] `python liveness_eval.py --config configs/config.yaml` runs end-to-end and produces all five plots plus `metrics.json`.
  - [ ] `score_distribution.png` shows green/red overlaid histograms with a dashed threshold line, matching `PIPELINE_DESIGN.md` §14.
  - [ ] `apcer_bpcer_curve.png` plots APCER (Y) vs. BPCER (X) with the operating point marked.
  - [ ] Reported mean CPU inference latency is under 500 ms per image.

### 12. M8 — Inference Interface

- **Objective:** Provide a single-image CLI inference entry point usable independently of training/evaluation.
- **Modules involved:** `src/inference.py`, `liveness_infer.py`.
- **Expected output:** `python liveness_infer.py --image path/to/image.jpg --config configs/config.yaml` prints `LIVE` or `SPOOF`, a confidence value, and elapsed inference time.
- **Dependency note:** M8's code depends only on M4 (a trained checkpoint) and can be implemented as soon as M4 completes. However, `liveness_infer.py` reads `calibration.threshold` from `configs/config.yaml`, which is `null` until M6 has run at least once (`PROJECT_STRUCTURE.md` §7). `liveness_infer.py` must raise an explicit error if `calibration.threshold` is still `null` rather than falling back to a default such as 0.5 — so M8 is *implementable* after M4 but only *demonstrable end-to-end* after M6.
- **Completion criteria:**
  - [ ] Runs correctly on a known LIVE test-set image and a known SPOOF test-set image, producing the expected label.
  - [ ] Elapsed time reported is under 500 ms on CPU.
  - [ ] Uses the calibrated threshold from `configs/config.yaml`, not a hardcoded value.
  - [ ] Raises an explicit, actionable error if `calibration.threshold` is `null` (i.e., M6 has not yet run).

### 13. M9 — Bonus: Real-Time Webcam Demo

- **Objective:** Provide a live webcam inference loop, overlaying LIVE ✅ / SPOOF ❌ and confidence per frame.
- **Modules involved:** `webcam_demo.py` (reuses `src/inference.py`).
- **Expected output:** An OpenCV window streaming webcam frames with an overlay text showing the current prediction and confidence, updated at interactive frame rates.
- **Completion criteria:**
  - [ ] Demo launches, opens the default webcam, and updates the overlay continuously.
  - [ ] Demo exits cleanly on a keypress (e.g., `q`) without leaving the camera device locked.

### 14. M10 — Report

- **Objective:** Produce `report.pdf` answering all 7 assignment report questions, using real numbers from `outputs/metrics/metrics.json`.
- **Modules involved:** `report/` (source Markdown/LaTeX + rendered PDF).
- **Expected output:** `report.pdf` at repository root (or `report/report.pdf`, copied to root).
- **Completion criteria:**
  - [ ] All 7 report questions are answered with specific, non-placeholder values pulled from `metrics.json`.
  - [ ] Report references the actual chosen backbone, threshold, APCER, BPCER, and EER — no values invented independently of the pipeline's output.

---

### 15. Roadmap Dependency Diagram

```mermaid
flowchart TD
    M0 --> M1 --> M2
    M0 --> M3
    M2 --> M4
    M3 --> M4
    M0 --> M5
    M4 --> M6
    M5 --> M6
    M6 --> M7
    M4 --> M8
    M6 -.->|meaningful run only| M8
    M8 --> M9
    M7 --> M10
    M8 --> M10
```

### 16. Interview Explanation

*"The roadmap follows the natural dependency order of an ML pipeline: scaffolding and data first, then a model that can be trained, then a metrics library built and tested independently of the model, then calibration, then evaluation, then the thin inference interface, then the bonus demo, then the report — which is written last because it can only be honest once real metrics exist."*

### 17. Summary

Ten milestones (M0–M10) carry the project from an empty repository to a fully evaluated, documented, and reported PAD system, with each milestone's completion criteria directly checkable against the requirements in `REQUIREMENTS.md`.
