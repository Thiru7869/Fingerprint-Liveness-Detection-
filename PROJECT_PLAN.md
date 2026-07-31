# PROJECT_PLAN.md

## Fingerprint Liveness Detection (PAD Module) — Project Plan

---

### 1. Purpose

This document defines the vision, scope, phases, and success criteria for the **Fingerprint Liveness Detection (Presentation Attack Detection)** project, built for the YellowSense Technologies Technical Assessment — **Assignment 3: FP-02, Basic Liveness**.

It is the top-level reference. Every other document (`REQUIREMENTS.md`, `SYSTEM_ARCHITECTURE.md`, `PIPELINE_DESIGN.md`, `MODEL_SELECTION.md`, `DATASET_STRATEGY.md`, `IMPLEMENTATION_ROADMAP.md`, `PROJECT_STRUCTURE.md`) implements a slice of the plan defined here. No decision in this document is provisional — implementation follows it as written.

---

### 2. Scope

**In scope:**
- A binary image classifier (LIVE vs SPOOF) trained via transfer learning on a CNN backbone.
- A reproducible data pipeline: collection → preprocessing → stratified split → augmentation.
- Threshold calibration driven by a fixed BPCER operating point (BPCER ≤ 3%).
- Full evaluation suite: APCER, BPCER, EER, ROC curve, DET curve, confusion matrix, inference latency.
- A CLI-based training script, inference script, and evaluation script.
- An optional real-time webcam demo (bonus).
- A written technical report answering the assignment's report questions.

**Out of scope (explicitly excluded):**
- Any deployment surface: REST/gRPC APIs, web frontends, authentication, user management.
- Any infrastructure: Docker Compose, Kubernetes, microservices, distributed training, cloud deployment.
- Any MLOps platform: experiment tracking servers, CI/CD pipelines, monitoring dashboards, model registries.
- Multi-modal biometrics, multi-attack-type classification (this module is binary LIVE/SPOOF only).
- Production-grade security hardening (this is a technical assessment, not a shipped security product).

This is a **standalone, script-driven ML research/assessment project**. Its structure should resemble a clean, well-organized ML repository a hiring engineer would recognize immediately — not an enterprise system.

---

### 3. Project Vision

Build a lightweight, CPU-deployable liveness classifier that plugs into a biometric authentication SDK as a **pre-matching security gate**: any fingerprint capture must pass this PAD check before it is allowed into the matching pipeline. The project demonstrates the full ML lifecycle — from raw data collection through calibrated decision-making — with the same rigor as a production biometric security component, scaled to an assessment-appropriate dataset size.

The deliverable is judged on three axes:
1. **Correctness** — the metrics (APCER, BPCER, EER) are computed correctly and match the assignment's formulas.
2. **Engineering quality** — modular, reproducible, readable code and documentation.
3. **Judgment** — the report questions (attack types, threshold philosophy, dataset limitations) are answered with genuine technical reasoning, not filler.

---

### 4. Objectives

| # | Objective | Success Signal |
|---|-----------|-----------------|
| O1 | Prepare a labeled LIVE/SPOOF dataset meeting the assignment's minimums | ≥30 live + ≥30 spoof images, organized under `data/raw/live/` and `data/raw/spoof/` |
| O2 | Train a binary CNN classifier via transfer learning | `liveness_model.pth` saved, training converges over ≥20 epochs |
| O3 | Calibrate a decision threshold using BPCER=3% as the fixed operating point | Threshold documented with corresponding APCER |
| O4 | Evaluate on a held-out test set | APCER, BPCER, EER, ROC, DET, confusion matrix all reported |
| O5 | Meet the CPU inference latency budget | < 500 ms per image on CPU |
| O6 | Produce a professional technical report | `report.pdf` answers all 7 report questions with justified reasoning |
| O7 | Ship clean, modular, reproducible code | Fixed seed, config-driven run, deterministic split |

---

### 5. Success Criteria

The project is considered complete when **all** of the following hold:

- [ ] `data/` contains the organized, resized (224×224) LIVE and SPOOF image sets with a documented 70/15/15 split.
- [ ] `liveness_train.py` reproducibly trains a MobileNetV3-Small-based classifier and writes `liveness_model.pth`.
- [ ] `liveness_eval.py` sweeps thresholds from 0.00 to 1.00 in 0.01 steps, locates the BPCER=3% operating point, reports APCER there, and separately reports the EER.
- [ ] `score_distribution.png` and `apcer_bpcer_curve.png` are generated and match the assignment's Part E spec.
- [ ] ROC curve, DET curve, and confusion matrix are generated as supplementary evaluation artifacts.
- [ ] `liveness_infer.py` classifies a single image path in under 500 ms on CPU and returns LIVE/SPOOF + confidence.
- [ ] `report.pdf` answers all 7 report questions defined in the assignment.
- [ ] The entire pipeline reruns deterministically given the same seed and raw data.

---

### 6. Engineering Principles

1. **Reproducibility over cleverness.** One fixed seed (42), one config file, deterministic splits. Anyone re-running the scripts gets the same numbers.
2. **Config-driven, not hardcoded.** Hyperparameters, paths, and the calibrated threshold live in `configs/config.yaml`, never inline in code.
3. **Small number of well-named modules.** Each file in `src/` has one responsibility (data, model, training loop, calibration, metrics, visualization, inference). No God-modules, no premature abstraction.
4. **Assignment-first, portfolio-second.** Every module exists because Assignment 3 requires it. Nothing is added purely to look impressive.
5. **Fail loudly on data assumptions.** If fewer than 30 images per class are found, or a split produces an empty class, the pipeline raises an explicit error rather than silently proceeding.
6. **Security semantics are explicit in code.** APCER/BPCER are named exactly that in code and docs — never abbreviated to generic "false positive/negative" language that would blur the security meaning.
7. **CPU-first design.** Since the target backbone (MobileNetV3-Small) and the 500 ms latency budget are both CPU-oriented, no part of the design assumes GPU availability; GPU is used opportunistically if present.

---

### 7. Development Phases

| Phase | Name | Deliverable | Depends On |
|-------|------|-------------|------------|
| 0 | Planning | This document + the other 6 planning docs | — |
| 1 | Data Collection & Preparation | `data/raw/{live,spoof}/`, `data/processed/{train,val,test}/`, resized to 224×224 | Phase 0 |
| 2 | Model & Training Pipeline | `src/model.py`, `src/dataset.py`, `src/engine.py`, `liveness_train.py`, `liveness_model.pth` | Phase 1 |
| 3 | Threshold Calibration | `src/calibration.py`, calibrated threshold written to `configs/config.yaml` | Phase 2 |
| 4 | Evaluation & Visualization | `liveness_eval.py`, `score_distribution.png`, `apcer_bpcer_curve.png`, ROC/DET/confusion matrix | Phase 3 |
| 5 | Inference Interface | `liveness_infer.py`, latency benchmark | Phase 2 (code); Phase 3 (meaningful run) |
| 6 | Bonus: Real-Time Demo | `webcam_demo.py` | Phase 5 |
| 7 | Reporting | `report.pdf` | Phase 4, 5 |

Phases 1–2 and 5 can proceed once their dependencies close; phase ordering exists to prevent building calibration logic before a trained model exists, not to force strict serialization of unrelated work. Phase 5 has a split dependency: `liveness_infer.py` can be *written* as soon as Phase 2 (a trained checkpoint) exists, since its code only calls into `src/model.py`/`src/inference.py`. But it cannot produce a *meaningful* LIVE/SPOOF decision until Phase 3 has run at least once — `configs/config.yaml`'s `calibration.threshold` starts as `null` (`PROJECT_STRUCTURE.md` §7), and `liveness_infer.py` must treat a `null` threshold as an explicit error ("run calibration first"), never as a silent default such as 0.5.

---

### 8. Expected Deliverables

Matches the assignment's deliverable table exactly, plus supplementary artifacts required to support the reported metrics:

| File | Description |
|------|-------------|
| `liveness_train.py` | Training entry point |
| `liveness_infer.py` | Single-image inference entry point |
| `liveness_eval.py` | Evaluation + all plots entry point |
| `liveness_model.pth` | Trained model weights |
| `score_distribution.png` | Live vs. spoof score histogram |
| `apcer_bpcer_curve.png` | APCER–BPCER tradeoff curve |
| `roc_curve.png` | Supplementary ROC curve |
| `det_curve.png` | Supplementary DET curve |
| `confusion_matrix.png` | Supplementary confusion matrix at the calibrated threshold |
| `report.pdf` | Written report answering all 7 assignment questions |
| `configs/config.yaml` | Single source of truth for hyperparameters, paths, calibrated threshold |
| `metrics.json` | Machine-readable record of APCER, BPCER, EER, latency |

---

### 9. Quality Goals

- **Determinism**: identical results across reruns given the same seed and data.
- **Readability**: any ML engineer should understand `src/` in under 10 minutes.
- **Traceability**: every reported number in `report.pdf` must trace to a value in `metrics.json`.
- **Minimalism**: no dependency, file, or abstraction that isn't exercised by the pipeline.
- **Correct security semantics**: APCER is always "attack accepted," BPCER is always "bona fide rejected" — never swapped.

---

### 10. Assumptions

- Data is self-collected using Option A (phone camera captures of a live fingertip, plus printed-photo and screen-replay spoofs), per `DATASET_STRATEGY.md`.
- A single CPU-class machine is used for both training and inference; GPU, if available, is used only to speed up training and is not required.
- The assignment's minimum sample counts (30 live + 30 spoof) are treated as a hard floor; the project targets a modest excess (see `DATASET_STRATEGY.md`) to keep the 15% validation/test slices non-trivial.
- "Higher score = more likely LIVE" (per the assignment) is implemented as `score = P(class = LIVE)` in `[0, 1]`.

---

### 11. Constraints

- No LivDet or gated datasets (explicitly disallowed by the assignment).
- No default 0.5 threshold — the operating threshold must be calibrated from validation data at BPCER = 3%.
- Minimum 20 training epochs, Adam optimizer, learning rate = 0.001 (fixed by the assignment, not tuned away from).
- Inference latency must stay under 500 ms per image on CPU.
- No infrastructure beyond what Section 2 permits.

---

### 12. Interview Explanation

*"This project is a Presentation Attack Detection module for fingerprint authentication. I treat it as a security-calibration problem, not just a classification problem: instead of picking a 0.5 threshold, I fix the false-rejection rate (BPCER) at a business-acceptable 3% and then measure how much security (APCER) that buys me. The repo is intentionally flat and dependency-light — a config file, a handful of single-responsibility modules, and three CLI entry points — because the assignment is about demonstrating PAD methodology correctly, not about building infrastructure."*

---

### 13. Summary

This plan scopes a standalone, CPU-first, config-driven PAD project built around MobileNetV3-Small, calibrated at BPCER=3%, and evaluated with the full APCER/BPCER/EER/ROC/DET metric suite. It explicitly excludes all infrastructure not required by Assignment 3. Every subsequent document narrows this plan into an implementable specification; none of them may contradict it.
