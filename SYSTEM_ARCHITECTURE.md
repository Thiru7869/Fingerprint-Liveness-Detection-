# SYSTEM_ARCHITECTURE.md

## Fingerprint Liveness Detection (PAD Module) — System Architecture

---

### 1. Purpose

This document defines the module boundaries, responsibilities, data flow, and dependency structure of the PAD system. It translates the requirements in `REQUIREMENTS.md` into a concrete, implementable module layout, matched 1:1 by `PROJECT_STRUCTURE.md`.

### 2. Scope

Covers the internal architecture of the `fingerprint-liveness-pad` repository: the `src/` library, the root-level CLI entry points, configuration, and artifact storage. Does not cover any external system (the SDK this module will eventually gate) — this repository has no external interfaces beyond a filesystem-based model artifact and CLI scripts.

---

### 3. Overall Architecture

The system is a **layered, script-orchestrated pipeline**, not a service. Three thin CLI entry points at the repository root orchestrate reusable library code in `src/`. There is no server, no daemon, no persistent process — every run is a single invocation that reads config, does work, and writes artifacts to disk.

```mermaid
flowchart TB
    subgraph Entry["Entry Points (repo root)"]
        T[liveness_train.py]
        E[liveness_eval.py]
        I[liveness_infer.py]
        W["webcam_demo.py (bonus)"]
    end

    subgraph Lib["src/ — Core Library"]
        CFG[config.py]
        DS[dataset.py]
        TR[transforms.py]
        MD[model.py]
        EN[engine.py]
        CAL[calibration.py]
        MET[metrics.py]
        VIZ[visualization.py]
        INF[inference.py]
        UTL[utils.py]
    end

    subgraph Store["Persistent Artifacts"]
        DATA[(data/)]
        CKPT[(outputs/checkpoints/liveness_model.pth)]
        PLOTS[(outputs/plots/*.png)]
        METJ[(outputs/metrics/metrics.json)]
        CONF[(configs/config.yaml)]
    end

    T --> CFG & DS & MD & EN & UTL
    E --> CFG & DS & CAL & MET & VIZ & INF & UTL
    I --> CFG & MD & INF & UTL
    W --> CFG & INF & UTL

    DS --> TR
    EN --> MD
    CAL --> MET
    INF --> MD

    T --> CKPT
    T --> DATA
    E --> DATA
    E --> CKPT
    E --> PLOTS
    E --> METJ
    E --> CONF
    I --> CKPT
    CFG --> CONF
```

---

### 4. Module Responsibilities

| Module | Responsibility | Consumed By |
|--------|-----------------|-------------|
| `src/config.py` | Load and validate `configs/config.yaml` into a typed config object; single source of truth for all run parameters. | All entry points |
| `src/utils.py` | Global seeding (Python/NumPy/PyTorch RNGs), device selection (CPU/CUDA), logging setup. | `liveness_train.py`, `liveness_infer.py`, `liveness_eval.py`, `webcam_demo.py` (all four select a device via `utils.py`; only `liveness_train.py` also uses it for RNG seeding, since evaluation/inference/webcam involve no stochastic operations to seed) |
| `src/dataset.py` | Discover raw images under `data/raw/{live,spoof}/`, build the stratified 70/15/15 split (seeded), expose PyTorch `Dataset`/`DataLoader` objects for train/val/test. | `liveness_train.py`, `liveness_eval.py` |
| `src/transforms.py` | Define the preprocessing pipeline (resize to 224×224, normalization) and the training-only augmentation pipeline. | `dataset.py` |
| `src/model.py` | Construct the MobileNetV3-Small backbone with a replaced 2-class head; load/save checkpoint weights. | `engine.py`, `inference.py` |
| `src/engine.py` | Training loop: epoch iteration, optimizer step (Adam, lr=0.001), validation-loss tracking, checkpoint saving. | `liveness_train.py` |
| `src/calibration.py` | Sweep thresholds 0.00–1.00 (step 0.01) over validation scores; locate the BPCER=3% operating point and the EER crossing point. | `liveness_eval.py` |
| `src/metrics.py` | Single implementation of APCER, BPCER, EER, confusion-matrix, and latency computations, used by both calibration and evaluation so metric logic is never duplicated. | `calibration.py`, `liveness_eval.py` |
| `src/visualization.py` | Generate all required plots: score histogram, APCER–BPCER curve, ROC curve, DET curve, confusion matrix. | `liveness_eval.py` |
| `src/inference.py` | Load a trained model once, run single-image preprocessing + forward pass, return `(label, confidence, score)`; shared by CLI inference and the webcam demo. | `liveness_infer.py`, `webcam_demo.py`, `liveness_eval.py` |

**Entry points** (`liveness_train.py`, `liveness_infer.py`, `liveness_eval.py`, `webcam_demo.py`) contain **no business logic** — they parse CLI args, load config, call into `src/`, and print/save results. This keeps the assignment's required deliverable filenames intact at the root while keeping actual logic testable and reusable.

---

### 5. Component Interaction

**Training run:**
1. `liveness_train.py` loads `configs/config.yaml` via `config.py`.
2. `utils.py` seeds all RNGs and selects the device.
3. `dataset.py` builds train/val `DataLoader`s (using `transforms.py`).
4. `model.py` constructs MobileNetV3-Small with a 2-class head.
5. `engine.py` runs the training loop, validating each epoch, saving the best checkpoint to `outputs/checkpoints/liveness_model.pth`.

**Evaluation run:**
1. `liveness_eval.py` loads config, the trained checkpoint, and the val/test `DataLoader`s.
2. `inference.py` scores every validation image.
3. `calibration.py` sweeps thresholds over validation scores using `metrics.py`, finds the BPCER=3% threshold and the EER, and writes the threshold back into `configs/config.yaml`.
4. `liveness_eval.py` re-scores the test set at the calibrated threshold, computes final APCER/BPCER/EER via `metrics.py`.
5. `visualization.py` renders all plots to `outputs/plots/`.
6. Results are serialized to `outputs/metrics/metrics.json`.

**Inference run:**
1. `liveness_infer.py` loads config and the checkpoint via `inference.py`.
2. A single image is preprocessed identically to training-time preprocessing (no augmentation).
3. The model returns a score; the calibrated threshold from config decides LIVE/SPOOF.
4. Label, confidence, and elapsed time are printed.

---

### 6. Data Flow

```mermaid
flowchart LR
    A[Raw Images\ndata/raw/live, data/raw/spoof] --> B[Preprocess\nresize 224x224, normalize]
    B --> C[Stratified Split\n70/15/15, seed=42]
    C --> D1[Train Set]
    C --> D2[Validation Set]
    C --> D3[Test Set]
    D1 --> E[Augmentation\ntrain-only]
    E --> F[Training Loop\nAdam, lr=0.001, 20+ epochs]
    D2 --> G[Validation Scoring]
    F --> G
    G --> H[Threshold Calibration\nBPCER=3% + EER]
    H --> I[Calibrated Threshold\nconfigs/config.yaml]
    D3 --> J[Test Scoring]
    F --> J
    I --> J
    J --> K[Final Metrics\nAPCER, BPCER, EER, latency]
    K --> L[Plots + report.pdf]
```

---

### 7. Directory Responsibilities

| Directory | Responsibility |
|-----------|-----------------|
| `data/` | Raw and processed image data (see `DATASET_STRATEGY.md` for layout). |
| `src/` | Reusable library code — the only place business logic lives. |
| `configs/` | The single `config.yaml`; no other configuration mechanism exists. |
| `outputs/` | All generated artifacts: checkpoints, plots, metrics, logs. Fully regenerable — never manually edited. |
| `tests/` | Unit tests for `src/` modules (dataset split correctness, metric formulas, model I/O shape). |
| `report/` | The written `report.pdf` and any source (e.g., Markdown/LaTeX) it's generated from. |

Full file-level detail is in `PROJECT_STRUCTURE.md`.

---

### 8. Design Rationale

- **Library vs. script separation** exists purely so `src/metrics.py`'s APCER/BPCER/EER formulas are written and tested exactly once, then reused identically by calibration, evaluation, and reporting — preventing metric drift between "the threshold I calibrated at" and "the threshold I evaluated at."
- **No service layer, no API** because the assignment's deliverables are scripts and a report, and the project scope explicitly excludes deployment surfaces (`PROJECT_PLAN.md` §2).
- **`inference.py` shared by CLI and webcam demo** because both need identical preprocessing and scoring logic; duplicating it would risk the webcam demo silently drifting from the calibrated CLI behavior.
- **Config-as-truth (`configs/config.yaml`)** because the assignment requires a specific, non-default calibrated threshold — storing it in one place (and writing it back after calibration) guarantees `liveness_infer.py` and `liveness_eval.py` never disagree on the operating point.

---

### 9. Architecture Principles

1. **Single responsibility per module** — each file in `src/` answers one question (data? model? metrics? plots?).
2. **One metric implementation** — APCER/BPCER/EER math lives only in `metrics.py`.
3. **Config over flags over hardcoding** — in that priority order.
4. **Entry points are thin** — orchestration only, zero business logic, so the deliverable filenames stay stable even as `src/` evolves.
5. **Artifacts are disposable** — everything under `outputs/` can be deleted and regenerated from `data/` + `configs/config.yaml` + `src/`.

---

### 10. Dependency Flow

```mermaid
flowchart TD
    subgraph L0["Level 0 — Foundation"]
        CFG[config.py]
        UTL[utils.py]
    end
    subgraph L1["Level 1 — Data & Model Primitives"]
        TR[transforms.py]
        MD[model.py]
        MET[metrics.py]
    end
    subgraph L2["Level 2 — Composed Logic"]
        DS[dataset.py]
        INF[inference.py]
        CAL[calibration.py]
    end
    subgraph L3["Level 3 — Orchestration"]
        EN[engine.py]
        VIZ[visualization.py]
    end
    subgraph L4["Level 4 — Entry Points"]
        T[liveness_train.py]
        E[liveness_eval.py]
        I[liveness_infer.py]
    end

    CFG --> DS
    UTL --> DS
    TR --> DS
    MD --> INF
    MD --> EN
    MET --> CAL
    DS --> EN
    INF --> CAL
    CAL --> VIZ
    MET --> VIZ
    EN --> T
    CAL --> E
    VIZ --> E
    INF --> I
```

Dependencies flow strictly downward (Level 0 → Level 4). No module in `src/` imports from an entry-point script — this keeps `src/` independently testable and importable without side effects.

---

### 11. Interview Explanation

*"I split the system into a thin CLI layer and a `src/` library so the metric math — APCER, BPCER, EER — is written exactly once and shared by calibration, evaluation, and the webcam demo. That one-implementation rule is the main thing protecting against the classic PAD bug where the threshold you calibrate at quietly isn't the threshold you evaluate or deploy at."*

### 12. Summary

The architecture is a single-process, script-orchestrated pipeline with a layered `src/` library (config/utils → transforms/model/metrics → dataset/inference/calibration → engine/visualization → entry points). Data flows one-directionally from raw images to calibrated metrics and plots. No network services, no databases, no orchestration — matching the "standalone ML project" constraint in `PROJECT_PLAN.md`.
