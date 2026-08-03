# PROJECT_STRUCTURE.md

## Fingerprint Liveness Detection (PAD Module) — Repository Structure

---

### 1. Purpose

This document is the authoritative definition of the repository layout. Every file and directory referenced by `SYSTEM_ARCHITECTURE.md`, `PIPELINE_DESIGN.md`, `DATASET_STRATEGY.md`, and `IMPLEMENTATION_ROADMAP.md` is defined here with its exact path and purpose. Implementation must not introduce files or directories outside this structure without amending this document first.

### 2. Scope

Covers the full repository tree: source code, configuration, data, outputs, tests, documentation, and deliverables. Does not cover the internal logic of any module (see `SYSTEM_ARCHITECTURE.md` for responsibilities, `PIPELINE_DESIGN.md` for behavior).

---

### 3. Full Repository Tree

```
fingerprint-liveness-pad/
├── PROJECT_PLAN.md
├── REQUIREMENTS.md
├── SYSTEM_ARCHITECTURE.md
├── PIPELINE_DESIGN.md
├── MODEL_SELECTION.md
├── DATASET_STRATEGY.md
├── IMPLEMENTATION_ROADMAP.md
├── PROJECT_STRUCTURE.md
├── README.md
├── requirements.txt
├── .gitignore
├── liveness_train.py
├── liveness_infer.py
├── liveness_eval.py
├── webcam_demo.py
├── liveness_model.pth              # deliverable copy — mirrors outputs/checkpoints/liveness_model.pth
├── score_distribution.png          # deliverable copy — mirrors outputs/plots/score_distribution.png
├── apcer_bpcer_curve.png           # deliverable copy — mirrors outputs/plots/apcer_bpcer_curve.png
├── report.pdf                      # deliverable copy — mirrors report/report.pdf
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   ├── live/
│   │   └── spoof/
│   └── processed/
│       ├── manifest.csv
│       ├── train/{live,spoof}/
│       ├── val/{live,spoof}/
│       └── test/{live,spoof}/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── transforms.py
│   ├── dataset.py
│   ├── model.py
│   ├── engine.py
│   ├── metrics.py
│   ├── calibration.py
│   ├── visualization.py
│   └── inference.py
│
├── outputs/
│   ├── checkpoints/
│   │   └── liveness_model.pth
│   ├── plots/
│   │   ├── score_distribution.png
│   │   ├── apcer_bpcer_curve.png
│   │   ├── roc_curve.png
│   │   ├── det_curve.png
│   │   └── confusion_matrix.png
│   ├── metrics/
│   │   └── metrics.json
│   └── logs/
│       └── train_log.csv
│
├── tests/
│   ├── test_config.py
│   ├── test_utils.py
│   ├── test_transforms.py
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_engine.py
│   ├── test_metrics.py
│   ├── test_calibration.py
│   ├── test_visualization.py
│   └── test_inference.py
│
└── report/
    ├── report.md                   # source content for the PDF
    └── report.pdf
```

---

### 4. Purpose of Every Top-Level File

| File | Purpose |
|------|---------|
| `PROJECT_PLAN.md` … `PROJECT_STRUCTURE.md` | The seven planning documents; read-only reference for implementation, never modified once implementation begins. |
| `TRAINING_IMPROVEMENTS_ANALYSIS.md` | Post-implementation investigation memo: root-cause analysis of a reported model-quality issue and the additive training/evaluation-pipeline improvements made in response. Not one of the seven frozen planning documents — it documents an amendment cycle, dated after initial implementation, and is itself cross-referenced from the planning docs it amended (`TRAINING_PIPELINE.md`, `DATASET_STRATEGY.md`, `METRICS.md`, `EVALUATION_PLAN.md`, `RISKS_AND_LIMITATIONS.md`). |
| `README.md` | Entry-point documentation: what the project is, how to install dependencies, how to run the three deliverable scripts, and pointers to the planning docs and `report.pdf`. |
| `requirements.txt` | Pinned Python dependencies (`REQUIREMENTS.md` §5). |
| `.gitignore` | Excludes `data/processed/`, `outputs/` (except the deliverable copies described below, if the project chooses to track those explicitly), and standard Python artifacts (`__pycache__/`, `.venv/`). |
| `liveness_train.py` | Deliverable entry point: training (`IMPLEMENTATION_ROADMAP.md` M4). |
| `liveness_infer.py` | Deliverable entry point: single-image inference (M8). |
| `liveness_eval.py` | Deliverable entry point: evaluation + all plots (M7). |
| `webcam_demo.py` | Bonus entry point: real-time webcam inference (M9). |
| `liveness_model.pth`, `score_distribution.png`, `apcer_bpcer_curve.png`, `report.pdf` | Root-level copies of the assignment's named deliverables, so a grader finds them without navigating into `outputs/`. These are generated copies, not independently maintained files — the canonical versions live under `outputs/` and `report/`. |

---

### 5. Purpose of Every Directory

| Directory | Purpose |
|-----------|---------|
| `configs/` | Holds the single `config.yaml` — the only configuration mechanism in the project (`REQUIREMENTS.md` CR-1). |
| `data/raw/` | Immutable original captures, organized by class (`DATASET_STRATEGY.md` §5). Never written to by any pipeline stage after initial data collection (M1). |
| `data/processed/` | Generated, resized, split data plus `manifest.csv`. Fully regenerable from `data/raw/` — safe to delete and rebuild. |
| `src/` | The only location containing business logic (`SYSTEM_ARCHITECTURE.md` §9, Architecture Principle 1). |
| `outputs/checkpoints/` | Trained model weights, canonical location. |
| `outputs/plots/` | All five generated plots, canonical location. |
| `outputs/metrics/` | `metrics.json`, the machine-readable record every report figure traces back to (`REQUIREMENTS.md` DOC-1). |
| `outputs/logs/` | Per-epoch training logs. |
| `tests/` | Unit tests for `src/` modules, one test file per `src/` module (`test_<module_name>.py`, per `PROJECT_STRUCTURE.md` §6), covering all ten modules (`config`, `utils`, `transforms`, `dataset`, `model`, `engine`, `metrics`, `calibration`, `visualization`, `inference`) per `TESTING_STRATEGY.md` §4. |
| `report/` | Source content and rendered PDF for the written report. |

---

### 6. Naming Conventions

| Convention | Rule |
|------------|------|
| Python modules | `snake_case.py`, one noun or noun-phrase per file matching its single responsibility (`dataset.py`, not `data_utils_helpers.py`). |
| Raw spoof filenames | Prefixed by attack sub-type: `spoof_print_###.jpg`, `spoof_screen_###.jpg` (`DATASET_STRATEGY.md` §5). |
| Raw live filenames | `live_###.jpg`. |
| Config keys | `snake_case`, grouped by concern (`data.*`, `training.*`, `calibration.*`, `paths.*`) — see Section 7. |
| Output artifacts | Match the assignment's exact required filenames where specified (`liveness_model.pth`, `score_distribution.png`, `apcer_bpcer_curve.png`); supplementary artifacts follow the same `snake_case.png`/`.json` pattern. |
| Test files | `test_<module_name>.py`, mirroring the `src/` module it covers. |

---

### 7. Configuration Strategy

A single `configs/config.yaml` drives every script. Structure:

```yaml
seed: 42

data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  manifest_path: "data/processed/manifest.csv"
  image_size: 224
  split:
    train: 0.70
    val: 0.15
    test: 0.15

training:
  backbone: "mobilenet_v3_small"
  batch_size: 8
  epochs: 20
  optimizer: "adam"
  learning_rate: 0.001
  weight_decay: 0.0001         # Adam L2 regularization; 0.0 reproduces the original unregularized loop (TRAINING_IMPROVEMENTS_ANALYSIS.md)
  label_smoothing: 0.05        # CrossEntropyLoss label smoothing; 0.0 reproduces the original loss exactly
  early_stopping_patience: null   # null disables early stopping (default); int enables it, floor-guarded at epoch 20 regardless of value

calibration:
  target_bpcer: 0.03
  threshold_sweep_step: 0.01
  threshold: null        # populated by src/calibration.py after M6 runs; null is the only field this pipeline ever writes back

paths:
  checkpoint: "outputs/checkpoints/liveness_model.pth"
  plots_dir: "outputs/plots"
  metrics_path: "outputs/metrics/metrics.json"
  logs_dir: "outputs/logs"

device: "auto"    # "auto" selects CUDA if available, else CPU
```

- `calibration.threshold` starts as `null` and is the **only** field the pipeline itself ever rewrites (by `src/calibration.py`, per `PIPELINE_DESIGN.md` §12 step 6) — every other field is author-set and static.
- No script accepts hyperparameter values as ad-hoc CLI flags that duplicate a config field (`REQUIREMENTS.md` CR-2/CR-3); the only CLI arguments are `--config` (all scripts) and `--image` (`liveness_infer.py` only).

---

### 8. Documentation Strategy

- The seven planning documents (`PROJECT_PLAN.md` through this file) are the permanent design record and are not rewritten during implementation, per the assessment's documentation philosophy.
- `README.md` is the only documentation file updated during implementation — it reflects actual run commands and actual reported metrics once available, and links out to the planning documents and `report.pdf` rather than duplicating their content.
- `report.pdf` is generated once, after M7 and M8 complete (`IMPLEMENTATION_ROADMAP.md` M10), from `report/report.md`, and is never edited independently of its source.
- No document in this repository duplicates the metric formulas, architecture rationale, or dataset rationale already defined in the relevant planning document — each fact has exactly one authoritative location, cross-referenced by name (e.g., "see `MODEL_SELECTION.md` §5") rather than restated.

---

### 9. Design Rationale for This Structure

- **Flat root, deep `src/`:** the assignment's required deliverable filenames (`liveness_train.py`, etc.) must be runnable directly from the repository root with no path juggling for a grader, while actual logic stays organized and testable inside `src/`.
- **`outputs/` as the canonical artifact store, root copies as deliverable mirrors:** avoids ambiguity about which file is "real" (it's always the one under `outputs/` or `report/`) while still satisfying the assignment's flat-filename deliverable expectations.
- **`data/raw/` vs. `data/processed/` separation:** guarantees raw captures are never accidentally mutated by a preprocessing bug — `processed/` can always be safely deleted and regenerated.
- **No `notebooks/` directory:** exploratory notebook work is excluded by design; all logic lives in versioned, testable `.py` modules, per the project's "no over-engineering, no throwaway artifacts" principle from `PROJECT_PLAN.md`.

---

### 10. Interview Explanation

*"The repo keeps the assignment's required script names runnable straight from the root, but every one of those scripts is a thin wrapper around a `src/` library organized by responsibility — data, model, metrics, calibration, visualization, inference. `outputs/` is the single canonical location for anything generated, so nothing in the repo is hand-edited output; the root-level copies of the deliverable files exist purely so a grader doesn't have to go hunting for them."*

### 11. Summary

The repository has three layers: seven static planning documents at the root, a thin set of deliverable-named entry-point scripts at the root, and a `src/` library holding all real logic — backed by `configs/config.yaml` as the single configuration source, `data/` split into immutable raw and regenerable processed tiers, and `outputs/` as the single canonical artifact store mirrored by root-level deliverable copies.
