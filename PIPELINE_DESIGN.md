# PIPELINE_DESIGN.md

## Fingerprint Liveness Detection (PAD Module) — Machine Learning Pipeline Design

---

### 1. Purpose

This document specifies the complete ML pipeline end-to-end: dataset loading through inference. It is the operational counterpart to `SYSTEM_ARCHITECTURE.md` — where that document defines module boundaries, this document defines the exact sequence of steps executed at runtime.

### 2. Scope

Covers everything that happens between `python liveness_train.py` / `python liveness_eval.py` / `python liveness_infer.py` being invoked and artifacts being written to disk. Does not cover dataset collection methodology (see `DATASET_STRATEGY.md`) or model architecture selection rationale (see `MODEL_SELECTION.md`).

---

### 3. Pipeline Overview

```mermaid
flowchart TD
    A[1. Dataset Loading] --> B[2. Preprocessing]
    B --> C[3. Stratified Split]
    C --> D[4. Augmentation - train only]
    D --> E[5. Batching]
    E --> F[6. Training Loop]
    F --> G[7. Validation per Epoch]
    G --> H{Best val loss so far?}
    H -->|Yes| I[8. Checkpointing]
    H -->|No| F
    I --> J[9. Threshold Calibration]
    J --> K[10. Test Evaluation]
    K --> L[11. Visualization]
    L --> M[12. Inference]
```

---

### 4. Stage 1 — Dataset Loading

- `src/dataset.py` scans `data/raw/live/` and `data/raw/spoof/`, assigning label 0 (LIVE) and label 1 (SPOOF) respectively.
- Every file is validated as a readable image (`PIL.Image.open` + `verify()`); unreadable files raise an explicit error rather than being silently skipped, so a corrupt capture is caught immediately rather than silently shrinking the dataset.
- A manifest (`data/processed/manifest.csv`) is written recording `filepath, label, attack_type, split` (`attack_type` is `"none"` for LIVE images, `"print"` or `"screen"` for SPOOF images) — this is the persisted record referenced by Reproducibility Requirement RR-2 in `REQUIREMENTS.md`, and the `attack_type` column is what makes the attack-sub-type stratification in `DATASET_STRATEGY.md` §6 possible without re-inspecting filenames.

### 5. Stage 2 — Preprocessing

Applied identically at train, validation, test, and inference time (no split-specific preprocessing divergence):

1. Load image, convert to RGB (handles grayscale scanner images or PNG-with-alpha phone captures uniformly).
2. Resize to 224×224 using bilinear interpolation.
3. Convert to tensor, scale to `[0, 1]`.
4. Normalize using ImageNet channel statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) — required because the backbone is ImageNet-pretrained (see `MODEL_SELECTION.md`).

This fixed preprocessing chain lives in `src/transforms.py` as `build_base_transform()` and is the **only** transform used at validation, test, and inference time.

### 6. Stage 3 — Stratified Split

- Split ratio: 70% train / 15% validation / 15% test, **stratified by class** so each split preserves the overall LIVE:SPOOF ratio.
- Performed once via `sklearn.model_selection.train_test_split` (two-stage: first carve out 70% train, then split the remaining 30% evenly into val/test), seeded with `seed=42` from `configs/config.yaml`.
- The resulting assignment is persisted to `data/processed/manifest.csv` (Stage 1) so re-running training does not reshuffle which images fall into which split — this is what makes calibration-on-validation and evaluation-on-test comparable across reruns.
- Full detail (folder layout, edge cases with very small classes) is specified in `DATASET_STRATEGY.md`.

### 7. Stage 4 — Augmentation (Train Only)

Applied only to the training split, after the base preprocessing resize but conceptually "on top of" Stage 2 (implemented as an extended transform chain in `src/transforms.py`, `build_train_transform()`):

| Augmentation | Range | Rationale |
|--------------|-------|-----------|
| Random rotation | ±15° | Simulates finger angle variation during phone capture. |
| Random brightness/contrast jitter | ±20% | Simulates lighting variation across capture sessions. |
| Random horizontal flip | p=0.5 | Fingertip images have no fixed orientation semantics that flipping would violate. |
| Random resized crop | scale 0.9–1.0 | Simulates distance/framing variation. |

Augmentation intentionally excludes transforms that could erase the texture cues that separate live skin from print/screen artifacts (e.g., no heavy blur, no aggressive color-channel dropout) — those cues are exactly what the model must learn to detect.

Validation, test, and inference use **only** Stage 2's base transform — never augmentation — so reported scores reflect the calibration-relevant, real-world (unaugmented) distribution.

### 8. Stage 5 — Batching

- `torch.utils.data.DataLoader` wraps each split's `Dataset`.
- Batch size: defined in `configs/config.yaml` (default 8), sized for the small assessment-scale dataset (see `DATASET_STRATEGY.md`) rather than a production-typical size.
- Training loader: `shuffle=True`, seeded generator for reproducible batch order.
- Validation/test loaders: `shuffle=False` — order stability makes score-to-filename tracing possible for debugging and for the score-distribution plot.

### 9. Stage 6 — Training Loop

Implemented in `src/engine.py`, invoked by `liveness_train.py`:

1. For each of `epochs` (≥20, from config): iterate training batches, forward pass through the MobileNetV3-Small model (`src/model.py`), compute cross-entropy loss over the 2-class output, backpropagate, step the Adam optimizer (`lr=0.001`, from config, per assignment Part B).
2. Track running training loss/accuracy for the epoch log (`outputs/logs/`).

### 10. Stage 7 — Validation Per Epoch

- After each training epoch, run a no-grad forward pass over the validation split.
- Compute validation loss and accuracy (a coarse health signal only — the operating threshold itself is calibrated later, in Stage 9, not derived from this accuracy figure).

### 11. Stage 8 — Checkpointing

- The checkpoint with the **lowest validation loss** across all epochs is saved as `outputs/checkpoints/liveness_model.pth` (and copied to repo root as `liveness_model.pth` per the assignment's flat deliverable naming — see `PROJECT_STRUCTURE.md`).
- Checkpoint contents: model `state_dict`, backbone name, image size, and class-index mapping (`{0: "live", 1: "spoof"}`) — enough for `inference.py` to reconstruct the model without depending on training-time code paths.

### 12. Stage 9 — Threshold Calibration

Implemented in `src/calibration.py`, invoked by `liveness_eval.py` (not by `liveness_train.py` — calibration is a post-training, evaluation-time step per `REQUIREMENTS.md` FR-9–FR-11):

1. Load the best checkpoint; run inference over the **validation** split to obtain a liveness score `s ∈ [0,1]` (`P(class=LIVE)`) per image.
2. Sweep threshold `t` from 0.00 to 1.00 in steps of 0.01. At each `t`:
   - `BPCER(t)` = fraction of LIVE validation images with `s < t` (real users wrongly rejected).
   - `APCER(t)` = fraction of SPOOF validation images with `s ≥ t` (spoofs wrongly accepted).
3. Select `t*` = the **largest** `t` such that `BPCER(t) ≤ 0.03` (this is the highest-security threshold that still keeps false rejection at or under the fixed 3% budget — consistent with `PROJECT_PLAN.md`'s "fix BPCER, read off APCER" philosophy).
4. Report `APCER(t*)` as the security metric at the chosen operating point.
5. Separately, locate the **EER**: the threshold where the `APCER(t)` and `BPCER(t)` curves cross (or are closest, since the sweep is discrete at 0.01 steps); report both the EER rate and its threshold.
6. Write `t*` into `configs/config.yaml` under `calibration.threshold` — this is the only threshold `liveness_infer.py` and subsequent evaluation ever use.

All BPCER/APCER math is a single call into `src/metrics.py` (`compute_apcer_bpcer(scores, labels, threshold)`), never reimplemented in `calibration.py` itself.

### 13. Stage 10 — Test Evaluation

- Run inference over the **test** split (never touched during calibration) using the calibrated `t*` from `configs/config.yaml`.
- Compute final APCER, BPCER (via `src/metrics.py`), confusion matrix, and mean per-image CPU inference latency.
- Serialize all results to `outputs/metrics/metrics.json`.

### 14. Stage 11 — Visualization

Implemented in `src/visualization.py`:

| Plot | Data Source | Spec |
|------|-------------|------|
| `score_distribution.png` | Test-split scores | Overlaid histogram, LIVE in green, SPOOF in red, calibrated threshold `t*` as a vertical dashed line. |
| `apcer_bpcer_curve.png` | Full threshold sweep (validation) | APCER (Y) vs. BPCER (X), operating point `t*` marked. |
| `roc_curve.png` | Full threshold sweep (test) | Standard ROC (TPR vs. FPR where "positive" = LIVE), for supplementary context. |
| `det_curve.png` | Full threshold sweep (test) | BPCER vs. APCER on normal-deviate axes — the standard biometric alternative to ROC, directly visualizing the same tradeoff as the APCER-BPCER curve on a different scale. |
| `confusion_matrix.png` | Test split at `t*` | 2×2 matrix, LIVE/SPOOF × predicted LIVE/SPOOF. |

### 15. Stage 12 — Inference

Implemented in `src/inference.py`, exposed via `liveness_infer.py` (and reused by `webcam_demo.py`):

1. Load config (for `t*` and backbone name) and the checkpoint once.
2. For a given image path: apply Stage 2's base transform (no augmentation), forward pass, obtain score `s`.
3. Decision rule: `LIVE` if `s ≥ t*`, else `SPOOF`. Confidence reported is `s` for LIVE, `1 - s` for SPOOF.
4. Measure and print wall-clock latency for the forward pass; this is the figure validated against the <500 ms budget (NFR-1).

---

### 16. Design Decisions

- **Calibration reads validation, never test** — keeps the test set's APCER/BPCER/EER an honest, unbiased estimate of generalization, since the operating threshold was never fit to it.
- **One score definition throughout** (`s = P(LIVE)`, higher = more live) — chosen because the assignment explicitly states "higher = more likely LIVE"; every module (calibration, evaluation, inference, plotting) uses this exact convention, eliminating a common source of sign-flip bugs in PAD systems.
- **Checkpoint selection by validation loss, not validation accuracy** — loss is a smoother, less split-size-sensitive signal than accuracy on a dataset this small.
- **Metrics computed once, in `src/metrics.py`** — reused verbatim by calibration and evaluation, per the architecture principle in `SYSTEM_ARCHITECTURE.md` §9.

### 17. Best Practices Reflected

- No test-set leakage into calibration.
- No augmentation at evaluation/inference time.
- Deterministic split persisted to disk rather than recomputed per run.
- Single metric implementation shared across calibration and evaluation.
- Explicit failure on corrupt/unreadable images rather than silent skipping.

### 18. Interview Explanation

*"The pipeline is a straight line: load, preprocess, split, train, validate, checkpoint on best val loss, then — as a distinct post-training stage — calibrate the threshold purely on validation scores, and only then touch the test set once, at that fixed threshold, to report final numbers. Keeping calibration and final evaluation on different splits is the detail that makes the reported APCER/BPCER trustworthy rather than optimistic."*

### 19. Summary

Twelve sequential stages carry data from raw images to a calibrated, evaluated, and deployable inference path. Preprocessing is uniform across all splits; augmentation is train-only; calibration strictly precedes and is data-disjoint from final test evaluation; and every metric is computed by a single shared implementation.
