# TRAINING_IMPROVEMENTS_ANALYSIS.md

## Fingerprint Liveness Detection (PAD Module) — Model Quality Investigation and Improvements

---

### 1. Purpose

This document records an investigation into a reported symptom ("everything looks like SPOOF") and the training-pipeline improvements made in response, under an explicit constraint: **no change to the MobileNetV3-Small architecture, the CLI/API surface, the folder structure, or the inference pipeline** (`src/inference.py`, `web/backend/*`). Every change described here lives inside `src/config.py`, `src/engine.py`, `src/transforms.py`, `src/metrics.py`, and `liveness_eval.py` — the training and evaluation pipeline only.

This document does not redesign anything already fixed by `TRAINING_PIPELINE.md`, `DATASET_STRATEGY.md`, `METRICS.md`, or `EVALUATION_PLAN.md`. It records *why* each addition on top of those documents exists, cross-referencing the section of each document that was amended.

### 2. Root-Cause Investigation: "Everything Looks Like SPOOF"

**Symptom reported:** the deployed model appeared to classify real fingertip photos as SPOOF.

**Investigation:** the repository's checkpoint at the time was trained entirely on synthetic placeholder images (flat-color JPEGs, explicitly generated outside the assignment's real-fingerprint-data requirement for local demonstration purposes only — see the placeholder-data notices under `data/raw/`). The four real, user-provided photos preserved in the repository were scored against that checkpoint using the unmodified `liveness_infer.py`:

| File | Labeled folder | Model score (P = LIVE) | Threshold at the time | Verdict |
|---|---|---|---|---|
| `raw-1.jpg` | `live/` | 0.9530 | 0.99 | SPOOF |
| `raw-2.jpg` | `live/` | 0.9580 | 0.99 | SPOOF |
| `test.jpg` | `spoof/` | 0.8957 | 0.99 | SPOOF |
| `test-2.jpg` | `spoof/` | 0.9994 | 0.99 | **LIVE** |

**Finding:** the image the user had labeled SPOOF scored the *highest* liveness of all four (0.9994) — higher than either genuine LIVE photo. This is decisive evidence that the model had learned no real liveness signal: it was trained exclusively on trivially-separable flat-color placeholders, so its output on real photographic textures is close to noise, not a miscalibrated-but-real decision boundary. The 0.99 threshold compounding this was itself an artifact of calibrating against those same trivially-separable placeholders, where a near-1.0 threshold still achieved 0% BPCER.

**Conclusion — and what this document does *not* do about it:** this is a **data problem, not a code or calibration bug**. No amount of threshold retuning, preprocessing adjustment, or architecture change fixes a model that has never seen a real fingerprint. Re-tuning the threshold against the same placeholder data would only produce a different-looking number with the same underlying lack of signal — that would be reporting a fixed *symptom* while leaving the actual cause (no real training data) untouched, which this project's data-integrity discipline explicitly rules out. The correct fix is acquiring a real, licensed fingerprint LIVE/SPOOF dataset and retraining (`DATASET_STRATEGY.md` §3) — outside this document's scope, since it requires data this repository does not have permission to fabricate.

**What this document *does* do:** everything short of acquiring real data that measurably improves how well the pipeline will learn *once* real data is supplied, and how honestly it reports what it learned. Sections 3–5 cover the concrete changes; Section 6 covers what remains genuinely blocked on real data.

### 3. Training Pipeline Improvements (Implemented)

All of the following are **additive and config-driven** — every new field has a default that keeps `liveness_train.py`'s behavior unchanged from before this investigation unless explicitly opted into, and none alter the assignment-fixed optimizer (Adam), learning rate (0.001), or minimum epoch count (20, `REQUIREMENTS.md` FR-6).

| Addition | Config field | Default | Full spec |
|---|---|---|---|
| Weight decay (L2 regularization) | `training.weight_decay` | `0.0001` | `TRAINING_PIPELINE.md` §10 |
| Label smoothing | `training.label_smoothing` | `0.05` | `TRAINING_PIPELINE.md` §12 |
| Class-weight safety net | *(automatic, no config)* | active only beyond 1.15 imbalance | `TRAINING_PIPELINE.md` §10a |
| Opt-in early stopping, floor-guarded at epoch 20 | `training.early_stopping_patience` | `null` (disabled) | `TRAINING_PIPELINE.md` §13 step 5, `ASSIGNMENT_MIN_EPOCHS` in `src/engine.py` |
| Probabilistic augmentation (p=0.8 per transform, was unconditional) | *(automatic, no config)* | active | `TRAINING_PIPELINE.md` §7 |
| Gaussian sensor-noise augmentation | *(automatic, no config)* | σ=0.02, p=0.5 | `TRAINING_PIPELINE.md` §7 |

**Why each one, specifically for this project's failure mode:**

- **Weight decay + label smoothing** target the same underlying risk: full fine-tuning of an ImageNet-pretrained backbone against a *small* target dataset (the assignment's own ~56-image training-split scale, `MODEL_SELECTION.md` §7) is prone to memorizing the training images rather than learning generalizable liveness texture cues, and to producing overconfident (saturated near-0/near-1) scores on data it has memorized. Both regularizers are standard, low-risk defaults for this scale of fine-tuning — not tuned against this project's placeholder data (that would be fitting the wrong problem), just set to conservative literature-typical values.
- **The class-weight safety net** guards against a subtler version of the same root-cause category as Section 2's finding: `DATASET_STRATEGY.md` §10 *designs* the dataset to be 1:1 balanced, but design intent and realized collection outcome are not the same thing. If a future real-data collection effort lands slightly imbalanced (e.g., screen-replay attacks were easier to capture than printed ones), an unweighted loss would silently let the majority class dominate — inflating whichever error rate (APCER or BPCER) belongs to the minority class, in a way that would not be obvious from training accuracy alone.
- **Early stopping** is a runtime-efficiency and overfitting-guard addition for when a *real, larger* dataset is eventually used and more than 20 epochs might genuinely be useful to sweep — it is floor-guarded so it can never be misused to satisfy the assignment's ≥20-epoch requirement by letter while violating it in spirit (`ASSIGNMENT_MIN_EPOCHS = 20` in `src/engine.py` is unconditional).
- **Augmentation changes** address a real geometric-diversity gap on a 56-image training set: applying rotation, jitter, and resized-crop unconditionally on *every* pass over *every* image means the model never sees a training image close to its original appearance — replacing that with p=0.8 application (a majority-but-not-all fraction) lets both distorted and near-original views contribute across epochs. Gaussian sensor noise is new: real capacitive/optical fingerprint scanners have mild fixed-pattern noise that flat, clean placeholder or even well-lit phone-camera images don't reproduce; this is a first, deliberately mild step (σ=0.02) toward closing that sensor-domain gap, not a substitute for training on real scanner output.

### 4. Evaluation Rigor Improvements (Implemented)

| Addition | Where | Full spec |
|---|---|---|
| Per-attack-type APCER breakdown | `src/metrics.py::compute_apcer_by_attack_type()`, wired into `liveness_eval.py` | `EVALUATION_PLAN.md` §11a |
| Bootstrap 95% confidence intervals for APCER/BPCER | `src/metrics.py::bootstrap_confidence_interval()`, wired into `liveness_eval.py` | `EVALUATION_PLAN.md` §11b |

**Why:** a single pooled APCER can hide a model that defends well against one attack type while being nearly blind to another — `METRICS.md` §4.5 already flagged this as a known limitation of the aggregate figure; this addition makes the check something the pipeline actually *does*, not just a documented caveat. Similarly, a 12-image test split (`RISKS_AND_LIMITATIONS.md` §3.13) means a point-estimate APCER of e.g. 8.33% could plausibly be anywhere from 0% to 30%+ depending on which single image flips outcome — reporting the interval alongside the point estimate turns a documented caveat into a quantified, actionable number.

Both additions are diagnostic reporting only: neither changes the calibrated operating threshold `t*` (still selected exactly as `THRESHOLD_CALIBRATION.md` specifies) or any accept/reject decision the inference pipeline makes.

### 5. What Was Deliberately Not Done

- **No threshold-only "fix."** Per Section 2, the reported symptom traces to an absence of real training signal. Adjusting `calibration.target_bpcer`, the sweep step, or hand-picking a different threshold against the same placeholder-trained model's scores would change which specific images get accepted/rejected without changing whether the model has learned anything real — that is reporting a different-looking symptom, not a fix, and this project's data-integrity discipline treats that as dishonest regardless of how it's framed.
- **No architecture change.** MobileNetV3-Small, full fine-tuning, 2-class head — unchanged, per this document's own scope constraint and `MODEL_SELECTION.md`'s frozen decision.
- **No change to `src/inference.py`, `webcam_demo.py`, or `web/backend/*`.** All of this document's changes are upstream of those consumers; `score_image()`/`decide()`/`predict()`/`predict_image()` are untouched, so nothing here changes how a trained checkpoint is *used*, only how it is *produced and evaluated*.
- **No fabricated "improved" metrics.** This document does not claim any accuracy/APCER/BPCER improvement, because no real fingerprint data has been used to retrain and re-evaluate under the new pipeline. Section 7 explains exactly what running these changes against the existing placeholder data can and cannot demonstrate.

### 6. Recommended, Not Implemented (Genuinely Blocked on Real Data or Out of Assignment Scope)

These would be the next priorities given a properly licensed real fingerprint dataset (extending `RISKS_AND_LIMITATIONS.md` §3.14's existing list, not replacing it):

1. **Acquire a real, licensed LIVE/SPOOF fingerprint dataset** (e.g., LivDet via its standard request process) — the actual unblocking step; everything else in this list is secondary to this.
2. **K-fold cross-validation** in place of a single fixed train/val/test split, to get a more statistically defensible performance estimate than one 12-image test split can provide — not implemented here because it would change `DATASET_STRATEGY.md`'s fixed single-split design (`TRAINING_PIPELINE.md` §17's reproducibility guarantees are built around one persisted `manifest.csv`), which is out of this document's "no redesign" scope; worth revisiting explicitly with the user if pursued.
3. **Broader spoof-attack coverage** (3D mold/silicone, gelatin, latex overlay) beyond the current print/screen sub-types — a data-collection task, already listed in `RISKS_AND_LIMITATIONS.md` §3.14.
4. **Sensor-matched or multi-sensor training data** — closing the sensor-domain gap (Section 3's noise augmentation is a mild first step, not a substitute) requires real capture-device diversity, not synthetic simulation of it.
5. **Hyperparameter validation on real data** — this document's `weight_decay=0.0001` / `label_smoothing=0.05` defaults are literature-typical starting points, not values tuned against this project's data (there is no real data to tune against yet); once real data exists, a small validation-set sweep over these two values specifically (holding Adam/lr/epochs fixed, per the assignment's constraint) would be a reasonable, low-risk next step.

### 7. How to Verify These Changes Actually Work (Pipeline Mechanics, Not Accuracy)

Because no real fingerprint data exists in this repository, "the model now performs better" cannot be honestly demonstrated here. What *can* be, and was, verified:

- Every new function (`_compute_class_weights`, `bootstrap_confidence_interval`, `compute_apcer_by_attack_type`) is unit-tested against hand-computed synthetic values (`tests/test_engine.py`, `tests/test_metrics.py`).
- Weight decay and label smoothing are verified to actually reach `torch.optim.Adam` and `nn.CrossEntropyLoss` respectively (not just accepted by config and silently dropped).
- Early stopping is verified to never fire before epoch 20 regardless of how aggressive the configured patience is, and to fire correctly once past that floor.
- A real (unmocked) end-to-end training run on tiny synthetic placeholder images confirms the full pipeline — augmentation, weight decay, label smoothing, class-weight safety net, checkpointing, logging — runs together without error (`tests/test_engine.py::test_train_real_smoke_run_on_synthetic_placeholder_images`, explicitly labeled pipeline-mechanics verification only).
- `liveness_eval.py` is confirmed (via `pyflakes` and code review) to correctly wire the two new evaluation functions into `metrics.json`'s `test.apcer_by_attack_type`, `test.apcer_ci_95`, and `test.bpcer_ci_95` keys.

None of this constitutes evidence about real-world liveness-detection accuracy. That evidence can only come from training on real fingerprint data and evaluating on a real, held-out test split — which is exactly what Section 6, item 1 describes as the actual next step.

### 8. Summary

The reported "everything looks like SPOOF" symptom is a real, correctly-diagnosed data problem: the deployed checkpoint had never been trained on a real fingerprint image. No threshold, preprocessing, or architecture change can substitute for real training data, and this document does not pretend otherwise. What this document delivers instead is a set of additive, individually-justified, individually-tested improvements to the training and evaluation pipeline — weight decay, label smoothing, an automatic class-imbalance safety net, opt-in floor-guarded early stopping, less aggressive/more realistic augmentation, per-attack-type APCER breakdown, and bootstrap confidence intervals — so that whenever real fingerprint data is supplied, the pipeline that trains and evaluates on it is measurably more robust and honest about its own uncertainty than it was before this investigation, without any change to the fixed architecture, hyperparameters, APIs, or folder structure this project commits to.
