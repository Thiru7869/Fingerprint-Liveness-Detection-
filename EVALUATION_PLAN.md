# EVALUATION_PLAN.md

## Fingerprint Liveness Detection (PAD Module) — Evaluation Methodology

---

### 1. Purpose

This document is the implementation-ready specification for the evaluation stage of `liveness_eval.py` (`PIPELINE_DESIGN.md` §13–§14, `IMPLEMENTATION_ROADMAP.md` M7). It specifies the workflow that runs *after* threshold calibration (`THRESHOLD_CALIBRATION.md`): scoring the test set, applying the calibrated threshold, and producing every required metric and plot. Metric formulas are defined once in `METRICS.md`; this document specifies the evaluation *process*, not the math.

### 2. Scope

Covers test-set scoring, confusion matrix generation, ROC/DET curve generation, APCER/BPCER/EER reporting on the test set, `metrics.json` construction, and the five required/supplementary plots. Does not cover calibration (owned by `THRESHOLD_CALIBRATION.md`) or training (owned by `TRAINING_PIPELINE.md`).

---

### 3. Evaluation Workflow

```mermaid
flowchart TD
    A[liveness_eval.py starts] --> B[Load config + trained checkpoint]
    B --> C[Run calibration stage\n(THRESHOLD_CALIBRATION.md)]
    C --> D[Load calibrated threshold t* from config]
    D --> E[Score test split\ndata/processed/test/live, spoof]
    E --> F[Apply t* to test scores\n-> predicted labels]
    F --> G[Compute confusion matrix]
    F --> H[Compute APCER, BPCER at t*]
    E --> I[Sweep thresholds on test scores\nfor ROC / DET / AUC]
    G --> J[Generate confusion_matrix.png]
    H --> K[Generate score_distribution.png]
    I --> L[Generate roc_curve.png]
    I --> M[Generate det_curve.png]
    C --> N[Generate apcer_bpcer_curve.png\nfrom validation sweep]
    H --> O[Measure mean CPU inference latency]
    G & H & O --> P[Write outputs/metrics/metrics.json]
    J & K & L & M & N --> Q[Save plots to outputs/plots/\n+ deliverable copies at root]
```

Evaluation runs calibration first (Step C) because the calibrated threshold is a required input to every subsequent test-set computation — `liveness_eval.py` is a single entry point that internally sequences calibration (`src/calibration.py`) then evaluation (this document), matching `SYSTEM_ARCHITECTURE.md`'s component interaction description.

---

### 4. Evaluation Dataset

- The **test split only** (`data/processed/test/{live,spoof}/`), fixed by `manifest.csv` (`DATASET_STRATEGY.md` §6), is used for every number reported in this document.
- The test split is never used during calibration (`THRESHOLD_CALIBRATION.md` §4 scores validation only) and never used during training's checkpoint selection (`TRAINING_PIPELINE.md` §14 validates on validation only) — it is touched exactly once, at evaluation time, at the already-fixed threshold `t*`. This is what makes the reported test-set APCER/BPCER an unbiased estimate rather than a threshold fit to the same data it's evaluated on.
- At the project's target dataset size (`DATASET_STRATEGY.md` §6), the test split contains 6 LIVE and 6 SPOOF (3 print-attack, 3 screen-attack) images — small, and explicitly documented as a limitation in `RISKS_AND_LIMITATIONS.md`, not hidden.

### 5. Prediction Generation

- Every test image is passed through `src/inference.py`'s scoring path — the exact same preprocessing (resize 224×224, normalize, no augmentation) used at validation-calibration time and at real single-image inference time (`PIPELINE_DESIGN.md` §5, §15), so test-time scores are produced under identical conditions to deployment-time scores.
- Output per image: `(filepath, true_label, score s = P(\text{LIVE}))`.

### 6. Score Generation and Threshold Application

- `s` is computed for all 12 (target-scale) test images.
- The calibrated threshold `t^*` (read from `configs/config.yaml`, written by `THRESHOLD_CALIBRATION.md` §10) is applied: `predicted = \text{LIVE}` if `s \ge t^*`, else `\text{SPOOF}`.
- This is the **only** place in evaluation where a threshold decision is made against test data — the ROC/DET sweep in Section 8 additionally sweeps thresholds over the test scores for curve-plotting purposes, but the single reported APCER/BPCER pair (Section 9) always corresponds to `t^*` specifically, not to whichever sweep point happens to look best on the test set (which would bias the report toward an unrealistically favorable number).

### 7. Confusion Matrix Generation

- Built from `(true_label, predicted_label)` pairs at `t^*`, using the **LIVE-positive convention** fixed in `METRICS.md` §4: rows/columns ordered `[LIVE, SPOOF]`, giving four cells — TP (LIVE correctly accepted), FN (LIVE wrongly rejected = BPCER numerator), FP (SPOOF wrongly accepted = APCER numerator), TN (SPOOF correctly rejected).
- Rendered as `confusion_matrix.png` via `src/visualization.py`, with raw counts (not just percentages) annotated in each cell — at a 12-image test set, percentages alone would obscure how few images each percentage point represents.

### 8. ROC Curve and DET Curve

- Both curves are derived from a **threshold sweep over test scores** (0.00 to 1.00, step 0.01 — same sweep mechanics as calibration, per `THRESHOLD_CALIBRATION.md` §6, but applied to the test split so the curve reflects held-out generalization rather than the validation data calibration was fit on).
- **ROC curve** (`roc_curve.png`): plots True Positive Rate (`TPR = 1 - BPCER(t)`) against False Positive Rate (`FPR = APCER(t)`) as `t` sweeps — using the LIVE-positive convention from `METRICS.md` §4. `AUC` (area under this curve, via trapezoidal integration over the 101 sweep points) is computed and included in `metrics.json` as a supplementary, threshold-independent separability summary.
- **DET curve** (`det_curve.png`): plots `BPCER(t)` (FRR) against `APCER(t)` (FAR) directly, typically on a normal-deviate (probit) axis scale — the standard biometric-literature alternative to ROC, chosen because it visualizes the exact error-rate trade-off (APCER vs. BPCER) the calibration decision in `THRESHOLD_CALIBRATION.md` is built around, rather than the TPR/FPR framing which obscures the operating-point language ("BPCER=3%") used throughout this project.
- Both plots mark the operating point `t^*` explicitly, so a reader can see exactly where the deployed threshold sits relative to the full trade-off curve.

### 9. APCER and BPCER Evaluation (Test Set)

- Computed once, at `t^*`, via `src/metrics.py::compute_apcer_bpcer(test_scores, test_labels, t^*)` — the same function used by calibration (Section 6), guaranteeing identical math.
- `APCER` = fraction of test SPOOF images with `s \ge t^*` (spoof accepted).
- `BPCER` = fraction of test LIVE images with `s < t^*` (live rejected).
- These are the two headline security/usability numbers reported in `metrics.json` and `report.pdf` (Assignment Part D).

### 10. EER Computation (Test Set)

- Reusing the same procedure as `THRESHOLD_CALIBRATION.md` §9, but applied to the test-score sweep from Section 8, giving a **test-set EER** as a secondary, held-out-data cross-check against the validation-set EER already reported during calibration.
- Both the validation-set EER (reported at calibration time) and the test-set EER (reported at evaluation time) are retained in `metrics.json`, distinguished by key name (`calibration.eer` vs. `test.eer`), so a reader can see whether the two splits agree — material disagreement is a signal of validation/test distribution mismatch, worth flagging in `report.pdf` given the very small split sizes (`RISKS_AND_LIMITATIONS.md`).

### 11. Inference Latency Measurement

- Mean wall-clock time for a single forward pass (preprocessing + model inference, excluding one-time model-loading cost) is measured across all test images on CPU, and averaged.
- Reported in `metrics.json` and validated against the <500 ms budget (`REQUIREMENTS.md` NFR-1).

### 11a. Per-Attack-Type APCER Breakdown (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §4)

- `src/metrics.py::compute_apcer_by_attack_type()` groups test-set SPOOF samples by attack sub-type (`print` / `screen`, from `src/dataset.py::infer_attack_type()` — the exact filename-prefix rule already used to build the manifest, never reimplemented) and reports APCER separately per group.
- Rationale: a single pooled APCER can hide a model that defends well against one attack type while being nearly blind to another (assignment report question 5, `RISKS_AND_LIMITATIONS.md` §3.13's small-test-set caveat applies per-subgroup even more sharply than to the pooled number). This is diagnostic, not a new operating point — the single calibrated threshold `t*` still governs the deployed decision; the breakdown only explains *which* attack type is driving the pooled APCER.

### 11b. Bootstrap Confidence Intervals (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §4)

- `src/metrics.py::bootstrap_confidence_interval()` resamples the LIVE and SPOOF test scores independently, with replacement, 2000 times (seeded, `seed=42`, for reproducibility), recomputes APCER/BPCER at `t*` each time, and reports the 95% percentile interval for each.
- Rationale: the assignment's test split is small by construction (`DATASET_STRATEGY.md` §6); a point-estimate APCER of, say, 5% means something very different with a `[2%, 8%]` interval than with a `[0%, 35%]` interval. Reporting the interval alongside the point estimate is standard practice for small-sample biometric evaluation and directly strengthens `report.pdf`'s honesty about what the numbers do and don't support.

### 12. Reporting Strategy

All test-set results are serialized into a single `outputs/metrics/metrics.json`:

```json
{
  "threshold": 0.00,
  "test": {
    "apcer": 0.00,
    "bpcer": 0.00,
    "eer": 0.00,
    "eer_threshold": 0.00,
    "auc": 0.00,
    "mean_inference_latency_ms": 0.00,
    "confusion_matrix": {"tp": 0, "fn": 0, "fp": 0, "tn": 0},
    "apcer_by_attack_type": {"print": 0.00, "screen": 0.00},
    "apcer_ci_95": [0.00, 0.00],
    "bpcer_ci_95": [0.00, 0.00]
  },
  "calibration": {
    "eer": 0.00,
    "eer_threshold": 0.00,
    "apcer_at_threshold": 0.00,
    "bpcer_at_threshold": 0.03
  }
}
```

`report.pdf` draws every quoted number directly from this file (`REQUIREMENTS.md` DOC-1) — no figure in the report is computed independently of this JSON. `apcer_by_attack_type`, `apcer_ci_95`, and `bpcer_ci_95` are additive keys (§11a, §11b); every pre-existing key and its meaning is unchanged.

### 13. Visualization Strategy

| Plot | Purpose | Data Source |
|------|---------|--------------|
| `score_distribution.png` | Shows how well-separated LIVE and SPOOF scores are, and where `t*` sits relative to both distributions | Test scores |
| `apcer_bpcer_curve.png` | Shows the full security/usability trade-off and the chosen operating point | Validation sweep (from calibration) |
| `roc_curve.png` | Standard, audience-familiar summary of separability (AUC) | Test sweep |
| `det_curve.png` | Biometric-standard trade-off view, directly comparable to APCER/BPCER language | Test sweep |
| `confusion_matrix.png` | Concrete, count-level view of the 12-image test set's outcomes at `t*` | Test predictions at `t*` |

Each plot is generated exactly once per `liveness_eval.py` run, via a dedicated function in `src/visualization.py` (`plot_score_distribution`, `plot_apcer_bpcer_curve`, `plot_roc_curve`, `plot_det_curve`, `plot_confusion_matrix`) — one function per plot, no shared plotting state between them.

---

### 14. Why Every Evaluation Metric Matters

| Metric | Why It's Reported |
|--------|---------------------|
| APCER | Directly answers "how much of an attacker's success rate remains at our deployed threshold" — the core security question the entire PAD module exists to answer. |
| BPCER | Confirms the deployed threshold actually respects the 3% usability budget it was calibrated against — a sanity check that calibration and evaluation agree. |
| EER | A threshold-independent separability summary, useful for comparing this model against a future model/backbone without re-deriving an operating point each time. |
| ROC / AUC | A widely recognized, audience-familiar separability summary (useful for a portfolio/interview context even though DET is the more PAD-idiomatic plot). |
| DET curve | The trade-off view directly aligned with the project's own operating-point language (APCER/BPCER), better suited to a biometric-systems audience than ROC. |
| Confusion matrix | Grounds all rate-based metrics in actual counts — critical given how small the test set is, where a percentage alone can be misleading. |
| Inference latency | Confirms the model satisfies the deployment constraint (NFR-1) that partly justified the MobileNetV3-Small backbone choice in the first place (`MODEL_SELECTION.md`). |

Full mathematical definitions, formulas, and PAD-specific interpretation for every metric are in `METRICS.md` — not repeated here to avoid duplicating the single source of truth for metric math.

### 15. Interview Explanation

*"Evaluation is deliberately the only stage that touches the test set, and it touches it exactly once, at the threshold calibration already fixed. I report APCER and BPCER as the headline numbers because they're literally what the business constraint was built around, EER and AUC as separability summaries that don't depend on the operating point, and I keep the confusion matrix front and center because with a 12-image test set, a bare percentage is almost meaningless without the underlying counts next to it."*

### 16. Summary

Evaluation loads the calibrated threshold, scores the untouched test split, applies `t*` for the headline APCER/BPCER/confusion-matrix numbers, separately sweeps test scores for ROC/DET/AUC, reuses the validation sweep for the APCER-BPCER trade-off plot, and serializes everything into `metrics.json` — the single source every figure in `report.pdf` must trace back to.
