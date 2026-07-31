# THRESHOLD_CALIBRATION.md

## Fingerprint Liveness Detection (PAD Module) — Threshold Calibration Methodology

---

### 1. Purpose

This document is the implementation-ready specification for `src/calibration.py`, invoked from `liveness_eval.py` (`PIPELINE_DESIGN.md` §12, `IMPLEMENTATION_ROADMAP.md` M6). It fully specifies how the operating threshold `t*` is derived from validation scores, and how the Equal Error Rate (EER) is separately estimated and reported.

### 2. Scope

Covers score generation on the validation split, the threshold sweep algorithm, operating-point selection at BPCER=3%, EER estimation, and how the calibrated threshold is persisted for use by `liveness_infer.py` and `liveness_eval.py`'s test-set evaluation. Metric formulas themselves (APCER, BPCER, FAR, FRR definitions) are specified once in `METRICS.md` and referenced here, not restated.

---

### 3. Why Threshold Calibration Is Required

A binary classifier's raw output is a continuous score `s = P(\text{LIVE}) \in [0,1]`, not a label — a decision boundary must be chosen to convert it into LIVE/SPOOF. Using the naive default of `t=0.5` (Assignment Part C explicitly forbids this) assumes the model's score distribution is symmetric around a meaningful midpoint, which is never guaranteed for a fine-tuned model on a small, custom dataset. Two systems can share an identical model and produce very different real-world outcomes purely by choice of threshold:

- A low threshold accepts more borderline scores as LIVE → fewer genuine users rejected (low BPCER/FRR), but more spoofs slip through (high APCER/FAR).
- A high threshold rejects more borderline scores as SPOOF → stronger security (low APCER/FAR), but more genuine users are inconvenienced (high BPCER/FRR).

Because APCER and BPCER move in opposite directions as the threshold changes (Section 6), the threshold is a **business decision encoded as a number**, not a modeling detail. This project fixes that business decision as: *accept at most 3% of genuine users being wrongly rejected (BPCER ≤ 3%), then read off how much security that buys (APCER at that point)* — the rationale is detailed in `PROJECT_PLAN.md` §3 ("Key insight — why we fix BPCER, not APCER") and is not re-derived here.

---

### 4. Probability Score Generation

- The **trained checkpoint** (`outputs/checkpoints/liveness_model.pth`, produced by `TRAINING_PIPELINE.md`) is loaded via `src/model.py::load_checkpoint()`.
- Every image in the **validation split** (`data/processed/val/{live,spoof}/`, per `DATASET_STRATEGY.md` §5) is passed through the model using the same base preprocessing as training (`PIPELINE_DESIGN.md` §5 — resize 224×224, normalize; **no augmentation**, consistent with `TRAINING_PIPELINE.md` §7 restricting augmentation to the training loader only).
- The model outputs 2 logits `[live_logit, spoof_logit]`; a softmax converts these to probabilities, and `s = \text{softmax}(\text{logits})_{\text{live}}` is retained as the liveness score — this is the exact convention fixed in `PIPELINE_DESIGN.md` §16 ("higher score = more likely LIVE").
- Each validation image's `(filepath, true_label, score)` triple is collected into an in-memory array for the sweep in Section 6; no intermediate file is required since this array is short-lived within a single `liveness_eval.py` run.

### 5. Validation Score Analysis

Before the sweep, `src/calibration.py` reports (to console/log, for diagnostic purposes only — not written to `metrics.json`, which is reserved for test-set results per `REQUIREMENTS.md` OR-3):

- Mean and standard deviation of LIVE scores and SPOOF scores separately.
- Whether the two distributions show any separation at all (i.e., `mean(LIVE scores) > mean(SPOOF scores)`) — if this check fails, it signals the model has not learned a useful decision boundary, and calibration would produce a degenerate threshold (Section 8, edge case).

This step is purely diagnostic and exists to catch a broken training run *before* investing effort in interpreting a calibration result derived from an undiscriminating model.

### 6. Threshold Search Strategy

The full sweep procedure (already fixed in `PIPELINE_DESIGN.md` §12, restated here at implementation precision):

1. Generate 101 candidate thresholds: `t \in \{0.00, 0.01, 0.02, \dots, 1.00\}`.
2. For each `t`, using `src/metrics.py::compute_apcer_bpcer(scores, labels, t)`:
   - `BPCER(t)` = fraction of LIVE validation images with `s < t`.
   - `APCER(t)` = fraction of SPOOF validation images with `s \ge t`.
3. Both curves are **monotonic** by construction: as `t` increases, strictly more LIVE images fall below it (`BPCER(t)` is non-decreasing) and strictly fewer SPOOF images meet or exceed it (`APCER(t)` is non-increasing). This monotonicity is what guarantees a well-defined "largest `t` satisfying a BPCER ceiling" (Section 7) and a well-defined EER crossing point (Section 9).
4. The full 101-point sweep (`t, APCER(t), BPCER(t)`) is retained in memory and passed to `src/visualization.py` for the `apcer_bpcer_curve.png` plot (`EVALUATION_PLAN.md` §7) — the sweep is computed once and reused for both threshold selection and plotting, never recomputed.

```mermaid
flowchart TD
    A[Load trained checkpoint] --> B[Score every validation image:\ns = P(LIVE)]
    B --> C[Sweep t = 0.00 to 1.00, step 0.01]
    C --> D["At each t: compute BPCER(t), APCER(t)\nvia src/metrics.py"]
    D --> E["Select t* = largest t where BPCER(t) <= 0.03"]
    D --> F["Locate EER: t where APCER(t) ~= BPCER(t)"]
    E --> G[Report APCER(t*) as security metric]
    F --> H[Report EER rate and EER threshold]
    E --> I[Write t* into configs/config.yaml\ncalibration.threshold]
    I --> J[liveness_infer.py and liveness_eval.py\ntest-set stage read t* from config]
```

### 7. FAR / FRR Relationship

This project uses the biometric-standard mapping between generic verification terminology and PAD-specific terminology, with **LIVE treated as the positive/genuine class** (consistent with the score convention `s = P(\text{LIVE})` and the "accept if `s \ge t`" decision rule). The full derivation and confusion-matrix layout is given once, authoritatively, in `METRICS.md` §4; the relationship used throughout calibration is:

| Biometric Term | PAD-Specific Term | Meaning | Behavior as `t` increases |
|-----------------|---------------------|---------|------------------------------|
| FAR (False Acceptance Rate) | **APCER** | Spoof wrongly accepted as LIVE | Decreases (stricter gate) |
| FRR (False Rejection Rate) | **BPCER** | Genuine LIVE wrongly rejected as SPOOF | Increases (stricter gate) |

FAR and FRR (equivalently APCER and BPCER) always move in opposite directions as `t` changes — this inverse relationship is the entire reason a *fixed* operating point must be chosen deliberately (Section 3) rather than optimized as if minimizing both simultaneously were possible.

### 8. Operating Point Selection (BPCER = 3%)

- **Selection rule:** `t^* = \max\{\, t \in [0.00, 1.00] : BPCER(t) \le 0.03 \,\}`, i.e., the *largest* threshold in the sweep that still keeps the false-rejection rate at or under the fixed 3% budget.
- **Why the largest, not just any, qualifying threshold:** among all thresholds that satisfy the BPCER ≤ 3% business constraint, the largest one is the *strictest* gate still compliant with that constraint — and since APCER is non-increasing in `t` (Section 6), the largest qualifying `t` is also the one that **minimizes APCER** subject to the BPCER ceiling. This is the correct interpretation of "fix BPCER, then get the best security (APCER) you can."
- **Reported result:** `APCER(t^*)` is the headline security metric at the assignment's fixed operating point (Assignment Part C, item 6).
- **Degenerate edge case:** because `BPCER(0.00) = 0` always holds (no score is `< 0.00`), a qualifying threshold always exists even in the worst case (`t^*` could resolve to `0.00`). If the sweep only ever satisfies the constraint at very low thresholds (e.g., `t^* \le 0.05`), this is a signal — surfaced in the console diagnostic of Section 5 and discussed in `RISKS_AND_LIMITATIONS.md` — that the model's score distributions are poorly separated, not a failure of the calibration procedure itself.

### 9. Equal Error Rate (EER) Estimation

- The EER is the point where `APCER(t) = BPCER(t)` (equivalently, `FAR = FRR`) — the threshold-independent, single-number summary of the model's overall separability, conventionally used to compare models independent of any business-specific operating point.
- **Estimation procedure:** iterate the 101-point sweep in ascending `t`; because `BPCER(t) - APCER(t)` is non-decreasing (from negative or zero at `t=0.00` to positive or zero at `t=1.00`, by the monotonicity in Section 6), locate the smallest `t` where this difference changes sign (or reaches exactly zero). The **EER rate** is reported as the mean of `APCER(t)` and `BPCER(t)` at that grid point (or, if the sign change falls between two adjacent grid points, linear interpolation between them for a more precise estimate); the corresponding `t` is reported as the **EER threshold**.
- **The EER threshold is a diagnostic/reporting reference point — it is never used as the deployment threshold.** The deployment threshold is always `t^*` from Section 8, because the project's fixed business requirement is BPCER ≤ 3%, not "APCER = BPCER" (`PROJECT_PLAN.md` §3). Reporting both numbers side by side (Assignment Part C, item 7) lets a reader compare "the threshold we actually deploy at" against "the model's best-possible balanced operating point."

### 10. Deployment Threshold Selection

- The deployment threshold is **exclusively** `t^*` from Section 8 (BPCER=3% operating point) — this is the value written to `configs/config.yaml`'s `calibration.threshold` field (`PROJECT_STRUCTURE.md` §7) after calibration completes.
- `liveness_infer.py` and the test-set evaluation stage of `liveness_eval.py` (`EVALUATION_PLAN.md` §5) read this single persisted value; neither script independently recomputes or overrides it. This guarantees the threshold used for real inference decisions always matches the one whose APCER was reported in calibration — the exact metric-drift failure mode `SYSTEM_ARCHITECTURE.md` §8 identifies as the reason `src/metrics.py` and the calibration/eval split exist in the first place.

### 11. Expected Outputs

| Output | Destination |
|--------|-------------|
| Calibrated threshold `t*` | `configs/config.yaml` → `calibration.threshold` |
| APCER at `t*` (validation) | Console/log during calibration; final authoritative APCER is the **test-set** value reported in `outputs/metrics/metrics.json` (`EVALUATION_PLAN.md`) |
| EER rate + EER threshold | `outputs/metrics/metrics.json` |
| Full threshold sweep (101 points) | Passed in-memory to `src/visualization.py` for `apcer_bpcer_curve.png` |

### 12. Reproducibility Considerations

- Calibration operates on the validation split as fixed by `manifest.csv` (`DATASET_STRATEGY.md` §11) — since the split is persisted, the same images are scored on every calibration run given the same trained checkpoint.
- Given a fixed checkpoint and a fixed validation split, the 101-point sweep, `t^*`, and the EER are fully deterministic — no randomness is introduced anywhere in `src/calibration.py`.
- If `liveness_train.py` is rerun (producing a new checkpoint from the same seeded procedure), calibration must be rerun before evaluation or inference, since `t^*` is specific to the checkpoint's score distribution — this is why calibration is a distinct pipeline stage rather than a one-time constant.

---

### 13. Interview Explanation

*"Threshold calibration is where I encode the actual security policy. I don't pick 0.5, and I don't try to jointly minimize both error types — I sweep 101 thresholds, find every one that keeps false rejection of real users at or under 3%, and take the strictest one that still qualifies, because APCER only gets better as I tighten the threshold. Then I separately report the EER as a threshold-independent 'how good is this model overall' number, but I never deploy at the EER threshold — deployment always uses the BPCER=3% point, because that's the actual business constraint, not the mathematically 'balanced' one."*

### 14. Summary

Calibration scores the validation split with the trained model, sweeps 101 thresholds computing APCER(t) and BPCER(t) via `src/metrics.py`, selects the largest threshold satisfying BPCER ≤ 3% as the deployment operating point `t*`, separately locates the EER as a diagnostic reference, and persists `t*` to `configs/config.yaml` as the single source of truth consumed by inference and test-set evaluation.
