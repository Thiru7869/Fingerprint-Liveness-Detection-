# METRICS.md

## Fingerprint Liveness Detection (PAD Module) — Metrics Reference

---

### 1. Purpose

This document is the single authoritative reference for every evaluation metric used in this project. `THRESHOLD_CALIBRATION.md` and `EVALUATION_PLAN.md` reference this document rather than restating formulas — if a number needs explaining, its definition lives here.

### 2. Scope

Covers definition, formula, interpretation, advantages, limitations, and PAD relevance for: Accuracy, Precision, Recall, F1 Score, APCER, BPCER, ACER, FAR, FRR, TPR, FPR, ROC Curve, AUC, DET Curve, and EER. Does not cover *when* each metric is computed in the pipeline (see `EVALUATION_PLAN.md` and `THRESHOLD_CALIBRATION.md`).

---

### 3. Score and Decision Convention (Read First)

All metrics below assume the conventions already fixed in Phase 1 and `TRAINING_PIPELINE.md`/`THRESHOLD_CALIBRATION.md`:

- The model produces a liveness score `s = P(\text{LIVE}) \in [0,1]`.
- Decision rule at threshold `t`: predicted class is **LIVE** if `s \ge t`, otherwise **SPOOF**.
- **LIVE is treated as the positive class** for every standard binary-classification metric in this document (Accuracy, Precision, Recall, F1, TPR, FPR, ROC, AUC), because the score is defined as `P(\text{LIVE})` and the threshold functions as an *acceptance* threshold for the genuine/live class — the natural biometric-verification framing (accept a genuine user, reject an impostor/attack).

Under this convention, the confusion matrix is:

| | Predicted LIVE (`s ≥ t`) | Predicted SPOOF (`s < t`) |
|---|---|---|
| **Actual LIVE** | TP (genuine correctly accepted) | FN (genuine wrongly rejected) |
| **Actual SPOOF** | FP (spoof wrongly accepted) | TN (spoof correctly rejected) |

This single table is the basis for every formula below — no metric in this document uses a different positive-class convention.

---

### 4. Metric Definitions

#### 4.1 Accuracy

- **Definition:** Fraction of all predictions (LIVE or SPOOF) that are correct.
- **Formula:** `\text{Accuracy} = \dfrac{TP + TN}{TP + TN + FP + FN}`
- **Interpretation:** Overall correctness across both classes, unweighted by class importance.
- **Advantages:** Simple, universally understood, useful as a first-pass sanity check during training (`TRAINING_PIPELINE.md` §13).
- **Limitations:** Treats a missed spoof (security failure) and a rejected genuine user (usability failure) as equally costly — which is false in a PAD context (`PROJECT_PLAN.md` §3). Also misleading under class imbalance, though this project's balanced dataset design (`DATASET_STRATEGY.md` §10) limits that specific risk.
- **PAD Relevance:** Reported only as a coarse training-time health signal (`TRAINING_PIPELINE.md` §13); never used as a deployment decision metric or reported as a headline result.
- **Interview Explanation:** *"Accuracy tells me the model is learning something during training, but I don't use it to decide the operating threshold — APCER and BPCER measure the two failure modes separately because they have completely different real-world costs."*

#### 4.2 Precision

- **Definition:** Of all samples predicted LIVE, the fraction that are actually LIVE.
- **Formula:** `\text{Precision} = \dfrac{TP}{TP + FP}`
- **Interpretation:** How trustworthy a "LIVE" prediction is.
- **Advantages:** Directly relevant to the cost of false acceptance (a spoof let through as "LIVE" is exactly an `FP`).
- **Limitations:** Says nothing about how many genuine users were wrongly rejected (ignores `FN`) — must be paired with Recall.
- **PAD Relevance:** Low precision means many "LIVE" verdicts are actually spoofs slipping through — conceptually adjacent to APCER (Section 4.5), though not threshold-fixed the way APCER is.
- **Interview Explanation:** *"Precision on the LIVE class answers 'when the system says live, can I trust it?' — which is really asking the same underlying question as APCER, just from the predicted-label side instead of the true-label side."*

#### 4.3 Recall (Sensitivity, True Positive Rate)

- **Definition:** Of all actually-LIVE samples, the fraction correctly predicted LIVE.
- **Formula:** `\text{Recall} = \dfrac{TP}{TP + FN} = TPR`
- **Interpretation:** Identical to `1 - \text{BPCER}` under this project's convention — the genuine-user acceptance rate.
- **Advantages:** Directly interpretable as user convenience (higher recall = fewer genuine users rejected).
- **Limitations:** Says nothing about spoof rejection (ignores `FP`/`TN`) — must be paired with a spoof-side metric (APCER).
- **PAD Relevance:** Recall = `1 - \text{BPCER}` = Genuine Acceptance Rate (GAR); reported implicitly whenever BPCER is reported.
- **Interview Explanation:** *"Recall here is exactly the flip side of BPCER — reporting one is the same information as the other, just framed as 'accept rate' instead of 'reject rate.'"*

#### 4.4 F1 Score

- **Definition:** Harmonic mean of Precision and Recall.
- **Formula:** `F_1 = 2 \cdot \dfrac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}`
- **Interpretation:** A single number balancing false acceptance and false rejection *without* a stated business preference between them.
- **Advantages:** More robust than Accuracy under imbalance; convenient for quick model comparison.
- **Limitations:** Same fundamental issue as Accuracy for this project — it implicitly weighs a security failure (accepting a spoof) and a usability failure (rejecting a genuine user) as interchangeable, whereas this project explicitly fixes the usability failure rate (BPCER ≤ 3%) as a hard constraint rather than something to trade off freely (`PROJECT_PLAN.md` §3).
- **PAD Relevance:** Reported as a supplementary, non-authoritative summary statistic only — never used to select the operating threshold.
- **Interview Explanation:** *"F1 is a fine general-purpose classification metric, but it isn't PAD-native — it doesn't know that a false rejection and a false acceptance shouldn't be weighed equally in a security context, which is exactly why we don't use it to pick the threshold."*

#### 4.5 APCER (Attack Presentation Classification Error Rate)

- **Definition:** Fraction of spoof (attack) presentations wrongly classified as LIVE.
- **Formula:** `\text{APCER} = \dfrac{FP}{FP + TN}`
- **Interpretation:** The **security metric** — the rate at which the system lets an attack through. Equivalent to `\text{FAR}` and to `\text{FPR}` under this project's LIVE-positive convention (Section 4.9, 4.10).
- **Advantages:** PAD-standard, ISO/IEC 30107-3-aligned terminology; directly answers "how often does a spoof succeed."
- **Limitations:** A single aggregate APCER can hide large differences between attack sub-types (e.g., very low APCER against printed photos but high APCER against screen replay) — this project's per-sub-type-stratified dataset (`DATASET_STRATEGY.md` §4) is designed so this can be checked, and the difference across attack types is discussed in `report.pdf` (report question 5). This check is implemented, not just designed-for: `src/metrics.py::compute_apcer_by_attack_type()` reports APCER separately per attack sub-type into `metrics.json`'s `apcer_by_attack_type` key (`EVALUATION_PLAN.md` §11a).
- **PAD Relevance:** The headline number reported at the calibrated operating point (`THRESHOLD_CALIBRATION.md` §8, `EVALUATION_PLAN.md` §9), alongside a bootstrap 95% confidence interval (`metrics.json`'s `apcer_ci_95`/`bpcer_ci_95` keys, `EVALUATION_PLAN.md` §11b) given how small the test split is (`RISKS_AND_LIMITATIONS.md` §3.13).
- **Interview Explanation:** *"APCER is the number that answers the question this whole assignment exists to answer: if someone shows my system a printed photo or a screen replay, how often does it get in?"*

#### 4.6 BPCER (Bona-fide Presentation Classification Error Rate)

- **Definition:** Fraction of genuine (bona fide) presentations wrongly classified as SPOOF.
- **Formula:** `\text{BPCER} = \dfrac{FN}{TP + FN}`
- **Interpretation:** The **usability metric** — the rate at which a real user is wrongly rejected. Equivalent to `\text{FRR}` and to `1 - \text{TPR}` under this project's convention.
- **Advantages:** PAD-standard terminology; directly answers "how often does a real user get annoyingly rejected."
- **Limitations:** Like APCER, a single aggregate figure can mask variation across capture conditions (angle, lighting) — mitigated here by deliberately varying capture conditions during collection (`DATASET_STRATEGY.md` §12).
- **PAD Relevance:** The metric this project fixes as a hard constraint (≤ 3%) before reading off APCER (`PROJECT_PLAN.md` §3, `THRESHOLD_CALIBRATION.md` §8).
- **Interview Explanation:** *"BPCER is the 'how annoying is this to a real user' number. We fix it first because user friction has a hard business ceiling — nobody tolerates a security gate that rejects real users 20% of the time — and then we ask how much security we can still get without crossing that ceiling."*

#### 4.7 ACER (Average Classification Error Rate)

- **Definition:** The unweighted mean of APCER and BPCER at a given threshold.
- **Formula:** `\text{ACER} = \dfrac{\text{APCER} + \text{BPCER}}{2}`
- **Interpretation:** A single-number summary of overall PAD error at one specific operating point — useful for quick model-to-model comparison at a *shared* threshold, but not for expressing the deliberate asymmetry this project's calibration policy is built on.
- **Advantages:** Common in PAD literature (ISO/IEC 30107-3) as a headline comparison number between competing PAD systems evaluated at the same operating point.
- **Limitations:** By averaging the two error types equally, ACER hides the asymmetric business preference this project encodes (BPCER fixed at 3%, APCER left to fall where it may) — for that reason, ACER is **not** used to select the threshold and is reported only as a supplementary, non-authoritative figure alongside APCER and BPCER in `metrics.json`, never as a replacement for reporting them individually.
- **PAD Relevance:** Included for completeness and comparability with other PAD systems/papers a reader might benchmark against; the assignment itself does not require it.
- **Interview Explanation:** *"ACER is the metric you'd quote if you wanted one number to compare two PAD systems evaluated at the same threshold. I report it, but I don't calibrate against it — averaging APCER and BPCER together would throw away the exact asymmetry (fix BPCER, optimize APCER) the whole calibration policy is built on."*

#### 4.8 FAR (False Acceptance Rate)

- **Definition:** Generic biometric-verification term for the rate at which an impostor/attack is wrongly accepted.
- **Formula:** `\text{FAR} = \dfrac{FP}{FP + TN}` — numerically identical to APCER under this project's convention (Section 4.5).
- **Interpretation:** Same as APCER; FAR is the general biometrics term, APCER is the PAD-specific term for the same quantity when the "impostor" is specifically a presentation attack rather than a different genuine person.
- **Advantages / Limitations:** Same as APCER (Section 4.5).
- **PAD Relevance:** Used in this project's documentation only to explicitly bridge generic biometric terminology and PAD-specific terminology (`THRESHOLD_CALIBRATION.md` §7) — `metrics.json` and `report.pdf` use the term **APCER**, not FAR, to avoid maintaining two names for one number.
- **Interview Explanation:** *"FAR and APCER are the same rate — FAR is the term you'd use in a general face/fingerprint/voice verification system, APCER is the ISO PAD-specific term for the same failure when the impostor is a spoof rather than a different person. I standardize on APCER throughout this project's outputs."*

#### 4.9 FRR (False Rejection Rate)

- **Definition:** Generic biometric-verification term for the rate at which a genuine user is wrongly rejected.
- **Formula:** `\text{FRR} = \dfrac{FN}{TP + FN}` — numerically identical to BPCER under this project's convention (Section 4.6).
- **Interpretation / Advantages / Limitations:** Same as BPCER.
- **PAD Relevance:** As with FAR/APCER, this project standardizes on **BPCER** as the reported term; FRR is documented here only to make the terminology bridge explicit.
- **Interview Explanation:** *"FRR is the general biometrics term for what PAD calls BPCER. I use BPCER everywhere in the code and report because that's the vocabulary the assignment specifies."*

#### 4.10 TPR (True Positive Rate) and FPR (False Positive Rate)

- **Definitions (LIVE-positive convention):**
  - `\text{TPR} = \dfrac{TP}{TP + FN} = \text{Recall} = 1 - \text{BPCER}`
  - `\text{FPR} = \dfrac{FP}{FP + TN} = \text{APCER}`
- **Interpretation:** TPR is the genuine-acceptance rate; FPR is the spoof-acceptance rate. These are the two axes of the ROC curve (Section 4.11).
- **Advantages:** Standard, widely understood outside biometrics specifically — useful for an audience unfamiliar with APCER/BPCER terminology.
- **Limitations:** Framed around a generic "positive/negative" split that requires an explicit convention statement (Section 3) to avoid ambiguity — without stating LIVE-as-positive, TPR/FPR could easily be miscomputed with the classes flipped.
- **PAD Relevance:** Used exclusively to construct the ROC curve and AUC (`EVALUATION_PLAN.md` §8); APCER/BPCER remain the terms used for the fixed operating-point report.
- **Interview Explanation:** *"TPR and FPR are just BPCER and APCER wearing their general machine-learning clothes — TPR = 1 minus BPCER, FPR = APCER, given that I treat LIVE as the positive class because the score itself is defined as P(live)."*

#### 4.11 ROC Curve (Receiver Operating Characteristic)

- **Definition:** Plot of TPR (Y-axis) against FPR (X-axis) as the decision threshold sweeps its full range.
- **Formula:** Parametric curve `\{(FPR(t), TPR(t)) : t \in [0,1]\}`.
- **Interpretation:** Visualizes the full achievable trade-off between genuine acceptance and spoof acceptance across every possible threshold, independent of any one operating point.
- **Advantages:** Widely recognized outside biometrics; threshold-independent; supports the single-number AUC summary.
- **Limitations:** Can look deceptively strong under class imbalance (not a major concern here given the project's balanced dataset, `DATASET_STRATEGY.md` §10); doesn't natively speak APCER/BPCER vocabulary, which is why the DET curve (Section 4.13) is also produced.
- **PAD Relevance:** Supplementary visualization (`EVALUATION_PLAN.md` §8) alongside the assignment-required APCER-BPCER curve; generated from the same test-score threshold sweep.
- **Interview Explanation:** *"The ROC curve is the general-audience version of the same trade-off the APCER-BPCER curve shows — same underlying sweep, just plotted as TPR/FPR instead of BPCER/APCER."*

#### 4.12 AUC (Area Under the ROC Curve)

- **Definition:** Integral of the ROC curve over `FPR \in [0,1]`.
- **Formula:** `\text{AUC} = \int_0^1 \text{TPR}(FPR) \, d(FPR)`, estimated numerically via trapezoidal integration over the 101-point sweep.
- **Interpretation:** Probability that a randomly chosen LIVE sample receives a higher score than a randomly chosen SPOOF sample; `1.0` is perfect separation, `0.5` is no better than chance.
- **Advantages:** Single-number, threshold-independent separability summary; standard for comparing models/backbones.
- **Limitations:** Does not indicate performance at any specific operating point — a high AUC does not guarantee a *good* APCER at the specific BPCER=3% point this project requires.
- **PAD Relevance:** Reported as a supplementary separability summary in `metrics.json`; never substituted for the operating-point APCER/BPCER report.
- **Interview Explanation:** *"AUC tells me how separable the two classes are overall, but it can't tell me what APCER I get at exactly BPCER=3% — that's why it's supplementary, not authoritative."*

#### 4.13 DET Curve (Detection Error Tradeoff)

- **Definition:** Plot of BPCER (Y-axis, equivalently FRR) against APCER (X-axis, equivalently FAR) as the threshold sweeps, conventionally on a normal-deviate (probit) axis scale.
- **Formula:** Parametric curve `\{(APCER(t), BPCER(t)) : t \in [0,1]\}`.
- **Interpretation:** The biometric-literature-standard visualization of the exact trade-off this project's calibration policy is built around — directly comparable to `apcer_bpcer_curve.png` (which plots the same two quantities on linear rather than probit axes).
- **Advantages:** Uses PAD-native vocabulary directly (APCER/BPCER, not TPR/FPR); the probit scale better separates curve behavior near the extremes (very low error rates), which is exactly the operating region a well-calibrated PAD system lives in.
- **Limitations:** Less familiar to a general ML audience than ROC — this is precisely why both are produced (`EVALUATION_PLAN.md` §8).
- **PAD Relevance:** Supplementary, biometric-idiomatic view of the identical trade-off the assignment's required `apcer_bpcer_curve.png` shows.
- **Interview Explanation:** *"The DET curve is the same information as the APCER-BPCER curve, just on the axis scale and terminology biometric engineers actually use in papers — I include both so the plot set works for a general ML reviewer and a biometrics-specialist reviewer equally well."*

#### 4.14 EER (Equal Error Rate)

- **Definition:** The error rate at the threshold where APCER equals BPCER (equivalently FAR = FRR).
- **Formula:** `\text{EER} = \text{APCER}(t_{EER}) = \text{BPCER}(t_{EER})`, where `t_{EER}` is the threshold solving `\text{APCER}(t) = \text{BPCER}(t)`.
- **Interpretation:** A single, business-agnostic number summarizing overall model separability at its most "balanced" point — useful for comparing this model against a future model/backbone without needing to agree on an operating policy first.
- **Advantages:** Threshold-independent (in the sense that it doesn't depend on a chosen business policy), standard in biometrics literature for cross-system comparison.
- **Limitations:** The EER operating point is **not** used for deployment in this project — it treats a false acceptance and a false rejection as equally undesirable, which directly contradicts the deliberate, fixed asymmetry (`PROJECT_PLAN.md` §3) that BPCER=3% calibration encodes. Reporting EER without also reporting the BPCER=3% operating-point APCER (which this project always does, per `THRESHOLD_CALIBRATION.md` §9–§10) would understate the project's actual deployed security posture or overstate its usability, depending on which side of the EER the deployed threshold falls.
- **PAD Relevance:** Explicitly required by Assignment Part C, item 7; reported alongside, never instead of, the BPCER=3% operating-point APCER.
- **Interview Explanation:** *"EER is the textbook 'how good is this biometric system' number, but it isn't the number that determines what threshold we ship — that's still BPCER=3%. I report EER because it's diagnostic and comparable across models, but the deployment decision is driven entirely by the fixed usability budget."*

---

### 5. Summary Table — All Metrics at a Glance

| Metric | Formula | Positive Class | Used For Threshold Selection? | Reported Where |
|--------|---------|------------------|----------------------------------|-------------------|
| Accuracy | `(TP+TN)/(TP+TN+FP+FN)` | LIVE | No | Training log only |
| Precision | `TP/(TP+FP)` | LIVE | No | Supplementary |
| Recall (TPR) | `TP/(TP+FN)` | LIVE | No (`=1-BPCER`) | Implicit via BPCER |
| F1 | Harmonic mean of Precision/Recall | LIVE | No | Supplementary |
| **APCER** | `FP/(FP+TN)` | LIVE | Read off at `t*` | `metrics.json`, `report.pdf` |
| **BPCER** | `FN/(TP+FN)` | LIVE | **Yes — fixed at ≤3%** | `metrics.json`, `report.pdf` |
| ACER | `(APCER+BPCER)/2` | LIVE | No | Supplementary |
| FAR | `FP/(FP+TN)` (=APCER) | LIVE | No (terminology bridge only) | Documentation only |
| FRR | `FN/(TP+FN)` (=BPCER) | LIVE | No (terminology bridge only) | Documentation only |
| FPR | `FP/(FP+TN)` (=APCER) | LIVE | No | ROC/DET axis |
| TPR | `TP/(TP+FN)` (=1-BPCER) | LIVE | No | ROC axis |
| ROC / AUC | Sweep of TPR vs FPR | LIVE | No | `roc_curve.png`, `metrics.json` |
| DET | Sweep of BPCER vs APCER | LIVE | No | `det_curve.png` |
| **EER** | `t` where `APCER(t)=BPCER(t)` | LIVE | No (diagnostic reference only) | `metrics.json`, `report.pdf` |

---

### 6. Best Practices Reflected

- One confusion-matrix convention (LIVE-positive) used consistently for every derived metric — no metric in this document silently flips the convention.
- APCER/BPCER are computed by a single shared implementation (`src/metrics.py`), never re-derived independently for ROC, DET, or ACER.
- Threshold selection is driven exclusively by BPCER/APCER (the assignment's actual policy); Accuracy, F1, and ACER are explicitly documented as non-authoritative for that decision.

### 7. Interview Explanation (Document-Level)

*"I keep one confusion-matrix convention — LIVE as positive — for every metric in this project, and I'm explicit that FAR/FRR/TPR/FPR are the same numbers as APCER/BPCER under that convention, just different vocabularies. That explicitness is what prevents the classic PAD bug of accidentally computing APCER and FPR with flipped classes and getting a security metric that's silently the wrong number."*

### 8. Summary

Fourteen metrics are defined under one fixed LIVE-positive convention. APCER and BPCER are the two metrics that actually drive the deployment threshold; EER, AUC, ACER, and standard classification metrics are retained as diagnostic and comparison references, explicitly marked as non-authoritative for threshold selection.
