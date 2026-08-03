# RISKS_AND_LIMITATIONS.md

## Fingerprint Liveness Detection (PAD Module) — Risk Assessment

---

### 1. Purpose

This document is a professional engineering assessment of the risks and limitations inherent to this project's dataset, model, calibration, and deployment scope. It exists so that every reported metric (`METRICS.md`, `EVALUATION_PLAN.md`) is read with an accurate understanding of what it does and does not prove — and so `report.pdf`'s answer to report question 7 ("what would you do differently with 3 months and a proper dataset") is grounded in specific, already-identified gaps rather than generic caveats.

### 2. Scope

Covers dataset, model, calibration, computational, reproducibility, ethical, and deployment risks specific to this project as scoped in `PROJECT_PLAN.md`. Does not cover risks of systems outside this repository (e.g., the upstream SDK this module would eventually gate).

---

### 3. Risk Register

#### 3.1 Dataset Size

- **Description:** The target dataset (`DATASET_STRATEGY.md` §4) contains 40 LIVE + 40 SPOOF images, yielding a 12-image test set and a 12-image validation set.
- **Impact:** APCER, BPCER, and EER estimates carry wide confidence intervals at this scale — a single misclassified test image shifts APCER or BPCER by roughly 8 percentage points (1-in-12). Reported metrics describe this specific sample, not a statistically robust population estimate.
- **Mitigation:** Dataset size is targeted above the assignment's stated 30/30 minimum specifically to reduce (not eliminate) this effect (`DATASET_STRATEGY.md` §4). The limitation is disclosed explicitly in `report.pdf` rather than presented as a robust production benchmark. No synthetic inflation of sample count (e.g., heavy duplication via augmentation counted as "more data") is used to mask this — augmentation is applied only within training, never to inflate reported validation/test counts.

#### 3.2 Spoof Diversity

- **Description:** The dataset covers exactly two attack types — printed-photo and screen-replay (`DATASET_STRATEGY.md` §4) — both 2D presentation attacks captured via phone camera.
- **Impact:** The model is not exposed to, and its APCER says nothing about, other presentation attack instruments: 3D printed/silicone finger molds, gelatin fingerprint replicas, latex overlays, or high-resolution professional print attacks. A model that performs well against this project's two attack types may fail against a 3D mold, since the discriminative cues differ substantially (2D attacks primarily present flatness/moiré/print-dot cues; 3D molds can replicate ridge depth and texture much more convincingly).
- **Mitigation:** This limitation is disclosed directly in `report.pdf` (report question 5), which explicitly ranks 3D mold attacks as the hardest of the three to defend against for exactly this reason — the model has no training signal for that attack class. No claim of generalized PAD robustness beyond the two collected attack types is made anywhere in this project's documentation or report.

#### 3.3 Sensor Dependency

- **Description:** All data (LIVE and SPOOF) is captured via a single phone camera, in a contactless framing, rather than a contact fingerprint scanner.
- **Impact:** Findings may not transfer to contact-scanner-based production biometric hardware, which captures fundamentally different image characteristics (direct ridge-valley contact impressions vs. photographic reflectance/texture). A model tuned on phone-camera captures could perform very differently — better or worse — on scanner imagery.
- **Mitigation:** This is an accepted, explicitly disclosed scope limitation (`DATASET_STRATEGY.md` §3, `REQUIREMENTS.md` §13) — the assignment itself frames this scenario as contactless, and Option B (SOCOFing scanner data) is documented as not representative of it either. The project's stated purpose is to demonstrate PAD methodology correctly, not to deliver a sensor-validated production system.

#### 3.4 Illumination Effects

- **Description:** Phone-camera fingertip capture is sensitive to lighting variation (glare, shadow, color temperature), which can alter score distributions in ways unrelated to true liveness.
- **Impact:** A model could learn illumination artifacts specific to the collection environment as a shortcut feature, rather than genuine live-vs-spoof texture cues — inflating apparent accuracy on this dataset while failing to generalize to different lighting conditions.
- **Mitigation:** Data collection deliberately varies angle, lighting, and distance across captures (`DATASET_STRATEGY.md` §4, §12); augmentation includes brightness/contrast jitter specifically to reduce sensitivity to lighting as a shortcut feature (`TRAINING_PIPELINE.md` §7). Neither measure eliminates the risk at this dataset scale — it is reduced, not resolved, and is named explicitly here rather than assumed away.

#### 3.5 Overfitting

- **Description:** Full fine-tuning of a ~2.5M-parameter backbone (`MODEL_SELECTION.md` §5) on ~56 training images (`DATASET_STRATEGY.md` §6) carries meaningful overfitting risk over 20+ epochs.
- **Impact:** Training loss may continue decreasing while validation loss stagnates or worsens, producing a model that has memorized specific training images rather than learned generalizable liveness cues — inflating training-time metrics without corresponding real-world performance.
- **Mitigation:** Checkpoint selection uses the epoch with lowest **validation** loss, not final-epoch or training-loss (`TRAINING_PIPELINE.md` §15), directly guarding against selecting an overfit late-epoch checkpoint. Augmentation increases effective training diversity (`TRAINING_PIPELINE.md` §7). MobileNetV3-Small's comparatively low parameter count was itself selected partly to reduce this risk relative to heavier backbones (`MODEL_SELECTION.md` §4). No additional regularization (dropout tuning, weight decay, early stopping beyond best-checkpoint selection) is introduced, since the assignment fixes the optimizer/LR/epoch count and this project does not deviate from those fixed hyperparameters (`PROJECT_PLAN.md` §11) — this is a deliberate trade-off, not an oversight.

#### 3.6 Threshold Sensitivity

- **Description:** The threshold sweep operates on a discrete 0.01 grid over a 12-image validation set (`THRESHOLD_CALIBRATION.md` §6), meaning `BPCER(t)` can only take values that are multiples of `1/12 ≈ 8.3\%` as `t` crosses each individual validation image's score.
- **Impact:** The "largest `t` with `BPCER(t) \le 0.03`" rule (`THRESHOLD_CALIBRATION.md` §8) is calibrated against a validation set too small to realize BPCER values finer than ~8.3% increments — in practice, at this scale, the achievable BPCER values are `\{0\%, 8.3\%, 16.7\%, \dots\}`, so the calibrated threshold effectively targets the largest `t` with `BPCER(t) = 0\%` (since 3% falls between the achievable 0% and 8.3% steps). The reported "BPCER ≤ 3%" operating point is real and correctly computed, but its practical resolution is coarser than the 1% sweep granularity suggests.
- **Mitigation:** This is disclosed explicitly rather than concealed by the fine 0.01 sweep resolution, which measures `t` finely even though the achievable BPCER values it produces are coarse at this dataset size. A larger validation set (Section 3.13) would resolve this by allowing finer-grained achievable BPCER values.

#### 3.7 Class Imbalance

- **Description:** The project targets 1:1 LIVE:SPOOF balance, and 1:1 print:screen balance within SPOOF (`DATASET_STRATEGY.md` §10), which is the primary imbalance risk this design already addresses directly.
- **Impact:** A secondary, harder-to-mitigate imbalance risk remains at the **subject** level: if LIVE images come from a single person's fingertip (or a small number of people), the model may learn subject-specific skin texture rather than generalizable liveness cues, which is a form of imbalance not addressed by class-level balancing alone.
- **Mitigation:** Class-level (LIVE/SPOOF) and attack-sub-type-level balance is structurally guaranteed by the stratified split (`DATASET_STRATEGY.md` §6). Subject-level diversity is not structurally guaranteed at this assignment's scale and is disclosed as a generalization limitation (Section 3.8), not claimed as solved.

#### 3.8 Generalization

- **Description:** With data from one or a small number of subjects, one phone camera, and one collection session's environment, the model's demonstrated performance describes this specific narrow population and capture setup.
- **Impact:** No claim can be made about performance across different skin tones, finger sizes, age groups, camera models, or environments — a production PAD system would need evaluation across all of these to make a credible generalization claim.
- **Mitigation:** This limitation is stated directly in `report.pdf` (report questions 1 and 7) and is the primary justification for the "3 months and a proper dataset" improvement plan (Section 3.14), rather than being implied only indirectly through dataset-size caveats.

#### 3.9 Computational Limitations

- **Description:** The project's inference latency budget (<500 ms, `REQUIREMENTS.md` NFR-1) and training procedure are both validated against CPU-only execution (`MODEL_SELECTION.md` §8).
- **Impact:** Backbone selection (MobileNetV3-Small) was partly driven by this constraint (`MODEL_SELECTION.md` §5) — a production system with guaranteed GPU inference could instead prioritize a heavier backbone's higher accuracy ceiling, a trade-off this project does not explore given its CPU-first scope.
- **Mitigation:** None needed beyond the backbone choice itself — this is a scoping decision, not an unresolved risk, and is stated as such rather than presented as a universal "best" backbone choice independent of the latency constraint.

#### 3.10 Reproducibility Challenges

- **Description:** While the pipeline fixes a global seed and persists the data split (`REQUIREMENTS.md` RR-1–RR-2, `TRAINING_PIPELINE.md` §17), bit-for-bit reproducibility across different hardware (different CPU architectures, or CPU vs. optionally-used GPU) is not guaranteed by PyTorch even with identical seeds, due to differences in floating-point operation ordering across backends.
- **Impact:** A checkpoint retrained on different hardware than the original may produce marginally different weights and, consequently, a marginally different calibrated threshold — not a correctness bug, but a limit on exact numerical reproducibility across environments.
- **Mitigation:** Reproducibility is guaranteed and tested (`TESTING_STRATEGY.md` §13) within a single, fixed hardware/software environment (the primary, stated target given the project's CPU-first scope) — cross-hardware bit-exact reproducibility is explicitly out of scope, and this document names that boundary rather than implying a stronger guarantee than the pipeline actually provides.

#### 3.11 Ethical Considerations

- **Description:** The dataset consists of self-collected biometric imagery (a real person's fingertip) captured specifically for this assessment (`DATASET_STRATEGY.md` §3).
- **Impact:** Fingerprint images are sensitive biometric data; even in an assessment context, careless handling (e.g., committing raw images to a public repository, or reusing them beyond this project's stated purpose) carries privacy risk to the individual whose fingertip was captured.
- **Mitigation:** Data is self-collected with the data subject's own informed participation (the assessment author's own fingertip, per `DATASET_STRATEGY.md` §3's Option A), collected specifically and solely for this assessment. Raw images remain under `data/raw/`, which is a project-local directory; the planning documents do not direct or require public redistribution of the raw biometric captures themselves — only code, configuration, documentation, model weights, and derived plots/metrics are treated as shareable deliverables (`PROJECT_STRUCTURE.md` §4). Separately, a secondary ethical consideration is dual-use: publishing a working PAD-bypass demonstration (i.e., a labeled example of exactly which spoof types succeed) has some informational value to a would-be attacker; this project's report frames such findings (Section 3.2) as expected PAD-research disclosure (what attack types are hard, and why) rather than as a working exploit guide against any real deployed system.

#### 3.12 Deployment Limitations

- **Description:** This project is an assessment-scale demonstration of PAD methodology, not a security-audited, production-hardened component.
- **Impact:** The model, threshold, and reported metrics should not be treated as sufficient evidence to deploy this exact checkpoint as a production security gate without further validation (larger dataset, broader attack coverage, adversarial robustness testing, sensor-matched data).
- **Mitigation:** `PROJECT_PLAN.md` §2 explicitly scopes this as a standalone assessment project, not a shipped SDK component; this document exists precisely to make that boundary unambiguous to any future reader considering reuse of the artifacts.

#### 3.13 Achievable Metric Resolution (Small Validation/Test Sets)

- **Description:** Beyond threshold-sweep granularity (Section 3.6), the small test set (12 images) means reported APCER/BPCER/EER values are drawn from a coarse discrete distribution — reportable values cluster around multiples of `1/12`.
- **Impact:** Precise-looking metric values (e.g., "APCER = 8.33%") should be read as "1 out of 12 spoof images accepted," not as a statistically precise population rate.
- **Mitigation:** `report.pdf` is written to reference the underlying counts (from the confusion matrix, `METRICS.md` §4.7's emphasis on counts over bare percentages) alongside every percentage figure, so this resolution limit is visible rather than hidden behind a decimal-precision percentage. `liveness_eval.py` additionally reports a bootstrap 95% confidence interval alongside every APCER/BPCER point estimate (`src/metrics.py::bootstrap_confidence_interval()`, `EVALUATION_PLAN.md` §11b, `TRAINING_IMPROVEMENTS_ANALYSIS.md` §4) — this turns the coarse-resolution caveat into a quantified interval a reader can act on, rather than a qualitative warning alone.

#### 3.14 Future Improvements (Within Assignment Context)

Given three months and a properly licensed dataset (e.g., LivDet, obtained through its standard request/agreement process rather than the assignment's disallowed shortcut), the following changes would be prioritized, in order:

1. **Scale and diversify the dataset:** hundreds to thousands of images across multiple subjects, multiple sensors (both contact scanners and contactless capture), and multiple environments — directly addressing Sections 3.1, 3.7, and 3.8.
2. **Expand attack coverage:** add 3D mold/silicone, gelatin, and latex-overlay attacks alongside the existing printed-photo and screen-replay types — directly addressing Section 3.2, and enabling a genuinely comparative APCER-by-attack-type analysis rather than the single aggregate figure this project reports.
3. **Cross-sensor and cross-subject evaluation splits:** hold out entire subjects and entire sensor types from training, not just individual images, to measure true generalization rather than in-distribution performance — directly addressing Section 3.8.
4. **Revisit backbone choice at scale:** with a dataset large enough to avoid the overfitting risk in Section 3.5, re-evaluate EfficientNet-B0 or a larger backbone against MobileNetV3-Small, since the small-dataset overfitting concern that favored MobileNetV3-Small here would no longer dominate the decision (`MODEL_SELECTION.md` §4).
5. **Statistically robust calibration:** with a validation set of hundreds of images rather than 12, the threshold-sweep resolution limitation in Section 3.6 would no longer bind, allowing a genuinely fine-grained BPCER=3% calibration.

This roadmap directly answers `report.pdf`'s report question 7 and is scoped to remain within the assignment's PAD framing — it does not introduce infrastructure, deployment, or MLOps elements excluded by `PROJECT_PLAN.md` §2.

---

### 4. Risk Summary Table

| # | Risk | Severity | Status |
|---|------|----------|--------|
| 3.1 | Dataset size | High | Disclosed; partially mitigated by exceeding assignment minimum |
| 3.2 | Spoof diversity | High | Disclosed; not mitigated within current scope |
| 3.3 | Sensor dependency | Medium | Disclosed; accepted scope limitation |
| 3.4 | Illumination effects | Medium | Partially mitigated via collection variation + augmentation |
| 3.5 | Overfitting | Medium | Mitigated via best-val-loss checkpointing |
| 3.6 | Threshold sensitivity | High | Disclosed; inherent to dataset scale |
| 3.7 | Class imbalance (subject-level) | Medium | Disclosed; class-level imbalance mitigated, subject-level not |
| 3.8 | Generalization | High | Disclosed; explicit non-claim |
| 3.9 | Computational limitations | Low | Resolved via backbone choice |
| 3.10 | Reproducibility (cross-hardware) | Low | Scoped out explicitly |
| 3.11 | Ethical considerations | Medium | Mitigated via self-collection + non-redistribution of raw biometric data |
| 3.12 | Deployment limitations | High | Disclosed; explicit non-claim of production readiness |
| 3.13 | Achievable metric resolution | High | Disclosed; addressed via count-based reporting |

---

### 5. Interview Explanation

*"The biggest honest risk in this project is scale — a 12-image test set means my reported APCER and BPCER are really 'how many out of 12,' not statistically robust rates, and I say that explicitly rather than let a precise-looking percentage imply more confidence than the data supports. The second biggest is spoof diversity: I only have two 2D attack types, so I make no claim about 3D mold attacks, which I'd expect to be the hardest to catch precisely because my model has never seen anything like that texture and depth profile during training."*

### 6. Summary

Thirteen risks are identified across dataset scale, spoof diversity, sensor mismatch, environmental sensitivity, overfitting, threshold-resolution, imbalance, generalization, compute, reproducibility, ethics, and deployment readiness — each with an explicit impact statement and mitigation status. None are hidden behind the reported metrics; `report.pdf` is required to disclose the highest-severity items (3.1, 3.2, 3.6, 3.8, 3.12, 3.13) directly rather than only in this document.
