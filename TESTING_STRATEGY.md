# TESTING_STRATEGY.md

## Fingerprint Liveness Detection (PAD Module) — Testing Strategy

---

### 1. Purpose

This document specifies what must be verified before the PAD module is considered implementation-complete, and why. It does not contain test code — it defines scope, targets, and pass/fail expectations that the `tests/` directory (`PROJECT_STRUCTURE.md` §3) must satisfy.

### 2. Scope

Covers unit testing of `src/` modules, integration testing of the full pipeline, data/preprocessing validation, training/inference/metric/threshold verification, reproducibility testing, and known failure scenarios/edge cases. Does not cover load testing, security penetration testing, or any testing infrastructure beyond plain `pytest`-style test files — consistent with the project's no-CI/CD, no-MLOps-tooling constraint.

---

### 3. Testing Philosophy

- **Test the contract, not the framework.** No test re-verifies that PyTorch's `Conv2d` or `CrossEntropyLoss` works — tests verify that *this project's* modules (`src/dataset.py`, `src/metrics.py`, `src/calibration.py`, etc.) use those primitives correctly and produce the outputs the planning documents specify.
- **Synthetic data over real data for unit tests.** Metric and calibration logic is verified against small, hand-constructed score/label arrays with known correct answers — not against the real (small, non-deterministic-to-hand-verify) fingerprint dataset. Real data is reserved for integration testing.
- **Lightweight, not exhaustive.** Given the project's "do not over-engineer" constraint, testing targets the highest-risk logic (metric formulas, threshold selection, split integrity) rather than pursuing full line coverage of every module.
- **Fail loudly, matching `PROJECT_PLAN.md` Engineering Principle 5.** Tests exist specifically to confirm that invalid states (corrupt image, empty split, missing config field) raise explicit errors rather than silently producing wrong results.

---

### 4. Unit Testing Scope

| Module Under Test | What Is Verified | Why |
|---------------------|---------------------|------|
| `src/config.py` | Loading a well-formed `config.yaml` produces a config object with every field from `PROJECT_STRUCTURE.md` §7 present and correctly typed; loading a config missing a required field raises an explicit error. | Config is the single source of truth (`REQUIREMENTS.md` CR-1) — a silent default for a missing field would violate that. |
| `src/utils.py` | Calling the seeding function twice, then drawing a random tensor/number each time, produces identical results across both calls. | Reproducibility (RR-1) depends entirely on this working correctly. |
| `src/transforms.py` | `build_base_transform()` output has shape `[3, 224, 224]` and values within the expected normalized range; `build_train_transform()` output has the same shape (augmentation must not alter tensor shape); calling the same augmented transform twice on identical input with different random state produces different output (confirming augmentation is actually stochastic). | Wrong output shape silently breaks every downstream stage; non-stochastic "augmentation" would silently defeat its purpose. |
| `src/dataset.py` | The stratified split produces train/val/test partitions in the documented ratio (`DATASET_STRATEGY.md` §6, ±rounding); no image appears in more than one split; class and attack-sub-type balance is preserved within each split; re-running the split against an existing `manifest.csv` reproduces the identical assignment rather than recomputing it. | This is the single highest-risk module for silent evaluation bias — a leaky or unbalanced split invalidates every downstream metric. |
| `src/model.py` | `build_model()` produces a model whose forward pass on a `[1,3,224,224]` input returns a `[1,2]` logits tensor; `save_checkpoint()` followed by `load_checkpoint()` on the same model produces bit-identical output on the same input. | Confirms the checkpoint contract (`TRAINING_PIPELINE.md` §15) that every downstream consumer (`liveness_eval.py`, `liveness_infer.py`, `webcam_demo.py`) depends on. |
| `src/metrics.py` | On synthetic score/label arrays with a known-correct answer (e.g., all-LIVE scores of `1.0`, all-SPOOF scores of `0.0` → APCER=0, BPCER=0 at any mid-range threshold; a deliberately overlapping synthetic distribution with a hand-computed expected APCER/BPCER at a specific threshold), `compute_apcer_bpcer()` returns the expected values exactly; `sweep_thresholds()` returns exactly 101 points spanning `[0.00, 1.00]`; `find_eer()` correctly locates a known crossing point in a synthetic monotonic sweep. | This is the second highest-risk module — every reported security number ultimately traces back to these formulas (`SYSTEM_ARCHITECTURE.md` §8 names this as the reason `metrics.py` exists as a single shared implementation). |
| `src/calibration.py` | Given a synthetic sweep with a known BPCER curve, the selected threshold is the largest `t` satisfying `BPCER(t) ≤ 0.03`, exactly matching the rule in `THRESHOLD_CALIBRATION.md` §8; given a synthetic sweep with a known crossing point, the reported EER threshold and rate match the expected values. | Confirms the operating-point selection rule is implemented exactly as specified, not approximately. |
| `src/engine.py` | On a tiny synthetic train/val `DataLoader` pair (a handful of batches) run for a few epochs: training loss is non-increasing on average across epochs; the checkpoint saved corresponds to the epoch with the lowest recorded validation loss (constructed so a later synthetic epoch is deliberately worse, confirming best-checkpoint-by-val-loss is actually enforced, not just last-epoch); `train_log.csv` gains exactly one row per epoch. | Training-loop correctness (Section 9's manual verification) is necessary but not sufficient on its own — a small, fast synthetic run gives a deterministic, hand-verifiable check of checkpoint-selection logic that a full real-dataset run cannot cheaply provide. |
| `src/visualization.py` | Each of `plot_score_distribution`, `plot_apcer_bpcer_curve`, `plot_roc_curve`, `plot_det_curve`, `plot_confusion_matrix` runs without error on synthetic score/label/sweep data and writes a non-empty PNG file to the expected path; `plot_score_distribution` is checked specifically for the presence of a vertical line artist at the supplied threshold value (not just that a file exists). | `EVALUATION_PLAN.md` §13 assigns one function per plot; a bug here would silently produce a misleading or empty plot while the pipeline still reports "success," since plot generation has no numeric pass/fail criterion elsewhere in the pipeline. |
| `src/inference.py` | Given a fixed checkpoint and a fixed input image, repeated calls produce identical scores (no non-determinism in the inference path); latency measurement excludes one-time model-loading cost. | Confirms inference is deterministic and that the reported latency figure (`REQUIREMENTS.md` NFR-1) measures the right thing. |

### 5. Integration Testing Scope

- **Full pipeline smoke test:** run `liveness_train.py` → `liveness_eval.py` → `liveness_infer.py` end-to-end against a small synthetic image set (a handful of solid-color or simple-pattern images standing in for LIVE/SPOOF, not the real dataset) with a reduced epoch count, confirming the pipeline completes without error and produces every expected artifact (`liveness_model.pth`, all five plots, `metrics.json`).
- **Config-round-trip integration test:** confirm that after calibration runs, `configs/config.yaml`'s `calibration.threshold` field is updated, and that a subsequent `liveness_infer.py` invocation reads and uses that updated value (not a stale or default one).
- **Artifact-location integration test:** confirm every deliverable file (`liveness_model.pth`, `score_distribution.png`, `apcer_bpcer_curve.png`, `report.pdf`) exists both at its canonical `outputs/`/`report/` location and its root-level mirror, per `PROJECT_STRUCTURE.md` §4.

Integration tests intentionally use a tiny synthetic dataset (not the real ~80-image collection) so they run quickly and do not depend on the specific outcome of real fingerprint data collection — they verify the pipeline's *mechanics*, not the *model's accuracy*.

### 6. Data Validation

| Check | Method | Failure Handling |
|-------|--------|---------------------|
| Every raw image is readable | `PIL.Image.open(...).verify()` per file during dataset preparation | Raise an explicit error naming the corrupt file — never silently skip it (`PIPELINE_DESIGN.md` §4). |
| Minimum sample counts met | Count files under `data/raw/live/` and `data/raw/spoof/`, compare against the 30/30 assignment floor (`DATASET_STRATEGY.md` §4) | Raise an explicit error before attempting a split if the floor is not met. |
| Label consistency | Every file under `data/raw/live/` is treated as label 0, every file under `data/raw/spoof/` as label 1 — verified by directory-derived labeling logic, not filename parsing, to avoid mislabeling from an inconsistent filename. | N/A — labeling is structurally guaranteed by directory placement. |
| Split integrity | `manifest.csv` contains every raw filename exactly once, with a split value in `{train, val, test}`. | Raise an explicit error if any raw file is missing from the manifest or appears more than once. |

### 7. Dataset Integrity Checks

- Class balance check: confirm LIVE and SPOOF counts are within an acceptable ratio of each other (per `DATASET_STRATEGY.md` §10's 1:1 target) before proceeding to training — a large imbalance is a signal that data collection (M1) did not follow the documented process, not something the pipeline should silently absorb via reweighting.
- Attack sub-type presence check: confirm both `spoof_print_*` and `spoof_screen_*` files are present in the raw SPOOF set before splitting, since `DATASET_STRATEGY.md` §6 stratifies by sub-type and a missing sub-type would make that stratification impossible.

### 8. Preprocessing Validation

- Confirm every processed image under `data/processed/{train,val,test}/` is exactly 224×224 after resizing.
- Confirm normalization statistics match the documented ImageNet mean/std (`DATASET_STRATEGY.md` §8) — not accidentally computed from the project's own small dataset.
- Confirm augmentation transforms are applied only within the training `DataLoader`'s pipeline and never present in validation/test/inference preprocessing (`TRAINING_PIPELINE.md` §7).

### 9. Model Training Verification

- Training loss decreases (or at minimum, does not diverge/NaN) over the course of 20+ epochs on the real dataset — a NaN loss or non-decreasing loss after several epochs signals a data or learning-rate problem requiring investigation before proceeding to calibration.
- The checkpoint saved corresponds to the epoch with the lowest recorded validation loss, not simply the final epoch (cross-checked against `outputs/logs/train_log.csv`).
- A saved-then-reloaded checkpoint produces identical validation loss to the value recorded at save time (confirms no silent corruption in the save/load round trip).

### 10. Inference Verification

- `liveness_infer.py` run against a known-LIVE test-set image and a known-SPOOF test-set image produces the expected label in both cases.
- Reported per-image latency is under 500 ms on the CPU used for verification (`REQUIREMENTS.md` NFR-1).
- Two consecutive invocations against the identical image produce an identical score (confirms no hidden non-determinism, e.g., from dropout layers left in training mode — `model.eval()` must be set before inference).

### 11. Metric Verification

- Test-set APCER/BPCER computed by `liveness_eval.py` match values manually recomputed from the confusion matrix in `metrics.json` (i.e., `metrics.json`'s reported APCER/BPCER are internally consistent with its own reported confusion-matrix counts).
- AUC computed from the ROC sweep is within the valid `[0,1]` range and equals `1.0` only in the degenerate synthetic case of perfectly separated scores (used as a unit-test sanity bound, not expected on real data).

### 12. Threshold Verification

- The threshold written to `configs/config.yaml` after calibration satisfies `BPCER(t*) ≤ 0.03` when independently recomputed from the validation sweep stored during that same run.
- `liveness_infer.py` and the test-set evaluation stage both read the identical threshold value from `configs/config.yaml` — verified by confirming no other code path independently computes or hardcodes a threshold.

### 13. Reproducibility Testing

- Running `liveness_train.py` twice from a clean `outputs/` directory (same `configs/config.yaml`, same `data/raw/`) produces byte-identical `manifest.csv` split assignments and a checkpoint whose final validation loss matches to within floating-point tolerance.
- Running `liveness_eval.py` twice against the same checkpoint produces an identical calibrated threshold, identical APCER/BPCER/EER, and identical `metrics.json` contents.

### 14. Failure Scenarios and Edge Cases

| Scenario | Expected Behavior |
|----------|----------------------|
| Corrupt or unreadable image file in `data/raw/` | Explicit error identifying the file, raised during data preparation — not a silent skip. |
| A stratification cell (e.g., screen-replay spoof) has zero samples at very small dataset sizes | Explicit `ValueError` from `src/dataset.py`, per `DATASET_STRATEGY.md` §6's documented edge-case handling. |
| All validation scores identical (degenerate model, no discrimination) | `src/calibration.py` still completes the sweep without crashing; the diagnostic check in `THRESHOLD_CALIBRATION.md` §5 flags the lack of separation; calibration falls back to whatever threshold the (degenerate) BPCER curve permits — the pipeline does not crash, but the resulting APCER is expected to be poor and is surfaced honestly, not concealed. |
| BPCER never exceeds 3% even at `t=0.00` in a pathological synthetic case | Handled by construction — `BPCER(0.00) = 0` always, so a qualifying threshold always exists (`THRESHOLD_CALIBRATION.md` §8). |
| Missing `configs/config.yaml` or a missing required field within it | Explicit error at startup from `src/config.py`, naming the missing field — no script proceeds with an undocumented default. |
| Missing `liveness_model.pth` at inference time | Explicit error from `src/inference.py` instructing the user to run `liveness_train.py` first — no silent fallback to an untrained model. |
| Webcam device unavailable (bonus demo) | `webcam_demo.py` exits with a clear error message rather than hanging or crashing with an unhandled exception. |

### 15. Expected Outputs

- A test run (`pytest tests/`) reports pass/fail per test function with clear names tied to the module and behavior under test (e.g., `test_dataset_split_is_stratified`, `test_calibration_selects_largest_qualifying_threshold`).
- No numeric test-coverage percentage is mandated — consistent with the project's "do not over-engineer" constraint, the goal is confidence in the highest-risk logic (Sections 4, 11, 12), not exhaustive coverage of every line.

---

### 16. Best Practices Reflected

- Unit tests use synthetic, hand-verifiable data; integration tests use a small synthetic dataset for speed; only manual verification (Sections 9–10) uses the real fingerprint dataset, since its ground truth for "does the model work well" cannot be hand-computed in advance.
- Every failure scenario in Section 14 corresponds to an explicit design decision already stated in Phase 1 or 2 documents — testing verifies those decisions are actually implemented, not new behavior invented at test-writing time.

### 17. Interview Explanation

*"I split testing into three tiers: synthetic unit tests for the metric and calibration math, where I know the exact right answer by hand; a small synthetic-data integration test that just confirms the pipeline's plumbing works end-to-end; and manual verification against the real fingerprint dataset, where I can't hand-verify the 'right' accuracy but I can verify the process — reproducible splits, correct checkpoint selection, deterministic inference. The highest-value tests are on `src/metrics.py` and `src/calibration.py`, because those are the modules where a subtle bug would silently produce a wrong — but plausible-looking — security number."*

### 18. Summary

Testing focuses on the two highest-risk modules (`metrics.py`, `calibration.py`) with hand-verifiable synthetic cases, validates data/preprocessing/split integrity structurally, confirms training/inference determinism and checkpoint correctness, and documents every known failure/edge case with its expected, non-silent behavior — without introducing coverage targets or testing infrastructure beyond plain unit and integration tests.
