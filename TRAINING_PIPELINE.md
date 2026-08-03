# TRAINING_PIPELINE.md

## Fingerprint Liveness Detection (PAD Module) — Training Pipeline Specification

---

### 1. Purpose

This document is the implementation-ready specification for `liveness_train.py` and `src/engine.py`. It expands Stages 1–8 of `PIPELINE_DESIGN.md` into exact, codeable procedure: what happens on every call, in what order, with what parameters, producing what artifacts. No design decision here may contradict `PIPELINE_DESIGN.md`, `MODEL_SELECTION.md`, `DATASET_STRATEGY.md`, or `SYSTEM_ARCHITECTURE.md` — this document only adds implementation depth.

### 2. Scope

Covers everything that happens during a `python liveness_train.py --config configs/config.yaml` invocation: data loading through checkpoint saving. Threshold calibration is explicitly out of scope (it is a separate, post-training stage owned by `src/calibration.py` and `liveness_eval.py`, per `PIPELINE_DESIGN.md` §12 and `IMPLEMENTATION_ROADMAP.md` M6).

---

### 3. Training Objectives

| Objective | Target | Source |
|-----------|--------|--------|
| Correctly classify LIVE vs. SPOOF fingertip images | Binary cross-entropy loss minimized over ≥20 epochs | `REQUIREMENTS.md` FR-6 |
| Avoid overfitting a small (~56-image) training set | Validation loss tracked every epoch; best-val-loss checkpoint retained | `MODEL_SELECTION.md` §7 |
| Produce a checkpoint usable independently of training code | Checkpoint stores `state_dict` + metadata, not the training script's state | `PIPELINE_DESIGN.md` §11 |
| Remain reproducible | Fixed seed 42, persisted split, deterministic batch order | `REQUIREMENTS.md` RR-1–RR-2 |

Training does **not** aim to directly optimize APCER/BPCER — the loss function optimizes standard classification accuracy; the operating threshold that translates that accuracy into a specific APCER/BPCER trade-off is a separate, downstream calibration concern (`THRESHOLD_CALIBRATION.md`).

---

### 4. End-to-End Training Workflow

```mermaid
flowchart TD
    A[Start: liveness_train.py --config configs/config.yaml] --> B[Load config via src/config.py]
    B --> C[Seed RNGs via src/utils.py]
    C --> D[Select device: config.device = auto/cpu/cuda]
    D --> E[Build train/val DataLoaders via src/dataset.py]
    E --> F[Build model via src/model.py:\nMobileNetV3-Small + 2-class head]
    F --> G[Initialize Adam optimizer, lr=0.001]
    G --> H[Initialize CrossEntropyLoss, unweighted]
    H --> I[Epoch Loop: 1..epochs]
    I --> J[Train Phase: forward, loss, backward, step]
    J --> K[Validation Phase: no_grad forward + loss]
    K --> L[Log epoch metrics to outputs/logs/train_log.csv]
    L --> M{val_loss < best_val_loss?}
    M -->|Yes| N[Save checkpoint to\noutputs/checkpoints/liveness_model.pth\n+ root liveness_model.pth]
    M -->|No| O[Continue]
    N --> P{Epoch < epochs?}
    O --> P
    P -->|Yes| I
    P -->|No| Q[Training complete]
```

---

### 5. Data Loading Process

- `src/dataset.py` reads `data/processed/manifest.csv` (generated once during data preparation, per `DATASET_STRATEGY.md` §5–§6). If `manifest.csv` does not exist, `liveness_train.py` triggers the one-time `prepare_dataset()` routine (stratified split + resize to `data/processed/{train,val,test}/`) before proceeding.
- Two `DataLoader` instances are constructed: `train_loader` and `val_loader`. The test split is **not** loaded during training — it remains untouched until `liveness_eval.py` (`PIPELINE_DESIGN.md` §13).
- `train_loader`: `shuffle=True`, backed by a seeded `torch.Generator` (seed 42) so batch order is reproducible across runs.
- `val_loader`: `shuffle=False`, so validation scores can be traced back to specific filenames for debugging.
- `batch_size` is read from `configs/config.yaml` (`training.batch_size`, default 8).

### 6. Preprocessing Sequence (Applied at Load Time)

Exactly the base transform defined in `PIPELINE_DESIGN.md` §5, applied identically to both `train_loader` and `val_loader` before any augmentation:
1. Open image, convert to RGB.
2. Resize to 224×224 (bilinear).
3. Convert to tensor, scale to `[0,1]`.
4. Normalize with ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`.

This sequence is implemented once in `src/transforms.py::build_base_transform()` and is never duplicated — `build_train_transform()` (Section 7) wraps it, it does not reimplement it.

### 7. Augmentation Strategy

Applied only inside `train_loader`'s transform pipeline (`src/transforms.py::build_train_transform()`), per `PIPELINE_DESIGN.md` §7 and `DATASET_STRATEGY.md` §9:

| Augmentation | Parameter | Applied To |
|--------------|-----------|------------|
| Random rotation | ±15°, applied with p=0.8 | Train only |
| Brightness/contrast jitter | ±20%, applied with p=0.8 | Train only |
| Random horizontal flip | p=0.5 | Train only |
| Random resized crop | scale 0.9–1.0, applied with p=0.8 | Train only |
| Gaussian sensor noise | σ=0.02 on the `[0,1]`-scale tensor, applied with p=0.5 | Train only |

Augmentation is applied **before** normalization, on the resized RGB image, then the result is normalized identically to Section 6. Validation uses `build_base_transform()` only — no augmentation branch is ever active on `val_loader`.

**Probabilistic application (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §3):** rotation, jitter, and resized-crop are each wrapped in `RandomApply(p=0.8)` rather than applied unconditionally on every training image. Unconditional stacking of three geometric/photometric transforms on every sample over-perturbs a training set this small (`DATASET_STRATEGY.md` §6) — some fraction of epochs should still see the image close to its original appearance so the model isn't only ever trained on compound-distorted inputs. Gaussian sensor noise is a new addition modeling the mild fixed-pattern noise real capacitive/optical fingerprint scanners introduce, absent from purely synthetic/placeholder images; it is applied post-`ToTensor()`, pre-normalization, and clamped to `[0,1]` before normalization runs.

### 8. Batch Creation

- Each batch: `images` tensor of shape `[batch_size, 3, 224, 224]`, `labels` tensor of shape `[batch_size]` with values in `{0=live, 1=spoof}`.
- `batch_size=8` (config default) is chosen because the training split (~56 images at the target dataset size, `DATASET_STRATEGY.md` §6) yields 7 batches per epoch at this size — small enough to keep gradient updates frequent given the limited data, large enough to keep batch statistics stable for the model's normalization layers.
- `drop_last=False` for both loaders — with a dataset this small, discarding a partial final batch would discard a meaningful fraction of already-scarce data.

### 9. Model Initialization

- `src/model.py::build_model()` constructs `torchvision.models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)`.
- The final classifier layer (`model.classifier[-1]`, originally `Linear(1024, 1000)` for ImageNet) is replaced with `Linear(1024, 2)`, producing `[live_logit, spoof_logit]` — consistent with the `0=live, 1=spoof` class-index convention fixed in `PIPELINE_DESIGN.md` §11.
- All backbone parameters remain trainable (full fine-tuning, not linear probing) — decision and rationale fixed in `MODEL_SELECTION.md` §9.
- New head weights are initialized by PyTorch's default `Linear` initialization (Kaiming-uniform); no custom initialization scheme is introduced.

### 10. Optimizer Selection

- **Adam**, `lr=0.001` — fixed by the assignment (`REQUIREMENTS.md` FR-6) and treated as a non-negotiable hyperparameter (`PROJECT_PLAN.md` §11 constraints), not tuned.
- Default PyTorch `Adam` betas (`0.9, 0.999`) and epsilon (`1e-8`) are used.
- A single optimizer instance covers all model parameters (backbone + head) — no differential/discriminative learning rates are used, keeping the optimizer configuration exactly as simple as the assignment's fixed-hyperparameter framing implies.
- **Weight decay (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §3):** `Adam(..., weight_decay=config.training.weight_decay)`, config-driven, defaulting to `0.0001`. This is standard L2 regularization on a full fine-tune of an ImageNet-pretrained backbone against a small target dataset, not a change to the assignment's fixed optimizer/learning-rate choice — the assignment specifies *which optimizer and what learning rate*, not that regularization is forbidden. Setting it to `0.0` in config reproduces the original unregularized behavior exactly.

### 10a. Robustness Additions (Class-Weight Safety Net)

- `src/engine.py::_compute_class_weights()` inspects the realized train-split label distribution (from `loaders["train"].dataset.labels`) every run and computes inverse-frequency class weights **only if** the LIVE:SPOOF ratio exceeds `CLASS_IMBALANCE_TOLERANCE = 1.15`; otherwise it returns `None` and the loss stays unweighted.
- Rationale: `DATASET_STRATEGY.md` §10 engineers a 1:1 class balance by design, so this is a safety net, not the primary balancing mechanism — real-world data collection can still land slightly off-balance (e.g. one attack sub-type harder to collect than another), and an untreated imbalance directly inflates whichever error rate (APCER or BPCER) corresponds to the minority class. The 1.15 tolerance avoids reacting to noise in a small dataset while still catching a meaningfully skewed split.

### 11. Learning Rate Strategy

- **Fixed learning rate, no scheduler.** The assignment specifies `lr=0.001` directly; no warmup, decay, or cyclical schedule is applied.
- Rationale: with only ≥20 epochs over ~7 batches each (~140+ optimizer steps total), a scheduler adds a tunable design surface the assignment does not call for and that a dataset this small cannot reliably validate the benefit of. A fixed rate keeps the run fully reproducible and directly traceable to the assignment's stated hyperparameters.

### 12. Loss Function Selection

- **`torch.nn.CrossEntropyLoss`** — operates directly on the model's 2-logit output and integer class labels (`0` or `1`).
- `weight=` is `None` by design whenever the realized split is class-balanced (`DATASET_STRATEGY.md` §10: 1:1 LIVE:SPOOF, and 1:1 print:screen within SPOOF); it is populated automatically by the class-weight safety net (§10a) only if that balance is not actually realized in a given run's split.
- **Label smoothing (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §3):** `label_smoothing=config.training.label_smoothing`, config-driven, defaulting to `0.05`. A small dataset fine-tuned for 20+ epochs can drive the model toward overconfident (near-0/near-1) predictions on training examples it has memorized; label smoothing caps how confident the loss rewards the model for being, which in turn keeps calibration (`THRESHOLD_CALIBRATION.md`) more meaningful — an operating threshold chosen against a saturated score distribution (everything near 0.0 or 1.0) is fragile to small distribution shifts at inference time. Setting it to `0.0` in config reproduces the original behavior exactly.

### 13. Epoch Workflow

For each epoch (`1..epochs`, `epochs ≥ 20` from config):

1. **Train phase:** set `model.train()`. For each batch in `train_loader`: zero gradients, forward pass, compute `CrossEntropyLoss`, backward pass, optimizer step. Accumulate running loss and accuracy across all batches to report an epoch-level train loss/accuracy.
2. **Validation phase:** set `model.eval()`, wrap in `torch.no_grad()`. For each batch in `val_loader`: forward pass, compute loss (no backward/step). Accumulate epoch-level validation loss/accuracy.
3. **Logging:** append one row (`epoch, train_loss, train_acc, val_loss, val_acc, timestamp`) to `outputs/logs/train_log.csv`.
4. **Checkpoint comparison:** if this epoch's validation loss is the lowest seen so far, save the checkpoint (Section 15).
5. **Early stopping check (added — `TRAINING_IMPROVEMENTS_ANALYSIS.md` §3, opt-in):** if `config.training.early_stopping_patience` is not `None` **and** the epoch number is `>= ASSIGNMENT_MIN_EPOCHS` (20, the assignment's floor per `REQUIREMENTS.md` FR-6) **and** validation loss has not improved for `patience` consecutive epochs, training stops after this epoch. The `>= 20` guard is unconditional and cannot be configured away — it exists specifically so early stopping can never be used to satisfy the letter of the ≥20-epoch requirement while violating its spirit. Disabled by default (`early_stopping_patience: null`), so default behavior is unchanged from the original fixed-epoch-count loop.

### 14. Validation Workflow

- Validation runs **every epoch**, immediately after the corresponding train phase, on the same fixed validation split every time (no reshuffling within a run).
- Validation loss/accuracy in this stage is a **training health signal only** — it answers "is the model still learning, or has it plateaued/started overfitting?" It is explicitly **not** the threshold-calibration step: threshold calibration is a separate, later invocation of `src/calibration.py` from `liveness_eval.py` that scores the validation set with the *final* trained model to derive APCER/BPCER/EER (`THRESHOLD_CALIBRATION.md`). Training-time validation loss and calibration-time validation scoring both use the validation split, but for two different purposes at two different pipeline stages.

### 15. Checkpoint Saving

- Saved whenever an epoch's validation loss improves on the best seen so far (per `PIPELINE_DESIGN.md` §11) — **not** saved every epoch, to avoid overwriting a better model with a later, worse one.
- Checkpoint dictionary contents:

| Key | Value |
|-----|-------|
| `state_dict` | Model weights (`model.state_dict()`) |
| `backbone` | `"mobilenet_v3_small"` |
| `image_size` | `224` |
| `class_mapping` | `{0: "live", 1: "spoof"}` |
| `epoch` | Epoch number at which this checkpoint was saved (diagnostic only) |
| `val_loss` | Validation loss at save time (diagnostic only) |

- Written to `outputs/checkpoints/liveness_model.pth` (canonical location, `PROJECT_STRUCTURE.md` §5) and copied to the repository root `liveness_model.pth` (deliverable mirror, `PROJECT_STRUCTURE.md` §4) after training completes.
- `src/model.py::load_checkpoint()` is the single function that reconstructs a usable model from this dictionary — used identically by `liveness_eval.py`, `liveness_infer.py`, and `webcam_demo.py`, so no consumer of the checkpoint reimplements model reconstruction.

### 16. Logging Strategy

- `outputs/logs/train_log.csv`: one row per epoch, columns `epoch, train_loss, train_acc, val_loss, val_acc, timestamp`. Plain CSV — no external logging service, consistent with the project's no-MLOps-tooling constraint.
- Console output mirrors the same per-epoch line for interactive visibility during a run.
- No experiment-tracking platform (e.g., MLflow, Weights & Biases) is introduced — `train_log.csv` is sufficient for a single-run, single-model assessment project and matches the "no MLOps tooling" constraint from Phase 1 and Phase 2 instructions.

### 17. Reproducibility Considerations

- `src/utils.py::seed_everything(seed)` sets: `random.seed`, `numpy.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all` (no-op if no GPU present).
- The `DataLoader` generator for `train_loader` is seeded explicitly so batch shuffling order is identical across runs given the same seed.
- The train/val/test split itself is not re-derived at training time if `manifest.csv` already exists (`DATASET_STRATEGY.md` §11) — this decouples "is training reproducible" from "is the split reproducible," and both are independently guaranteed.
- Given CPU-only execution (the project's primary target per `MODEL_SELECTION.md` §8), determinism is inherently strong; if CUDA is used opportunistically, `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` are set to preserve determinism at a modest performance cost.

### 18. Expected Outputs

| Artifact | Path |
|----------|------|
| Trained weights | `outputs/checkpoints/liveness_model.pth`, mirrored to `liveness_model.pth` (root) |
| Training log | `outputs/logs/train_log.csv` |
| Console summary | Final epoch's train/val loss and accuracy printed on completion |

No plots, metrics.json, or calibrated threshold are produced by `liveness_train.py` — those are `liveness_eval.py`'s responsibility (`EVALUATION_PLAN.md`).

---

### 19. Design Decisions

- **Validation is used for model selection (checkpointing), never for threshold calibration, during the training script itself** — this separation keeps `liveness_train.py` a pure model-fitting step and `liveness_eval.py` the sole owner of calibration and reporting, matching `SYSTEM_ARCHITECTURE.md`'s module responsibility split.
- **No learning-rate scheduler** — a legitimate technique in general, but not specified by the assignment and not addable without also deciding a schedule shape/tunable that a dataset this small cannot reliably validate; adding one would be an undocumented deviation from the fixed hyperparameters the assessment asks for.
- **Weight decay, label smoothing, and the class-weight safety net are additive, config-driven, and off-by-default-equivalent** (weight_decay=0.0001 and label_smoothing=0.05 are small enough to be a mild regularization default, not a hyperparameter change to Adam/lr=0.001 itself — see `TRAINING_IMPROVEMENTS_ANALYSIS.md` for the full rationale) — the assignment's fixed hyperparameters (optimizer=Adam, lr=0.001, epochs≥20) are unchanged; these are regularization/robustness additions layered on top, all disable-able via config (`weight_decay: 0.0`, `label_smoothing: 0.0`) to reproduce the original loop exactly.
- **Early stopping is opt-in and floor-guarded at epoch 20** — it never lets a run finish before the assignment's minimum, only ever shortens runs *beyond* that floor when validation loss has genuinely plateaued.
- **Best-checkpoint-by-val-loss, not last-epoch** — protects against the last epoch being a worse model than an earlier one, a realistic risk when fine-tuning a small dataset for 20+ epochs.

### 20. Best Practices Reflected

- Single responsibility: `engine.py` only trains; it does not calibrate, evaluate, or plot.
- No metric duplication: training-time accuracy is a coarse signal, not a substitute for `src/metrics.py`'s APCER/BPCER, which are computed only during calibration/evaluation.
- Deterministic, config-driven, checkpoint metadata is self-describing (no dependency on training-time code to interpret a checkpoint later).

### 21. Interview Explanation

*"Training is a standard supervised fine-tuning loop — Adam at a fixed 0.001 learning rate, cross-entropy loss, 20+ epochs — with one deliberate architectural boundary: the training script never touches APCER, BPCER, or threshold calibration. It only tracks validation loss to decide which checkpoint to keep. Calibration happens afterward, in a separate script, against the *trained* model's scores — that separation is what keeps the reported security metrics honest rather than something baked into the training loop by accident."*

### 22. Summary

`liveness_train.py` orchestrates a seeded, config-driven fine-tuning loop over MobileNetV3-Small: load data → preprocess (+probabilistic augment and sensor-noise simulation for train) → batch → forward/backward with Adam (lr=0.001, config-driven weight decay) and label-smoothed, imbalance-aware cross-entropy → validate every epoch → checkpoint on best validation loss → optionally stop early past the epoch-20 floor once validation loss plateaus → log to CSV. It produces exactly one artifact class — a trained, self-describing checkpoint — and defers all calibration and evaluation to later, clearly separated stages. See `TRAINING_IMPROVEMENTS_ANALYSIS.md` for the investigation and rationale behind every addition in this revision.
