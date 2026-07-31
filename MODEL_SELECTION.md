# MODEL_SELECTION.md

## Fingerprint Liveness Detection (PAD Module) — Model Selection Rationale

---

### 1. Purpose

This document justifies the choice of CNN backbone for the PAD classifier. It is written to be interview-ready: the reasoning here should be defensible verbally, not just on paper.

### 2. Scope

Covers backbone selection only. Training procedure is specified in `PIPELINE_DESIGN.md`; the model's exact construction (head replacement, checkpoint format) is specified in `SYSTEM_ARCHITECTURE.md` (`src/model.py`).

---

### 3. Candidate Architectures

The assignment permits any of three pretrained CNNs. All three are evaluated below on the axes that matter for this task: parameter count, CPU inference speed, ImageNet top-1 accuracy (a proxy for transfer-learning feature quality), and suitability for a small (~80-image) fine-tuning set.

| Backbone | Params | Approx. CPU Latency (224×224, single image) | ImageNet Top-1 | Notes |
|----------|--------|-----------------------------------------------|-----------------|-------|
| **MobileNetV3-Small** | ~2.5M | Fastest (~15–40 ms on a modern laptop CPU) | ~67.4% | Designed explicitly for mobile/edge CPU inference; uses depthwise-separable convolutions + squeeze-and-excite blocks. |
| EfficientNet-B0 | ~5.3M | Moderate (~40–90 ms) | ~77.1% | Higher accuracy ceiling, but compound-scaled architecture is heavier per-layer than MobileNet's depthwise design; more prone to overfitting an 80-image fine-tuning set without careful regularization. |
| ResNet-18 | ~11.7M | Slower (~60–120 ms) | ~69.8% | Well-understood, robust baseline, but 4–5× the parameters of MobileNetV3-Small for comparable or lower ImageNet accuracy — the extra capacity is a liability, not an asset, on a small dataset. |

*(Latency figures are indicative CPU order-of-magnitude ranges for single-image forward passes on typical laptop-class x86_64 CPUs; `liveness_eval.py` measures and reports the actual figure for the deployment machine, per FR-13.)*

---

### 4. Lightweight vs. Heavy Models — Trade-off Analysis

| Consideration | Favors Lightweight (MobileNetV3-Small) | Favors Heavier (EfficientNet-B0 / ResNet-18) |
|----------------|------------------------------------------|-----------------------------------------------|
| Latency budget (<500 ms CPU, NFR-1) | Large safety margin even on constrained hardware | Still meets budget, but with less margin |
| Dataset size (~80 images total) | Fewer parameters → lower overfitting risk when fine-tuning on very little data | More parameters need either more data or heavier regularization to avoid memorizing the small training set |
| Deployment target (SDK gate, potentially mobile/edge) | Purpose-built for exactly this use case | Not designed for edge deployment |
| Feature complexity needed | Live-vs-spoof texture/moiré/reflection cues are learnable with modest capacity | Marginal accuracy gains on ImageNet don't necessarily transfer to more discriminative fingerprint-specific features |
| Training time (20+ epochs, CPU-plausible) | Fastest to iterate on during development | Slower iteration loop during threshold calibration experiments |

---

### 5. Selected Model: MobileNetV3-Small

**Decision: MobileNetV3-Small**, pretrained on ImageNet (`torchvision.models.mobilenet_v3_small(weights=IMAGENET1K_V1)`), with its final classifier layer replaced by a `Linear(in_features, 2)` head producing `[live_logit, spoof_logit]`.

**Why:**
1. **Latency dominates the requirement set.** NFR-1 fixes a hard <500 ms CPU budget; MobileNetV3-Small clears it with the widest margin of the three candidates, which matters because the assessment environment's CPU class is unknown in advance.
2. **Small-dataset fit.** With ~80 total images (56 train after the 70/15/15 split — see `DATASET_STRATEGY.md`), a smaller-capacity backbone reduces the risk of the fine-tuned head simply memorizing individual training images rather than learning generalizable live-vs-spoof texture cues.
3. **Deployment intent matches the assignment's framing.** The assignment explicitly recommends MobileNetV3-Small "for mobile," and this PAD module is described as an SDK security gate — an edge-deployment framing where MobileNetV3-Small's design goals (Google's mobile/edge inference target) directly apply.
4. **Transfer learning still works well at this scale.** ImageNet pretraining gives the backbone generic low/mid-level texture and edge detectors (ridges, print-dot patterns, screen moiré, specular highlights) that are directly relevant to distinguishing real skin from printed paper or an LCD screen — the fine-tuned head only needs to learn to combine these into a live/spoof decision, not learn texture detection from scratch.

---

### 6. Expected Strengths

- Comfortably meets the <500 ms CPU latency requirement with margin for slower assessment hardware.
- Low overfitting risk on an ~80-image dataset relative to heavier backbones.
- Fast enough to support rapid iteration during threshold calibration (Part C) and repeated evaluation runs.
- Small checkpoint size (`liveness_model.pth` in the low tens of MB), easy to hand off as a deliverable.
- Architecture (depthwise-separable convolutions) is well-suited to detecting the fine, repetitive texture differences (ridge continuity, print dot patterns, screen sub-pixel moiré) that separate live skin from spoof media.

---

### 7. Expected Weaknesses

- Lower raw representational capacity than EfficientNet-B0 means it may plateau below EfficientNet-B0's accuracy ceiling if the dataset were scaled to thousands of images — acceptable here since the assignment's dataset is intentionally small.
- Because it hasn't seen fingerprint-specific patterns during ImageNet pretraining (ImageNet has no biometric texture class), all live-vs-spoof discrimination must be learned during fine-tuning from a small dataset — same caveat applies to the other two candidates, but is worth naming as a shared limitation, not one unique to MobileNetV3-Small.
- Squeeze-and-excite blocks and hard-swish activations add minor implementation surface versus a plain ResNet, though this is fully abstracted by `torchvision`'s pretrained implementation and does not affect this project's code complexity.

---

### 8. Computational Considerations

- **Training:** 20+ epochs over ~56 training images at batch size 8 is computationally trivial (well under a minute per epoch on CPU); backbone choice does not meaningfully affect whether training is CPU-feasible for this assignment.
- **Inference:** The <500 ms CPU budget (NFR-1) is the binding constraint that most directly favors MobileNetV3-Small over the alternatives.
- **Memory:** ~2.5M parameters (~10 MB in fp32) keeps the checkpoint and runtime memory footprint minimal, consistent with the 4 GB RAM minimum in `REQUIREMENTS.md`.

---

### 9. Design Decisions

- Only the classifier head is replaced; convolutional backbone weights start from ImageNet pretraining and are fine-tuned jointly with the new head (full fine-tuning, not frozen-backbone linear probing), since the dataset, while small, is large enough (with augmentation) to avoid destructive forgetting at a 0.001 learning rate over 20 epochs.
- The head outputs 2 logits (not 1 sigmoid logit) to keep the model's output format consistent with standard `CrossEntropyLoss` and to make the class-index convention (`0=live, 1=spoof`) explicit and inspectable in the checkpoint metadata (per `PIPELINE_DESIGN.md` §11).

### 10. Interview Explanation

*"I chose MobileNetV3-Small over EfficientNet-B0 and ResNet-18 mainly because of two constraints working in the same direction: a hard CPU latency budget and a very small fine-tuning dataset. MobileNetV3-Small has the best latency margin of the three, and its lower parameter count reduces overfitting risk when I'm fine-tuning on roughly 56 training images. EfficientNet-B0 would likely win on a dataset with thousands of images per class, but at this scale its extra capacity is closer to a liability."*

### 11. Summary

MobileNetV3-Small is selected as the PAD backbone because it best satisfies the two constraints that matter most here — CPU inference latency and small-dataset fine-tuning stability — while EfficientNet-B0 and ResNet-18 remain valid, documented alternatives with clearly stated trade-offs.
