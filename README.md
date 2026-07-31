# Fingerprint Liveness Detection (PAD Module)

Presentation Attack Detection for fingerprint images — classifies a captured image as **LIVE** or **SPOOF** before it is allowed into a biometric matching pipeline. Built for the YellowSense Technologies Technical Assessment, Assignment 3.

## Design documentation

The complete, frozen design specification lives in the Markdown files at the repository root:

- `PROJECT_PLAN.md`, `REQUIREMENTS.md`, `SYSTEM_ARCHITECTURE.md`, `PIPELINE_DESIGN.md`, `MODEL_SELECTION.md`, `DATASET_STRATEGY.md`, `IMPLEMENTATION_ROADMAP.md`, `PROJECT_STRUCTURE.md` (Phase 1)
- `TRAINING_PIPELINE.md`, `THRESHOLD_CALIBRATION.md`, `EVALUATION_PLAN.md`, `METRICS.md`, `TESTING_STRATEGY.md`, `RISKS_AND_LIMITATIONS.md` (Phase 2)

Implementation follows these documents exactly; consult them before changing any behavior.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python liveness_train.py --config configs/config.yaml
python liveness_eval.py --config configs/config.yaml
python liveness_infer.py --config configs/config.yaml --image path/to/image.jpg
python webcam_demo.py --config configs/config.yaml
```

## Data

Place self-collected images under `data/raw/live/` and `data/raw/spoof/` (see `DATASET_STRATEGY.md`) before running `liveness_train.py`.

## Report

`report.pdf` answers the assignment's 7 report questions using the numbers in `outputs/metrics/metrics.json`.
