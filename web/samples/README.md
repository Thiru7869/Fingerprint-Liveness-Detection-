# Sample Images for the Web Demo's "Try Sample Images" Tab

This directory is intentionally **empty** in this repository.

> The web gallery is **not** empty, however. `web/demo_samples/` holds
> procedurally generated illustrations (`tools/generate_demo_samples.py`)
> so the UI has something to show. Those are watermarked, flagged
> `synthetic: true` by the API, and labelled as illustrative in the UI.
> Any real, rights-cleared image placed *here* is listed ahead of them
> automatically, with no code change.

Per the project's data-integrity discipline (see `RISKS_AND_LIMITATIONS.md`
section 3.11 and `DATASET_STRATEGY.md`), no fabricated or synthetic images
are checked in here to simulate real fingerprint samples — that would
mislead anyone trying the demo into thinking they're seeing real model
behavior on real biometric data when they aren't.

## Why no publicly licensed fingerprint samples are bundled

Before leaving this directory empty, we researched whether any publicly
available fingerprint dataset could be legally redistributed alongside this
project (a handful of sample images bundled in the repo, redistributed to
anyone who clones or visits the deployed demo). Findings, sourced 2026-08-01:

| Dataset | License / terms found | Redistributable here? |
|---|---|---|
| SOCOFing (Sokoto Coventry Fingerprint Dataset) | CC BY-NC-SA 4.0 — non-commercial, share-alike, attribution required | No — NonCommercial/ShareAlike terms don't clearly fit a bundled repo asset, and SA would obligate this whole project under the same license |
| FVC2000/2002/2004, Neurotechnology CrossMatch/UareU, FVS | "Unspecified, free download" — no redistribution grant stated | No — absence of an explicit license is not a license |
| NIST fingerprint datasets, CASIA, FVC2006 | Require registration/signed data-use agreements | No — explicitly access-gated, matching the reason `DATASET_STRATEGY.md` already excludes LivDet |
| Public-domain/CC0 stock "fingerprint" images (e.g. clipart/vector sites) | Genuinely CC0 | Not usable — these are graphic/illustrative fingerprint icons, not real photographic captures a PAD model could meaningfully classify |

**Conclusion: no dataset was found that is both (a) a real photographic
fingerprint capture and (b) under a license that clearly permits
redistribution in a public repository/demo without attribution or
non-commercial obligations.** Rather than take on unclear legal/licensing
risk — the same reasoning `DATASET_STRATEGY.md` already applied when ruling
out LivDet — this project bundles no third-party fingerprint images.
Sources consulted: the [robertvazan/fingerprint-datasets](https://github.com/robertvazan/fingerprint-datasets)
curated license survey, the [SOCOFing Kaggle listing](https://www.kaggle.com/datasets/ruizgara/socofing),
and the [SOCOFing paper](https://arxiv.org/abs/1807.10609).

## What to add, once you have real data

After you've collected your real dataset (`data/raw/live/`,
`data/raw/spoof/`) and trained/calibrated the model, copy a small, clearly
representative handful of real images here using this exact naming
convention:

```
web/samples/
├── live_1.jpg
├── live_2.jpg
├── spoof_1.jpg
└── spoof_2.jpg
```

- Prefix must be `live` or `spoof` (case-insensitive), followed by `_<number>`.
- Accepted extensions: `.jpg`, `.jpeg`, `.png`.
- Any number of samples is supported — the backend (`web/backend/inference_service.py`)
  discovers files matching this pattern automatically at request time. No
  code changes are needed.

## What NOT to do

- Do not use these images for training or calibration — they exist purely
  for the demo gallery (`liveness_train.py`/`liveness_eval.py` never read
  from this directory).
- Do not commit sample images that reveal a real person's fingerprint if
  this repository is public, unless you're comfortable with that biometric
  data being publicly visible (same consideration as `data/raw/`, per
  `RISKS_AND_LIMITATIONS.md` section 3.11).

## Behavior with zero samples (current state)

`GET /api/samples` returns an empty list, and the frontend's "Try Sample
Images" tab shows a clear "no samples yet" message instead of broken
images or an error. This is the expected, correct state until real samples
are added — not a bug.
