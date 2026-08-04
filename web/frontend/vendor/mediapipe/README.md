# Vendored MediaPipe Tasks Vision (Hand Landmarker)

Used by `web/frontend/hand-guide.js` for real-time fingertip detection on the
capture page.

| File | Source | Version |
|---|---|---|
| `vision_bundle.mjs` | npm `@mediapipe/tasks-vision` | 1.0.1 |
| `wasm/vision_wasm_internal.{js,wasm}` | same package | 1.0.1 |
| `hand_landmarker.task` | `storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/` | float16 rev 1 |

## Why vendored rather than CDN-loaded

1. **No third-party request from a page using the camera.** The capture page
   can state plainly that nothing leaves the machine. A CDN fetch would not
   send video anywhere, but it would still contact another host from the page
   holding the camera stream, and avoiding that is worth 19 MB.
2. **The feature cannot be broken by someone else's outage** or by a network
   that blocks the CDN.
3. **Works offline**, like the rest of the app.

The non-SIMD WASM build is deliberately excluded (it doubles the footprint).
WASM SIMD has shipped in Chrome 91+, Firefox 89+ and Safari 16.4+. Browsers
without it degrade to quality-only guidance rather than failing - see
`hand-guide.js`.

## Refreshing

    python tools/fetch_hand_model.py
