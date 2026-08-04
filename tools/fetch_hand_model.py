"""Re-download the vendored MediaPipe Hand Landmarker assets.

    python tools/fetch_hand_model.py

The assets are committed (see web/vendor/mediapipe/README.md for why), so
this is only needed to refresh or repair them - not as a build step.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

VENDOR = Path("web/vendor/mediapipe")
PACKAGE_VERSION = "1.0.1"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Only what the browser loads. The non-SIMD WASM build is excluded on
# purpose: it doubles the footprint, and SIMD is universal on browsers new
# enough to matter (see the vendor README).
WANTED = {
    "package/vision_bundle.mjs": "vision_bundle.mjs",
    "package/wasm/vision_wasm_internal.js": "wasm/vision_wasm_internal.js",
    "package/wasm/vision_wasm_internal.wasm": "wasm/vision_wasm_internal.wasm",
}


def _get(url: str, timeout: int = 300) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    (VENDOR / "wasm").mkdir(exist_ok=True)

    meta_url = f"https://registry.npmjs.org/@mediapipe/tasks-vision/{PACKAGE_VERSION}"
    print(f"Resolving @mediapipe/tasks-vision@{PACKAGE_VERSION} ...")
    tarball = json.loads(_get(meta_url, timeout=60))["dist"]["tarball"]

    print(f"Downloading {tarball} ...")
    raw = _get(tarball)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member, target in WANTED.items():
            extracted = tar.extractfile(member)
            if extracted is None:
                print(f"  MISSING in package: {member}", file=sys.stderr)
                return 1
            out = VENDOR / target
            out.write_bytes(extracted.read())
            print(f"  {out}  ({out.stat().st_size / 1048576:.1f} MB)")

    print("Downloading hand landmarker model ...")
    model = VENDOR / "hand_landmarker.task"
    model.write_bytes(_get(MODEL_URL))
    print(f"  {model}  ({model.stat().st_size / 1048576:.1f} MB)")

    total = sum(f.stat().st_size for f in VENDOR.rglob("*") if f.is_file())
    print(f"\nVendored assets total {total / 1048576:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
