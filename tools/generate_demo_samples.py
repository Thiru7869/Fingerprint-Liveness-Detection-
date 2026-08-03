"""Generate clearly-labelled synthetic demo tiles for the web gallery.

    python tools/generate_demo_samples.py

WHY THESE EXIST
---------------
The "Try Sample Images" gallery shipped empty because no real fingerprint
dataset is both photographic and redistributable (see web/samples/README.md).
An empty gallery reads as unfinished, so this generates *synthetic*,
*obviously-synthetic* tiles that demonstrate the interface and teach the
three artefact families the Knowledge Center describes.

WHAT THESE ARE NOT
------------------
These are procedural graphics. They are not fingerprints, not captures, and
not biometric data. Three independent guards keep them out of the training
path, so this can never degrade into "we trained on fabricated data":

  1. Location  - they are written to web/demo_samples/, not data/raw*/ where
                 the dataset lives and not web/samples/ where real
                 rights-cleared samples would go.
  2. Filename  - the demo_ prefix does not match the live_N / spoof_N pattern
                 that inference_service._SAMPLE_NAME_PATTERN requires, so the
                 real-sample loader cannot pick them up even by accident.
  3. Pixels    - a SYNTHETIC DEMO watermark is burned into every image, so a
                 file that escapes this directory still announces itself.

The API marks them synthetic:true and the UI labels every score derived from
them as illustrative. A model score on a procedural texture is a real number
about a fake input - useful for showing the pipeline works end to end, and
worthless as evidence of biometric accuracy. The UI says exactly that.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT_DIR = Path("web/demo_samples")
SIZE = 512          # render resolution
OUTPUT_SIZE = 384   # shipped resolution
RNG = np.random.default_rng(20260803)


def _ridge_field(size: int, seed: int, kind: str) -> np.ndarray:
    """A fingerprint-*like* flow field: concentric ridges warped into a loop.

    Real ridges follow a smoothly varying orientation field around a core and
    a delta. Approximating that with a warped radial sinusoid gives something
    that reads as a ridge pattern at a glance without pretending to be a
    biometric template - there are no real minutiae here.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    cx, cy = size * 0.5, size * 0.52

    nx = (x - cx) / size
    ny = (y - cy) / size

    # Low-frequency warp so the ridges bend rather than sitting as perfect
    # circles - perfect circles look like a target, not a print.
    warp = np.zeros_like(nx)
    for _ in range(4):
        fx, fy = rng.uniform(1.5, 4.0, size=2)
        px, py = rng.uniform(0, 2 * math.pi, size=2)
        warp += np.sin(nx * fx * math.pi + px) * np.cos(ny * fy * math.pi + py)
    warp *= 0.022

    if kind == "whorl":
        r = np.sqrt(nx**2 + (ny * 1.15) ** 2) + warp
        phase = r * 62.0
    else:  # loop
        r = np.sqrt(nx**2 + (ny * 1.3 + 0.10) ** 2) + warp
        theta = np.arctan2(ny, nx)
        phase = r * 58.0 + np.sin(theta) * 2.4

    ridges = 0.5 + 0.5 * np.sin(phase * 2 * math.pi)

    # Fingertip mask: an oval that fades out, so the pattern doesn't run to
    # the frame edge like wallpaper.
    mask = 1.0 - np.clip(
        (np.sqrt(((x - cx) / (size * 0.40)) ** 2 + ((y - cy) / (size * 0.47)) ** 2) - 0.72) / 0.42,
        0,
        1,
    )
    return ridges, mask


def _to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), mode="L").convert("RGB")


def make_live(seed: int, kind: str) -> Image.Image:
    """Smooth ridges, soft 3D falloff, fine skin noise."""
    ridges, mask = _ridge_field(SIZE, seed, kind)

    # Contrast varies across the pad: a curved surface is not evenly lit.
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    shading = 1.0 - 0.30 * (((x - SIZE * 0.42) / SIZE) ** 2 + ((y - SIZE * 0.45) / SIZE) ** 2) * 6.0
    shading = np.clip(shading, 0.45, 1.0)

    base = 0.30 + 0.62 * ridges
    base = base * shading + (1 - mask) * 0.85
    base += RNG.normal(0, 0.016, base.shape)  # pore/skin micro-texture

    img = _to_img(base).filter(ImageFilter.GaussianBlur(0.35))
    return _tint(img, (1.03, 0.97, 0.93))  # warm skin cast


def make_print(seed: int, kind: str) -> Image.Image:
    """Ridges rebuilt out of halftone dots on flat paper - the print artefact."""
    ridges, mask = _ridge_field(SIZE, seed, kind)
    base = 0.30 + 0.62 * ridges
    base = base * 1.0 + (1 - mask) * 0.92

    # Halftone screen: ink coverage quantised onto a rotated dot grid. This is
    # the single most recognisable print tell, and the reason the Knowledge
    # Center page names "dot pattern" as a cue.
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    angle = math.radians(22)
    xr = x * math.cos(angle) - y * math.sin(angle)
    yr = x * math.sin(angle) + y * math.cos(angle)
    cell = 4.0
    dot = (np.sin(xr * 2 * math.pi / cell) * np.sin(yr * 2 * math.pi / cell) + 1) / 2
    base = np.where(dot > (base * 0.92), base * 0.55 + 0.30, base * 1.05)

    base += RNG.normal(0, 0.030, base.shape)  # paper fibre
    base = np.clip(base, 0, 1) * 0.97 + 0.03  # ink can't reach true black

    img = _to_img(base)
    return _tint(img, (1.02, 1.00, 0.95))  # paper white


def make_screen(seed: int, kind: str) -> Image.Image:
    """Ridges behind a pixel grid, with moire and a specular band."""
    ridges, mask = _ridge_field(SIZE, seed, kind)
    base = 0.32 + 0.58 * ridges
    base = base * 1.0 + (1 - mask) * 0.55  # screens sit on a dark bezel

    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)

    # Subpixel grid, slightly off the sampling frequency so it beats against
    # the ridges and produces visible moire banding.
    grid = 0.90 + 0.10 * np.sin(x * math.pi / 1.55) * np.sin(y * math.pi / 1.55)
    moire = 0.94 + 0.06 * np.sin((x * 0.19 + y * 0.11) * math.pi)
    base = base * grid * moire

    # Specular reflection band across the glass.
    glare = np.exp(-(((x * 0.7 + y * 0.3) - SIZE * 0.38) ** 2) / (2 * (SIZE * 0.16) ** 2))
    base = base + glare * 0.34

    img = _to_img(np.clip(base, 0, 1))
    return _tint(img, (0.95, 0.98, 1.08))  # cool backlight cast


def _tint(img: Image.Image, factors: tuple[float, float, float]) -> Image.Image:
    arr = np.asarray(img).astype(np.float64)
    for i, f in enumerate(factors):
        arr[:, :, i] *= f
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _watermark(img: Image.Image) -> Image.Image:
    """Burn 'SYNTHETIC DEMO' into the pixels.

    Deliberately not subtle and deliberately not removable by cropping the
    corner - it runs across the middle. If one of these files is ever seen
    outside this gallery, it has to be self-evident that it is not a capture.
    """
    img = img.convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    text = "SYNTHETIC DEMO"
    font = None
    for candidate in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(candidate, 34)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]

    band_h = th + 26
    draw.rectangle(
        [(0, img.height // 2 - band_h // 2), (img.width, img.height // 2 + band_h // 2)],
        fill=(10, 10, 14, 130),
    )
    draw.text(
        ((img.width - tw) // 2, (img.height - th) // 2 - 6),
        text,
        font=font,
        fill=(255, 255, 255, 235),
    )

    # Corner tag too, so a centre crop still carries the marker.
    draw.text((14, 12), "not a real capture", font=ImageFont.load_default(), fill=(255, 255, 255, 200))

    return Image.alpha_composite(img, layer).convert("RGB")


TILES = [
    ("demo_live_1", make_live, "whorl", 101),
    ("demo_live_2", make_live, "loop", 102),
    ("demo_print_1", make_print, "whorl", 101),
    ("demo_print_2", make_print, "loop", 102),
    ("demo_screen_1", make_screen, "whorl", 101),
    ("demo_screen_2", make_screen, "loop", 102),
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn, kind, seed in TILES:
        img = _watermark(fn(seed, kind))

        # Rendered at 512 for clean supersampled detail, shipped at 384. The
        # gallery displays these at ~138 CSS px, so 384 still covers a 2x
        # display with room to spare, and 512 was pure download weight.
        img = img.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.LANCZOS)

        # These are near-monochrome with a slight tint, so a 128-colour
        # adaptive palette costs nothing visible while cutting PNG size ~75%.
        # Verified that the halftone dot grid and screen moire - the whole
        # educational point of the print/screen tiles - survive intact.
        img = img.quantize(colors=128, method=Image.MEDIANCUT)

        path = OUTPUT_DIR / f"{name}.png"
        img.save(path, "PNG", optimize=True)
        print(f"  {path}  ({path.stat().st_size // 1024} KB)")
    print(f"\n{len(TILES)} synthetic demo tiles written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
