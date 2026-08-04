#!/usr/bin/env python
"""Generate the Knowledge Center pages from a single content source.

Why generate rather than hand-write nine HTML files, or render one page
client-side from a query parameter:

* Nine near-identical hand-maintained files drift apart the moment the
  shared chrome changes - which it has, repeatedly, this session.
* A single client-rendered page (`learn.html?topic=...`) would be one
  URL to search engines, with no per-topic title, description, canonical
  or structured data. The whole point of these pages is discoverability.

So: real, crawlable, per-topic static HTML, emitted from one Python
dict. Re-run after editing TOPICS:

    python tools/generate_learn_pages.py

Output is deterministic, so re-running with no content change produces no
diff.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

OUTPUT_DIR = Path("web/frontend/learn")
SITE_NAME = "Fingerprint PAD"

FAVICON = (
    "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzMiAzMiI+"
    "PHJlY3Qgd2lkdGg9IjMyIiBoZWlnaHQ9IjMyIiByeD0iOCIgZmlsbD0iIzUzNDZlNiIvPjxwYXRoIGQ9Ik0xNiA3Yy00LjYgMC04LjcgMi4y"
    "LTExLjMgNS43IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iMS45IiBzdHJva2UtbGluZWNhcD0icm91bmQiIG9wYWNpdHk9IjAu"
    "NDUiLz48cGF0aCBkPSJNMTYgMTAuNmMtMy40IDAtNi40IDEuNy04LjMgNC40IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iMS45"
    "IiBzdHJva2UtbGluZWNhcD0icm91bmQiIG9wYWNpdHk9IjAuNjIiLz48cGF0aCBkPSJNMTYgMTQuMmMtMi4yIDAtNC4zIDEuMS01LjYgMyIg"
    "c3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjEuOSIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBvcGFjaXR5PSIwLjgiLz48cGF0aCBk"
    "PSJNMTYgMTcuOGMtMS4xIDAtMi4yLjU1LTIuOCAxLjQ1IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iMS45IiBzdHJva2UtbGlu"
    "ZWNhcD0icm91bmQiLz48Y2lyY2xlIGN4PSIxNiIgY3k9IjIxLjQiIHI9IjEuMzUiIGZpbGw9IiNmZmZmZmYiLz48L3N2Zz4="
)

# Reusable inline SVG diagrams. Inline so they inherit the theme's CSS
# custom properties and need no extra network request.
DIAGRAM_PIPELINE = """
<svg class="diagram" viewBox="0 0 720 130" role="img" aria-label="Capture flows into preprocessing, then the PAD model, then a calibrated threshold, which either rejects the sample or passes it to fingerprint matching.">
  <title>PAD sits before matching</title>
  <g class="diagram-node"><rect x="8" y="38" width="118" height="54" rx="10"/><text x="67" y="70">Capture</text></g>
  <g class="diagram-node"><rect x="152" y="38" width="118" height="54" rx="10"/><text x="211" y="70">Preprocess</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="296" y="38" width="118" height="54" rx="10"/><text x="355" y="65">PAD model</text><text x="355" y="80" class="diagram-sub">LIVE / SPOOF</text></g>
  <g class="diagram-node diagram-node--danger"><rect x="440" y="4" width="118" height="48" rx="10"/><text x="499" y="33">Reject</text></g>
  <g class="diagram-node diagram-node--live"><rect x="440" y="78" width="118" height="48" rx="10"/><text x="499" y="107">Matching</text></g>
  <path class="diagram-arrow" d="M126 65 H152"/><path class="diagram-arrow" d="M270 65 H296"/>
  <path class="diagram-arrow" d="M414 60 C430 60 424 28 440 28"/>
  <path class="diagram-arrow" d="M414 70 C430 70 424 102 440 102"/>
</svg>
"""

DIAGRAM_PRINT_ATTACK = """
<svg class="diagram" viewBox="0 0 720 110" role="img" aria-label="An attacker obtains a fingerprint image, prints it on paper, and re-photographs the print in front of the sensor.">
  <title>Printed-photo attack chain</title>
  <g class="diagram-node"><rect x="8" y="28" width="150" height="54" rx="10"/><text x="83" y="60">Obtain image</text></g>
  <g class="diagram-node"><rect x="190" y="28" width="150" height="54" rx="10"/><text x="265" y="60">Print on paper</text></g>
  <g class="diagram-node diagram-node--danger"><rect x="372" y="28" width="150" height="54" rx="10"/><text x="447" y="60">Re-photograph</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="554" y="28" width="158" height="54" rx="10"/><text x="633" y="55">PAD detects</text><text x="633" y="70" class="diagram-sub">dot pattern, flatness</text></g>
  <path class="diagram-arrow" d="M158 55 H190"/><path class="diagram-arrow" d="M340 55 H372"/><path class="diagram-arrow" d="M522 55 H554"/>
</svg>
"""

DIAGRAM_REPLAY_ATTACK = """
<svg class="diagram" viewBox="0 0 720 110" role="img" aria-label="An attacker displays a fingerprint image on a screen and re-photographs the screen, which PAD detects via moire and backlight cues.">
  <title>Screen-replay attack chain</title>
  <g class="diagram-node"><rect x="8" y="28" width="150" height="54" rx="10"/><text x="83" y="60">Obtain image</text></g>
  <g class="diagram-node"><rect x="190" y="28" width="150" height="54" rx="10"/><text x="265" y="60">Show on screen</text></g>
  <g class="diagram-node diagram-node--danger"><rect x="372" y="28" width="150" height="54" rx="10"/><text x="447" y="60">Re-photograph</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="554" y="28" width="158" height="54" rx="10"/><text x="633" y="55">PAD detects</text><text x="633" y="70" class="diagram-sub">moire, glare, pixels</text></g>
  <path class="diagram-arrow" d="M158 55 H190"/><path class="diagram-arrow" d="M340 55 H372"/><path class="diagram-arrow" d="M522 55 H554"/>
</svg>
"""

DIAGRAM_THRESHOLD = """
<svg class="diagram" viewBox="0 0 720 150" role="img" aria-label="Score distributions for spoof and live samples overlap; the operating threshold is placed where BPCER is at most three percent.">
  <title>Threshold calibration</title>
  <path class="dist dist--spoof" d="M40 120 C110 120 110 40 175 40 C240 40 240 120 310 120 Z"/>
  <path class="dist dist--live" d="M330 120 C400 120 400 45 465 45 C530 45 530 120 600 120 Z"/>
  <line class="threshold-line" x1="392" y1="18" x2="392" y2="128"/>
  <text x="392" y="12" class="diagram-sub" text-anchor="middle">threshold (BPCER &#8804; 3%)</text>
  <text x="175" y="140" class="diagram-sub" text-anchor="middle">SPOOF scores</text>
  <text x="465" y="140" class="diagram-sub" text-anchor="middle">LIVE scores</text>
  <line class="diagram-axis" x1="30" y1="120" x2="690" y2="120"/>
</svg>
"""

DIAGRAM_ARCHITECTURE = """
<svg class="diagram" viewBox="0 0 720 210" role="img" aria-label="Layered architecture: data collection tooling feeds the src ML pipeline, which the CLI entry points and the FastAPI web layer both consume.">
  <title>System architecture</title>
  <g class="diagram-node"><rect x="20" y="8" width="680" height="42" rx="10"/><text x="360" y="34">Data collection &#183; capture_dataset.py &#183; /collect &#183; verify_dataset.py</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="20" y="66" width="680" height="52" rx="10"/><text x="360" y="88">src/ ML pipeline</text><text x="360" y="106" class="diagram-sub">config &#183; dataset &#183; transforms &#183; model &#183; engine &#183; metrics &#183; calibration &#183; inference</text></g>
  <g class="diagram-node"><rect x="20" y="134" width="330" height="52" rx="10"/><text x="185" y="156">CLI entry points</text><text x="185" y="174" class="diagram-sub">train &#183; eval &#183; infer &#183; webcam</text></g>
  <g class="diagram-node"><rect x="370" y="134" width="330" height="52" rx="10"/><text x="535" y="156">web/ FastAPI layer</text><text x="535" y="174" class="diagram-sub">predict &#183; collect &#183; analytics &#183; auth</text></g>
  <path class="diagram-arrow" d="M360 50 V66"/>
  <path class="diagram-arrow" d="M185 118 V134"/>
  <path class="diagram-arrow" d="M535 118 V134"/>
</svg>
"""


DIAGRAM_LIVENESS_CUES = """
<svg class="diagram" viewBox="0 0 720 170" role="img" aria-label="Three families of liveness cue: ridge texture continuity, moisture and elasticity gradients, and three-dimensional curvature shading.">
  <title>What separates a live finger from a replica</title>
  <g class="diagram-node"><rect x="8" y="20" width="216" height="126" rx="12"/>
    <path class="cue-ridge" d="M40 62 C74 44 118 44 152 62"/>
    <path class="cue-ridge" d="M40 76 C74 58 118 58 152 76"/>
    <path class="cue-ridge" d="M40 90 C74 72 118 72 152 90"/>
    <text x="116" y="122">Ridge continuity</text>
    <text x="116" y="138" class="diagram-sub">unbroken flow, no dot grid</text>
  </g>
  <g class="diagram-node"><rect x="252" y="20" width="216" height="126" rx="12"/>
    <circle class="cue-blob" cx="330" cy="70" r="26"/>
    <circle class="cue-blob cue-blob--soft" cx="378" cy="78" r="18"/>
    <text x="360" y="122">Moisture &#38; elasticity</text>
    <text x="360" y="138" class="diagram-sub">soft gradients, contact spread</text>
  </g>
  <g class="diagram-node"><rect x="496" y="20" width="216" height="126" rx="12"/>
    <path class="cue-solid" d="M566 96 C566 52 642 52 642 96 Z"/>
    <path class="cue-ridge" d="M572 92 C580 66 628 66 636 92"/>
    <text x="604" y="122">3D curvature</text>
    <text x="604" y="138" class="diagram-sub">shading falls off at the edges</text>
  </g>
</svg>
"""

DIAGRAM_CAPTURE_LOOP = """
<svg class="diagram" viewBox="0 0 720 150" role="img" aria-label="Capture quality loop: framing, focus and lighting are checked before a frame is accepted; a failed check returns the user to adjust rather than scoring a bad frame.">
  <title>Quality gate before scoring</title>
  <g class="diagram-node"><rect x="8" y="48" width="120" height="54" rx="10"/><text x="68" y="80">Frame</text></g>
  <g class="diagram-node"><rect x="164" y="48" width="132" height="54" rx="10"/><text x="230" y="72">Quality gate</text><text x="230" y="88" class="diagram-sub">focus &#183; light &#183; size</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="332" y="48" width="120" height="54" rx="10"/><text x="392" y="80">Accept</text></g>
  <g class="diagram-node diagram-node--live"><rect x="488" y="48" width="132" height="54" rx="10"/><text x="554" y="72">Score</text><text x="554" y="88" class="diagram-sub">LIVE / SPOOF</text></g>
  <path class="diagram-arrow" d="M128 75 H164"/>
  <path class="diagram-arrow" d="M296 75 H332"/>
  <path class="diagram-arrow" d="M452 75 H488"/>
  <path class="diagram-arrow" d="M230 102 C230 132 68 132 68 102"/>
  <text x="149" y="146" class="diagram-sub" text-anchor="middle">too blurry / too dark &#8594; adjust and retry</text>
</svg>
"""

DIAGRAM_DEFENCE_LAYERS = """
<svg class="diagram" viewBox="0 0 720 190" role="img" aria-label="Defence in depth: presentation attack detection is one layer among capture integrity, liveness, matching and transaction-level controls. No single layer is sufficient alone.">
  <title>PAD is one layer, not the whole defence</title>
  <g class="diagram-node"><rect x="120" y="8" width="480" height="34" rx="8"/><text x="360" y="30">Transaction controls &#183; rate limits, step-up auth</text></g>
  <g class="diagram-node"><rect x="100" y="50" width="520" height="34" rx="8"/><text x="360" y="72">Fingerprint matching &#183; is it the right person?</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="80" y="92" width="560" height="38" rx="8"/><text x="360" y="110">Presentation attack detection</text><text x="360" y="124" class="diagram-sub">is this a real finger, or a print / screen?</text></g>
  <g class="diagram-node"><rect x="100" y="138" width="520" height="34" rx="8"/><text x="360" y="160">Capture integrity &#183; trusted sensor, signed frames</text></g>
</svg>
"""

DIAGRAM_DEPLOYMENT = """
<svg class="diagram" viewBox="0 0 720 165" role="img" aria-label="Deployment topology: a client sends a captured image over TLS to the API, which runs the model in process and returns a score and verdict. The image is not retained.">
  <title>Deployment topology</title>
  <g class="diagram-node"><rect x="8" y="52" width="140" height="60" rx="10"/><text x="78" y="78">Client</text><text x="78" y="94" class="diagram-sub">browser / device</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="248" y="52" width="180" height="60" rx="10"/><text x="338" y="78">Inference API</text><text x="338" y="94" class="diagram-sub">model in process</text></g>
  <g class="diagram-node diagram-node--live"><rect x="528" y="52" width="176" height="60" rx="10"/><text x="616" y="78">Verdict + score</text><text x="616" y="94" class="diagram-sub">threshold applied</text></g>
  <path class="diagram-arrow" d="M148 82 H248"/>
  <path class="diagram-arrow" d="M428 82 H528"/>
  <text x="198" y="44" class="diagram-sub" text-anchor="middle">TLS</text>
  <text x="338" y="140" class="diagram-sub" text-anchor="middle">image held in memory for the request only &#8212; not written to disk</text>
</svg>
"""

DIAGRAM_SPLIT = """
<svg class="diagram" viewBox="0 0 720 175" role="img" aria-label="Stratified split: every class and attack sub-type is divided across train, validation and test in the same proportions, so no split is missing an attack type.">
  <title>Stratified split by class and attack type</title>
  <text x="60" y="30" class="diagram-sub" text-anchor="middle">LIVE</text>
  <text x="60" y="76" class="diagram-sub" text-anchor="middle">PRINT</text>
  <text x="60" y="122" class="diagram-sub" text-anchor="middle">SCREEN</text>
  <g class="split-row">
    <rect class="split-train" x="110" y="12" width="300" height="26" rx="5"/>
    <rect class="split-val" x="418" y="12" width="130" height="26" rx="5"/>
    <rect class="split-test" x="556" y="12" width="150" height="26" rx="5"/>
  </g>
  <g class="split-row">
    <rect class="split-train" x="110" y="58" width="300" height="26" rx="5"/>
    <rect class="split-val" x="418" y="58" width="130" height="26" rx="5"/>
    <rect class="split-test" x="556" y="58" width="150" height="26" rx="5"/>
  </g>
  <g class="split-row">
    <rect class="split-train" x="110" y="104" width="300" height="26" rx="5"/>
    <rect class="split-val" x="418" y="104" width="130" height="26" rx="5"/>
    <rect class="split-test" x="556" y="104" width="150" height="26" rx="5"/>
  </g>
  <text x="260" y="152" class="diagram-sub" text-anchor="middle">train</text>
  <text x="483" y="152" class="diagram-sub" text-anchor="middle">val (threshold)</text>
  <text x="631" y="152" class="diagram-sub" text-anchor="middle">test (report once)</text>
</svg>
"""

DIAGRAM_METRIC_FLOW = """
<svg class="diagram" viewBox="0 0 720 185" role="img" aria-label="The confusion matrix yields APCER and BPCER; sweeping the threshold across all operating points yields the EER and the AUC.">
  <title>Where each metric comes from</title>
  <g class="diagram-node"><rect x="8" y="60" width="164" height="64" rx="10"/><text x="90" y="86">Confusion matrix</text><text x="90" y="102" class="diagram-sub">at one threshold</text></g>
  <g class="diagram-node diagram-node--danger"><rect x="232" y="16" width="188" height="56" rx="10"/><text x="326" y="40">APCER</text><text x="326" y="56" class="diagram-sub">spoofs accepted as live</text></g>
  <g class="diagram-node diagram-node--live"><rect x="232" y="110" width="188" height="56" rx="10"/><text x="326" y="134">BPCER</text><text x="326" y="150" class="diagram-sub">live users wrongly rejected</text></g>
  <g class="diagram-node diagram-node--accent"><rect x="484" y="60" width="228" height="64" rx="10"/><text x="598" y="84">EER &#38; AUC</text><text x="598" y="102" class="diagram-sub">sweep every threshold</text></g>
  <path class="diagram-arrow" d="M172 82 C202 82 202 44 232 44"/>
  <path class="diagram-arrow" d="M172 102 C202 102 202 138 232 138"/>
  <path class="diagram-arrow" d="M420 44 C452 44 452 82 484 82"/>
  <path class="diagram-arrow" d="M420 138 C452 138 452 102 484 102"/>
</svg>
"""


def section(title: str, body: str) -> dict:
    return {"type": "prose", "title": title, "body": body}


def cards(title: str, items: list[tuple[str, str]]) -> dict:
    return {"type": "cards", "title": title, "items": items}


def table(title: str, headers: list[str], rows: list[list[str]], caption: str = "") -> dict:
    return {"type": "table", "title": title, "headers": headers, "rows": rows, "caption": caption}


def steps(title: str, items: list[tuple[str, str]]) -> dict:
    return {"type": "steps", "title": title, "items": items}


def diagram(title: str, svg: str, caption: str = "") -> dict:
    return {"type": "diagram", "title": title, "svg": svg, "caption": caption}


def callout(body: str, kind: str = "key", title: str = "Key point") -> dict:
    """A pulled-out takeaway.

    Long technical prose buries its own conclusions. A callout marks the
    sentence a reader should leave with, so skimming still yields the
    argument and not just the topic.
    """
    return {"type": "callout", "kind": kind, "title": title, "body": body}


def faq(items: list[tuple[str, str]]) -> dict:
    return {"type": "faq", "title": "Frequently asked questions", "items": items}


def refs(items: list[tuple[str, str]]) -> dict:
    return {"type": "refs", "title": "References & further reading", "items": items}


TOPICS: dict[str, dict] = {
    "presentation-attack-detection": {
        "title": "Presentation Attack Detection (PAD)",
        "tagline": "The security gate that runs before biometric matching.",
        "description": (
            "What Presentation Attack Detection is, where it sits in a biometric pipeline, "
            "how APCER, BPCER and EER are defined, and why the operating threshold is calibrated rather than assumed."
        ),
        "icon": "shield",
        "sections": [
            section(
                "What PAD actually is",
                "<p>A <strong>presentation attack</strong> is any attempt to defeat a biometric system by presenting "
                "a fake artefact to the sensor - a printed photo, a screen replay, a moulded finger. "
                "<strong>Presentation Attack Detection</strong> is the countermeasure: a classifier that decides whether "
                "the thing in front of the sensor is a real, live human trait or an artefact.</p>"
                "<p>Crucially, PAD is not identity verification. It answers <em>&ldquo;is this real?&rdquo;</em>, never "
                "<em>&ldquo;who is this?&rdquo;</em>. Those are separate stages, and PAD runs first.</p>",
            ),
            callout(
                "A matcher asks <em>whose</em> fingerprint this is. PAD asks whether it is a fingerprint at all. A system with only the first question will happily authenticate a photograph of the right person.",
                kind="key",
                title="The core asymmetry",
            ),
            diagram(
                "Where PAD sits",
                DIAGRAM_PIPELINE,
                "Rejecting an artefact early means the matching stage only ever sees plausible real captures.",
            ),
            section(
                "Why matching alone is not enough",
                "<p>A fingerprint matcher compares ridge patterns. It has no concept of liveness, so a sufficiently "
                "good <em>copy</em> of a fingerprint matches just as well as the finger it came from. Without a "
                "liveness gate, anyone holding a printed photo of someone's fingerprint can authenticate as them. "
                "The matcher isn't broken - it's answering a different question.</p>",
            ),
            table(
                "The metrics that matter",
                ["Metric", "Definition", "What it costs you"],
                [
                    ["<strong>APCER</strong>", "Attack Presentation Classification Error Rate &mdash; the fraction of attacks wrongly accepted as real", "Security. Every miss is an attacker who got in."],
                    ["<strong>BPCER</strong>", "Bona-fide Presentation Classification Error Rate &mdash; the fraction of genuine users wrongly rejected", "Usability. Every miss is a real user told to try again."],
                    ["<strong>EER</strong>", "Equal Error Rate &mdash; the point where APCER and BPCER cross", "A single summary number for comparing systems."],
                    ["<strong>AUC</strong>", "Area under the ROC curve", "Threshold-independent separability."],
                ],
                "APCER and BPCER trade off against each other. You cannot minimise both at once.",
            ),
            section(
                "Why the threshold is fixed on BPCER, not APCER",
                "<p>This is the design decision most often got backwards. APCER and BPCER move in opposite directions as "
                "you slide the threshold, so you must pin one and report the other.</p>"
                "<p>This project pins <strong>BPCER &le; 3%</strong> - an explicit statement that at most 3% of genuine "
                "users will be asked to retry - and then reports the APCER that policy buys. Pinning APCER instead would "
                "mean choosing a security level and letting user friction float, which is far harder to reason about in "
                "product terms and impossible to promise a user.</p>"
                "<p>The threshold is swept from 0.00 to 1.00 on a <em>held-out validation split</em>, never on the test "
                "split. Calibrating on test data leaks it and inflates every number you then report.</p>",
            ),
            diagram(
                "Calibrating the operating point",
                DIAGRAM_THRESHOLD,
                "Real score distributions overlap. The threshold decides how that overlap is split between the two error types.",
            ),
            cards(
                "Common failure modes",
                [
                    ("Defaulting to 0.5", "A softmax output of 0.5 is not a calibrated decision boundary. It's an artefact of the loss function, and using it means never having chosen an operating point at all."),
                    ("Calibrating on test data", "Produces beautiful numbers that don't survive contact with real inputs."),
                    ("Reporting a single aggregate APCER", "Hides that the model may be excellent at one attack type and blind to another."),
                    ("Ignoring confidence intervals", "On a small test set, a point estimate of APCER carries far more uncertainty than one decimal place suggests."),
                ],
            ),
            faq([
                ("Is PAD the same as liveness detection?", "In practice the terms are used interchangeably. PAD is the more precise standards term (ISO/IEC 30107) because it covers artefacts that aren't strictly about 'liveness' at all."),
                ("Can PAD be defeated?", "Yes. PAD raises cost, it doesn't provide certainty. A model trained on printed and screen attacks has no knowledge of a well-made 3D mould."),
                ("Does PAD need a special sensor?", "No. Hardware PAD (thermal, capacitive, pulse) exists and is strong, but software PAD like this project's works on a plain camera image."),
            ]),
            refs([
                ("ISO/IEC 30107-3 &mdash; Biometric presentation attack detection, Part 3: Testing and reporting", "https://www.iso.org/standard/79520.html"),
                ("NIST &mdash; Presentation Attack Detection resources", "https://www.nist.gov/programs-projects/presentation-attack-detection"),
                ("LivDet &mdash; Liveness Detection Competition series", "https://livdet.org/"),
            ]),
        ],
    },
    "fingerprint-liveness": {
        "title": "Fingerprint Liveness Detection",
        "tagline": "Telling a living fingertip from a convincing copy of one.",
        "description": (
            "How fingerprint liveness detection works, the visual cues a model learns, contact versus contactless "
            "capture, and the limits of a small self-collected dataset."
        ),
        "icon": "fingerprint",
        "sections": [
            section(
                "The core problem",
                "<p>Fingerprints are not secret. They're left on every surface you touch, they appear in photographs, "
                "and they can be lifted, printed, moulded or displayed. Any biometric system that treats a fingerprint "
                "<em>image</em> as proof of a fingerprint's <em>owner being present</em> is making an unwarranted leap.</p>"
                "<p>Fingerprint liveness detection closes that gap by asking whether the ridge pattern in front of the "
                "camera belongs to living tissue right now.</p>",
            ),
            callout(
                "Every hand-written liveness rule is a single cue an attacker can target. A texture model has to be defeated on many correlated cues at once, which is a materially harder problem than beating any one threshold.",
                kind="key",
                title="Why texture, not rules",
            ),
            diagram("The cues a model learns", DIAGRAM_LIVENESS_CUES,
                    "Liveness is not one signal. A replica usually fails several of these at once, which is why a texture model generalises better than any single hand-written rule."),
            cards(
                "What the model actually learns",
                [
                    ("Ridge continuity & depth", "Real skin has three-dimensional ridge structure that scatters light unevenly. A flat reproduction does not."),
                    ("Print artefacts", "Halftone dot patterns, ink bleed, and paper fibre texture that never appear on skin."),
                    ("Screen artefacts", "Moir&eacute; interference, pixel grid structure, backlight uniformity and specular glare."),
                    ("Perspiration & elasticity", "Subtle moisture and deformation cues present in live tissue, absent in a static artefact."),
                ],
            ),
            table(
                "Contact vs contactless capture",
                ["", "Contact scanner", "Contactless (camera)"],
                [
                    ["Image source", "Direct sensor contact (optical, capacitive, ultrasonic)", "Standard camera at a distance"],
                    ["Consistency", "Highly controlled and repeatable", "Varies with lighting, angle, distance, background"],
                    ["Extra PAD signals", "Capacitance, temperature, pulse available", "Visual texture cues only"],
                    ["Attack surface", "Moulds, gelatin, latex overlays", "Printed photos, screen replays, moulds"],
                    ["Used by this project", "No", "<strong>Yes</strong> &mdash; phone/webcam capture"],
                ],
                "This project targets the contactless case, which has fewer signals available and is correspondingly harder.",
            ),
            section(
                "How this project approaches it",
                "<p>A MobileNetV3-Small backbone, ImageNet-pretrained and fully fine-tuned (not a frozen-feature linear "
                "probe), classifies 224&times;224 RGB captures into LIVE and SPOOF. Augmentation is deliberately "
                "constrained: rotation, mild brightness/contrast jitter, flips, small crops and light sensor noise - "
                "but nothing that would destroy the very texture cues the model needs. Heavy blur or grayscale "
                "conversion would erase print dots and screen moir&eacute; along with the noise.</p>",
            ),
            cards(
                "Known limitations, stated plainly",
                [
                    ("Two attack types only", "Printed photo and screen replay. A 3D mould or latex overlay is out of scope and untested."),
                    ("Few subjects", "A single- or few-subject dataset makes no claim of demographic or cross-subject generalisation."),
                    ("Small test split", "At assessment scale, APCER and BPCER carry wide confidence intervals - which is why this project reports bootstrap CIs rather than bare point estimates."),
                    ("Not production-validated", "Demonstrative of methodology, not a certified biometric component."),
                ],
            ),
            faq([
                ("Why MobileNetV3-Small?", "It's a strong accuracy-per-FLOP trade-off designed for mobile inference, keeping CPU-only latency well under the 500ms budget while remaining accurate enough for a texture-discrimination task."),
                ("Would a bigger model do better?", "Probably marginally, on a dataset this size the bottleneck is data, not capacity. More real, more varied images would help far more than a larger backbone."),
                ("Can it run on-device?", "Yes. The model is a few megabytes and runs comfortably on CPU - that's why this backbone was chosen."),
            ]),
            refs([
                ("Howard et al., 'Searching for MobileNetV3' (ICCV 2019)", "https://arxiv.org/abs/1905.02244"),
                ("ISO/IEC 30107-1 &mdash; PAD framework", "https://www.iso.org/standard/53227.html"),
            ]),
        ],
    },
    "live-detection": {
        "title": "Live Detection",
        "tagline": "Confirming a real, present fingertip - with a calibrated decision, not a guess.",
        "description": (
            "How a single capture becomes a LIVE or SPOOF verdict: preprocessing, scoring, the calibrated threshold, "
            "and the confidence and latency reported alongside it."
        ),
        "icon": "pulse",
        "sections": [
            section(
                "From capture to verdict",
                "<p>Every prediction in this system - CLI, webcam demo, web upload, phone capture - runs through the "
                "same code path. There is exactly one implementation of &ldquo;how an image becomes a decision&rdquo;, "
                "so no entry point can drift from another.</p>",
            ),
            callout(
                "The model returns a confident number for a blurred, dark, or badly framed image just as readily as for a good one. Rejecting bad frames before scoring is part of the detector, not a nicety on top of it.",
                kind="warn",
                title="A score is only as good as the frame",
            ),
            diagram("Quality gate before scoring", DIAGRAM_CAPTURE_LOOP,
                    "Scoring a blurred or badly lit frame produces a confident number from bad evidence. Rejecting the frame and asking for another is the honest response."),
            steps(
                "The inference path",
                [
                    ("Capture", "An image arrives from a camera, an upload, or a bundled sample. Nothing is stored."),
                    ("Preprocess", "Convert to RGB, resize to 224&times;224 bilinear, scale to [0,1], normalise with ImageNet statistics. Identical at train, validation, test and inference time - no augmentation ever runs here."),
                    ("Score", "A forward pass produces logits; softmax yields <code>s = P(LIVE)</code> in [0, 1]."),
                    ("Decide", "LIVE if <code>s &ge; threshold</code>, else SPOOF - using the threshold calibrated on validation data, never a hardcoded 0.5."),
                    ("Report", "Verdict, confidence, raw score and measured latency are returned together, so the decision is auditable rather than opaque."),
                ],
            ),
            section(
                "Confidence is not the same as the score",
                "<p>The raw score <code>s</code> is always <code>P(LIVE)</code>. Confidence is reported relative to the "
                "<em>decision that was made</em>: <code>s</code> when the verdict is LIVE, and <code>1 - s</code> when "
                "it's SPOOF. A SPOOF verdict at <code>s = 0.02</code> is a 98%-confident rejection, not a 2%-confident "
                "anything. Conflating the two makes rejections look far weaker than they are.</p>",
            ),
            section(
                "Refusing to guess",
                "<p>If no calibrated threshold exists yet, inference does not fall back to 0.5 - it raises an error and "
                "refuses to produce a verdict. An uncalibrated decision is not a weak decision, it's a meaningless one, "
                "and silently emitting it would be worse than returning nothing.</p>"
                "<p>The web layer surfaces this as an honest <em>&ldquo;model not ready&rdquo;</em> state rather than "
                "serving predictions that look authoritative and aren't.</p>",
            ),
            table(
                "What a result contains",
                ["Field", "Meaning"],
                [
                    ["<code>prediction</code>", "LIVE or SPOOF"],
                    ["<code>score</code>", "<code>P(LIVE)</code>, in [0, 1] - the raw model output"],
                    ["<code>confidence</code>", "Confidence in the verdict actually returned"],
                    ["<code>inference_time_ms</code>", "Measured preprocessing + forward pass, excluding model load"],
                ],
            ),
            faq([
                ("Why is the first prediction slower?", "Importing PyTorch and loading the checkpoint is a one-time ~20-40s cost. The app now warms the model on a background thread at startup, so the site is usable immediately and only an unlucky first request waits."),
                ("Is the captured image stored?", "No. Predictions keep only metadata - verdict, score, latency. The image itself is never written to disk or database."),
                ("What latency should I expect?", "Well under the 500ms CPU budget on typical hardware once the model is warm."),
            ]),
            refs([
                ("ISO/IEC 30107-1 &mdash; PAD framework and vocabulary", "https://www.iso.org/standard/53227.html"),
                ("LivDet &mdash; Liveness Detection Competition series and datasets", "https://livdet.org/"),
                ("Marcel et al. &mdash; Handbook of Biometric Anti-Spoofing", "https://link.springer.com/book/10.1007/978-3-319-92627-8"),
            ]),
        ],
    },
    "print-attack": {
        "title": "Print Attack Detection",
        "tagline": "Catching a fingerprint printed on paper and re-photographed.",
        "description": (
            "How printed-photo presentation attacks work, what visual artefacts give them away, how to reproduce them "
            "for testing, and their real-world limitations."
        ),
        "icon": "printer",
        "sections": [
            section(
                "The attack",
                "<p>The cheapest credible presentation attack. An attacker obtains a fingerprint image - from a "
                "photograph, a lifted latent print, or a leaked database - prints it, and holds the print in front of "
                "the sensor. No specialist equipment, no materials science, just a printer.</p>",
            ),
            callout(
                "A printed attack needs a printer and a photograph. That low bar is exactly why it is the most common attack - and its halftone dot structure is also the most visually distinctive artefact of the three.",
                kind="key",
                title="Cheap to mount, cheap to detect",
            ),
            diagram("Attack chain", DIAGRAM_PRINT_ATTACK),
            cards(
                "What gives it away",
                [
                    ("Halftone dots", "Printers reproduce continuous tone as discrete dot patterns. At capture resolution these form a regular texture skin never has."),
                    ("Absolute flatness", "Paper has no ridge depth. Lighting falls evenly across it instead of catching raised ridges."),
                    ("Paper fibre & sheen", "Substrate texture and specular reflection differ sharply from skin's subsurface scattering."),
                    ("Edges & context", "Paper borders, hand-held creases and shadows frequently intrude into the frame."),
                    ("Colour gamut", "Printed ink cannot reproduce the exact spectral response of skin under the same illumination."),
                ],
            ),
            steps(
                "Reproducing it for testing",
                [
                    ("Select source images", "Take a handful of your own sharpest live captures."),
                    ("Print at high quality", "Plain A4 on a standard printer is representative of the realistic threat."),
                    ("Re-photograph", "Capture the print from several angles, distances and lighting conditions."),
                    ("Keep the artefacts", "Do not eliminate glare or paper edges - they're genuine attack cues the model must learn to use."),
                    ("Name correctly", "Files must be prefixed <code>spoof_print_</code> so the pipeline can stratify by attack sub-type."),
                ],
            ),
            table(
                "Print attack vs screen replay",
                ["", "Print attack", "Screen replay"],
                [
                    ["Cost", "Very low (a printer)", "Very low (any phone)"],
                    ["Primary artefacts", "Halftone dots, paper fibre", "Moir&eacute;, pixel grid, backlight"],
                    ["Illumination", "Reflective - lit externally", "Emissive - lights itself"],
                    ["Ease of detection", "Generally easier", "Often harder"],
                    ["Colour fidelity", "Limited by ink gamut", "Often closer to the original"],
                ],
            ),
            section(
                "Where it still succeeds",
                "<p>Print attacks defeat systems that verify ridge geometry alone. High-resolution printing on "
                "skin-toned or textured media narrows the artefact gap considerably, and a model trained only on "
                "low-quality prints may not generalise to good ones. Detection strength depends heavily on how "
                "representative the training attacks were.</p>",
            ),
            faq([
                ("Does a better printer defeat this?", "It narrows the gap. Halftone structure and flatness remain, but at high DPI on quality media the cues get subtler - which is why varied, realistic attack samples matter in training."),
                ("Why keep glare in training images?", "Glare is a real property of the attack. Removing it would train the model on an artificially clean version of a threat that doesn't occur in the wild."),
            ]),
            refs([
                ("Marcel et al., <em>Handbook of Biometric Anti-Spoofing</em>", "https://link.springer.com/book/10.1007/978-3-319-92627-8"),
                ("LivDet &mdash; fingerprint liveness competition datasets and results", "https://livdet.org/"),
            ]),
        ],
    },
    "replay-attack": {
        "title": "Replay Attack Detection",
        "tagline": "Catching a fingerprint displayed on a screen and re-captured.",
        "description": (
            "How screen-replay presentation attacks work, the moiré and backlight artefacts that expose them, and "
            "why they are often harder to detect than printed attacks."
        ),
        "icon": "monitor",
        "sections": [
            section(
                "The attack",
                "<p>Instead of printing, the attacker displays the fingerprint image on a phone, tablet or monitor and "
                "photographs the screen. It requires no consumables, can be adjusted instantly for brightness and "
                "scale, and every attacker already owns the hardware.</p>",
            ),
            callout(
                "A display cannot show a fingerprint without also showing its own pixel grid, backlight uniformity and specular glare. The attack carries its own evidence.",
                kind="key",
                title="The screen betrays itself",
            ),
            diagram("Attack chain", DIAGRAM_REPLAY_ATTACK),
            cards(
                "What gives it away",
                [
                    ("Moir&eacute; interference", "The camera's sensor grid beating against the display's pixel grid produces characteristic banding that exists in no natural image."),
                    ("Pixel structure", "At close range the RGB subpixel layout becomes visible as regular high-frequency texture."),
                    ("Emissive lighting", "A screen produces its own light. Its illumination profile and colour temperature differ from a surface lit externally."),
                    ("Specular glare", "Glass reflects the surrounding environment, often revealing the room - or the attacker."),
                    ("Bezels & refresh banding", "Device edges and rolling-shutter interaction with the refresh rate frequently intrude."),
                ],
            ),
            section(
                "Why replay is often harder than print",
                "<p>A screen reproduces colour and contrast far more faithfully than ink, so the gross appearance is "
                "closer to a genuine capture. Moir&eacute; - the strongest single cue - is also <em>fragile</em>: it "
                "depends on the angle, distance and resolution relationship between camera and display, so an attacker "
                "who adjusts position can weaken or eliminate it. A model that leans too heavily on moir&eacute; "
                "generalises poorly.</p>",
            ),
            steps(
                "Reproducing it for testing",
                [
                    ("Display the source", "Show a live capture full-screen on a phone, tablet or monitor."),
                    ("Vary brightness", "Different backlight levels change the artefact profile considerably."),
                    ("Vary angle and distance", "This is what modulates moir&eacute; strength - capture the full range, not just the worst case."),
                    ("Include some glare", "Reflections are a genuine cue, not a flaw in your sample."),
                    ("Name correctly", "Prefix files <code>spoof_screen_</code> so attack sub-types stay stratified across splits."),
                ],
            ),
            section(
                "Why both attack types must be in every split",
                "<p>A single aggregate APCER can hide a model that catches every printed attack and misses every "
                "screen replay. This project stratifies the train/validation/test split by attack sub-type as well as "
                "by class, so no split can accidentally end up all-print or all-screen, and reports APCER broken down "
                "per attack type alongside the aggregate.</p>",
            ),
            faq([
                ("Would a higher-resolution screen defeat detection?", "It reduces visible pixel structure, but emissive lighting and glare cues persist. No single cue carries the decision."),
                ("Does an anti-glare display help the attacker?", "It suppresses one cue while leaving the others. Detection degrades gracefully rather than failing outright."),
            ]),
            refs([
                ("ISO/IEC 30107-3 &mdash; PAD testing and reporting", "https://www.iso.org/standard/79520.html"),
                ("Marcel et al., <em>Handbook of Biometric Anti-Spoofing</em>", "https://link.springer.com/book/10.1007/978-3-319-92627-8"),
            ]),
        ],
    },
    "security": {
        "title": "Security Benefits",
        "tagline": "What a liveness gate actually buys you - and what it doesn't.",
        "description": (
            "The threat model PAD addresses, its position in defence in depth, the privacy posture of this "
            "implementation, and an honest account of residual risk."
        ),
        "icon": "lock",
        "sections": [
            section(
                "The threat model",
                "<p>PAD addresses one specific attacker: someone who has obtained a copy of a legitimate user's "
                "fingerprint and presents that copy to the sensor. That attacker is realistic - fingerprints are "
                "left on everything and appear in ordinary photographs - and matching alone offers no defence at all "
                "against them.</p>"
                "<p>PAD does <em>not</em> address stolen templates, compromised endpoints, replayed network traffic, or "
                "coerced genuine users. Those need different controls.</p>",
            ),
            callout(
                "Passing a liveness check proves a real finger was present. It does not prove whose finger, and it does not authorise anything. Treating a PAD verdict as an authentication decision is the most common design error in this space.",
                kind="warn",
                title="PAD is not authentication",
            ),
            diagram("PAD is one layer, not the whole defence", DIAGRAM_DEFENCE_LAYERS,
                    "PAD answers \u201cis this a real finger?\u201d It does not answer \u201cis this the right person?\u201d or \u201cshould this transaction proceed?\u201d Treating it as a complete defence is a design error."),
            cards(
                "What it adds",
                [
                    ("Raises attack cost", "A photograph is no longer sufficient. The attacker needs an artefact that survives texture analysis."),
                    ("Fails closed", "An uncertain sample is rejected, not waved through. The default is safety."),
                    ("Auditable decisions", "Every verdict carries a score, a threshold and a latency - so a decision can be reviewed rather than trusted blindly."),
                    ("Calibrated, stated policy", "BPCER &le; 3% is an explicit, defensible commitment, not an emergent property of a default."),
                ],
            ),
            table(
                "Defence in depth",
                ["Layer", "Answers", "Defeated by"],
                [
                    ["Liveness (PAD)", "Is this real?", "A sufficiently good artefact"],
                    ["Matching", "Is this the right person?", "A copy of the right person's trait"],
                    ["Possession factor", "Do they hold the enrolled device?", "Device theft"],
                    ["Knowledge factor", "Do they know the secret?", "Phishing, shoulder-surfing"],
                    ["Behavioural signals", "Does usage look normal?", "Patient, careful attackers"],
                ],
                "No single layer is sufficient. PAD closes a gap the others structurally cannot.",
            ),
            section(
                "Privacy posture of this implementation",
                "<p>Security controls that themselves create a breach target are a poor trade. This implementation "
                "takes deliberate positions:</p>"
                "<ul>"
                "<li><strong>No captured image is ever stored.</strong> Predictions persist metadata only - verdict, "
                "score, latency.</li>"
                "<li><strong>No biometric template is ever stored.</strong> WebAuthn step-up keeps only a public key "
                "and an opaque credential id; the fingerprint or face that unlocks the device never leaves it.</li>"
                "<li><strong>Raw captures stay out of version control.</strong> The dataset directories are "
                "git-ignored, because committing biometric images to a public repository is irreversible.</li>"
                "<li><strong>Audit logs hash the client IP</strong> and expire automatically after 90 days.</li>"
                "</ul>",
            ),
            section(
                "Residual risk, stated honestly",
                "<p>This model was trained on two attack types from a small, few-subject dataset. It has no knowledge "
                "of 3D moulds, gelatin or latex overlays, and makes no claim of cross-demographic generalisation. It "
                "raises the cost of the attacks it has seen; it does not make the system unspoofable, and should not "
                "be described as if it did.</p>",
            ),
            faq([
                ("Can PAD replace multi-factor authentication?", "No. It strengthens the biometric factor - it doesn't turn one factor into two."),
                ("What happens on an uncertain sample?", "It's rejected. BPCER &le; 3% is the explicit budget for that inconvenience."),
                ("Is biometric data transmitted anywhere?", "No. Prediction sends an image the user chose to capture and stores none of it; WebAuthn transmits no biometric data at all."),
            ]),
            refs([
                ("OWASP Authentication Cheat Sheet", "https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html"),
                ("W3C Web Authentication (WebAuthn) Level 2", "https://www.w3.org/TR/webauthn-2/"),
                ("NIST SP 800-63B &mdash; Digital Identity Guidelines: Authentication", "https://pages.nist.gov/800-63-3/sp800-63b.html"),
            ]),
        ],
    },
    "enterprise": {
        "title": "Enterprise Applications",
        "tagline": "Where a liveness gate earns its place in production.",
        "description": (
            "Deployment patterns, integration models, operational considerations and compliance context for "
            "presentation attack detection in production systems."
        ),
        "icon": "building",
        "sections": [
            section(
                "Where PAD is deployed",
                "<p>Anywhere a biometric decision carries real consequence and the capture device isn't physically "
                "supervised. The less control you have over the capture environment, the more a liveness gate matters.</p>",
            ),
            callout(
                "APCER failures are security incidents and get attention. BPCER failures are support tickets, abandoned signups and silent churn - usually the larger bill, and the reason the threshold is calibrated on BPCER.",
                kind="key",
                title="Cost lives in the false rejects",
            ),
            diagram("Deployment topology", DIAGRAM_DEPLOYMENT,
                    "The captured image lives in memory for the duration of the request and is not written to disk, which keeps the deployment out of biometric-retention scope."),
            cards(
                "Representative use cases",
                [
                    ("Remote onboarding (KYC)", "Account opening where the user is never physically present and the capture device is entirely theirs."),
                    ("Workforce access", "High-security facility entry, where an unsupervised reader is an obvious target."),
                    ("Payment authorisation", "Step-up verification on high-value or anomalous transactions."),
                    ("Field service verification", "Confirming the right technician is physically at the site."),
                    ("Attendance integrity", "Preventing buddy-punching with a photograph of a colleague's finger."),
                    ("Regulated access", "Healthcare and government systems where audit trails are mandatory."),
                ],
            ),
            table(
                "Integration patterns",
                ["Pattern", "Where PAD runs", "Trade-off"],
                [
                    ["<strong>On-device</strong>", "Client hardware", "Best latency and privacy; hardest to update; client is untrusted"],
                    ["<strong>Server-side</strong>", "Backend service", "Centrally updatable and auditable; images must be transmitted"],
                    ["<strong>Hybrid</strong>", "Client pre-filter, server decides", "Cheap rejection of obvious fakes; server retains authority"],
                    ["<strong>Sensor-integrated</strong>", "Inside the reader", "Extra physical signals; vendor lock-in"],
                ],
                "This project implements the server-side pattern, with the same code path reused by the CLI.",
            ),
            steps(
                "Operational considerations",
                [
                    ("Set the policy first", "Decide the acceptable BPCER before measuring APCER. The threshold follows from a product decision, not the other way round."),
                    ("Monitor drift", "New devices, cameras and attack techniques shift the input distribution. A model that was accurate at launch will degrade."),
                    ("Keep a fallback", "Users legitimately fail liveness checks. A path that doesn't strand them is mandatory, not optional."),
                    ("Log decisions, not images", "Retain scores, thresholds and outcomes for audit; retaining biometric captures creates a breach target."),
                    ("Version the model", "Every decision should be attributable to a specific model version and threshold."),
                    ("Re-evaluate periodically", "Recalibrate against fresh data rather than trusting a launch-day threshold indefinitely."),
                ],
            ),
            section(
                "Compliance context",
                "<p>Biometric data is a special category under GDPR (Article 9) and is separately regulated by statutes "
                "such as Illinois' BIPA. The strongest compliance posture is architectural: <strong>not retaining "
                "biometric data at all</strong>. A system that stores only decision metadata has dramatically less "
                "regulatory surface than one warehousing captures - and nothing to lose in a breach.</p>"
                "<p>ISO/IEC 30107-3 defines the standard testing and reporting methodology; procurement processes "
                "increasingly expect APCER/BPCER reported against it.</p>",
            ),
            faq([
                ("What accuracy is needed for production?", "It depends entirely on consequence. A building door and a payment authorisation warrant very different operating points - which is why the threshold is a configurable policy, not a constant."),
                ("How often should the model be retrained?", "Whenever the input distribution shifts - new capture hardware, a new attack technique, or a new user population. Monitoring tells you; a calendar doesn't."),
                ("Is this project production-ready?", "It's a complete, working methodology demonstration built to production engineering standards. It is not a certified biometric component and shouldn't be deployed as one."),
            ]),
            refs([
                ("ISO/IEC 30107-3 &mdash; PAD testing and reporting", "https://www.iso.org/standard/79520.html"),
                ("GDPR Article 9 &mdash; Processing of special categories of personal data", "https://gdpr-info.eu/art-9-gdpr/"),
                ("NIST SP 800-63B &mdash; Digital Identity Guidelines", "https://pages.nist.gov/800-63-3/sp800-63b.html"),
            ]),
        ],
    },
    "dataset-research": {
        "title": "Dataset & Research",
        "tagline": "How the data was collected, split, and verified - and why that matters more than the model.",
        "description": (
            "Dataset composition, stratified splitting, the automated verification gate, and the research context "
            "behind this project's methodology."
        ),
        "icon": "database",
        "sections": [
            section(
                "Data quality dominates model choice",
                "<p>At this scale, the dataset determines the result far more than the architecture does. A larger "
                "backbone trained on unrepresentative images will underperform a small one trained on varied, honest "
                "captures. That's why most of this project's engineering effort went into collection tooling and "
                "verification rather than model search.</p>",
            ),
            callout(
                "Calibrating on test data produces a number that describes the data you already have rather than the users you don't. Validation calibrates; test is read once, at the end.",
                kind="warn",
                title="The threshold must never see the test set",
            ),
            diagram("Stratified split by class and attack type", DIAGRAM_SPLIT,
                    "Splitting on the class alone can leave a whole attack sub-type out of validation, so the threshold gets calibrated against an attack the model never had to face."),
            table(
                "Dataset composition",
                ["Class", "Target", "Description"],
                [
                    ["<strong>LIVE</strong>", "40", "Real fingertip captures, varied in angle, lighting, distance and background"],
                    ["<strong>SPOOF &mdash; print</strong>", "20", "A live capture printed on paper, then re-photographed"],
                    ["<strong>SPOOF &mdash; screen</strong>", "20", "A live capture displayed on a screen, then re-photographed"],
                ],
                "30 per class is the assignment floor; 40 is this project's target so the 15% test split isn't vanishingly small.",
            ),
            section(
                "Stratified splitting, and why it's not optional",
                "<p>The split is 70% train / 15% validation / 15% test, stratified by class <em>and</em> by attack "
                "sub-type. With ~80 images, an unlucky random split could place every screen-replay sample in training "
                "and none in test - and the reported APCER would then say nothing whatsoever about screen attacks "
                "while looking perfectly respectable.</p>"
                "<p>The split is computed once with a fixed seed and persisted to a manifest, so re-running training "
                "or recalibrating a threshold never quietly reshuffles which images count as test data.</p>",
            ),
            steps(
                "The verification gate",
                [
                    ("Structure & naming", "Directory layout and filename prefixes are checked against the exact rules the training pipeline enforces - reused, not reimplemented, so they cannot drift."),
                    ("Counts & balance", "Per-class and per-attack-type counts against both the floor and the target."),
                    ("Blur", "Laplacian variance flags soft captures for human review."),
                    ("Near-duplicates", "Perceptual hashing catches images that would inflate apparent dataset size without adding information."),
                    ("Resolution & integrity", "Sub-224px sources and unreadable files are surfaced before training, not during it."),
                    ("Contamination", "Any leftover placeholder-named file is a hard failure, so a partially-cleaned directory cannot silently pass."),
                ],
            ),
            section(
                "Evaluation methodology",
                "<p>The threshold is calibrated on the validation split only, then applied unchanged to the held-out "
                "test split exactly once. Reported alongside APCER, BPCER and EER: AUC, a per-attack-type APCER "
                "breakdown, mean CPU latency, and <strong>bootstrap 95% confidence intervals</strong> - because at this "
                "sample size a bare point estimate implies precision the data cannot support.</p>",
            ),
            cards(
                "Data integrity commitments",
                [
                    ("No synthetic images", "No generated, downloaded or AI-produced fingerprints are used as training or evaluation data. Ever."),
                    ("No unlicensed datasets", "The sample gallery ships empty rather than redistribute images without clear rights."),
                    ("Placeholder results are labelled", "Metrics from placeholder data were explicitly marked as meaningless rather than quietly reported."),
                    ("Raw captures stay private", "Dataset directories are git-ignored; biometric images never enter version control."),
                ],
            ),
            faq([
                ("Why not use a public fingerprint dataset?", "Most are access-gated or licensed in ways that don't permit redistribution, and the assignment explicitly disallows agreement-gated sets. Self-collection also matches the contactless attack scenario being modelled."),
                ("Is 80 images enough?", "For demonstrating methodology, yes. For a production claim, no - and this project states that rather than implying otherwise."),
                ("Why report confidence intervals?", "Because with ~6 test images per class, a single APCER figure is far less precise than one decimal place suggests."),
            ]),
            refs([
                ("LivDet &mdash; Liveness Detection Competition series", "https://livdet.org/"),
                ("ISO/IEC 30107-3 &mdash; Testing and reporting", "https://www.iso.org/standard/79520.html"),
                ("Efron & Tibshirani, <em>An Introduction to the Bootstrap</em>", "https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317"),
            ]),
        ],
    },
    "analytics": {
        "title": "Analytics",
        "tagline": "Measuring what the model does in the field, without storing what it sees.",
        "description": (
            "What the analytics layer records, how detection trends and confidence bands are derived, and the "
            "privacy boundaries that shape the schema."
        ),
        "icon": "chart",
        "sections": [
            section(
                "Why measure at all",
                "<p>A model's test-set metrics describe the day it was evaluated. Production behaviour drifts: new "
                "devices, new lighting, new attack techniques. Analytics is how you notice a spoof rate climbing or a "
                "confidence distribution flattening <em>before</em> it becomes an incident.</p>",
            ),
            callout(
                "APCER and BPCER describe a single chosen operating point; EER and AUC describe the model across all of them. Quoting one without the other hides exactly the trade-off a reader needs to judge.",
                kind="key",
                title="One number is never the answer",
            ),
            diagram("Where each metric comes from", DIAGRAM_METRIC_FLOW,
                    "APCER and BPCER describe one chosen operating point. EER and AUC describe the model across all of them - they answer different questions and neither replaces the other."),
            table(
                "What is recorded per detection",
                ["Field", "Purpose"],
                [
                    ["<code>prediction</code>", "The verdict, for rate tracking"],
                    ["<code>score</code> / <code>confidence</code>", "Distribution monitoring and drift detection"],
                    ["<code>threshold</code>", "Which operating point produced this decision"],
                    ["<code>latency_ms</code>", "Performance regression tracking"],
                    ["<code>source</code>", "Upload, webcam, sample or phone"],
                    ["<code>model_backbone</code> / <code>model_version</code>", "Attribution - which model made this call"],
                    ["<code>created_at</code>", "Time bucketing for trends"],
                ],
                "Note what is absent: the image. There is no field for it, by design.",
            ),
            section(
                "The privacy boundary",
                "<p>The detection schema has no field capable of holding image data, and a test asserts that - so the "
                "guarantee is structural rather than a convention someone could quietly break later. Analytics answers "
                "<em>&ldquo;how is the model behaving?&rdquo;</em>, never <em>&ldquo;what did this person's finger look "
                "like?&rdquo;</em></p>",
            ),
            cards(
                "What the dashboard shows",
                [
                    ("Detection trend", "Daily volume with the rejected (SPOOF) line overlaid, so a rising attack rate is visible at a glance."),
                    ("Verdict split", "Accepted versus rejected across the selected window."),
                    ("Confidence bands", "How decisive the model has been - a flattening distribution signals drift."),
                    ("Latency", "Mean inference time, to catch performance regressions."),
                    ("Recent activity", "The newest verdicts with score, confidence and latency."),
                ],
            ),
            section(
                "Demo data is labelled as demo data",
                "<p>Without a database configured, every analytics endpoint returns clearly-flagged illustrative data "
                "and the dashboard shows a persistent banner saying so. This is deliberate. The same discipline applied "
                "when placeholder-trained metrics were explicitly marked meaningless: a dashboard that presents "
                "invented traffic as measured traffic is worse than one showing nothing at all.</p>"
                "<p>The attack-type breakdown stays flagged as illustrative <em>even with a live database</em>, because "
                "the model outputs LIVE/SPOOF - not which spoof. Deriving a print-versus-screen split from that would "
                "be fabrication; it needs a labelled feedback loop first.</p>",
            ),
            faq([
                ("Is anything recorded when signed out?", "Detection metadata is recorded anonymously - no user id. With no database configured, nothing is persisted at all."),
                ("Can I export the data?", "Yes, the dashboard exports the trend series as CSV."),
                ("Why are aggregates pre-computed?", "Daily rollups keep the dashboard responsive without scanning the full detection history on every load."),
            ]),
            refs([
                ("ISO/IEC 30107-3 &mdash; the source of the APCER and BPCER definitions used here", "https://www.iso.org/standard/79520.html"),
                ("NIST FRVT / PAD reporting guidance on operating points", "https://www.nist.gov/programs-projects/presentation-attack-detection"),
                ("Fawcett (2006) &mdash; An introduction to ROC analysis", "https://doi.org/10.1016/j.patrec.2005.10.010"),
            ]),
        ],
    },
}


ICONS = {
    "shield": '<path d="M12 3l7 3v6c0 4.4-3 8.3-7 9.3-4-1-7-4.9-7-9.3V6l7-3Z"/><path d="M9 12l2 2 4-4"/>',
    "fingerprint": '<path d="M12 5c-3.9 0-7 3.1-7 7"/><path d="M12 9c-1.7 0-3 1.3-3 3"/><path d="M19 12c0-3.9-3.1-7-7-7"/><path d="M12 13v6"/><circle cx="12" cy="12" r="1"/>',
    "pulse": '<path d="M3 12h4l3 8 4-16 3 8h4"/>',
    "printer": '<path d="M6 9V3h12v6M6 18H4a1 1 0 0 1-1-1v-5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v5a1 1 0 0 1-1 1h-2M6 14h12v7H6v-7Z"/>',
    "monitor": '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8M12 17v4"/>',
    "lock": '<rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>',
    "building": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M9 8h2M13 8h2M9 12h2M13 12h2M9 16h6"/>',
    "database": '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
}


def icon_svg(name: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{ICONS.get(name, ICONS["shield"])}</svg>'
    )


def render_section(block: dict) -> str:
    kind = block["type"]
    title = block.get("title", "")

    if kind == "prose":
        return f'<section class="learn-section"><h2>{title}</h2>{block["body"]}</section>'

    if kind == "diagram":
        caption = f'<p class="diagram-caption">{block["caption"]}</p>' if block.get("caption") else ""
        return (
            f'<section class="learn-section"><h2>{title}</h2>'
            f'<div class="diagram-wrap">{block["svg"]}</div>{caption}</section>'
        )

    if kind == "cards":
        items = "".join(
            f'<div class="learn-card"><h3>{name}</h3><p>{body}</p></div>' for name, body in block["items"]
        )
        return f'<section class="learn-section"><h2>{title}</h2><div class="learn-card-grid">{items}</div></section>'

    if kind == "steps":
        items = "".join(
            f'<li><span class="step-index" aria-hidden="true">{i + 1}</span>'
            f'<div><h3>{name}</h3><p>{body}</p></div></li>'
            for i, (name, body) in enumerate(block["items"])
        )
        return f'<section class="learn-section"><h2>{title}</h2><ol class="step-list">{items}</ol></section>'

    if kind == "table":
        head = "".join(f"<th>{h}</th>" for h in block["headers"])
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in block["rows"])
        caption = f'<p class="hint hint--spaced">{block["caption"]}</p>' if block.get("caption") else ""
        return (
            f'<section class="learn-section"><h2>{title}</h2>'
            f'<div class="table-scroll"><table class="data-table data-table--compare">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{caption}</section>"
        )

    if kind == "callout":
        return (
            f'<aside class="learn-callout learn-callout--{block["kind"]}">'
            f'<p class="learn-callout-title">{block["title"]}</p>'
            f'<p>{block["body"]}</p></aside>'
        )

    if kind == "faq":
        items = "".join(
            f"<details class=\"faq-item\"><summary>{q}</summary><p>{a}</p></details>" for q, a in block["items"]
        )
        return f'<section class="learn-section"><h2>{title}</h2><div class="faq-list">{items}</div></section>'

    if kind == "refs":
        items = "".join(
            f'<li><a href="{url}" target="_blank" rel="noopener noreferrer">{label} &#8599;</a></li>'
            for label, url in block["items"]
        )
        return f'<section class="learn-section"><h2>{title}</h2><ul class="ref-list">{items}</ul></section>'

    raise ValueError(f"Unknown block type: {kind}")


def structured_data(slug: str, topic: dict) -> str:
    """Schema.org TechArticle + FAQPage, so search engines can surface the FAQ answers directly."""
    graph: list[dict] = [
        {
            "@type": "TechArticle",
            "headline": topic["title"],
            "description": topic["description"],
            "articleSection": "Knowledge Center",
            "url": f"/learn/{slug}.html",
            "isPartOf": {"@type": "WebSite", "name": SITE_NAME},
        }
    ]

    faq_block = next((b for b in topic["sections"] if b["type"] == "faq"), None)
    if faq_block:
        graph.append(
            {
                "@type": "FAQPage",
                "mainEntity": [
                    {
                        "@type": "Question",
                        "name": _strip_tags(q),
                        "acceptedAnswer": {"@type": "Answer", "text": _strip_tags(a)},
                    }
                    for q, a in faq_block["items"]
                ],
            }
        )

    return json.dumps({"@context": "https://schema.org", "@graph": graph}, indent=2)


def _strip_tags(value: str) -> str:
    import re

    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()


def related_links(current: str) -> str:
    items = "".join(
        f'<a class="related-card" href="/learn/{slug}.html">'
        f'<span class="related-icon">{icon_svg(topic["icon"])}</span>'
        f'<span><strong>{topic["title"]}</strong><span class="related-tagline">{topic["tagline"]}</span></span></a>'
        for slug, topic in TOPICS.items()
        if slug != current
    )
    return f'<section class="learn-section"><h2>Continue reading</h2><div class="related-grid">{items}</div></section>'


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title} &mdash; {site}</title>
  <meta name="description" content="{description}" />
  <link rel="canonical" href="{canonical}" />
  <meta name="robots" content="index, follow" />

  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="{site}" />
  <meta property="og:title" content="{title} &mdash; {site}" />
  <meta property="og:description" content="{description}" />
  <meta property="og:url" content="{canonical}" />

  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{title} &mdash; {site}" />
  <meta name="twitter:description" content="{description}" />

  <link rel="icon" type="image/svg+xml" href="{favicon}" />
  <link rel="stylesheet" href="/styles.css" />
  <script type="application/ld+json">
{structured}
  </script>
  <script>
    (function () {{
      try {{
        var t = localStorage.getItem("pad-theme");
        if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
      }} catch (e) {{}}
    }})();
  </script>
</head>
<body>
  <div id="navbar-root"></div>

  <header class="hero hero--compact">
    <div class="hero-inner">
      <span class="learn-hero-icon">{icon}</span>
      <p class="learn-eyebrow">Knowledge Center</p>
      <h1 class="hero-title">{title}</h1>
      <p class="hero-subtitle">{tagline}</p>
    </div>
  </header>

  <main id="main-content" tabindex="-1" class="learn-main">
    <nav class="breadcrumb" aria-label="Breadcrumb">
      <a href="/index.html">Home</a> <span aria-hidden="true">/</span>
      <a href="/learn/index.html">Knowledge Center</a> <span aria-hidden="true">/</span>
      <span aria-current="page">{title}</span>
    </nav>

{body}

{related}
  </main>

  <div id="footer-root"></div>

  <script src="/api-base.js"></script>
  <script src="/partials.js"></script>
  <script src="/auth.js"></script>
  <script src="/reveal.js"></script>
</body>
</html>
"""


def build_index_page() -> str:
    cards_html = "".join(
        f'<a class="learn-index-card" href="/learn/{slug}.html">'
        f'<span class="learn-index-icon">{icon_svg(topic["icon"])}</span>'
        f'<h2>{topic["title"]}</h2><p>{topic["tagline"]}</p>'
        f'<span class="learn-index-more">Read more &#8594;</span></a>'
        for slug, topic in TOPICS.items()
    )

    structured = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "CollectionPage",
            "name": "Knowledge Center",
            "description": "Documentation on fingerprint presentation attack detection.",
            "hasPart": [
                {"@type": "TechArticle", "headline": t["title"], "url": f"/learn/{s}.html"}
                for s, t in TOPICS.items()
            ],
        },
        indent=2,
    )

    return PAGE_TEMPLATE.format(
        title="Knowledge Center",
        site=SITE_NAME,
        description="Documentation on fingerprint presentation attack detection: attack types, metrics, security implications and dataset methodology.",
        canonical="/learn/index.html",
        favicon=FAVICON,
        structured=structured,
        icon=icon_svg("shield"),
        tagline="Everything behind the model, written like documentation rather than a blog.",
        body=f'<section class="learn-section"><div class="learn-index-grid">{cards_html}</div></section>',
        related="",
    ).replace(
        '<a href="/learn/index.html">Knowledge Center</a> <span aria-hidden="true">/</span>\n      <span aria-current="page">Knowledge Center</span>',
        '<span aria-current="page">Knowledge Center</span>',
    )


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for slug, topic in TOPICS.items():
        body = "\n".join(render_section(block) for block in topic["sections"])
        page = PAGE_TEMPLATE.format(
            title=topic["title"],
            site=SITE_NAME,
            description=topic["description"],
            canonical=f"/learn/{slug}.html",
            favicon=FAVICON,
            structured=structured_data(slug, topic),
            icon=icon_svg(topic["icon"]),
            tagline=topic["tagline"],
            body=body,
            related=related_links(slug),
        )
        (OUTPUT_DIR / f"{slug}.html").write_text(page, encoding="utf-8")

    (OUTPUT_DIR / "index.html").write_text(build_index_page(), encoding="utf-8")

    print(f"Generated {len(TOPICS)} topic pages + index in {OUTPUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
