#!/usr/bin/env python
"""Generate sitemap.xml and robots.txt, and inject SEO metadata into the main pages.

Generated rather than hand-maintained for the same reason the Knowledge
Center is: a sitemap that has to be edited by hand every time a page is
added is a sitemap that goes stale immediately.

The site URL is read from SITE_URL at generation time, defaulting to a
placeholder that is obviously a placeholder - a sitemap silently full of
`example.com` URLs would be worse than no sitemap at all.

    python tools/generate_seo.py
    SITE_URL=https://your-app.vercel.app python tools/generate_seo.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

FRONTEND = Path("web/frontend")
SITE_URL = os.environ.get("SITE_URL", "https://fingerprint-liveness-detection-yhvl.onrender.com").rstrip("/")
SITE_NAME = "Fingerprint PAD"
DESCRIPTION = (
    "Presentation Attack Detection for fingerprint liveness - detects printed-photo and "
    "screen-replay spoofing before biometric matching runs."
)

# priority/changefreq are hints, not directives; kept conservative and honest.
PAGES = [
    ("/index.html", "1.0", "weekly"),
    ("/collect.html", "0.8", "monthly"),
    ("/dashboard.html", "0.8", "daily"),
    ("/about.html", "0.7", "monthly"),
    ("/learn/index.html", "0.9", "monthly"),
]

LEARN_SLUGS = [
    "presentation-attack-detection",
    "fingerprint-liveness",
    "live-detection",
    "print-attack",
    "replay-attack",
    "security",
    "enterprise",
    "dataset-research",
    "analytics",
]

# collect-mobile.html is deliberately excluded and noindex'd: it's a
# single-purpose page reached only by scanning a QR code, and is useless
# (and confusing) as a search result.
NOINDEX_PAGES = ["collect-mobile.html"]

PAGE_META = {
    "index.html": {
        "title": "Fingerprint Liveness Detection — Presentation Attack Detection",
        "description": DESCRIPTION,
        "path": "/index.html",
    },
    "collect.html": {
        "title": "Dataset Capture — Fingerprint PAD",
        "description": "Collect LIVE and SPOOF fingerprint samples using this device's camera, or hand off to a phone via QR code.",
        "path": "/collect.html",
    },
    "about.html": {
        "title": "About — Fingerprint PAD",
        "description": "Architecture, dataset strategy, training pipeline and security posture of the Fingerprint Presentation Attack Detection module.",
        "path": "/about.html",
    },
    "dashboard.html": {
        "title": "Analytics Dashboard — Fingerprint PAD",
        "description": "Detection trends, verdict split, confidence bands and recent activity for the PAD module.",
        "path": "/dashboard.html",
    },
}


def build_sitemap() -> str:
    today = dt.date.today().isoformat()
    entries = list(PAGES) + [(f"/learn/{slug}.html", "0.7", "monthly") for slug in LEARN_SLUGS]

    urls = "\n".join(
        f"  <url>\n"
        f"    <loc>{SITE_URL}{path}</loc>\n"
        f"    <lastmod>{today}</lastmod>\n"
        f"    <changefreq>{freq}</changefreq>\n"
        f"    <priority>{priority}</priority>\n"
        f"  </url>"
        for path, priority, freq in entries
    )
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}\n</urlset>\n'


def build_robots() -> str:
    return (
        "# Fingerprint PAD\n"
        "User-agent: *\n"
        "Allow: /\n"
        "\n"
        "# API responses are JSON, not content - no value in a search index.\n"
        "Disallow: /api/\n"
        "\n"
        "# Reached only by scanning a QR code; meaningless as a search result.\n"
        "Disallow: /collect-mobile.html\n"
        "\n"
        f"Sitemap: {SITE_URL}/sitemap.xml\n"
    )


def software_schema() -> str:
    return json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "SoftwareApplication",
            "name": SITE_NAME,
            "applicationCategory": "SecurityApplication",
            "description": DESCRIPTION,
            "url": SITE_URL,
            "operatingSystem": "Web",
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            "author": {"@type": "Person", "name": "P Thirumala Narasimha"},
        },
        indent=2,
    )


def inject_meta(filename: str, meta: dict) -> bool:
    """Add canonical/OG/Twitter/JSON-LD tags to a page, idempotently."""
    path = FRONTEND / filename
    if not path.is_file():
        return False

    content = path.read_text(encoding="utf-8")
    if 'property="og:title"' in content and "<link rel=\"canonical\"" in content:
        return False  # already done

    canonical = f"{SITE_URL}{meta['path']}"
    block = f"""  <link rel="canonical" href="{canonical}" />
  <meta name="robots" content="index, follow" />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="{SITE_NAME}" />
  <meta property="og:title" content="{meta['title']}" />
  <meta property="og:description" content="{meta['description']}" />
  <meta property="og:url" content="{canonical}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{meta['title']}" />
  <meta name="twitter:description" content="{meta['description']}" />
  <script type="application/ld+json">
{software_schema()}
  </script>
"""

    # Ensure a description exists, then insert the block before the stylesheet.
    if 'name="description"' not in content:
        content = content.replace(
            "  <title>", f'  <meta name="description" content="{meta["description"]}" />\n  <title>', 1
        )

    content = content.replace('  <link rel="stylesheet" href="/styles.css" />', block + '  <link rel="stylesheet" href="/styles.css" />', 1)
    path.write_text(content, encoding="utf-8")
    return True


def mark_noindex(filename: str) -> bool:
    path = FRONTEND / filename
    if not path.is_file():
        return False
    content = path.read_text(encoding="utf-8")
    if 'content="noindex' in content:
        return False
    content = content.replace(
        '  <link rel="stylesheet" href="/styles.css" />',
        '  <meta name="robots" content="noindex, nofollow" />\n  <link rel="stylesheet" href="/styles.css" />',
        1,
    )
    path.write_text(content, encoding="utf-8")
    return True


def main() -> int:
    (FRONTEND / "sitemap.xml").write_text(build_sitemap(), encoding="utf-8")
    (FRONTEND / "robots.txt").write_text(build_robots(), encoding="utf-8")
    print(f"sitemap.xml  ({len(PAGES) + len(LEARN_SLUGS)} URLs, base {SITE_URL})")
    print("robots.txt")

    for filename, meta in PAGE_META.items():
        if inject_meta(filename, meta):
            print(f"meta injected -> {filename}")
        else:
            print(f"meta already present -> {filename}")

    for filename in NOINDEX_PAGES:
        if mark_noindex(filename):
            print(f"noindex -> {filename}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
