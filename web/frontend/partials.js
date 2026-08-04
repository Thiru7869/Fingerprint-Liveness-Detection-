"use strict";

/**
 * Shared navbar, footer, and back-to-top button, injected into placeholder
 * elements so every full page (index.html, collect.html, about.html) stays
 * visually and structurally consistent without duplicating markup across
 * separate HTML files. This project has no server-side templating (FastAPI
 * just serves static files) and no bundler - a small JS partial-include is
 * the lightest-weight way to share these without introducing a build step
 * or a new dependency. collect-mobile.html deliberately does not include
 * this script: it's a focused, single-purpose page reached only via a QR
 * scan, and site-wide navigation chrome would work against that focus.
 */

const APP_VERSION = "1.0.0";
const GITHUB_URL = "https://github.com/Thiru7869/Fingerprint-Liveness-Detection-";
const PORTFOLIO_URL = "https://personal-portfolio-three-sand-92.vercel.app/";
const THEME_STORAGE_KEY = "pad-theme";

const LOGOMARK_SVG =
  '<svg viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">' +
  '<path d="M16 7c-4.6 0-8.7 2.2-11.3 5.7" stroke="#fff" stroke-width="1.9" stroke-linecap="round" opacity="0.45"/>' +
  '<path d="M16 10.6c-3.4 0-6.4 1.7-8.3 4.4" stroke="#fff" stroke-width="1.9" stroke-linecap="round" opacity="0.62"/>' +
  '<path d="M16 14.2c-2.2 0-4.3 1.1-5.6 3" stroke="#fff" stroke-width="1.9" stroke-linecap="round" opacity="0.8"/>' +
  '<path d="M16 17.8c-1.1 0-2.2.55-2.8 1.45" stroke="#fff" stroke-width="1.9" stroke-linecap="round"/>' +
  '<circle cx="16" cy="21.4" r="1.35" fill="#fff"/></svg>';

const NAV_ITEMS = [
  { label: "Home", href: "/index.html" },
  { label: "Collect", href: "/collect.html" },
  { label: "Learn", href: "/learn/index.html" },
  { label: "Dashboard", href: "/dashboard.html" },
  { label: "About", href: "/about.html" },
];

/**
 * Resolve the theme actually in effect right now: an explicit stored choice
 * if one exists, otherwise whatever the OS prefers. Kept separate from the
 * stored value because "no stored choice" is a real third state - it means
 * "follow the system", not "light".
 */
function resolvedTheme() {
  const stored = localStorage.getItem(THEME_STORAGE_KEY);
  if (stored === "light" || stored === "dark") {
    return stored;
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function toggleTheme() {
  const next = resolvedTheme() === "dark" ? "light" : "dark";
  const root = document.documentElement;

  // Animate only across the switch itself - see .theme-transition in styles.css
  // for why this isn't a permanent transition on every element.
  root.classList.add("theme-transition");
  root.setAttribute("data-theme", next);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch (_err) {
    // Private browsing / storage disabled: the theme still applies for this
    // page view, it just won't persist. Not worth surfacing to the user.
  }
  window.setTimeout(() => root.classList.remove("theme-transition"), 250);
}

function buildThemeToggle() {
  const button = document.createElement("button");
  button.className = "theme-toggle";
  button.type = "button";
  button.setAttribute("aria-label", "Toggle light and dark theme");
  button.innerHTML =
    '<svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.2 5.2l1.4 1.4M17.4 17.4l1.4 1.4M18.8 5.2l-1.4 1.4M6.6 17.4l-1.4 1.4"/></svg>' +
    '<svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 13.5A8.2 8.2 0 0 1 10.5 4a8.3 8.3 0 1 0 9.5 9.5Z"/></svg>';
  button.addEventListener("click", toggleTheme);
  return button;
}

function isCurrentPage(href) {
  const path = window.location.pathname;
  if (href === "/index.html") {
    return path === "/" || path === "/index.html" || path === "";
  }
  return path === href;
}

function renderNavbar() {
  const root = document.getElementById("navbar-root");
  if (!root) return;

  // Skip link, first in the tab order. Without it a keyboard or screen-reader
  // user tabs through all seven nav items on every single page before
  // reaching the content they came for. Visually hidden until focused.
  const skip = document.createElement("a");
  skip.className = "skip-link";
  skip.href = "#main-content";
  skip.textContent = "Skip to main content";
  root.appendChild(skip);

  const nav = document.createElement("nav");
  nav.className = "site-nav";
  nav.setAttribute("aria-label", "Primary");

  const inner = document.createElement("div");
  inner.className = "site-nav-inner";

  const brand = document.createElement("a");
  brand.className = "site-nav-brand";
  brand.href = "/index.html";
  brand.innerHTML = `<span class="logomark logomark--sm">${LOGOMARK_SVG}</span><span>PAD Studio</span>`;

  const links = document.createElement("div");
  links.className = "site-nav-links";

  NAV_ITEMS.forEach((item) => {
    const a = document.createElement("a");
    a.href = item.href;
    a.textContent = item.label;
    if (isCurrentPage(item.href)) {
      a.className = "active";
      a.setAttribute("aria-current", "page");
    }
    links.appendChild(a);
  });

  const sampleLink = document.createElement("a");
  sampleLink.href = "/index.html#tab-samples";
  sampleLink.textContent = "Try Sample";
  links.appendChild(sampleLink);

  const githubLink = document.createElement("a");
  githubLink.href = GITHUB_URL;
  githubLink.textContent = "GitHub ↗";
  githubLink.className = "site-nav-github";
  githubLink.target = "_blank";
  githubLink.rel = "noopener noreferrer";
  links.appendChild(githubLink);
  links.appendChild(buildThemeToggle());

  // Filled asynchronously by auth.js once /api/auth/status resolves, so the
  // navbar renders immediately instead of waiting on a network round-trip.
  const authSlot = document.createElement("span");
  authSlot.id = "auth-slot";
  authSlot.className = "auth-slot";
  links.appendChild(authSlot);

  inner.append(brand, links);
  nav.appendChild(inner);
  root.appendChild(nav);
}

function renderFooter() {
  const root = document.getElementById("footer-root");
  if (!root) return;

  const footer = document.createElement("footer");
  footer.className = "site-footer";
  footer.innerHTML = `
    <div class="site-footer-inner">
      <div class="site-footer-grid">
        <div class="site-footer-col site-footer-col--brand">
          <div class="site-footer-brand"><span class="logomark logomark--sm">${LOGOMARK_SVG}</span><span>Fingerprint PAD</span></div>
          <p class="site-footer-desc">
            An open-source Presentation Attack Detection module for fingerprint liveness -
            catches printed-photo and screen-replay spoofing before biometric matching ever runs.
          </p>
        </div>
        <div class="site-footer-col">
          <p class="site-footer-heading">Navigate</p>
          <a href="/index.html">Home</a>
          <a href="/collect.html">Collect Dataset</a>
          <a href="/learn/index.html">Knowledge Center</a>
          <a href="/about.html">About</a>
        </div>
        <div class="site-footer-col">
          <p class="site-footer-heading">Built with</p>
          <p class="site-footer-tech">PyTorch &middot; MobileNetV3-Small &middot; FastAPI &middot; Vanilla JS</p>
          <a href="${GITHUB_URL}" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>
        </div>
      </div>
      <div class="site-footer-bottom">
        <span>v${APP_VERSION}</span>
        <span>&copy; ${new Date().getFullYear()} Fingerprint Liveness Detection (PAD Module)</span>
        <span>Built with ❤ for the YellowSense Technical Assessment</span>
      </div>
      <div class="signature-block">
        <span class="signature-label">Crafted by</span>
        <a
          class="signature"
          href="${PORTFOLIO_URL}"
          target="_blank"
          rel="noopener noreferrer"
          aria-label="P Thirumala Narasimha \u2014 open portfolio in a new tab"
        >
          <!--
            Drawn, not typed. Each path is a real pen stroke rendered with
            stroke-dashoffset, so the ink appears along the direction the pen
            actually travels. A signature is a handful of continuous strokes
            with the pen lifted between them - not one letter at a time -
            which is why the name is split into three runs plus a flourish
            rather than 21 glyphs.
          -->
          <svg class="signature-mark" viewBox="0 0 460 96" xmlns="http://www.w3.org/2000/svg" role="img">
            <title>P Thirumala Narasimha</title>
            <g class="sig-ink" fill="none" stroke-linecap="round" stroke-linejoin="round">
              <path class="sig-stroke sig-stroke--1"
                d="M30 86 C34 60 39 34 44 20 C47 10 62 9 65 20 C68 33 52 42 34 43" />
              <path class="sig-stroke sig-stroke--2"
                d="M78 24 C96 16 120 14 142 18 M112 16 C107 36 105 56 111 70 C115 78 124 76 129 66 M133 70 C130 50 132 28 137 14 C139 30 136 52 138 66 C142 55 148 48 154 48 C160 48 162 54 161 62 C160 68 162 71 166 70 C171 62 174 54 178 51 C182 48 185 51 184 58 C186 52 190 47 195 47 C200 47 201 54 200 62 C199 68 202 71 206 69 C209 60 213 51 218 48 C223 45 226 49 226 57 C229 49 233 45 238 46 C243 47 244 53 243 61 C247 52 252 47 257 47 C262 47 263 54 262 62 C261 68 264 71 268 69 M274 68 C271 48 273 26 278 13 C280 30 277 52 279 66 C283 55 288 48 294 48 C299 48 300 55 299 63 C298 69 301 72 305 70" />
              <path class="sig-stroke sig-stroke--3"
                d="M316 74 C314 54 316 30 321 16 C328 34 336 52 345 66 C347 48 348 28 352 14 C356 50 353 62 355 70 C359 58 364 50 370 50 C375 50 376 57 375 64 C374 70 377 73 381 71 C384 62 388 54 392 51 C396 48 399 51 398 58 C400 52 404 48 409 48 C414 48 415 55 414 63 C413 69 416 72 420 70 C423 62 427 55 431 53 M436 50 C433 34 435 22 439 16 C441 32 438 54 440 66 C443 56 447 50 452 51 C456 52 457 58 455 66 C453 76 449 84 443 88" />
              <path class="sig-stroke sig-stroke--4 sig-flourish"
                d="M26 92 C110 100 250 98 350 89 C400 84 434 76 452 68" />
            </g>
            <circle class="sig-nib" r="2.4" cx="0" cy="0" />
          </svg>
        </a>
      </div>
    </div>
  `;
  root.appendChild(footer);
}

function initBackToTop() {
  const button = document.createElement("button");
  button.className = "back-to-top";
  button.type = "button";
  button.setAttribute("aria-label", "Back to top");
  button.innerHTML =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
  document.body.appendChild(button);

  function updateVisibility() {
    const scrollable = document.documentElement.scrollHeight - window.innerHeight;
    const progress = scrollable > 0 ? window.scrollY / scrollable : 0;
    button.classList.toggle("visible", progress > 0.6);
  }

  window.addEventListener("scroll", updateVisibility, { passive: true });
  updateVisibility();

  button.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

/**
 * Toast helper available on every page.
 *
 * auth.js and others call window.padToast() without knowing whether the
 * current page has its own toast container, so this creates one on demand
 * rather than requiring every page to declare the markup.
 */
function padToast(message) {
  let container = document.getElementById("toast-container");
  if (!container) {
    container = document.createElement("div");
    container.id = "toast-container";
    container.className = "toast-container";
    container.setAttribute("aria-live", "polite");
    document.body.appendChild(container);
  }
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 3000);
}

window.padToast = padToast;

document.addEventListener("DOMContentLoaded", () => {
  renderNavbar();
  renderFooter();
  initBackToTop();
});
