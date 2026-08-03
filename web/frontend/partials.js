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
const GITHUB_URL = "https://github.com/Thiru7869/Fingerprint-Liveness-Detection";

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
  { label: "About", href: "/about.html" },
];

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

document.addEventListener("DOMContentLoaded", () => {
  renderNavbar();
  renderFooter();
  initBackToTop();
});
