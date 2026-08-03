"use strict";

/**
 * Scroll-triggered section reveals.
 *
 * The hard requirement here is that this is *content*, not decoration:
 * a section must never end up permanently invisible because an animation
 * mechanism didn't fire. During development, IntersectionObserver was
 * observed failing to fire for several below-fold sections - they scrolled
 * entirely past the viewport while still at opacity 0. So this is built
 * defensively, with three independent paths to revealing an element:
 *
 *   1. IntersectionObserver - the nice path, does the work off the main thread
 *   2. A rAF-throttled scroll/resize check - catches anything the observer misses
 *   3. A hard timeout - after REVEAL_FAILSAFE_MS, everything still hidden is shown
 *
 * The animation is also opt-in rather than opt-out: the hiding CSS only
 * applies once this script adds `js-reveal` to <html>, so if the script
 * never loads at all, every section renders normally.
 */

const REVEAL_SELECTOR = ".learn-section, .about-section, .feature-card, .stat-tile, .overview-card";
const REVEAL_FAILSAFE_MS = 2500;

let pending = [];
let rafQueued = false;

function reveal(node) {
  node.classList.add("revealed");
}

function revealAll() {
  pending.forEach(reveal);
  pending = [];
}

/** Reveal anything whose top edge has entered (or passed) the viewport. */
function revealVisible() {
  rafQueued = false;
  if (pending.length === 0) return;

  const viewportHeight = window.innerHeight || document.documentElement.clientHeight;
  const remaining = [];

  pending.forEach((node) => {
    const rect = node.getBoundingClientRect();
    // `rect.top < viewportHeight` catches elements coming into view;
    // `rect.bottom > 0` is deliberately NOT required, so an element the
    // user has already scrolled past is revealed rather than stranded.
    if (rect.top < viewportHeight) {
      reveal(node);
    } else {
      remaining.push(node);
    }
  });

  pending = remaining;
}

function scheduleCheck() {
  if (rafQueued) return;
  rafQueued = true;
  window.requestAnimationFrame(revealVisible);
}

function initReveal() {
  const nodes = Array.from(document.querySelectorAll(REVEAL_SELECTOR));
  if (nodes.length === 0) return;

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (prefersReducedMotion) {
    // Nothing is ever hidden in the first place - no class added, no animation.
    return;
  }

  // Opt in to the hidden state only now that JS is definitely running.
  document.documentElement.classList.add("js-reveal");
  nodes.forEach((node) => node.classList.add("reveal"));
  pending = nodes.slice();

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          reveal(entry.target);
          pending = pending.filter((node) => node !== entry.target);
          observer.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.01 }
    );
    nodes.forEach((node) => observer.observe(node));
  }

  // Fallback path 2: cheap, passive, coalesced into one check per frame.
  window.addEventListener("scroll", scheduleCheck, { passive: true });
  window.addEventListener("resize", scheduleCheck, { passive: true });

  // Reveal whatever is already on screen at startup.
  scheduleCheck();
  window.addEventListener("load", scheduleCheck);

  // Fallback path 3: whatever happens, nothing stays invisible for long.
  window.setTimeout(revealAll, REVEAL_FAILSAFE_MS);
}

document.addEventListener("DOMContentLoaded", initReveal);
