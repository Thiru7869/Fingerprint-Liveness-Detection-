"use strict";

/**
 * Resolves the API origin for every page.
 *
 * Same-origin (current Render deploy) needs nothing: relative paths work.
 * Split deployment (frontend on Vercel, API on Render) needs an absolute
 * origin, and since these are static files with no build step there's no
 * bundler to inline it - so it's resolved at runtime, in priority order:
 *
 *   1. `?api=https://...`      - override for quick manual testing
 *   2. `window.PAD_API_BASE`   - set by an inline snippet on the host page
 *                                (Vercel can inject this per-environment)
 *   3. `<meta name="pad-api-base" content="...">`
 *   4. "" (same origin)
 *
 * Every fetch in the app goes through `apiUrl()` and `apiFetch()` so the
 * cookie-credentials flag is applied in exactly one place - a credentialed
 * cross-origin request silently drops its cookie without it, which is an
 * easy thing to get wrong per-call-site.
 */

const PAD_API_BASE = (() => {
  try {
    const fromQuery = new URLSearchParams(window.location.search).get("api");
    if (fromQuery) return fromQuery.replace(/\/$/, "");
  } catch (_err) {
    /* malformed query string - fall through */
  }
  if (typeof window.PAD_API_BASE === "string" && window.PAD_API_BASE) {
    return window.PAD_API_BASE.replace(/\/$/, "");
  }
  const meta = document.querySelector('meta[name="pad-api-base"]');
  if (meta && meta.content) return meta.content.replace(/\/$/, "");
  return "";
})();

/** Absolute URL for an API path (pass paths beginning with "/"). */
function apiUrl(path) {
  return `${PAD_API_BASE}${path}`;
}

/**
 * fetch() with cookies always attached.
 *
 * `credentials: "include"` is required for the session cookie to travel on
 * a cross-origin request; on same-origin it's harmless. Centralised so no
 * call site can forget it.
 */
function apiFetch(path, options = {}) {
  return fetch(apiUrl(path), { credentials: "include", ...options });
}

window.apiUrl = apiUrl;
window.apiFetch = apiFetch;
window.PAD_RESOLVED_API_BASE = PAD_API_BASE;
