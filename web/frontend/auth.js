"use strict";

/**
 * Authentication UI: sign-in button, session state, and the WebAuthn
 * step-up ceremony.
 *
 * Anonymous browsing is the default and stays fully functional - this only
 * ever *adds* a control to the navbar. Three states are handled distinctly
 * rather than collapsed together, because they need different messaging:
 *
 *   - Google not configured on this deployment  -> explain, don't offer login
 *   - Signed in, step-up not yet done           -> offer device verification
 *   - Browser has no platform authenticator     -> fall back gracefully,
 *                                                  the session still works
 *
 * No biometric data is handled here. `navigator.credentials` asks the
 * operating system to verify the user locally; the browser returns only a
 * signed assertion. No camera is opened and no image is captured.
 */

const AUTH_POLL_KEY = "pad-auth-state";

function b64urlToBytes(value) {
  const padded = value.replace(/-/g, "+").replace(/_/g, "/");
  const raw = atob(padded + "=".repeat((4 - (padded.length % 4)) % 4));
  return Uint8Array.from(raw, (ch) => ch.charCodeAt(0));
}

function bytesToB64url(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  bytes.forEach((b) => {
    binary += String.fromCharCode(b);
  });
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** True if this browser exposes a platform authenticator (Hello / Touch ID / Face ID). */
async function platformAuthenticatorAvailable() {
  if (!window.PublicKeyCredential || !PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable) {
    return false;
  }
  try {
    return await PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable();
  } catch (_err) {
    return false;
  }
}

async function fetchAuthStatus() {
  try {
    const response = await apiFetch("/api/auth/status");
    if (!response.ok) return null;
    return await response.json();
  } catch (_err) {
    return null;
  }
}

function buildSignInButton(status) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "auth-button";

  if (!status || !status.google_configured) {
    button.classList.add("auth-button--disabled");
    button.textContent = "Sign in";
    button.title = "Google sign-in isn't configured on this deployment. Everything else works anonymously.";
    button.addEventListener("click", () =>
      window.padToast?.("Sign-in isn't configured on this deployment — browsing anonymously is fully supported.")
    );
    return button;
  }

  if (status.authenticated) {
    button.classList.add("auth-button--user");
    const initial = (status.user?.name || status.user?.email || "?").trim().charAt(0).toUpperCase();
    button.innerHTML =
      `<span class="auth-avatar" aria-hidden="true">${initial}</span>` +
      `<span class="auth-name">${status.step_up_complete ? "Verified" : "Sign out"}</span>`;
    button.title = status.user?.email || "Signed in";
    button.addEventListener("click", async () => {
      await apiFetch("/api/auth/logout", { method: "POST" });
      window.location.reload();
    });
    return button;
  }

  button.textContent = "Sign in";
  button.addEventListener("click", () => {
    window.location.href = apiUrl("/api/auth/login");
  });
  return button;
}

/** Prompt the user's device to verify them, then upgrade the session. */
async function runStepUp() {
  if (!(await platformAuthenticatorAvailable())) {
    window.padToast?.("This device has no built-in authenticator — continuing without device verification.");
    return false;
  }

  try {
    const optionsResponse = await apiFetch("/api/auth/webauthn/authenticate/options", { method: "POST" });
    if (!optionsResponse.ok) return false;
    const { options } = await optionsResponse.json();

    // No enrolled credential yet - enrol this device first.
    if (!options.allowCredentials || options.allowCredentials.length === 0) {
      return await enrolDevice();
    }

    const assertion = await navigator.credentials.get({
      publicKey: {
        ...options,
        challenge: b64urlToBytes(options.challenge),
        allowCredentials: options.allowCredentials.map((cred) => ({
          ...cred,
          id: b64urlToBytes(cred.id),
        })),
      },
    });

    const verifyResponse = await apiFetch("/api/auth/webauthn/authenticate/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: assertion.id,
        rawId: bytesToB64url(assertion.rawId),
        response: {
          clientDataJSON: bytesToB64url(assertion.response.clientDataJSON),
          authenticatorData: bytesToB64url(assertion.response.authenticatorData),
          signature: bytesToB64url(assertion.response.signature),
          signCount: 0,
        },
      }),
    });

    if (verifyResponse.ok) {
      window.padToast?.("Device verified");
      return true;
    }
    window.padToast?.("Device verification failed — you're still signed in.");
    return false;
  } catch (err) {
    // A user cancelling the OS prompt is an ordinary outcome, not an error.
    if (err && err.name === "NotAllowedError") {
      window.padToast?.("Device verification cancelled.");
    }
    return false;
  }
}

/** Register this device's platform authenticator against the signed-in account. */
async function enrolDevice() {
  try {
    const optionsResponse = await apiFetch("/api/auth/webauthn/register/options", { method: "POST" });
    if (!optionsResponse.ok) return false;
    const { options } = await optionsResponse.json();

    const credential = await navigator.credentials.create({
      publicKey: {
        ...options,
        challenge: b64urlToBytes(options.challenge),
        user: { ...options.user, id: b64urlToBytes(options.user.id) },
      },
    });

    const verifyResponse = await apiFetch("/api/auth/webauthn/register/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: credential.id,
        rawId: bytesToB64url(credential.rawId),
        response: {
          clientDataJSON: bytesToB64url(credential.response.clientDataJSON),
          attestationObject: bytesToB64url(credential.response.attestationObject),
          signCount: 0,
        },
      }),
    });

    if (verifyResponse.ok) {
      window.padToast?.("This device is now enrolled");
      return true;
    }
    return false;
  } catch (err) {
    if (err && err.name === "NotAllowedError") {
      window.padToast?.("Enrolment cancelled.");
    }
    return false;
  }
}

async function initAuth() {
  const slot = document.getElementById("auth-slot");
  if (!slot) return;

  const status = await fetchAuthStatus();
  slot.innerHTML = "";
  slot.appendChild(buildSignInButton(status));

  try {
    sessionStorage.setItem(AUTH_POLL_KEY, JSON.stringify(status || {}));
  } catch (_err) {
    /* storage disabled - not worth surfacing */
  }

  // Freshly returned from Google: offer the step-up rather than forcing it,
  // so a device without an authenticator isn't locked out of its session.
  if (status?.authenticated && status.step_up_required) {
    const params = new URLSearchParams(window.location.search);
    if (params.get("auth") === "success") {
      await runStepUp();
      slot.innerHTML = "";
      slot.appendChild(buildSignInButton(await fetchAuthStatus()));
    }
  }
}

window.padAuth = { initAuth, runStepUp, enrolDevice, platformAuthenticatorAvailable };
document.addEventListener("DOMContentLoaded", initAuth);
