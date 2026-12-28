"use strict";
// Helpers shared by every page: element lookup, the one way to call the dashboard's API, and the theme.
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
// A late acknowledgement is not a rejection. Keep polling and never replay a write.
const confirmationWindow = 20000;
const unconfirmedAction = "No confirmation yet. Check the current status before trying again. The request may still take effect.";
function commandNotice(action, s, uncertain) {
    const name = {
        start: "Start", stop: "Stop", pause: "Pause", timed: "Timed break", resume: "Resume",
        maintenance_on: "Enable maintenance", maintenance_off: "End maintenance", restart: "Restart",
    }[action];
    if (!s.connected || !s.lifecycle_resolved || s.stale)
        return name + " requested. Waiting for a fresh worker update.";
    if (!uncertain) return name + " requested. Waiting for confirmation…";
    const reading = ["pause", "timed", "resume"].includes(action) && s.worker_running && s.snapshot_timestamp
        ? s.local_paused ? "Local pause is on." : "Local pause is off."
        : "Worker status: " + s.lifecycle + ".";
    const current = action.startsWith("maintenance") ? "Check the maintenance controls." : reading;
    return name + " unconfirmed. " + current + " The request may still take effect.";
}
function confirmationExpired(s, since, wait = confirmationWindow) {
    return Date.now() - since >= wait && s.connected && s.lifecycle_resolved && !s.stale &&
        !["starting", "restarting", "stopping"].includes(s.lifecycle);
}
async function api(path, body) {
    const issuedAt = Date.now();
    if (!path.startsWith("/native/api/")) throw Error("Invalid dashboard address.");
    const options = { cache: "no-store", redirect: "error", mode: "same-origin" };
    if (body !== undefined)
        Object.assign(options, {
            method: "POST",
            body: JSON.stringify(body),
            headers: { "Content-Type": "application/json", "X-Horde-CSRF": $('meta[name="csrf"]').content },
        });
    if (path === "/native/api/state" || path === "/native/api/config?live=1") options.signal = AbortSignal.timeout(12000);
    const command = body && !body.preview && ["/native/api/action", "/native/api/control", "/native/api/availability"].includes(path);
    if (command) options.signal = AbortSignal.timeout(12000);
    let response, result;
    try {
        response = await fetch(path, options);
        if (response.ok) result = await response.json();
    } catch (error) {
        if (command) throw Object.assign(Error(unconfirmedAction), { unconfirmed: true });
        throw error;
    }
    const version = response.headers.get("X-Worker-Instance");
    if (version && version !== $('meta[name="worker-instance"]').content)
        window.dispatchEvent(new Event("worker-version"));
    if (!response.ok) {
        const error = Error(
            response.status === 500
                ? "Could not complete the request. Check the worker logs."
                : await response.text()
        );
        error.status = response.status;
        throw error;
    }
    if (body && !body.preview && result?.accepted !== false)
        window.dispatchEvent(new CustomEvent("worker-request", { detail: { path, action: body.action, issuedAt } }));
    return result;
}
function showMessage(text, error = false) {
    const el = $("#feedback");
    el.className = error ? "error" : "notice";
    el.textContent = text;
    el.hidden = !text;
}
function formatBytes(bytes) {
    if (bytes == null) return "Size unknown";
    return bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : Math.ceil(bytes / 1e6) + " MB";
}
try {
    document.documentElement.dataset.theme = localStorage.getItem("worker-theme") || "";
} catch {}
$(".theme").onclick = () => {
    const root = document.documentElement;
    root.dataset.theme = getComputedStyle(root).colorScheme === "dark" ? "light" : "dark";
    try {
        localStorage.setItem("worker-theme", root.dataset.theme);
    } catch {}
};
for (const button of $$("[data-preference]"))
    button.onclick = async () => {
        try {
            await api("/native/api/dashboard", { dashboard: button.dataset.preference });
            showMessage("Saved. That dashboard opens the next time you launch the worker.");
            window.scrollTo(0, 0);
        } catch (e) {
            showMessage(e.message, true);
        }
    };
