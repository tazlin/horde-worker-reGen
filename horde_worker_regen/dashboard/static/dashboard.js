"use strict";
// Helpers shared by every page: element lookup, the one way to call the dashboard's API, and the theme.
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
async function api(path, body) {
    if (!path.startsWith("/native/api/")) throw Error("Invalid dashboard address.");
    const options = { cache: "no-store", redirect: "error", mode: "same-origin" };
    if (body !== undefined)
        Object.assign(options, {
            method: "POST",
            body: JSON.stringify(body),
            headers: { "Content-Type": "application/json", "X-Horde-CSRF": $('meta[name="csrf"]').content },
        });
    if (path === "/native/api/state") options.signal = AbortSignal.timeout(12000);
    const response = await fetch(path, options);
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
    const result = await response.json();
    if (body && !body.preview)
        window.dispatchEvent(new CustomEvent("worker-request", { detail: { path, action: body.action } }));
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
