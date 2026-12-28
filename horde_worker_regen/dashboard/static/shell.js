"use strict";
// The frame shared by every page: the side panel, the quick search, connection status and the commands
// that are still waiting for the worker to confirm them.
(() => {
    const landing = $("#start-activity");
    if (landing) {
        try {
            landing.checked = localStorage.getItem("worker-start-page") === "activity";
        } catch { landing.disabled = true; }
        landing.onchange = () => {
            try {
                localStorage.setItem("worker-start-page", landing.checked ? "activity" : "home");
            } catch {
                landing.checked = !landing.checked;
                showMessage("This browser could not save your start page.", true);
            }
        };
    }
    const rail = $("#rail"),
        menuToggle = $("#menu-toggle"),
        advanced = $("#advanced-tools");
    function setRail(open) {
        document.body.classList.toggle("rail-open", open);
        menuToggle.setAttribute("aria-expanded", String(open));
    }
    menuToggle.onclick = () => setRail(!document.body.classList.contains("rail-open"));
    document.addEventListener("click", (e) => {
        if (!e.target.closest("#rail, #menu-toggle")) setRail(false);
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") setRail(false);
    });
    // The advanced section stays open on the advanced pages. Elsewhere it opens as the visitor last left it.
    const advancedKey = "worker-advanced-tools";
    try {
        if (!advanced.open) advanced.open = localStorage.getItem(advancedKey) === "open";
    } catch {}
    advanced.addEventListener("toggle", () => {
        try {
            localStorage.setItem(advancedKey, advanced.open ? "open" : "closed");
        } catch {}
    });

    const dialog = $("#palette"),
        lookup = $("#lookup"),
        results = $("#results"),
        pages = JSON.parse($("#page-index").textContent);
    let settings = [],
        state,
        lastContact = Date.now(),
        restarted = false;
    // Until the first live state arrives, the links rendered by the server show which pages can open.
    function openable() {
        if (state?.openable) return new Set(state.openable);
        return new Set(
            $$("[data-page]")
                .filter((a) => !a.hidden)
                .map((a) => a.dataset.page)
                .concat(["home", "activity", "help"])
        );
    }
    function search() {
        const query = lookup.value.toLowerCase().trim().split(/\s+/);
        const open = openable();
        // Focus the relevant controls. Searching or pressing Enter never issues a worker command.
        const commands = [
            { page: "control", label: "Start, pause, resume or stop the worker", target: "run-worker" },
            { page: "availability", label: "Take a timed break", target: "timer" },
            { page: "availability", label: "Set quiet hours", target: "quiet" },
            { page: "availability", label: "Limit simultaneous image requests", target: "capacity" },
        ];
        const entries = pages
            .filter((p) => open.has(p.page))
            .map((p) => ({ ...p, detail: p.summary }));
        if (query[0]) {
            for (const command of commands) {
                const page = pages.find((p) => p.page === command.page);
                if (page && open.has(page.page))
                    entries.push({ ...command, detail: "Open controls · " + page.label, href: page.href + "#" + command.target });
            }
        }
        if (open.has("settings")) entries.push(...settings);
        const exact = query.join(" ");
        const match = (item) => Number(item.label.toLowerCase() === exact);
        if (exact) entries.sort((a, b) => match(b) - match(a));
        results.replaceChildren();
        for (const item of entries
            .filter((x) =>
                query.every((term) =>
                    [x.label, x.key, x.section, x.path, x.summary, x.keywords].join(" ").toLowerCase().includes(term)
                )
            )
            .slice(0, 40)) {
            const link = document.createElement("a");
            link.href = item.page === "home" ? "/native?view=home" : item.href || "/native/settings?key=" + encodeURIComponent(item.key);
            link.onclick = () => dialog.close();
            link.textContent = item.label;
            const detail = document.createElement("small");
            detail.textContent = item.detail || "Setting · " + item.section;
            link.append(detail);
            results.append(link);
        }
        if (!results.childElementCount) results.textContent = "Nothing matches. Try a page or a setting name.";
    }
    async function open() {
        if (document.querySelector("dialog[open]")) return;
        setRail(false);
        lookup.value = "";
        dialog.showModal();
        lookup.focus();
        search();
        if (openable().has("settings") && !settings.length) {
            try {
                settings = await api("/native/api/palette");
                search();
            } catch {
                results.append("Settings are not searchable right now. Check that the worker is connected.");
            }
        }
    }
    $("#find-command").onclick = open;
    $("#close-find").onclick = () => dialog.close();
    lookup.oninput = search;
    document.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
            e.preventDefault();
            open();
        }
        if (!dialog.open) return;
        if (e.key === "Enter" && e.target === lookup) results.querySelector("a")?.click();
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            const items = [lookup, ...$$("a", results)];
            items[
                (items.indexOf(document.activeElement) + (e.key === "ArrowDown" ? 1 : -1) + items.length) %
                    items.length
            ].focus();
        }
    });

    const connection = $("#connection"),
        operation = $("#operation"),
        restart = $("#restart-state"),
        pause = $("#pause-state");
    const labels = {
        start: "Starting the worker",
        stop: "Stopping the worker",
        pause: "Pausing",
        resume: "Resuming",
        restart: "Restarting the worker",
        reload: "Waiting for the worker to re-read its settings",
    };
    const storageKey = "worker-operation-" + $('meta[name="worker-instance"]').content;
    let pending;
    // Home and Activity show their own confirmation until the user navigates away.
    let hasLocalNotice = false;
    try {
        pending = JSON.parse(sessionStorage.getItem(storageKey));
    } catch {
        pending = null;
    }
    function track(value) {
        pending = value;
        try {
            if (value) sessionStorage.setItem(storageKey, JSON.stringify(value));
            else sessionStorage.removeItem(storageKey);
        } catch {}
    }
    window.addEventListener("worker-request", ({ detail }) => {
        const { path, action } = detail;
        if (["/native/api/control", "/native/api/action"].includes(path) && Object.hasOwn(labels, action)) {
            hasLocalNotice = !!window.workerStatePolled;
            track({ action, at: detail.issuedAt, session: state?.session_start_time, revision: state?.config_revision });
        }
        if (!window.workerStatePolled) poll();
    });
    function message(el, text) {
        el.hidden = !text;
        if (el.textContent !== text) el.textContent = text;
    }
    function render() {
        const offline = !state?.connected || !state.lifecycle_resolved || Date.now() - lastContact > 15000;
        const age = Math.round((Date.now() - lastContact) / 1000) + (state?.reading_age || 0);
        const stale = !!state?.stale && state.worker_running;
        const unavailable = offline || restarted || stale;
        connection.dataset.offline = String(unavailable);
        message(
            connection,
            restarted ? "Reopen dashboard" : offline ? "Reconnecting" : stale ? "Not updating · " + age + "s" : "Connected"
        );
        connection.title = offline
            ? "Waiting for the worker. It may still be running."
            : state.reading_age == null
              ? "Connected · worker " + state.lifecycle
              : "Latest reading is " + age + " seconds old";
        document.body.classList.toggle("unavailable", unavailable);
        if (!offline) {
            message($("#worker-access"), (state.demo ? "Simulation · " : "") + (state.access || "Worker"));
            const identity = $("#worker-identity");
            const lastName = state.last_worker_name;
            const name = state.worker_name || (lastName ? "Last worker · " + lastName : "");
            message(identity, name || (state.worker_running ? "Waiting for worker name" : "No active worker"));
            identity.title = identity.textContent;
            const computer = $("#worker-computer");
            const address = ["Network access", "Remote admin"].includes(state.access) ? location.host : "";
            message(computer, state.worker_computer || address);
            computer.title = computer.textContent;
            const open = openable();
            for (const element of $$("[data-page]")) element.hidden = !open.has(element.dataset.page);
            for (const element of $$("[data-real]")) element.hidden = state.demo || !state.editable;
            $("#demo").hidden = !state.demo;
        }
        const a = state?.availability;
        const quiet = a?.start
            ? (a.skipped ? "Skipped this time · " : "") + "Quiet hours " + a.start + "–" + a.end + " (worker time)"
            : "";
        const active = state?.worker_running && a?.owned && a.reason;
        const summary = active || (a?.until ? "Break ends " + new Date(a.until * 1000).toLocaleString() : quiet);
        const explainedOnHome = active && state.local_paused && document.body.dataset.view === "home";
        message(pause, a?.error || (explainedOnHome ? "" : summary));
        const keys = state?.pending_restart || [];
        message(
            restart,
            keys.length
                ? keys.length + " saved " + (keys.length === 1 ? "change needs" : "changes need") + " a restart"
                : ""
        );
        restart.title = keys.join(", ");
        if (pending && !offline) {
            const done = {
                start: state.lifecycle === "running",
                stop: !state.worker_running,
                pause: state.local_paused,
                resume: !state.local_paused,
                restart:
                    state.lifecycle === "running" &&
                    state.session_start_time &&
                    state.session_start_time !== pending.session,
                reload: state.config_revision != null && state.config_revision !== pending.revision,
            };
            if (done[pending.action] || state.lifecycle === "crashed" ||
                (pending.action !== "reload" && confirmationExpired(state, pending.at)) ||
                Date.now() - pending.at > 3600000)
                track(null);
        }
        const text =
            pending?.action === "reload" && Date.now() - pending.at > 60000
                ? "The worker has not reported new settings. Compare the live values in Settings."
                : pending && !hasLocalNotice
                  ? labels[pending.action] + "…"
                  : "";
        message(
            operation,
            restarted
                ? "The dashboard was restarted. Reconnect to load the new version."
                : offline
                  ? "Lost contact with the worker. The figures below are the last ones received."
                  : stale
                    ? "The worker has stopped sending updates. The figures below may be out of date."
                    : text
        );
        $("#renew").hidden = !restarted;
        $("#system-status").hidden = ![$("#renew"), pause, restart, operation].some((el) => !el.hidden);
        for (const el of $$("[data-command], #availability button")) {
            if (unavailable && !el.disabled) {
                el.disabled = true;
                el.dataset.offline = "true";
            }
            if (!unavailable && el.dataset.offline) {
                el.disabled = false;
                delete el.dataset.offline;
            }
        }
    }
    $("#renew").onclick = () => location.reload();
    window.addEventListener("worker-state", (e) => {
        state = e.detail;
        lastContact = Date.now();
        render();
    });
    window.addEventListener("worker-disconnected", () => {
        lastContact = 0;
        render();
    });
    window.addEventListener("worker-version", () => {
        restarted = true;
        render();
    });
    // A page that polls the live state itself sets workerStatePolled and publishes each result as a
    // worker-state event. Every other page is polled from here.
    let busy = false;
    async function poll() {
        if (busy || document.hidden) return;
        busy = true;
        try {
            const detail = await api("/native/api/state");
            window.dispatchEvent(new CustomEvent("worker-state", { detail }));
        } catch {
            window.dispatchEvent(new Event("worker-disconnected"));
        } finally {
            busy = false;
        }
    }
    window.addEventListener("load", () => {
        if (window.workerStatePolled) return;
        poll();
        setInterval(poll, 4000);
        document.addEventListener("visibilitychange", poll);
    });
    setInterval(() => {
        if (!document.hidden && (pending || Date.now() - lastContact > 15000)) render();
    }, 1000);
})();
