"use strict";
(() => {
    const capacity = $("#capacity"),
        profile = capacity.elements.profile,
        custom = capacity.elements.threads;
    const minutes = $("#timer").elements.minutes;
    let latest;
    const target = () =>
        ({
            background: 1,
            balanced: Math.ceil(latest.ceiling / 2),
            dedicated: latest.ceiling,
            custom: custom.valueAsNumber,
        })[profile.value];
    function display() {
        const state = latest,
            a = state.availability,
            ready =
                !document.body.classList.contains("unavailable") &&
                state.connected &&
                state.lifecycle_resolved &&
                !state.stale &&
                state.lifecycle === "running";
        $("#intake").textContent = !ready
            ? "Worker " + state.lifecycle
            : state.local_paused
              ? "Paused · not taking new requests"
              : "Taking requests";
        $("#host-clock").textContent = a ? "Worker computer's clock · " + a.clock : "";
        $("#window").textContent = !a
            ? "Scheduling needs a newer worker launcher. Close the launcher window and start the worker again."
            : a.until
              ? "On a break until " + new Date(a.until * 1000).toLocaleString() + ", in your time zone."
              : a.start
                ? "Quiet hours every day from " + a.start + " to " + a.end + ", by the worker computer's clock."
                : "Nothing scheduled.";
        $("#clear-window").hidden = !(a?.start || a?.until);
        $("#timer button").disabled = !a || !ready || (state.local_paused && !a.owned);
        $("#quiet button").disabled = $("#clear-window").disabled =
            !a ||
            !state.connected ||
            !state.lifecycle_resolved ||
            state.stale ||
            document.body.classList.contains("unavailable");
        const live = ready && state.ceiling;
        $("#capacity-status").textContent = live
            ? "Running up to " + state.threads + " of " + state.ceiling + " image jobs at the same time."
            : "Start a worker that generates images to see its limit.";
        custom.max = state.ceiling || 1;
        $("#custom-limit").hidden = profile.value !== "custom";
        custom.disabled = $("#custom-limit").hidden;
        $("#capacity button").disabled = !live;
        $("#capacity button").textContent = live ? "Run up to " + (target() || "…") + " at the same time" : "Apply";
    }
    window.addEventListener("worker-state", ({ detail }) => {
        latest = detail;
        display();
    });
    async function send(body) {
        try {
            const result = await api("/native/api/availability", body);
            showMessage(result.message);
        } catch (e) {
            showMessage(e.message, true);
        }
        $("#feedback").scrollIntoView({ block: "nearest" });
    }
    minutes.oninput = () => {
        $("#timer button").textContent =
            minutes.value === "60" ? "Pause for 1 hour" : "Pause for " + minutes.value + " min";
    };
    $("#timer").onsubmit = (e) => {
        e.preventDefault();
        send({ action: "pause_for", minutes: minutes.valueAsNumber });
    };
    $("#quiet").onsubmit = (e) => {
        e.preventDefault();
        const { start, end } = e.target.elements;
        send({ action: "quiet", start: start.value, end: end.value });
    };
    $("#clear-window").onclick = () => send({ action: "clear" });
    capacity.oninput = () => {
        if (latest) display();
    };
    capacity.onsubmit = (e) => {
        e.preventDefault();
        send({ action: "concurrency", threads: target() });
    };
})();
