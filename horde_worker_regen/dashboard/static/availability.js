"use strict";
(() => {
    const capacity = $("#capacity"),
        profile = capacity.elements.profile,
        custom = capacity.elements.threads;
    const minutes = $("#timer").elements.minutes;
    const device = $("#device");
    let latest, quietEdited = false, deviceEdited = false, savingDevice, savingQuiet;
    device.oninput = () => { deviceEdited = true; savingDevice = undefined; };
    $("#quiet").oninput = () => { quietEdited = true; savingQuiet = undefined; };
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
        const heading = !state.connected || state.stale || !state.lifecycle_resolved
            ? "Waiting for a worker update"
            : !ready
              ? "Worker " + state.lifecycle
              : state.local_paused
                ? "Paused · no new requests"
                : state.effective_maintenance
                  ? "Maintenance · check worker controls"
                  : "No local pause";
        if ($("#intake").textContent !== heading) $("#intake").textContent = heading;
        $("#host-clock").textContent = a ? "Worker computer's clock · " + a.clock : "";
        const details = [];
        const rules = a?.device;
        $("#device-options").hidden = !rules;
        if (rules) {
            details.push(...rules.reasons);
            $("#idle-rule").hidden = !rules.supports_idle;
            if (savingDevice && savingDevice.idle_minutes === rules.idle_minutes &&
                savingDevice.on_battery === rules.on_battery &&
                savingDevice.applications.join(",").toLowerCase() === rules.applications.join(",").toLowerCase()) deviceEdited = false;
            if (!deviceEdited) {
                device.elements.idle.value = rules.idle_minutes;
                device.elements.battery.checked = rules.on_battery;
                device.elements.applications.value = rules.applications.join(", ");
            }
        }
        if (savingQuiet && savingQuiet.start === a?.start && savingQuiet.end === a?.end) quietEdited = false;
        if (a?.until) details.push("Break ends " + new Date(a.until * 1000).toLocaleString() + " in your time zone.");
        if (a?.start) {
            details.push("Quiet hours every day from " + a.start + " to " + a.end + " on the worker computer.");
            if (a.skipped) details.push("Skipping this quiet period.");
            if (!quietEdited) {
                $("#quiet").elements.start.value = a.start;
                $("#quiet").elements.end.value = a.end;
            }
        }
        const summary = details.join(" ") || (a ? "Nothing scheduled." : "Waiting for schedule details.");
        if ($("#window").textContent !== summary) $("#window").textContent = summary;
        const problem = a && !a.independent && state.connected && state.lifecycle_resolved
            ? "Restart the worker host to use independent breaks and quiet hours."
            : a?.error || "";
        const error = $("#schedule-error");
        if (error.textContent !== problem) error.textContent = problem;
        error.hidden = !problem;
        $("#persistence").textContent = !a ? "" : a.persistent
            ? "Quiet hours and automatic pause rules are saved for future dashboard launches."
            : "In a simulation, quiet hours last until the host exits.";
        const legacy = a && !a.independent;
        $("#clear-legacy").hidden = !legacy || !(a.until || a.start);
        $("#clear-legacy").disabled = !state.connected || !state.lifecycle_resolved;
        $("#clear-break").hidden = legacy || !a?.until;
        $("#clear-quiet").hidden = legacy || !a?.start;
        const disabled = !a?.independent || !state.connected || !state.lifecycle_resolved || state.stale ||
            document.body.classList.contains("unavailable");
        $("#device button").disabled = disabled || !rules;
        $("#timer button").disabled = disabled || !ready || (state.local_paused && !a.owned);
        $("#quiet button").disabled = $("#clear-break").disabled = $("#clear-quiet").disabled = disabled;
        const live = ready && state.ceiling;
        $("#capacity-status").textContent = live
            ? "Running up to " + state.threads + " of " + state.ceiling + " image jobs at the same time." +
              (state.temporary_image_limit ? " Temporary limit. Configured limit: " + state.configured_threads + "." : "")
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
            if (body.action === "clear_quiet") quietEdited = false;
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
        savingQuiet = { action: "quiet", start: start.value, end: end.value };
        send(savingQuiet);
    };
    device.onsubmit = (event) => {
        event.preventDefault();
        savingDevice = {
            action: "device",
            idle_minutes: device.elements.idle.valueAsNumber,
            on_battery: device.elements.battery.checked,
            applications: device.elements.applications.value.split(",").map(x => x.trim()).filter(Boolean)
                .filter((name, i, all) => all.findIndex(other => name.toLowerCase() === other.toLowerCase()) === i),
        };
        send(savingDevice);
    };
    $("#clear-legacy").onclick = () => send({ action: "clear" });
    $("#clear-break").onclick = () => send({ action: "clear_break" });
    $("#clear-quiet").onclick = () => send({ action: "clear_quiet" });
    capacity.oninput = () => {
        if (latest) display();
    };
    capacity.onsubmit = (e) => {
        e.preventDefault();
        send({ action: "concurrency", threads: target() });
    };
})();
