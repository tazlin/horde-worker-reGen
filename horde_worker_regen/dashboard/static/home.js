"use strict";
// Home: one headline for the worker's state, the three everyday controls, and what it is doing now.
window.workerStatePolled = true;
const starting = new URLSearchParams(location.search).get("view") === "starting";
if (starting) history.replaceState(null, "", "/native?view=home");
// The control whose result is still awaited. The buttons stay disabled until the worker confirms it.
let pending = starting ? "start" : "",
    pendingAt = Date.now(),
    uncertain = false,
    first = true;
const EVENT_COUNT = 5;
const number = (n) => (n == null ? "—" : Math.round(n).toLocaleString());
function duration(seconds) {
    const minutes = Math.floor(Math.max(0, seconds) / 60);
    if (minutes >= 60) return Math.floor(minutes / 60) + "h " + (minutes % 60) + "m";
    return minutes ? minutes + "m" : Math.floor(Math.max(0, seconds)) + "s";
}
function sentence(text) {
    const p = document.createElement("p");
    p.textContent = text;
    return p;
}
const preference = "worker-show-performance";
const performanceToggle = $("#performance");
function showPerformance() {
    $("#rate").hidden = $("#usage").hidden = !performanceToggle.checked;
}
try {
    performanceToggle.checked = localStorage.getItem(preference) === "1";
} catch { /* Storage is optional. */ }
showPerformance();
performanceToggle.onchange = () => {
    showPerformance();
    try {
        localStorage.setItem(preference, performanceToggle.checked ? "1" : "0");
    } catch { /* Keep the choice for this visit. */ }
};
const breaks = $("#break-options");
function disconnect() {
    $(".hero").classList.remove("active");
    $(".hero").dataset.severity = "";
    $("#effects").hidden = $("#next-step").hidden = $("#background").hidden = $("#first-success").hidden = true;
    if ($("#headline").textContent !== "Waiting to reconnect…") $("#headline").textContent = "Waiting to reconnect…";
    $("#detail").textContent = "Your worker may still be running. These are the last figures we received.";
    for (const b of $$("button", $(".hero"))) b.disabled = true;
    if (breaks.open) breaks.close("");
}
function progress(name, value) {
    const label = document.createElement("label"),
        bar = document.createElement("progress");
    label.textContent = name + (value != null ? " · " + Math.round(value) + "%" : "");
    bar.max = 100;
    if (value != null) bar.value = value;
    label.append(bar);
    return label;
}
// A request that has not started does not have progress yet, so it is shown as a plain line.
function job(j) {
    const name = [j.model || "A request", j.stage_label].join(" · ");
    return j.progress_percent == null ? sentence(name) : progress(name, j.progress_percent);
}
function render(s) {
    window.dispatchEvent(new CustomEvent("worker-state", { detail: s }));
    const online = s.connected && s.lifecycle_resolved;
    const running = s.worker_running,
        needsSetup = online && s.needs_setup && !running;
    $("#start").textContent = s.demo ? "Start simulation" : "Start contributing";
    if (first && online) {
        first = false;
        // A brand-new worker opens straight into guided setup. A visitor who navigated here on purpose,
        // which the query string shows, stays on Home.
        if (!needsSetup && !location.search && !location.hash) {
            try {
                if (localStorage.getItem("worker-start-page") === "activity") {
                    location.replace("/native?view=overview");
                    return;
                }
            } catch { /* Storage is optional. */ }
        }
        if (needsSetup && !location.search) {
            location.replace("/native/setup");
            return;
        }
    }
    if (
        (pending || uncertain) &&
        online &&
        (s.lifecycle === "crashed" ||
            {
                start: running,
                stop: !running && s.lifecycle === "stopped",
                pause: s.local_paused || !running,
                timed: s.local_paused || !running || !!s.availability?.error,
                resume: (!s.local_paused && s.snapshot_timestamp) || !running,
            }[pending || uncertain])
    ) {
        pending = "";
        uncertain = false;
        showMessage("");
    } else if (uncertain && confirmationExpired(s, pendingAt, 90000)) {
        uncertain = false;
    } else if (pending && confirmationExpired(s, pendingAt)) {
        uncertain = pending;
        pending = "";
        showMessage("");
    }
    const waiting = $("#waiting");
    const notice = pending || uncertain ? commandNotice(pending || uncertain, s, uncertain) : "";
    waiting.hidden = !notice;
    if (waiting.textContent !== notice) waiting.textContent = notice;
    const disabled = !online || !!pending || ["starting", "stopping", "restarting"].includes(s.lifecycle);
    for (const button of $$("button", $(".hero"))) button.disabled = disabled;
    if (running && s.stale) $("#pause").disabled = $("#break").disabled = true;
    $("#start").hidden = running || needsSetup;
    $("#stop").hidden = $("#pause").hidden = !running;
    $("#setup").hidden = !needsSetup;
    // A break only means something to a worker that is taking requests.
    $("#effects").hidden = $("#background").hidden = !running || !online || s.lifecycle !== "running";
    const schedule = s.availability;
    const scheduled = s.local_paused && schedule?.owned && schedule.active;
    let effect = "Pause blocks new requests. Stop also frees resources once accepted requests finish.";
    if (scheduled)
        effect = "Resume skips your current pause rules. Other limits still apply.";
    else if (s.local_paused)
        effect = "Resume lifts your local pause. Other limits still apply.";
    $("#effects").textContent = effect;
    $("#break").hidden = !running || s.stale || !s.availability?.independent || s.local_paused || s.effective_maintenance;
    if (breaks.open && (disabled || $("#break").hidden)) breaks.close("");
    $("#pause").textContent = scheduled ? "Resume now" : s.local_paused ? "Resume" : "Pause";
    $("#pause").dataset.action = s.local_paused ? "resume" : "pause";
    $("#identity").textContent = s.worker_name || "Your worker";
    $("#uptime").textContent = s.session_start_time
        ? "Running since " + new Date(s.session_start_time * 1000).toLocaleTimeString()
        : "";
    $(".hero").classList.toggle("active", online && running && !s.stale && s.phase === "serving" && !s.local_paused);
    $(".hero").dataset.severity = online ? s.severity || "" : "WARN";
    const launching = online && pending === "start" && !running;
    let headline = s.headline,
        detail = s.detail;
    if (!online) {
        headline = "Connecting to your worker…";
        detail = "Your worker may still be running.";
    } else if (launching) {
        headline = s.demo ? "Starting the simulation…" : "Starting your worker…";
        detail = s.demo ? "Preparing sample requests." : "The first start downloads models, which can take a while.";
    } else if (needsSetup) {
        headline = "Ready to set up";
        detail = "Choose how your worker will help. It takes a few minutes.";
    } else if (s.demo && s.lifecycle === "stopped") {
        headline = "Ready to simulate";
        detail = "Start the simulation to see sample requests. No account or model downloads are required.";
    }
    if ($("#headline").textContent !== headline) $("#headline").textContent = headline;
    $("#detail").textContent = detail;
    $("#first-success").hidden = !online || s.demo || s.completed !== 1;
    $("#duty").textContent = s.gpu_duty_percent == null ? "—" : number(s.gpu_duty_percent) + "%";
    const next = $("#next-step");
    next.hidden = !s.next_step || !online || s.demo;
    if (!next.hidden) [next.textContent, next.href] = s.next_step;
    const attention = $("#attention");
    attention.hidden = !online || !s.checks?.length;
    const issue = !attention.hidden && s.severity === "ERROR";
    if (issue && attention.dataset.issue !== "true") attention.open = true;
    attention.dataset.issue = String(issue);
    $("#attention summary").textContent = issue ? "What needs attention" : "Technical details";
    $("#checks").replaceChildren(...(s.checks || []).map((c) => sentence(c.name + " · " + c.detail)));
    const roles = (s.contributions || []).map((r) =>
        sentence(r.label + " · " + number(r.completed) + " completed · " + number(r.kudos) + " kudos")
    );
    $("#roles").replaceChildren(
        ...(roles.length ? roles : ["Each kind of work you offer gets a line here once it completes a request."])
    );
    $("#completed").textContent = number(s.completed);
    $("#earned").textContent = number(s.kudos_this_session);
    $("#pace").textContent = number(s.kudos_per_hour);
    const transfers = (s.transfers || []).map((t) => {
        const sizes = formatBytes(t.bytes) + (t.size ? " of " + formatBytes(t.size) : "");
        const speed = t.speed && !s.downloads_paused ? formatBytes(t.speed) + "/s" : "";
        const eta = t.eta != null && !s.downloads_paused ? "about " + duration(t.eta) + " left" : "";
        return progress(["Downloading " + t.name, sizes, speed, eta].filter(Boolean).join(" · "), t.percent);
    });
    if (s.download_queue)
        transfers.push(
            sentence(s.download_queue + (s.download_queue === 1 ? " more file is" : " more files are") + " waiting to download.")
        );
    if (s.text_starting && running && !s.local_paused && s.lifecycle === "running") transfers.push(progress("Loading the text model", null));
    if (s.downloads_paused) transfers.unshift(sentence("Downloads are paused."));
    if (s.downloads_failed) transfers.push(sentence("Some files did not download. The Downloads page shows why."));
    $("#transfers").replaceChildren(...transfers);
    $("#jobs").replaceChildren(...(s.active_jobs || []).map(job));
    $("#work").hidden = !transfers.length && !s.active_jobs?.length;
    const events = (s.recent_events || []).slice(0, EVENT_COUNT).map((e) => {
        return sentence((e.age_seconds == null ? "" : duration(e.age_seconds) + " ago · ") + e.sentence);
    });
    $("#events").replaceChildren(...(events.length ? events : ["What your worker does will be listed here."]));
}
async function requestAction(action, minutes) {
    uncertain = false;
    pending = action;
    pendingAt = Date.now();
    showMessage("Sending request…");
    for (const b of $$("button", $(".hero"))) b.disabled = true;
    try {
        const result = minutes
            ? await api("/native/api/availability", { action: "pause_for", minutes })
            : await api("/native/api/action", { action });
        if (pending !== action) return;
        showMessage("");
        if (result.accepted === false) {
            pending = "";
            showMessage(result.message, true);
        }
    } catch (e) {
        if (pending !== action) return;
        if (!e.unconfirmed) pending = "";
        showMessage(e.unconfirmed ? "" : e.message, !e.unconfirmed);
    }
}
for (const button of $$("#start, #stop, #pause"))
    button.onclick = () => requestAction(button.dataset.action || button.id);
$("#break").onclick = () => {
    breaks.returnValue = "";
    breaks.showModal();
};
breaks.onclose = () => {
    if (breaks.returnValue && !$("#break").disabled && !$("#break").hidden)
        requestAction("timed", Number(breaks.returnValue));
};
async function refresh() {
    try {
        render(await api("/native/api/state"));
    } catch (e) {
        window.dispatchEvent(new CustomEvent("worker-disconnected"));
        disconnect();
    }
    setTimeout(refresh, document.hidden ? 5000 : 1000);
}
refresh();
