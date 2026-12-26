"use strict";
// Home: one headline for the worker's state, the three everyday controls, and what it is doing now.
window.workerStatePolled = true;
const starting = new URLSearchParams(location.search).get("view") === "starting";
if (starting) history.replaceState(null, "", "/native?view=home");
// The control whose result is still awaited. The buttons stay disabled until the worker confirms it.
let pending = starting ? "start" : "",
    pendingAt = Date.now(),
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
// A second line under the headline, for the states a newcomer would otherwise read as a fault.
function explain(s) {
    if (s.downloads_paused) return "Downloads are paused. Resume them on the Downloads page when you are ready.";
    if (s.downloads_failed) return "Some files did not download. The Downloads page shows why.";
    if (s.text_starting)
        return "The text service is loading its model. It takes requests as soon as the model is ready.";
    if (s.download_queue || s.transfers?.length)
        return "Each model serves requests as soon as its download finishes. You can close this tab and check back later.";
    if (["idle", "ready"].includes(s.phase) && !s.jobs_in_hand && !s.checks?.length) {
        const age = s.seconds_since_request;
        const when =
            age == null ? "Waiting for the first matching request." : "Last request received " + duration(age) + " ago.";
        return when + " Demand comes and goes, so a quiet spell is normal.";
    }
    if (!s.completed && s.phase === "serving") return "Your first contribution counts once its result is delivered.";
    return "";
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
        if (needsSetup && !location.search) {
            location.replace("/native/setup");
            return;
        }
    }
    if (
        pending &&
        online &&
        (s.lifecycle === "crashed" ||
            {
                start: running,
                stop: !running && s.lifecycle === "stopped",
                pause: s.local_paused || !running,
                resume: (!s.local_paused && s.snapshot_timestamp) || !running,
            }[pending])
    ) {
        pending = "";
        showMessage("");
    }
    const waiting = $("#waiting");
    const notice =
        pending && Date.now() - pendingAt > 20000
            ? "Still waiting for the worker to confirm. Keep the launcher window open. Reloading this page checks again without sending the request twice."
            : "";
    waiting.hidden = !notice;
    if (waiting.textContent !== notice) waiting.textContent = notice;
    const disabled = !online || !!pending || ["starting", "stopping", "restarting"].includes(s.lifecycle);
    for (const button of $$("button", $(".hero"))) button.disabled = disabled;
    $("#start").hidden = running || needsSetup;
    $("#stop").hidden = $("#pause").hidden = !running;
    $("#setup").hidden = !needsSetup;
    // A break only means something to a worker that is taking requests.
    if (!running) $("[data-availability]").hidden = true;
    $("#pause").textContent = s.local_paused ? "Resume" : "Pause";
    $("#pause").dataset.action = s.local_paused ? "resume" : "pause";
    $("#identity").textContent = s.worker_name || "Your worker";
    $("#uptime").textContent = s.session_start_time
        ? "Running since " + new Date(s.session_start_time * 1000).toLocaleTimeString()
        : "";
    $(".hero").classList.toggle("active", online && running && !s.effective_maintenance && !s.local_paused);
    $(".hero").dataset.severity = online ? s.severity || "" : "WARN";
    $("#phase").textContent = online ? s.phase : "Not connected";
    const launching = online && pending === "start" && !running;
    let headline = s.headline,
        detail = s.detail;
    if (!online) {
        headline = "Connecting to your worker…";
        detail = "Check that the launcher window is still open.";
    } else if (launching) {
        headline = s.demo ? "Starting the simulation…" : "Starting your worker…";
        detail = s.demo ? "Preparing sample requests." : "The first start downloads models, which can take a while.";
    } else if (needsSetup) {
        headline = "Ready to set up";
        detail = "Choose how this computer will help. It takes a few minutes.";
    } else if (s.demo && s.lifecycle === "stopped") {
        headline = "Ready to practice";
        detail = "Start a stream of sample requests, or try guided setup first. It does not need a GPU, downloads or an account.";
    }
    if ($("#headline").textContent !== headline) $("#headline").textContent = headline;
    $("#detail").textContent = detail;
    $("#first-success").hidden = s.completed !== 1;
    $("#guidance").textContent = online && running ? explain(s) : "";
    const next = $("#next-step");
    next.hidden = !s.next_step || !online || s.demo;
    if (!next.hidden) [next.textContent, next.href] = s.next_step;
    $("#attention").hidden = !online || !s.checks?.length;
    $("#attention").replaceChildren(...(s.checks || []).map((c) => sentence(c.name + " · " + c.detail)));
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
    if (s.text_starting && !s.local_paused) transfers.push(progress("Loading the text model", null));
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
for (const button of $$("button", $(".hero")))
    button.onclick = async () => {
        pending = button.dataset.action || button.id;
        pendingAt = Date.now();
        for (const b of $$("button", $(".hero"))) b.disabled = true;
        try {
            const result = await api("/native/api/action", { action: pending });
            if (!result.accepted) pending = "";
            showMessage(result.message, !result.accepted);
        } catch (e) {
            pending = "";
            showMessage(e.message, true);
        }
    };
async function refresh() {
    try {
        render(await api("/native/api/state"));
    } catch (e) {
        window.dispatchEvent(new CustomEvent("worker-disconnected"));
        $("#phase").textContent = "Not connected";
        $("#guidance").textContent = "";
        $("#next-step").hidden = true;
        $("#headline").textContent = "Waiting to reconnect…";
        $("#detail").textContent = "Check that the launcher window is still open. The figures below are the last ones received.";
        for (const b of $$("button", $(".hero"))) b.disabled = true;
    }
    setTimeout(refresh, document.hidden ? 5000 : 1000);
}
refresh();
