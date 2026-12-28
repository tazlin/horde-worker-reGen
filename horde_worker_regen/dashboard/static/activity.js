"use strict";
// Activity: every request in progress and the processes that serve them, with the compact Glance layout.
(() => {
    // This page polls the live state itself and shares each result with the page frame.
    window.workerStatePolled = true;
    const byId = (id) => document.getElementById(id);
    const number = new Intl.NumberFormat();
    let current = null;
    let polling = false;
    let pendingAction = null;
    let pendingWorkload = null;
    let pendingSince = 0;
    let uncertain = false;

    const setText = (id, value) => {
        if (byId(id).textContent !== value) byId(id).textContent = value;
    };
    const formatNumber = (value) =>
        value === null || value === undefined ? "—" : number.format(Math.round(value));
    const formatDuration = (seconds) => {
        if (!Number.isFinite(seconds) || seconds < 0) return "—";
        const days = Math.floor(seconds / 86400);
        const hours = Math.floor((seconds % 86400) / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);
        if (days) return `${days}d ${hours}h`;
        if (hours) return `${hours}h ${minutes}m`;
        if (minutes) return `${minutes}m`;
        return `${Math.floor(seconds)}s`;
    };
    const humanState = (value) => (value || "unknown").replaceAll("_", " ").toLowerCase();
    const shortId = (value) => (value ? value.slice(0, 8) : "—");
    const addProgress = (parent, percent) => {
        if (percent === null || percent === undefined) return;
        const progress = document.createElement("progress");
        progress.max = 100;
        progress.value = percent;
        progress.setAttribute("aria-label", `${Math.round(percent)}% complete`);
        parent.appendChild(progress);
    };
    const emptyRow = (container, message) => {
        const empty = document.createElement("p");
        empty.className = "empty";
        empty.textContent = message;
        container.appendChild(empty);
    };
    const configureEntryGrid = (container, count, shareProperty) => {
        const columns = count > 1 ? 2 : 1;
        const rows = Math.max(1, Math.ceil(count / columns));
        container.style.setProperty("--entry-columns", String(columns));
        container.style.setProperty("--entry-rows", String(rows));
        container.classList.toggle("dense", rows > 3);
        byId("dashboard-body").style.setProperty(shareProperty, `${count ? rows : 0.65}fr`);
    };
    const setGlance = (enabled) => {
        document.body.classList.toggle("glance", enabled);
        const toggle = byId("view-toggle");
        toggle.textContent = enabled ? "Full view" : "Compact view";
        toggle.setAttribute("aria-pressed", String(enabled));
        try {
            localStorage.setItem("horde-native-glance", enabled ? "1" : "0");
        } catch (_) {
            /* optional */
        }
    };
    const renderInsight = (state) => {
        const insight = byId("insight");
        const offline = Math.max(0, state.processes_total - state.processes_alive);
        let summary;
        let attention = false;
        if (!state.connected || !state.lifecycle_resolved) {
            summary = "The dashboard is reconnecting to the worker host.";
            attention = true;
        } else if (!state.worker_running) {
            summary = "The worker is stopped and is not accepting work.";
        } else if (state.self_throttle_paused) {
            summary = "The worker paused itself after repeated resource or job faults.";
            attention = true;
        } else if (state.local_paused || state.horde_maintenance) {
            const holds = [
                state.local_paused ? "local pause" : null,
                state.horde_maintenance ? "Horde maintenance" : null,
            ].filter(Boolean);
            summary = `New work is held by ${holds.join(" and ")}.`;
            attention = true;
        } else if (state.effective_maintenance) {
            summary = "The horde returned maintenance mode for the last job request. New jobs are paused.";
            attention = true;
        } else if (offline) {
            summary = `${offline} worker process${offline === 1 ? " is" : "es are"} offline.`;
            attention = true;
        } else if (state.active_jobs.length) {
            const stages = new Map();
            state.active_jobs.forEach((job) => stages.set(job.stage, (stages.get(job.stage) || 0) + 1));
            const busiest = [...stages.entries()].sort((a, b) => b[1] - a[1])[0];
            summary = `${state.active_jobs.length} active job${state.active_jobs.length === 1 ? "" : "s"}. The most common stage is ${humanState(busiest[0])}.`;
        } else if (state.jobs_queued) {
            summary = `${state.jobs_queued} queued job${state.jobs_queued === 1 ? " is" : "s are"} waiting for a free image process.`;
        } else {
            summary = "Running and waiting for a job from the horde.";
        }
        const processFact = state.processes_total
            ? `${state.processes_alive}/${state.processes_total} processes alive · ${state.processes_busy} busy`
            : "Waiting for the process list";
        const detailed = document.body.matches(".technical, .glance");
        const connected = state.connected && state.lifecycle_resolved;
        insight.textContent = !connected ? summary : detailed || !state.headline
            ? `${summary} ${processFact}.`
            : [state.headline, state.detail].filter(Boolean).join(" · ");
        if (!detailed && connected) attention = ["WARN", "ERROR"].includes(state.severity);
        insight.className = `insight${attention ? " attention" : ""}`;
    };
    const renderJobs = (state) => {
        const jobs = byId("active-jobs");
        jobs.replaceChildren();
        configureEntryGrid(jobs, state.active_jobs.length, "--jobs-share");
        setText("active-job-count", formatNumber(state.active_jobs.length));
        if (!state.active_jobs.length) {
            emptyRow(jobs, state.jobs_queued ? "Jobs are queued and have not started yet." : "No active jobs.");
            return;
        }
        state.active_jobs.forEach((job) => {
            const row = document.createElement("div");
            row.className = "state-row";
            const stage = document.createElement("span");
            stage.className = "state-label";
            stage.textContent = document.body.matches(".technical, .glance") ? humanState(job.stage) : job.stage_label || humanState(job.stage);
            const main = document.createElement("div");
            main.className = "row-main";
            const isText = job.workload === "text_generation";
            const name = document.createElement("b");
            name.textContent = job.model || (isText ? "Text request" : "Image request");
            name.title = name.textContent;
            const detail = document.createElement("small");
            detail.textContent = `job ${shortId(job.job_id)}${job.process_id === null ? "" : ` · process ${job.process_id}`}`;
            main.append(name);
            if (document.body.matches(".technical, .glance")) main.append(detail);
            addProgress(main, job.progress_percent);
            const meta = document.createElement("span");
            meta.className = "row-meta";
            // Some units do not have a known total. A row in such a unit shows the count and the unit,
            // because a percentage cannot be worked out.
            const counted =
                job.progress_current === null || job.progress_current === undefined
                    ? null
                    : `${formatNumber(job.progress_current)} ${job.progress_unit}`;
            const progress =
                job.progress_percent === null
                    ? counted || (job.stage === "queued" ? "waiting" : "working")
                    : `${Math.round(job.progress_percent)}%`;
            const rateUnit = isText ? "tok/s" : "it/s";
            const speed = document.body.matches(".technical, .glance") && job.iterations_per_second ? ` · ${job.iterations_per_second.toFixed(1)} ${rateUnit}` : "";
            meta.textContent = `${progress}${speed}`;
            row.append(stage, main, meta);
            jobs.appendChild(row);
        });
    };
    const renderRecentEvents = (state) => {
        const events = byId("recent-events");
        events.replaceChildren();
        setText("recent-event-count", formatNumber(state.recent_events.length));
        if (!state.recent_events.length) {
            emptyRow(events, "Nothing has happened yet.");
            return;
        }
        // The worker's projection supplies the sentence, which keeps the wording of an event the same here
        // and in the terminal feed. The row adds only the age and the model.
        state.recent_events.forEach((event) => {
            const row = document.createElement("div");
            row.className = "state-row";
            const kind = document.createElement("span");
            kind.className = "state-label";
            kind.textContent = humanState(event.kind);
            const main = document.createElement("div");
            main.className = "row-main";
            const sentence = document.createElement("b");
            sentence.textContent = event.sentence;
            sentence.title = event.sentence;
            const detail = document.createElement("small");
            detail.textContent = event.model || (event.workload ? humanState(event.workload) : "the worker");
            detail.title = detail.textContent;
            main.append(sentence, detail);
            const meta = document.createElement("span");
            meta.className = "row-meta";
            meta.textContent =
                event.age_seconds === null || event.age_seconds === undefined
                    ? ""
                    : `${formatDuration(event.age_seconds)} ago`;
            row.append(kind, main, meta);
            events.appendChild(row);
        });
    };
    const renderProcesses = (state) => {
        const processes = byId("processes");
        processes.replaceChildren();
        configureEntryGrid(processes, state.process_states.length, "--process-share");
        setText("process-count", `${state.processes_alive}/${state.processes_total} alive`);
        if (!state.process_states.length) {
            emptyRow(processes, "Waiting for process state.");
            return;
        }
        state.process_states.forEach((process) => {
            const row = document.createElement("div");
            row.className = `state-row${process.alive ? "" : " offline"}`;
            const kind = document.createElement("span");
            kind.className = "state-label";
            kind.textContent = `${humanState(process.process_type)} ${process.process_id}`;
            const main = document.createElement("div");
            main.className = "row-main";
            const stateLabel = document.createElement("b");
            stateLabel.textContent = process.alive ? humanState(process.state) : "offline";
            const detail = document.createElement("small");
            detail.textContent =
                process.model || (process.busy ? `job ${shortId(process.current_job_id)}` : "No model loaded");
            detail.title = detail.textContent;
            main.append(stateLabel, detail);
            addProgress(main, process.progress_percent);
            const meta = document.createElement("span");
            meta.className = "row-meta";
            // An external program reports a measured footprint instead of an allocator reading. Its freshness
            // is the age of its last health response.
            const card = process.device_index === null ? "" : `GPU ${process.device_index} · `;
            const vram = process.is_external
                ? process.footprint_mb === null
                    ? "VRAM not measured"
                    : `${formatNumber(process.footprint_mb)} MB measured`
                : process.vram_total_mb
                  ? `${(process.vram_used_mb / 1024).toFixed(1)}/${(process.vram_total_mb / 1024).toFixed(0)} GB`
                  : `${formatNumber(process.vram_used_mb)} MB`;
            const age = process.is_external ? process.health_age_seconds : process.heartbeat_age_seconds;
            const heartbeat = age === null || age === undefined ? "" : ` · ${Math.round(age)}s`;
            const requests =
                process.is_external && (process.active_requests || process.queued_requests)
                    ? ` · ${formatNumber(process.active_requests)} active, ${formatNumber(process.queued_requests)} queued`
                    : "";
            const rate =
                process.is_external && process.tokens_per_second
                    ? ` · ${process.tokens_per_second.toFixed(1)} tok/s`
                    : "";
            meta.textContent = `${card}${vram}${requests}${rate}${heartbeat}`;
            row.append(kind, main, meta);
            processes.appendChild(row);
        });
    };
    const actionSatisfied = (state) => {
        if (!pendingAction) return true;
        if (!state.connected || !state.lifecycle_resolved) return false;
        if (state.lifecycle === "crashed") return true;
        if (pendingAction === "start") return state.worker_running;
        if (pendingAction === "stop") return !state.worker_running && state.lifecycle === "stopped";
        if (!state.worker_running || !state.snapshot_timestamp) return state.lifecycle === "stopped";
        if (pendingAction === "pause") return state.local_paused;
        if (pendingAction === "resume") return !state.local_paused;
        const targets = (state.horde_workers || []).filter(
            (worker) => !pendingWorkload || worker.workload === pendingWorkload
        );
        if (targets.length)
            return targets.every((worker) => worker.maintenance === (pendingAction === "maintenance_on"));
        if (pendingWorkload) return false;
        const heldFor = state.horde_maintenance;
        if (pendingAction === "maintenance_on") return heldFor;
        if (pendingAction === "maintenance_off") return !heldFor;
        return true;
    };

    function render(state) {
        window.dispatchEvent(new CustomEvent("worker-state", { detail: state }));
        current = state;
        if (pendingAction && actionSatisfied(state)) {
            setText("action-notice", state.lifecycle === "crashed" ? state.headline : "Worker status updated.");
            pendingAction = null;
            uncertain = false;
        } else if (uncertain && confirmationExpired(state, pendingSince, 90000)) {
            pendingAction = null;
            uncertain = false;
            setText("action-notice", "");
        } else if (pendingAction) {
            uncertain ||= confirmationExpired(state, pendingSince);
            setText("action-notice", commandNotice(pendingAction, state, uncertain));
        }
        const connected = state.connected && state.lifecycle_resolved;
        const lifecycle = connected ? state.lifecycle : "disconnected";
        const pill = byId("status-pill");
        pill.className = `status ${lifecycle}`;
        setText("status", lifecycle.replaceAll("_", " "));
        setText("worker-name", state.worker_name || "Your worker");
        setText(
            "identity",
            state.worker_version
                ? `v${state.worker_version}${state.horde_username ? ` · ${state.horde_username}` : ""}`
                : "Waiting for the worker's first status update…"
        );
        setText(
            "uptime",
            state.session_start_time
                ? `up ${formatDuration(state.server_time - state.session_start_time)}`
                : state.worker_running ? "starting" : "not running"
        );
        setText("active", formatNumber(state.jobs_active));
        setText("queued", formatNumber(state.jobs_queued));
        setText("submitted", formatNumber(state.completed ?? state.jobs_submitted));
        setText("faulted", formatNumber(state.jobs_faulted));
        setText("kudos-rate", formatNumber(state.kudos_per_hour));
        setText("kudos-session", formatNumber(state.kudos_this_session));
        setText("gpu-duty", state.gpu_duty_percent === null ? "—" : `${Math.round(state.gpu_duty_percent)}%`);
        setText(
            "freshness",
            state.snapshot_timestamp
                ? `updated ${formatDuration(state.server_time - state.snapshot_timestamp)} ago`
                : "No data yet"
        );
        setText("pipe-in-hand", `${formatNumber(state.jobs_in_hand)} in hand`);
        setText("pipe-queue", formatNumber(state.jobs_queued));
        setText("pipe-active", formatNumber(state.jobs_active));
        setText("pipe-post", formatNumber(state.jobs_post_processing));
        setText("pipe-safety", formatNumber(state.jobs_safety));
        setText("pipe-submit", formatNumber(state.jobs_submitting));
        setText("jobs-popped", formatNumber(state.jobs_popped));
        setText("slowdowns", formatNumber(state.job_slowdowns));
        setText("recoveries", formatNumber(state.process_recoveries));
        setText("no-work", formatDuration(state.no_jobs_seconds));
        setText("local-pause", state.local_paused ? "On" : "Off");
        const heldNames = (state.horde_workers || []).filter((w) => w.maintenance).map((w) => w.worker_name);
        const partialHold = heldNames.length > 0 && heldNames.length < (state.horde_workers || []).length;
        setText(
            "horde-maintenance",
            state.horde_maintenance ? (partialHold ? `On (${heldNames.join(", ")})` : "On") : "Off"
        );
        byId("local-pause").className = state.local_paused ? "maintenance-on" : "";
        byId("horde-maintenance").className = state.horde_maintenance ? "maintenance-on" : "";

        const lifecycleButton = byId("lifecycle-button");
        lifecycleButton.textContent = state.worker_running
            ? state.lifecycle === "stopping"
                ? "Stopping…"
                : "Stop worker"
            : state.demo
              ? "Start simulation"
              : "Start contributing";
        lifecycleButton.dataset.action = state.worker_running ? "stop" : "start";
        const pauseButton = byId("pause-button");
        pauseButton.textContent = state.local_paused ? "Resume" : "Pause";
        pauseButton.dataset.action = state.local_paused ? "resume" : "pause";
        lifecycleButton.classList.toggle("primary", !state.worker_running);
        pauseButton.classList.toggle("primary", state.worker_running);
        pauseButton.hidden = !state.worker_running;
        renderMaintenanceControls(state, connected && !state.stale && lifecycle === "running");
        lifecycleButton.disabled =
            !connected ||
            (pendingAction && !uncertain) ||
            ["starting", "restarting", "stopping"].includes(state.lifecycle);
        pauseButton.disabled = !connected || state.stale || lifecycle !== "running" || (pendingAction && !uncertain);

        state.active_jobs = state.active_jobs || [];
        state.recent_events = state.recent_events || [];
        state.process_states = state.process_states || [];
        renderInsight(state);
        renderJobs(state);
        renderRecentEvents(state);
        renderProcesses(state);

        const alchemyTotal =
            state.alchemy_pending +
            state.alchemy_active +
            state.alchemy_submitting +
            state.alchemy_submitted +
            state.alchemy_faulted;
        byId("alchemy-section").hidden = alchemyTotal === 0;
        setText("alchemy-pending", formatNumber(state.alchemy_pending));
        setText("alchemy-active", formatNumber(state.alchemy_active));
        setText("alchemy-submitting", formatNumber(state.alchemy_submitting));
        setText("alchemy-done", formatNumber(state.alchemy_submitted));
        setText("alchemy-faulted", formatNumber(state.alchemy_faulted));
        const textTotal = state.text_in_flight + state.text_submitted + state.text_faulted;
        byId("text-section").hidden = textTotal === 0 && !state.text_backend_ready && !state.text_model;
        setText("text-backend", state.text_backend_ready ? "Ready" : "Not ready");
        setText("text-model", state.text_model || "-");
        setText("text-in-flight", formatNumber(state.text_in_flight));
        setText("text-done", formatNumber(state.text_submitted));
        setText("text-faulted", formatNumber(state.text_faulted));
        // A backend without a statistics route never reports a token rate. The page shows "not reported"
        // because a dash would suggest that a reading is still to come.
        setText(
            "text-rate",
            state.text_tokens_per_second === null || state.text_tokens_per_second === undefined
                ? "not reported"
                : `${state.text_tokens_per_second.toFixed(1)} tok/s`
        );

        const models = byId("models");
        models.replaceChildren();
        if (!state.active_models.length) {
            const empty = document.createElement("span");
            empty.className = "detail";
            empty.textContent = "No active models.";
            models.appendChild(empty);
        } else {
            state.active_models.forEach((model) => {
                const chip = document.createElement("span");
                chip.className = "chip";
                chip.textContent = model;
                models.appendChild(chip);
            });
        }
        const messages = byId("messages");
        messages.closest("section").hidden = !state.api_messages.length;
        messages.replaceChildren();
        state.api_messages.forEach((message) => {
            const item = document.createElement("li");
            item.textContent = message;
            messages.appendChild(item);
        });
    }

    async function poll() {
        if (polling) return;
        polling = true;
        try {
            const response = await fetch("/native/api/state", {
                cache: "no-store",
                signal: AbortSignal.timeout(12000),
            });
            const version = response.headers.get("X-Worker-Instance");
            if (version && version !== document.querySelector('meta[name="worker-instance"]').content)
                window.dispatchEvent(new Event("worker-version"));
            if (!response.ok) throw new Error(`State request failed (${response.status})`);
            render(await response.json());
            byId("action-notice").className = "notice";
        } catch (error) {
            window.dispatchEvent(new CustomEvent("worker-disconnected"));
            document.querySelectorAll(".controls button").forEach((button) => {
                button.disabled = true;
            });
            byId("status-pill").className = "status disconnected";
            setText("status", "disconnected");
            setText("insight", "Waiting to reconnect. The worker may still be running.");
            const notice = byId("action-notice");
            notice.textContent = "Waiting for the worker to respond.";
            notice.className = "notice error";
        } finally {
            polling = false;
        }
    }

    // Each enabled role is a separate worker on the horde with a separate maintenance flag. A single role
    // has one button. Several roles have a button for each worker and a pair for all workers. Each worker's
    // button sends the workload of its role, so the command reaches the right worker.
    function renderMaintenanceControls(state, connected) {
        const container = byId("maintenance-controls");
        const workers = state.horde_workers || [];
        const disabled = !connected || !state.worker_running || (pendingAction && !uncertain);
        // Keep keyboard focus when the next poll reports the same maintenance controls.
        const layout = JSON.stringify([state.horde_maintenance, workers.map(
            (worker) => [worker.worker_name, worker.workload, worker.maintenance]
        )]);
        if (container.dataset.layout === layout) {
            for (const button of container.querySelectorAll("button")) button.disabled = disabled;
            return;
        }
        container.dataset.layout = layout;
        const button = (label, action, workload) => {
            const element = document.createElement("button");
            element.className = "warn";
            element.textContent = label;
            element.dataset.action = action;
            if (workload) element.dataset.workload = workload;
            element.disabled = disabled;
            element.addEventListener("click", (event) =>
                perform(event.currentTarget.dataset.action, event.currentTarget.dataset.workload)
            );
            return element;
        };
        container.replaceChildren();
        if (workers.length <= 1) {
            container.appendChild(
                button(
                    state.horde_maintenance ? "Turn maintenance off" : "Turn maintenance on",
                    state.horde_maintenance ? "maintenance_off" : "maintenance_on",
                    null
                )
            );
            return;
        }
        workers.forEach((worker) => {
            container.appendChild(
                button(
                    `${worker.worker_name}: ${worker.maintenance ? "end" : "start"} maintenance`,
                    worker.maintenance ? "maintenance_off" : "maintenance_on",
                    worker.workload
                )
            );
        });
        container.appendChild(button("All: start maintenance", "maintenance_on", null));
        container.appendChild(button("All: end maintenance", "maintenance_off", null));
    }

    async function perform(action, workload) {
        if (!action || (pendingAction && !uncertain)) return;
        uncertain = false;
        pendingAction = action;
        pendingWorkload = workload || null;
        pendingSince = Date.now();
        document.querySelectorAll(".controls button").forEach((button) => {
            button.disabled = true;
        });
        const notice = byId("action-notice");
        notice.className = "notice";
        notice.textContent = "Sending request…";
        try {
            const payload = pendingWorkload ? { action, workload: pendingWorkload } : { action };
            const result = await api("/native/api/action", payload);
            if (pendingAction !== action) return;
            if (!result.accepted) throw Error(result.message || "Request declined.");
            notice.textContent = result.message || "Request sent.";
        } catch (error) {
            if (pendingAction !== action) return;
            if (!error.unconfirmed) {
                pendingAction = null;
                notice.textContent = error.message;
                notice.className = "notice error";
            }
        }
        await poll();
    }

    ["lifecycle-button", "pause-button"].forEach((id) => {
        byId(id).addEventListener("click", (event) => perform(event.currentTarget.dataset.action));
    });
    byId("view-toggle").addEventListener("click", () => {
        const glance = !document.body.classList.contains("glance");
        setGlance(glance);
        if (current) {
            renderInsight(current);
            renderJobs(current);
        }
        history.replaceState(null, "", glance ? "/native?view=glance" : "/native?view=overview");
    });
    const detailToggle = byId("detail-toggle");
    function setDetails(enabled) {
        document.body.classList.toggle("technical", enabled);
        detailToggle.setAttribute("aria-expanded", String(enabled));
        detailToggle.textContent = enabled ? "Hide technical details" : "Show technical details";
        if (current) {
            renderInsight(current);
            renderJobs(current);
        }
    }
    detailToggle.onclick = () => {
        setDetails(!document.body.classList.contains("technical"));
        try {
            localStorage.setItem("worker-activity-details", document.body.classList.contains("technical") ? "1" : "0");
        } catch { /* Storage is optional. */ }
    };
    let savedGlance = false;
    try {
        setDetails(localStorage.getItem("worker-activity-details") === "1");
        savedGlance = localStorage.getItem("horde-native-glance") === "1";
    } catch (_) {
        /* optional */
    }
    if (new URLSearchParams(location.search).get("view") === "glance") savedGlance = true;
    setGlance(savedGlance);
    poll();
    setInterval(poll, 1000);
})();
