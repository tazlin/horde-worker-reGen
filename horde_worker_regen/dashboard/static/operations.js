"use strict";
(() => {
    const root = $("#operator");
    const page = root.dataset.page;
    const follow = $("#follow");
    const readings = $("#readings");
    let busy = false;
    let reading = false;
    let ticket = 0;

    async function update() {
        const current = ++ticket;
        try {
            const response = await fetch(location.href, {
                cache: "no-store",
                redirect: "error",
                mode: "same-origin",
            });
            if (!response.ok) throw Error("This page could not update. Reload it to reconnect.");
            const doc = new DOMParser().parseFromString(await response.text(), "text/html");
            const next = $("#readings", doc);
            if (!next || $('meta[name="csrf"]', doc)?.content !== $('meta[name="csrf"]').content)
                throw Error("The dashboard was restarted. Reload this page to reconnect.");
            if (current !== ticket) return;
            const old = $$(".scroll", readings);
            $$(".scroll", next).forEach((node, index) => {
                node.dataset.left = old[index]?.scrollLeft || 0;
                node.dataset.top = old[index]?.scrollTop || 0;
            });
            readings.replaceChildren(...next.childNodes);
            for (const node of $$(".scroll", readings)) {
                node.scrollTop = Number(node.dataset.top);
                node.scrollLeft = Number(node.dataset.left);
            }
            const status = $("#worker-status", doc);
            if (status) $("#worker-status").textContent = status.textContent;
            if (page === "benchmark") $('[data-command="run"]').disabled = $('[data-command="run"]', doc).disabled;
        } catch (e) {
            if (follow) follow.checked = false;
            showMessage(e.message, true);
        }
    }

    function preview(rows) {
        const list = document.createElement("ul");
        for (const row of rows) {
            const line = document.createElement("li");
            const memory = row.vram == null ? "VRAM unknown" : row.vram + " MB VRAM";
            line.textContent = [row.level, memory, row.disk + " GB free space", row.verdict].join(" · ");
            list.append(line);
        }
        $("#preview").replaceChildren(list);
    }

    // Start and stop are controls shared by every page, so they go to the shared endpoint.
    root.addEventListener("click", async (event) => {
        const button = event.target.closest("[data-action]");
        if (!button || busy) return;
        busy = true;
        button.disabled = true;
        try {
            const result = await api("/native/api/action", { action: button.dataset.action });
            showMessage(result.message, !result.accepted);
            await update();
        } catch (e) {
            showMessage(e.message, true);
        } finally {
            if (button.isConnected) button.disabled = false;
            busy = false;
        }
    });

    root.addEventListener("click", async (event) => {
        const button = event.target.closest("[data-command]");
        if (!button || busy) return;
        const action = button.dataset.command;
        const prompts = {
            restart: "Restart the worker? It finishes its current requests first.",
            cancel: "Stop this benchmark now?",
            apply: "Save these settings to your worker?",
            restore: "Replace your current limits with the last settings that worked?",
            run: "Run the benchmark now? Leave the worker stopped until it finishes.",
        };
        if (prompts[action] && !confirm(prompts[action])) return;
        const payload = { action };
        if (action === "rate") payload.limit = $("#limit").valueAsNumber;
        if (action === "policy") payload.policy = $("#policy").value;
        if (action === "fetch") {
            payload.models = $$("#models input:checked").map((input) => input.value);
            payload.aux = $("#aux").checked;
        }
        if (action === "apply") payload.run_id = button.dataset.run;
        if (action === "restore") payload.digest = button.dataset.digest;
        if (button.dataset.revision) payload.revision = button.dataset.revision;
        if (action === "run" || action === "plan") {
            const form = new FormData($("#benchmark-options"));
            payload.tiers = form.getAll("tiers");
            for (const key of ["validate", "downloads", "verbose", "per_card"]) payload[key] = form.has(key);
            payload.exclude = $$('input[name="checks"]:not(:checked)').map((input) => input.value);
            const limit = $('input[name="minutes"]');
            if (!limit.checkValidity()) {
                limit.reportValidity();
                return;
            }
            if (limit.value) payload.minutes = limit.valueAsNumber;
        }
        busy = true;
        ticket++;
        button.disabled = true;
        showMessage(action === "plan" ? "Checking the worker computer and its model files…" : "Sending…");
        try {
            const result = await api("/native/api/" + page, payload);
            showMessage(result.message);
            if (result.choices) {
                const list = $("#models");
                list.replaceChildren();
                for (const [name, size] of Object.entries(result.choices)) {
                    const label = document.createElement("label");
                    const check = document.createElement("input");
                    check.type = "checkbox";
                    check.value = name;
                    label.append(check, " ", name, " · ", size);
                    list.append(label);
                }
                $("#picker").hidden = !list.childElementCount;
            } else if (result.plan) preview(result.plan);
            else {
                if (action === "fetch") $("#picker").hidden = true;
                if (action === "run") follow.checked = true;
                await update();
            }
        } catch (e) {
            showMessage(e.message, true);
        } finally {
            if (button.isConnected && action !== "run") button.disabled = false;
            if (action === "run" && !follow.checked) await update();
            busy = false;
        }
    });

    readings.addEventListener("input", () => {
        ticket++;
        if (follow) follow.checked = false;
    });
    if (follow) {
        const interval = $("#interval");
        const key = "worker-refresh:" + location.pathname;
        try {
            const stored = localStorage.getItem(key);
            if (Array.from(interval.options).some((option) => option.value === stored)) interval.value = stored;
        } catch {
            /* Browser storage is optional. */
        }
        interval.onchange = () => {
            try {
                localStorage.setItem(key, interval.value);
            } catch {
                /* Keep this tab's preference. */
            }
        };
        let lastUpdate = performance.now();
        follow.onchange = () => {
            ticket++;
        };
        setInterval(async () => {
            if (
                !follow.checked ||
                performance.now() - lastUpdate < Number(interval.value) * 1000 ||
                busy ||
                reading ||
                document.hidden ||
                readings.contains(document.activeElement) ||
                $("details[open]", readings) ||
                !window.getSelection()?.isCollapsed
            )
                return;
            reading = true;
            lastUpdate = performance.now();
            await update();
            reading = false;
        }, 1000);
    }
})();
