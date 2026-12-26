"use strict";
(() => {
    const revision = $("#history").dataset.revision;
    const send = (action, body = {}) => api("/native/api/history", { action, revision, ...body });
    let source, checked;
    const display = (value) => {
        if (typeof value === "boolean") return value ? "On" : "Off";
        if (Array.isArray(value)) return value.join(", ") || "None";
        return value ?? "Automatic";
    };
    async function run(callback) {
        const controls = $$("#history button, #history input, #history select").filter((el) => !el.disabled);
        controls.forEach((el) => (el.disabled = true));
        showMessage("");
        try {
            await callback();
        } catch (error) {
            showMessage(error.message, true);
        } finally {
            controls.forEach((el) => (el.disabled = false));
            update();
        }
    }
    $("#capture").onclick = () =>
        run(async () => {
            await send("capture");
            location.reload();
        });
    $("#export").onclick = () =>
        run(async () => {
            const data = await send("export");
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
            const link = document.createElement("a");
            link.href = URL.createObjectURL(blob);
            link.download = "horde-worker-settings.json";
            link.click();
            setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        });
    async function compare(candidate, label) {
        $("#comparison").hidden = true;
        const { rows } = await send("compare", candidate);
        source = candidate;
        checked = null;
        $("#source").textContent = label;
        $("#summary").textContent = rows.length ? "Only differences are shown." : "All portable settings match.";
        $("#selection").hidden = !rows.length;
        $("#review").textContent = "";
        $("#developer").checked = false;
        $("#rows").replaceChildren();
        for (const row of rows) {
            const line = $("#rows").insertRow();
            const name = document.createElement("label");
            const check = document.createElement("input");
            check.type = "checkbox";
            check.value = row.key;
            check.dataset.developer = String(row.developer);
            name.append(check, " " + row.label + (row.developer ? " · Developer" : ""));
            line.insertCell().append(name);
            line.insertCell().textContent = display(row.current);
            line.insertCell().textContent = display(row.value);
            line.insertCell().textContent = row.restart ? "After restart" : "On reload";
        }
        $("#comparison").hidden = false;
        $("#source").focus();
    }
    if ($("#version")) {
        for (const option of $$("#version option")) {
            option.textContent = new Date(option.dataset.time).toLocaleString() + " · " + option.textContent.trim();
        }
        $("#compare").onclick = () =>
            run(() => compare({ id: $("#version").value }, $("#version").selectedOptions[0].textContent));
    }
    $("#import").onchange = () =>
        run(async () => {
            const file = $("#import").files[0];
            $("#import").value = "";
            if (!file) return;
            $("#comparison").hidden = true;
            if (file.size > 128 * 1024) throw Error("Choose a profile smaller than 128 KB.");
            let profile;
            try {
                profile = JSON.parse(await file.text());
            } catch {
                throw Error("Choose a valid JSON settings profile.");
            }
            await compare({ profile }, "Imported profile · " + file.name);
        });
    const selected = () => $$("#rows input:checked");
    function update() {
        const active = selected();
        const advanced = active.some((box) => box.dataset.developer === "true");
        $("#warning").hidden = !advanced;
        if (!advanced) $("#developer").checked = false;
        $("#preview").disabled = !active.length || (advanced && !$("#developer").checked);
        $("#restore").disabled = !checked;
    }
    $("#selection").onchange = () => {
        checked = null;
        $("#review").textContent = "";
        update();
    };
    for (const id of ["all", "clear"]) {
        $("#" + id).onclick = () => {
            for (const box of $$("#rows input")) box.checked = id === "all";
            $("#selection").onchange();
        };
    }
    $("#preview").onclick = () =>
        run(async () => {
            checked = null;
            const proposal = {
                ...source,
                selected: selected().map((box) => box.value),
                developer: $("#developer").checked,
            };
            const result = await send("preview", proposal);
            $("#review").textContent = [
                "Changes checked. " + result.restart.length + " require a restart.",
                ...result.warnings,
            ].join(" ");
            checked = proposal;
        });
    $("#restore").onclick = () =>
        run(async () => {
            const result = await send("restore", checked);
            $("#selection").disabled = true;
            $("#version")?.closest(".row").setAttribute("hidden", "");
            $("#history").querySelector("section").hidden = true;
            $("#refresh").hidden = false;
            $("#review").textContent = [
                "Settings saved.",
                result.restart.length ? "Restart the worker to apply all changes." : "",
                ...result.warnings,
            ].join(" ");
            checked = null;
        });
})();
