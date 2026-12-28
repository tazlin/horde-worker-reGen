"use strict";

// Keep all controls mounted so a change survives navigation and search.
let refreshSettings;
function settingsForm() {
    const search = $("#search"),
        depth = $("#depth"),
        mobile = $("#category");
    const groups = new Map();
    const showKeys = $("#show-keys");
    const preference = "horde-show-config-keys";
    try {
        showKeys.checked = localStorage.getItem(preference) === "1";
    } catch {
        // The checkbox still works when browser storage is unavailable.
    }
    showKeys.onchange = () => {
        try {
            localStorage.setItem(preference, showKeys.checked ? "1" : "0");
        } catch {
            // Keep the choice for this page only.
        }
    };
    const filters = $("#filter");
    const showDefaults = $("#show-defaults");
    showDefaults.onchange = () => refreshSettings();
    const prefsKey = "horde-native-preferences";
    const recoverKey = "horde-settings-draft-" + model.draft_scope;
    let prefs = {},
        recovery = null;
    try {
        prefs = JSON.parse(localStorage.getItem(prefsKey)) || {};
    } catch {
        /* Optional local preferences. */
    }
    try {
        recovery = JSON.parse(sessionStorage.getItem(recoverKey));
    } catch {
        /* Storage may be blocked. */
    }
    const favorites = new Set(Array.isArray(prefs.favorites) ? prefs.favorites : []);
    if (["Simple", "Advanced", "Developer"].includes(prefs.depth)) depth.value = prefs.depth;
    developer = depth.value === "Developer";
    let active = Object.hasOwn(model.groups, prefs.category) ? prefs.category : "Essentials",
        changedOnly = false;

    function button(text, action) {
        const b = node("button", text);
        b.type = "button";
        b.onclick = action;
        return b;
    }

    function topOfCategory() {
        $("#fields").scrollTop = 0;
        if ($("#settings-content").getBoundingClientRect().top < 0) $("#settings-content").scrollIntoView();
    }

    function choose(name) {
        active = name;
        filters.value = "all";
        search.value = "";
        changedOnly = false;
        refreshSettings();
        $("#category-title").focus({ preventScroll: true });
        topOfCategory();
    }

    function addField(f, panel) {
        const row = control(f, panel);
        const item = fields.get(f.key);
        const info = node("div", null, "setting-info"),
            input = node("div", null, "setting-value");
        const help = $("small", row);
        if (f.kind === "select_multi") {
            const caption = node("span", $("legend", row).textContent, "setting-label");
            $("legend", row).className = "sr-only";
            item.el.setAttribute("aria-label", f.label);
            info.append(caption);
        } else {
            const label = $("label", row);
            label.className = "setting-label";
            info.append(label);
        }
        input.append(item.el);
        info.append(node("code", f.yaml_path, "config-key"), help);
        const status = node("span", "", "setting-state");
        info.append(status);
        item.status = status;
        if (f.requires_restart && !model.demo) info.append(node("span", "Restart on change", "restart-tag"));
        if (f.key === "gpu_overrides") input.prepend(button("Edit per-card settings", () => gpuPicker(item)));
        const undo = button("Undo", () => {
            item.set(JSON.parse(item.initial));
            refreshSettings();
            (row.hidden ? $("#category-title") : item.el).focus();
        });
        undo.className = "undo";
        undo.setAttribute("aria-label", "Undo " + f.label);
        const favorite = button("☆", () => {
            if (favorites.has(f.key)) favorites.delete(f.key);
            else favorites.add(f.key);
            refreshSettings();
        });
        favorite.setAttribute("aria-label", "Favorite " + f.label);
        favorite.className = "favorite";
        const reset = button("Use default", () => {
            item.set(f.default);
            refreshSettings();
            (row.hidden ? $("#category-title") : item.el).focus();
        });
        reset.className = "undo";
        reset.setAttribute("aria-label", "Use default for " + f.label);
        const facts = node("div", null, "facts");
        const comparison = node("span");
        facts.append(comparison, reset);
        const hint = node("small", null, "dependency");
        const issue = node("small", null, "field-error");
        const title = node("div", null, "setting-title");
        title.append(info.firstChild, favorite);
        info.prepend(title);
        info.append(undo, hint, issue);
        input.append(facts);
        Object.assign(item, { favorite, reset, facts, comparison, hint, issue });
        item.undo = undo;
        row.replaceChildren(info, input);
    }

    for (const [name, sections] of Object.entries(model.groups)) {
        const tab = button(name, () => choose(name));
        const count = node("span");
        tab.append(count);
        $("#categories").append(tab);
        const option = new Option(name, name);
        mobile.add(option);
        const panels = [];
        for (const section of sections) {
            const panel = node("section", null, "settings-panel card");
            const heading = node("h3", section);
            const items = model.fields.filter((f) => f.section === section);
            panel.append(heading);
            for (const field of items) addField(field, panel);
            $("#fields").append(panel);
            panels.push({ panel, heading, section, items });
        }
        groups.set(name, { tab, count, option, panels });
    }

    function format(v) {
        if (typeof v === "boolean") return v ? "On" : "Off";
        if (Array.isArray(v)) return v.join(", ") || "Empty";
        return v === null || v === undefined || v === "" ? "Unset" : String(v);
    }
    function canonical(v) {
        return v === null || v === undefined || v === ""
            ? ""
            : typeof v === "object"
              ? JSON.stringify(v)
              : String(v);
    }
    function compareValues(item, readingsOnly) {
        const { f, facts, favorite, reset, hint } = item;
        const live = model.effective || {};
        const selected = favorites.has(f.key);
        favorite.textContent = selected ? "★" : "☆";
        favorite.setAttribute("aria-pressed", String(selected));
        const known = !f.secret && Object.hasOwn(live, f.key);
        item.modified = !f.secret && canonical(item.read()) !== canonical(f.default);
        item.different = known && canonical(live[f.key]) !== canonical(f.value);
        const showDefault = item.modified && (showDefaults.checked || filters.value === "modified");
        const lines = [];
        const edited = !item.undo.hidden;
        const temporary = known && f.key === "max_threads" && model.temporary_image_limit;
        const waiting = model.pending_restart?.includes(f.key) && (!known || item.different);
        const label = edited ? "Unsaved"
            : model.demo ? "Temporary settings"
            : temporary ? "Temporary limit"
            : waiting ? "Saved · restart pending"
            : item.different ? "Saved · differs from worker"
            : known ? "Active"
            : "No live reading";
        if (item.status.textContent !== label) item.status.textContent = label;
        item.status.hidden = !label;
        item.status.classList.toggle("attention", Boolean(edited || waiting || item.different || temporary));
        if (edited && !f.secret) lines.push("Saved on disk: " + format(f.value));
        if (edited && temporary) lines.push("Temporary limit in effect.");
        if (item.different || (known && edited && !changedOnly)) lines.push("Worker is using: " + format(live[f.key]));
        if (showDefault) lines.push("Default: " + format(f.default));
        facts.hidden = !lines.length;
        item.comparison.textContent = lines.join("\n");
        reset.hidden = !showDefault;
        if (readingsOnly === true) return;
        const dependency = fields.get(f.dependency);
        const needs = dependency && !dependency.read() && !(dependency.f.secret && dependency.f.configured);
        hint.replaceChildren();
        hint.hidden = !needs;
        if (needs)
            hint.append(
                "Depends on ",
                button(dependency.f.label, () => reveal(f.dependency))
            );
    }
    function reveal(key) {
        const target = fields.get(key);
        if (!target) return;
        const { f } = target;
        if (f.risk_level === "dangerous" && !developer) {
            developer = confirm("This setting affects worker safety or recovery. Show Developer settings?");
            if (!developer) return;
        }
        if (f.risk_level === "dangerous") depth.selectedIndex = 2;
        else if ((!f.simple || f.risk_level === "advanced") && !depth.selectedIndex) depth.selectedIndex = 1;
        choose(Object.keys(model.groups).find((g) => model.groups[g].includes(f.section)));
        const input = target.el.querySelector("input") || target.el;
        input.focus({ preventScroll: true });
        target.wrapper.scrollIntoView({ block: "center" });
    }
    // Store only controlled choices and public worker names. Never persist arbitrary
    // YAML, credentials, filesystem paths or free-form strings in browser storage.
    function recoverable(f) {
        return (
            !f.secret &&
            (["int", "float", "bool", "select", "select_multi"].includes(f.kind) ||
                ["dreamer_name", "scribe_name", "alchemist_name"].includes(f.key))
        );
    }
    function collectDraft(forStorage) {
        const changes = {},
            base = {};
        let omitted = false;
        for (const [key, item] of fields) {
            if (item.undo.hidden) continue;
            if (item.f.secret || (forStorage && !recoverable(item.f))) {
                omitted = true;
                continue;
            }
            changes[key] = item.read();
            base[key] = item.initial;
        }
        return { changes, base, omitted };
    }
    function remember() {
        try {
            localStorage.setItem(
                prefsKey,
                JSON.stringify({ depth: depth.value, category: active, favorites: [...favorites] })
            );
            if (recovery) return;
            const draft = collectDraft(true);
            if (Object.keys(draft.changes).length) sessionStorage.setItem(recoverKey, JSON.stringify(draft));
            else sessionStorage.removeItem(recoverKey);
        } catch {
            /* The editor still works in memory. */
        }
    }

    function compare(draft, latest) {
        const dialog = $("#picker"),
            box = $("#options");
        const available = new Map(latest.fields.map((f) => [f.key, f]));
        box.replaceChildren(
            node("h2", latest === model ? "Recover unsaved changes" : "Compare with disk"),
            node(
                "p",
                "Choose which edits to keep. Conflicting edits start unchecked. Review and save again to write changes."
            )
        );
        if (draft.omitted)
            box.append(
                node("p", "Re-enter any credentials, paths and other edits missing from this list.", "notice")
            );
        const rows = node("div", null, "stack scroll"),
            checks = [];
        for (const [key, v] of Object.entries(draft.changes)) {
            const next = available.get(key);
            if (!next || next.secret || !fields.has(key) || (latest === model && !recoverable(next)))
                continue;
            if (canonical(v) === canonical(next.value)) continue;
            const conflict = canonical(next.value) !== canonical(JSON.parse(draft.base[key]));
            const el = node("input");
            el.type = "checkbox";
            el.checked = !conflict;
            rows.append(
                choice(
                    el,
                    next.label + (conflict ? " · Also changed on disk" : ""),
                    "Saved · " + format(next.value) + " → Your edit · " + format(v)
                )
            );
            checks.push({ key, v, el });
        }
        const use = button("Keep selected edits", () => {
            if (
                checks.some(({ el, key }) => el.checked && available.get(key).risk_level === "dangerous") &&
                !developer
            ) {
                developer = confirm("Apply selected Developer settings to the draft?");
                if (!developer) return;
                depth.selectedIndex = 2;
            }
            model = latest;
            for (const [key, item] of fields) {
                const next = available.get(key);
                item.f.value = next.value;
                item.f.configured = next.configured;
                if (next.secret && !latest.demo)
                    item.el.placeholder = next.configured ? "Saved · Leave blank to keep" : "";
                item.set(next.value);
                item.initial = JSON.stringify(item.read());
            }
            for (const { key, v, el } of checks) if (el.checked) fields.get(key).set(v);
            if (recovery === draft) recovery = null;
            changedOnly = true;
            $("#conflict").hidden = true;
            showMessage("");
            dialog.close();
            refreshSettings();
        });
        const recovering = latest === model;
        const cancel = button(recovering ? "Discard draft" : "Cancel", () => {
            if (recovering) recovery = null;
            dialog.close();
        });
        use.className = "primary";
        box.append(rows, use, cancel);
        if (recovering) box.append(button("Review later", () => dialog.close()));
        dialog.showModal();
    }
    $("#review-draft").onclick = () => {
        if (recovery && !dirty) compare(recovery, model);
    };
    $("#rebase").onclick = async () => {
        const compareButton = $("#rebase");
        compareButton.disabled = true;
        try {
            const latest = await api(endpoint);
            compare(collectDraft(false), latest);
        } catch (e) {
            showMessage(e.message, true);
        } finally {
            compareButton.disabled = false;
        }
    };
    let lastCheck = "",
        timer;
    function validate() {
        const payload = draft();
        for (const [key, v] of Object.entries(payload.changes))
            if (fields.get(key).f.secret) payload.changes[key] = v ? "provided" : "";
        const stamp = JSON.stringify(payload);
        if (stamp === lastCheck) return;
        lastCheck = stamp;
        clearTimeout(timer);
        const banner = $("#validation");
        banner.hidden = true;
        for (const item of fields.values()) {
            item.el.removeAttribute("aria-invalid");
            item.issue.textContent = "";
        }
        if (!dirty) return;
        timer = setTimeout(async () => {
            try {
                const result = await api(endpoint, { ...payload, preview: true, validate: true });
                if (lastCheck !== stamp) return;
                banner.replaceChildren();
                for (const issue of result.issues) {
                    const item = fields.get(issue.key);
                    if (!item) continue;
                    item.issue.textContent += issue.message + " ";
                    if (issue.blocking) {
                        item.el.setAttribute("aria-invalid", "true");
                        banner.append(button(item.f.label + " · " + issue.message, () => reveal(issue.key)));
                    }
                }
                banner.hidden = !banner.childElementCount;
            } catch (e) {
                if (lastCheck !== stamp) return;
                if (e.status === 409) $("#conflict").hidden = false;
                else {
                    banner.textContent = "Live validation unavailable. Review changes to check again.";
                    banner.hidden = false;
                }
            }
        }, 400);
    }

    // Refresh only the worker readings. Incoming snapshots must never replace a draft or take focus.
    let reading = 0, inFlight = false;
    function updateReadings(data) {
        const previous = [model.effective, model.pending_restart, model.temporary_image_limit];
        const next = [data.effective || {}, data.pending_restart || [], !!data.temporary_image_limit];
        const message = model.demo ? "" : Object.keys(next[0]).length
            ? "Active means the worker reports the saved value. Some settings have no live reading."
            : "Live values unavailable. The form shows saved settings and your edits.";
        const note = $("#live-note");
        if (note.textContent !== message) note.textContent = message;
        note.hidden = !message;
        if (JSON.stringify(previous) === JSON.stringify(next)) return;
        [model.effective, model.pending_restart, model.temporary_image_limit] = next;
        refreshSettings(true);
    }
    function offline() {
        reading++;
        updateReadings({ pending_restart: model.pending_restart });
    }
    window.addEventListener("worker-disconnected", offline);
    window.addEventListener("worker-version", offline);
    window.addEventListener("worker-state", async ({ detail: state }) => {
        if (state.connected && state.lifecycle_resolved && !state.worker_running) {
            reading++;
            return updateReadings({});
        }
        if (model.demo || state.demo || !state.connected || !state.lifecycle_resolved || !state.editable ||
            state.lifecycle !== "running" || state.stale) return offline();
        if (inFlight) return;
        inFlight = true;
        const ticket = ++reading;
        try {
            const data = await api(endpoint + "?live=1");
            if (ticket === reading) updateReadings(data);
        } catch {
            if (ticket === reading) offline();
        } finally {
            inFlight = false;
        }
    });
    refreshSettings = (readingsOnly = false) => {
        const query = search.value.trim().toLowerCase(),
            level = depth.selectedIndex;
        let total = 0,
            restart = 0,
            hits = 0,
            hiddenLevel = 0;
        for (const item of fields.values()) {
            const changed = JSON.stringify(item.read()) !== item.initial;
            item.wrapper.classList.toggle("modified", changed);
            item.undo.hidden = !changed;
            compareValues(item, readingsOnly);
            if (changed) {
                total++;
                if (item.f.requires_restart) restart++;
            }
        }
        dirty = total > 0;
        $("#earlier-draft").hidden = !recovery;
        $("#review-draft").disabled = dirty;
        if (!dirty) changedOnly = false;
        const global = !!query || changedOnly || filters.value !== "all";
        let first;
        for (const [name, group] of groups) {
            let edits = 0,
                size = 0;
            for (const { panel, heading, section, items } of group.panels) {
                let visible = 0;
                for (const f of items) {
                    const { wrapper, undo } = fields.get(f.key);
                    const changed = !undo.hidden;
                    if (changed) edits++;
                    const risk = { normal: 0, advanced: 1, dangerous: 2 }[f.risk_level] ?? 1;
                    const allowed = (level > 0 || f.simple) && risk <= level;
                    if (allowed) size++;
                    const match = [name, section, f.label, f.key, f.yaml_path, f.help, f.aliases]
                        .join(" ")
                        .toLowerCase()
                        .includes(query);
                    if (query && match && !allowed) hiddenLevel++;
                    const item = fields.get(f.key);
                    const included = {
                        all: true,
                        favorites: favorites.has(f.key),
                        modified: item.modified,
                        restart: f.requires_restart,
                        different: item.different,
                    }[filters.value];
                    wrapper.hidden = changedOnly ? !changed : !allowed || !match || !included;
                    if (!wrapper.hidden) visible++;
                }
                heading.textContent = global && name !== section ? name + " / " + section : section;
                heading.hidden = !global && name === section;
                panel.hidden = !visible;
                if (global) hits += visible;
            }
            group.tab.hidden = !size;
            group.option.hidden = !size;
            group.count.textContent = edits ? edits + " edited" : "";
            if (!first && size) first = name;
        }
        if (groups.get(active).tab.hidden) active = first;
        for (const [name, group] of groups) {
            group.tab.setAttribute("aria-pressed", String(!global && name === active));
            if (!global && name !== active) for (const { panel } of group.panels) panel.hidden = true;
        }
        mobile.options[0].text = changedOnly ? "Unsaved changes" : "Search results";
        mobile.value = global ? "" : active;
        $("#category-title").textContent = changedOnly
            ? "Unsaved changes"
            : query
              ? "Search results"
              : global
                ? filters.selectedOptions[0].textContent
                : active;
        $("#matches").textContent =
            global && !changedOnly
                ? (hits ? hits + (hits === 1 ? " match" : " matches") : "No settings found") +
                  (hiddenLevel ? " · " + hiddenLevel + " hidden at this detail level" : "")
                : "";
        $("#model-actions").hidden = global || active !== "Models";
        $("#next").disabled = !dirty;
        $("#back").textContent = dirty ? "Discard changes" : "Reload from disk";
        $("#changed").hidden = !dirty;
        $("#changed").setAttribute("aria-pressed", String(changedOnly));
        $("#changed").textContent = changedOnly ? "All settings" : "Show changes";
        $("#change-count").textContent = dirty
            ? total +
              (total === 1 ? " unsaved change" : " unsaved changes") +
              (restart ? " · Restart required" : "")
            : "No unsaved changes";
        if (readingsOnly !== true) {
            remember();
            validate();
        }
    };
    $("#changed").onclick = () => {
        changedOnly = !changedOnly;
        search.value = "";
        refreshSettings();
        topOfCategory();
    };
    filters.onchange = () => {
        changedOnly = false;
        refreshSettings();
        topOfCategory();
    };
    mobile.onchange = () => choose(mobile.value);
    depth.onchange = () => {
        if (depth.selectedIndex === 2 && !developer) {
            developer = confirm(
                "Developer settings affect memory limits and recovery. Incorrect values can stop the worker. Show them?"
            );
            if (!developer) depth.selectedIndex = 1;
        }
        refreshSettings();
        topOfCategory();
    };
    search.oninput = () => {
        changedOnly = false;
        refreshSettings();
        topOfCategory();
    };
    search.onkeydown = (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            $("#category-title").focus();
        }
    };
    $("#back").onclick = () => {
        if (!dirty) return location.reload();
        if (!confirm("Discard all unsaved edits in every category?")) return;
        for (const item of fields.values()) item.set(JSON.parse(item.initial));
        showMessage("");
        refreshSettings();
    };
    $("#picker").addEventListener("close", () => refreshSettings());
    $("#hardware").disabled = false;
    $("#hardware").onclick = () => picker("presets");
    $("#models").onclick = () => picker("models");
    refreshSettings();
    updateReadings(model);
    form.hidden = false;
    const params = new URLSearchParams(location.search);
    const category = params.get("category")?.toLowerCase();
    const groupName = [...groups.keys()].find((name) => name.toLowerCase() === category);
    if (groupName) {
        if (groups.get(groupName).tab.hidden) depth.selectedIndex = 1;
        choose(groupName);
    }
    const key = params.get("key");
    if (key) reveal(model.fields.find((f) => f.key === key || f.yaml_path === key)?.key);
    if (recovery?.base && recovery.changes) compare(recovery, model);
}
