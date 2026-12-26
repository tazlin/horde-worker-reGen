"use strict";
// The form behind both guided setup and the settings editor: one control per field, a review step that
// asks the server to validate the edit, and a save that is refused if the file changed meanwhile.
// setup.js and settings.js supply what differs between the two pages.
const setup = document.body.dataset.view === "setup";
const endpoint = "/native/api/" + (setup ? "setup" : "config");
const form = $("#editor"),
    fields = new Map(),
    steps = $$(".step");
let model,
    step = -1,
    dirty = false,
    review,
    developer = false;
function node(tag, text, cls) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
}
function choice(input, title, desc) {
    const label = node("label", null, "choice card"),
        body = node("div");
    body.append(node("strong", title), node("small", desc));
    label.append(input, body);
    return label;
}
function control(f, parent, title = f.label, registry = fields) {
    const wrapper = node("div", null, "field");
    const multi = f.kind === "select_multi",
        list = ["str_list", "model_list"].includes(f.kind);
    const select = f.kind === "select" || (setup && f.key === "text_model");
    const el = node(multi ? "fieldset" : list || f.kind === "yaml" ? "textarea" : select ? "select" : "input");
    el.id = (registry === fields ? "field-" : "override-") + f.key;
    const label = node(multi ? "legend" : "label", title + (f.unit ? " (" + f.unit + ")" : ""));
    label.htmlFor = el.id;
    if (multi) {
        el.append(label);
        for (const [idx, v] of f.choices.entries()) {
            const input = node("input"),
                row = node("label", null, "row");
            input.type = "checkbox";
            input.value = v;
            row.append(input, f.choice_labels[idx] || v);
            el.append(row);
        }
        wrapper.append(el);
    } else if (f.kind === "bool") {
        el.type = "checkbox";
        label.className = "row";
        label.prepend(el);
        wrapper.append(label);
    } else {
        if (select) {
            if (f.key === "text_model") {
                el.add(new Option("Choose a model…", ""));
                for (const m of model.text_models)
                    el.add(
                        new Option(m.name + " · " + (m.on_disk ? "Installed" : formatBytes(m.size_bytes)), m.name)
                    );
            } else for (const [i, v] of f.choices.entries()) el.add(new Option(f.choice_labels[i] || v, v));
        } else if (f.secret) {
            el.type = "password";
            el.autocomplete = "new-password";
            el.placeholder = f.configured ? "Saved · Leave blank to keep" : "";
        } else if (["float", "int"].includes(f.kind)) {
            el.type = "number";
            el.step = f.kind === "int" ? "1" : "any";
            if (f.minimum != null) el.min = f.minimum;
            if (f.maximum != null) el.max = f.maximum;
        } else if (f.key === "text_model") {
            const dl = node("datalist");
            dl.id = "text-models";
            el.setAttribute("list", dl.id);
            el.addEventListener(
                "focus",
                async () => {
                    try {
                        const names = await api("/native/api/text-models");
                        for (const name of names) dl.append(new Option(name, name));
                        if (names.length) return;
                    } catch (error) {
                        console.warn("Text model suggestions unavailable", error.message);
                    }
                    wrapper.append(node("small", "Suggestions unavailable. You can enter a model name manually."));
                },
                { once: true }
            );
            wrapper.append(dl);
        }
        wrapper.append(label, el);
    }
    const help = node(
        "small",
        (list && !/one per line/i.test(f.help) ? "One entry per line. " : "") +
            f.help
    );
    wrapper.append(help);
    help.id = el.id + "-help";
    el.setAttribute("aria-describedby", help.id);
    function set(value) {
        if (multi) for (const input of $$("input", el)) input.checked = (value || []).includes(input.value);
        else if (f.kind === "bool") el.checked = !!value;
        else el.value = list ? (value || []).join("\n") : (value ?? "");
    }
    function read() {
        if (multi) return $$("input:checked", el).map((item) => item.value);
        if (f.kind === "bool") return el.checked;
        if (list)
            return el.value
                .split("\n")
                .map((t) => t.trim())
                .filter(Boolean);
        if (el.type === "number" && el.value === "") return null;
        return el.value.trim();
    }
    set(f.value);
    // Keep the catalogue for the settings input when the layout moves its label.
    if (!setup && f.key === "text_model") parent.append($("datalist", wrapper));
    registry.set(f.key, { el, wrapper, f, set, read, initial: JSON.stringify(read()) });
    parent.append(wrapper);
    if (model.demo && f.secret) {
        el.disabled = true;
        el.placeholder = "Disabled during simulation";
        help.textContent = "The simulation uses sample credentials.";
    }
    if (!model.demo && setup && (f.key === "api_key" || f.key.endsWith("_name")))
        el.onblur = async () => {
            const value = read();
            if (!value) return;
            try {
                const r = await api("/native/api/check", { key: f.key, value });
                if (value !== read()) return;
                help.textContent =
                    r.status === "ok"
                        ? "Looks good."
                        : r.status === "problem"
                          ? f.secret
                              ? "The Horde did not accept this key. Check your entry."
                              : "Already registered. Use this name only if it belongs to you."
                          : "Unable to verify now. The worker will check on start.";
            } catch {
                help.textContent = "Verification unavailable. You can still save.";
            }
        };
    return wrapper;
}
const value = (k) => fields.get(k).read();
async function gpuPicker(field) {
    const dialog = $("#picker"),
        box = $("#options"),
        device = node("input"),
        select = node("select"),
        panel = node("div"),
        error = node("p", null, "error");
    device.type = "number";
    device.min = 0;
    device.value = 0;
    const close = node("button", "Done");
    close.onclick = () => dialog.close();
    box.replaceChildren(close, "Reading settings…");
    dialog.showModal();
    const request = (changes) =>
        api(endpoint, {
            preview: true,
            revision: model.revision,
            gpu_override: { yaml: field.read(), ...changes },
        });
    let draft;
    try {
        draft = await request({});
    } catch (e) {
        box.replaceChildren(close, e.message);
        return;
    }
    const deviceLabel = node("label", "GPU number"),
        keyLabel = node("label", "Setting");
    deviceLabel.append(device);
    keyLabel.append(select);
    for (const f of model.gpu_fields) select.add(new Option(f.section + " · " + f.label, f.key));
    const apply = node("button", "Set override", "primary"),
        remove = node("button", "Use global value");
    const actions = node("div", null, "row"),
        summary = node("small");
    actions.append(apply, remove, close);
    error.hidden = true;
    box.replaceChildren(node("h2", "Per-card settings"), deviceLabel, keyLabel, summary, panel, error, actions);
    const controls = new Map();
    function render() {
        const f = model.gpu_fields[select.selectedIndex],
            existing = draft.cards[device.value] || {};
        panel.replaceChildren();
        const global = fields.get(f.key)?.read() ?? f.value;
        const row = control({ ...f, value: existing[f.key] ?? global }, panel, f.label, controls);
        row.prepend(node("code", "gpu_overrides." + device.value + "." + f.key, "config-key"));
        remove.disabled = !Object.hasOwn(existing, f.key);
        summary.textContent = "Overrides on this card · " + (Object.keys(existing).join(", ") || "None");
    }
    async function change(inherit) {
        error.hidden = true;
        apply.disabled = remove.disabled = true;
        try {
            draft = await request({
                device: device.valueAsNumber,
                key: select.value,
                value: controls.get(select.value).read(),
                inherit,
            });
            field.set(draft.yaml);
            dirty = true;
            render();
        } catch (e) {
            error.textContent = e.message;
            error.hidden = false;
            remove.disabled = false;
        } finally {
            apply.disabled = false;
        }
    }
    device.onchange = select.onchange = render;
    apply.onclick = () => change(false);
    remove.onclick = () => change(true);
    render();
}
async function picker(type) {
    const dialog = $("#picker"),
        box = $("#options"),
        close = node("button", "Cancel");
    close.onclick = () => dialog.close();
    box.replaceChildren(close, "Loading…");
    dialog.showModal();
    try {
        const data = await api("/native/api/" + type);
        box.replaceChildren(close);
        if (!data.length) {
            box.append("Catalogue unavailable. Try again later.");
            return;
        }
        const list = node("div", null, "stack scroll"),
            apply = node("button", "Apply to form", "primary");
        if (type === "models") {
            const search = node("input");
            search.placeholder = "Find a model";
            search.ariaLabel = search.placeholder;
            const selected = new Set(value("models_to_load"));
            function filter() {
                list.replaceChildren();
                for (const m of data
                    .filter((m) => m.name.toLowerCase().includes(search.value.toLowerCase()))
                    .slice(0, 100)) {
                    const input = node("input");
                    input.type = "checkbox";
                    input.checked = selected.has(m.name);
                    input.onchange = () => (input.checked ? selected.add(m.name) : selected.delete(m.name));
                    list.append(
                        choice(
                            input,
                            m.name,
                            [m.baseline, m.nsfw ? "Adult" : "", m.on_disk ? "Installed" : formatBytes(m.size_bytes)]
                                .filter(Boolean)
                                .join(" · ")
                        )
                    );
                }
            }
            search.oninput = filter;
            box.append("Add or remove image models. Existing rules are kept. Showing up to 100 matches.", search);
            filter();
            apply.onclick = () => {
                fields.get("models_to_load").set([...selected]);
                dirty = true;
                dialog.close();
            };
        } else {
            const select = node("select");
            select.ariaLabel = "Hardware preset";
            data.forEach((p) => select.add(new Option(p.label)));
            box.append(select);
            select.onchange = () => {
                const p = data[select.selectedIndex];
                list.replaceChildren(node("p", p.description), ...p.warnings.map((w) => node("small", w)));
                const chosen = [];
                for (const c of p.changes.filter((c) => c.changed && fields.has(c.key))) {
                    const input = node("input");
                    input.type = "checkbox";
                    input.checked = c.selected;
                    input.disabled = fields.get(c.key).f.risk_level === "dangerous" && !developer;
                    if (input.disabled) input.checked = false;
                    chosen.push({ c, input });
                    list.append(choice(input, c.label + " · " + c.current + " → " + c.value, c.rationale));
                }
                apply.onclick = () => {
                    for (const { c, input } of chosen) if (input.checked) fields.get(c.key).set(c.value);
                    dirty = true;
                    dialog.close();
                };
            };
            select.onchange();
        }
        box.append(list, apply);
    } catch (e) {
        box.replaceChildren(close, e.message);
    }
}
function draft() {
    const changes = {};
    for (const [key, item] of fields) {
        if (setup) {
            // Earlier wizard steps are hidden during review. Only omit disabled roles.
            const role = item.wrapper.closest("[data-role]")?.dataset.role;
            if (role && !value(role)) continue;
            if (key === "civitai_api_token" && $("#token").hidden) continue;
            if (key === "nsfw" && $("#content").hidden) continue;
        }
        if (setup || JSON.stringify(item.read()) !== item.initial) changes[key] = item.read();
    }
    if (setup) setupDerived(changes);
    return {
        revision: model.revision,
        changes,
        developer,
        preset: setup ? form.elements.preset.value : undefined,
    };
}
form.oninput = (e) => {
    if (e.target.closest(".field,.choice")) dirty = true;
    if (setup) update();
    else if (e.target.closest(".field")) refreshSettings();
};
form.onsubmit = async (event) => {
    event.preventDefault();
    showMessage("");
    $("#next").disabled = true;
    try {
        if (setup) validateSetupStep();
        if (setup && step < 2) {
            move(step + 1);
            return;
        }
        const pending = draft();
        const result = await api(endpoint, { ...pending, preview: true });
        if (JSON.stringify(pending) !== JSON.stringify(draft()))
            throw Error("You changed something while it was being checked. Press Review again.");
        const summary = $("#summary");
        summary.replaceChildren();
        if (setup) {
            setupSummary(summary, pending);
        } else {
            if (!result.changed.length) {
                showMessage("No changes to save.");
                return;
            }
            for (const key of result.changed) {
                const { f, read } = fields.get(key);
                summary.append(
                    node(
                        "p",
                        f.label +
                            " · " +
                            (f.secret ? "Replace saved credential" : String(f.value ?? "Default") + " → " + read())
                    )
                );
            }
        }
        if (result.restart.length && !setup && !model.demo)
            summary.append(
                node(
                    "p",
                    "Restart required for " + result.restart.map((k) => fields.get(k).f.label).join(", "),
                    "notice"
                )
            );
        for (const warning of result.warnings) summary.append(node("p", warning, "notice"));
        if (!setup) {
            $("#save-apply").hidden = model.demo || !result.running;
            $("#save-apply").textContent = result.restart.length ? "Save and restart" : "Save and reload";
            $("#save-apply").onclick = () => save(false, result.restart.length ? "restart" : "reload");
        }
        if (setup && model.demo) {
            $("#save").textContent = result.simulating ? "Save changes" : "Save and start simulation";
            $("#later").hidden = result.simulating;
        }
        $("#save").onclick = () => save(setup && !result.simulating);
        $("#save-error").hidden = true;
        review = pending;
        $("#review").showModal();
    } catch (e) {
        showMessage(e.message, true);
        if (!setup && e.status === 409) $("#conflict").hidden = false;
        if (!setup) $("#feedback").scrollIntoView({ block: "center" });
    } finally {
        $("#next").disabled = !setup && !dirty;
    }
};
$("#cancel").onclick = () => $("#review").close();
$("#review").oncancel = (event) => {
    if ($("#save").disabled) event.preventDefault();
};
$("#review").onclose = () => {
    review = null;
};
async function save(start, action) {
    for (const b of $$("#review button")) b.disabled = true;
    let saved = false;
    try {
        const result = await api(endpoint, review);
        saved = true;
        dirty = false;
        if (setup) {
            if (start && !result.simulating) {
                await api("/native/api/action", { action: "start" });
                location.replace("/native?view=starting");
                return;
            }
            location.replace("/native?view=home");
        } else {
            $("#review").close();
            model.revision = result.revision;
            for (const item of fields.values()) {
                if (item.f.secret && item.read()) {
                    item.f.configured = true;
                    item.set("");
                    item.el.placeholder = "Saved · Leave blank to keep";
                }
                item.initial = JSON.stringify(item.read());
                item.f.value = item.read();
            }
            refreshSettings();
            if (action) {
                const response = await api("/native/api/control", { action });
                showMessage("Settings saved. " + response.message);
            } else
                showMessage(
                    model.demo
                        ? "Settings saved until the dashboard server closes."
                        : result.restart.length
                          ? "Saved. Restart from Worker controls to apply all changes."
                          : "Settings saved."
                );
        }
    } catch (e) {
        if (saved) {
            $("#review").close();
            showMessage(
                setup
                    ? "Your setup is saved, but the worker did not start. Go to Home and press Start."
                    : "Settings saved. Could not request " + action + ". " + e.message,
                true
            );
        } else if (!setup && e.status === 409) {
            $("#review").close();
            $("#conflict").hidden = false;
            $("#rebase").focus();
        } else {
            $("#save-error").textContent = e.message;
            $("#save-error").hidden = false;
        }
    } finally {
        for (const b of $$("#review button")) b.disabled = false;
    }
}
if (setup) $("#later").onclick = () => save(false);
window.addEventListener("beforeunload", (e) => {
    if (dirty) {
        e.preventDefault();
        e.returnValue = true;
    }
});
api(endpoint)
    .then((data) => {
        model = data;
        if (setup) setupForm();
        else settingsForm();
        $("#loading").hidden = true;
    })
    .catch((e) => {
        $("#loading").textContent = e.message;
    });
