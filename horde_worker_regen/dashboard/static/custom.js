"use strict";

if ($("#custom")) {
    $("#custom").onclick = () => {
        const dialog = $("#picker"),
            box = $("#options");
        const builder = node("form", null, "stack");
        const name = node("input"),
            baseline = node("select"),
            path = node("input");
        const offer = node("input"),
            error = node("div", null, "error");
        const add = node("button", "Add to form", "primary"),
            cancel = node("button", "Cancel");

        function field(title, input, help) {
            const label = node("label", title);
            input.required = true;
            label.append(input);
            builder.append(label, node("small", help));
        }

        builder.autocomplete = "off";
        builder.append(
            node("h2", "Add a custom model"),
            node("p", "You need the Horde customizer role. The worker checks the file and name when you restart.")
        );
        field("Public model name", name, "Choose a unique name that requesters will recognise.");
        for (const item of model.custom_baselines) {
            baseline.add(new Option(item.label, item.value, false, item.value === "stable_diffusion_1"));
        }
        field("Baseline", baseline, "Select the architecture of this single-file checkpoint.");
        field("Checkpoint file path", path, "Enter the full path to a readable file on the worker machine.");
        offer.type = "checkbox";
        offer.checked = true;
        builder.append(choice(offer, "Offer this model", "Add the name to the models this worker serves."));
        error.role = "alert";
        error.hidden = true;
        cancel.type = "button";
        cancel.onclick = () => dialog.close();
        const actions = node("div", null, "row");
        actions.append(add, cancel);
        builder.append(error, actions);
        builder.onsubmit = async (event) => {
            event.preventDefault();
            add.disabled = true;
            error.hidden = true;
            const record = {
                name: name.value.trim(),
                baseline: baseline.value,
                filepath: path.value.trim().replaceAll("\\", "/"),
            };
            const current = fields.get("custom_models"),
                offered = fields.get("models_to_load");
            const include = offer.checked;
            try {
                const draft = await api(endpoint, {
                    preview: true,
                    revision: model.revision,
                    custom_model: { yaml: current.read(), record },
                });
                if (!dialog.open || !builder.isConnected) return;
                current.set(draft.yaml);
                if (include) offered.set([...new Set([...offered.read(), record.name])]);
                dirty = true;
                dialog.close();
                showMessage("Added " + record.name + " to the form. Review changes, save and restart to use it.");
            } catch (exception) {
                error.textContent = exception.message;
                error.hidden = false;
            } finally {
                add.disabled = false;
            }
        };
        box.replaceChildren(builder);
        dialog.showModal();
        name.focus();
    };
}
