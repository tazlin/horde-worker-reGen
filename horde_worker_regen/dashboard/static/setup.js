"use strict";
// Guided setup: three steps that take a new volunteer from nothing to a running worker.
// form.js contains the fields, the review dialog and saving. This file contains the steps and their wording.
const roles = {
    dreamer: ["Generate images", "Your graphics card makes pictures from the descriptions people send."],
    alchemist: ["Process images", "Upscale, describe or sort images. Works without a graphics card."],
    scribe: ["Generate text", "Run a language model that writes text on request. This is in beta."],
};
// Shorter help than the settings editor uses, written for someone who has never seen these options.
const setupHelp = {
    civitai_api_token:
        "Optional. Some models and all LoRA styles download from Civitai, which requires a free account. Leave this empty to skip them for now.",
    forms: "Each one is a kind of request. Untick any you would rather not serve.",
    text_model: "The worker downloads this model and runs it for you.",
    max_context_length:
        "How much text one request may hold, in tokens. Choosing a model sets this to what the model was measured at.",
    max_length: "The longest response your worker will write, in tokens.",
    nsfw: "This tells AI Horde whether to send generation requests marked as adult. Image processing tasks are separate.",
    api_key: "The key links your worker to your account, so your kudos go to you. Treat it like a password.",
    dreamer_name: "Public. The horde lists your worker under this name.",
    alchemist_name: "Public. It must differ from your other worker names.",
    scribe_name: "Public. It must differ from your other worker names.",
};
const stepNames = ["Choose how to help", "Choose what to offer", "Connect your account"];

function setupField(key, parent, title) {
    const field = model.fields.find((f) => f.key === key);
    if (model.demo && key.endsWith("_name")) field.help = "Choose a different name for each role.";
    else if (model.demo && key === "text_model") field.help = "No model is downloaded.";
    else if (model.demo && key === "nsfw") field.help = "This choice is saved locally with the other sample settings.";
    else if (setupHelp[key]) field.help = setupHelp[key];
    return control(field, $(parent), title);
}
function setupForm() {
    if (model.demo) stepNames[2] = "Name the simulated workers";
    const cpu = model.cpu_only;
    const available = model.keep_images || model.presets.some((p) => p.selectable);
    $("#recommendation").textContent = model.demo
        ? "The simulation uses sample hardware. It cannot measure the worker computer's performance."
        : cpu
          ? "This installation uses the CPU. Start with image processing. Generating images needs graphics card support."
          : !available
            ? "No image preset is available right now. Start with image processing or check disk space."
            : "Start with one option. If you're unsure about your graphics card, image processing also works without one.";
    $("#image-recommendation").textContent = model.image_recommendation;
    $("#image-recommendation").hidden = !model.image_recommendation;
    for (const [key, [label, description]] of Object.entries(roles)) {
        const input = node("input");
        input.type = "checkbox";
        input.id = key;
        input.disabled = key === "dreamer" && cpu;
        input.checked = !input.disabled && model.fields.find((f) => f.key === key).value;
        if (model.incomplete && (cpu || !available) && key !== "scribe") input.checked = key === "alchemist";
        const wrapper = choice(input, label, input.disabled ? "Needs an installation with graphics card support." : description);
        fields.set(key, { el: input, wrapper, read: () => input.checked, f: { label } });
        $("#roles").append(wrapper);
    }
    if (model.keep_images)
        model.presets.unshift({
            id: "keep", title: "Keep current image settings", selectable: true,
            offer: "Keep your existing models and features.", stance: "", disk: "", models: []
        });
    for (const p of model.presets) {
        const input = node("input");
        input.type = "radio";
        input.name = "preset";
        input.value = p.id;
        input.disabled = !p.selectable;
        input.checked = p.id === (model.keep_images ? "keep" : "recommended") && p.selectable;
        const card = choice(input, p.title + (p.selectable ? "" : " · unavailable"), p.offer);
        $("div", card).append(node("small", p.stance), node("small", p.disk, "disk"));
        if (p.models.length) {
            const list = node("details");
            list.append(node("summary", p.models.length === 1 ? "1 model" : p.models.length + " models"), node("small", p.models.join(", ")));
            $("div", card).append(list);
        }
        $("#presets").append(card);
    }
    if (!form.elements.preset.value && $("#presets input:enabled")) $("#presets input:enabled").checked = true;
    setupField("civitai_api_token", "#token", "Civitai token");
    const tasks = model.fields.find((f) => f.key === "forms");
    // Captions need a second model, so they start unticked unless this worker already loads it.
    const captions = model.fields.find((f) => f.key === "alchemy_caption_enabled").value;
    const offered = tasks.value?.length ? tasks.value : tasks.choices;
    tasks.value = offered.filter((task) => task !== "caption" || captions);
    setupField("forms", "#alchemy", "Requests to accept");
    if (!model.demo)
        setupField("text_backend_managed", "#text-service", "Let the worker download and run the text model");
    setupField("text_model", "#text-model", "Language model");
    setupField("max_context_length", "#text-advanced", "Context length");
    setupField("max_length", "#text-advanced", "Longest response");
    setupField("nsfw", "#content", "Accept adult (NSFW) requests");
    setupField("api_key", "#identity", model.demo ? "Sample account" : "Your AI Horde API key");
    for (const [key, title] of Object.entries({
        dreamer: "Name for your image worker",
        alchemist: "Name for your image processing worker",
        scribe: "Name for your text worker",
    }))
        setupField(key + "_name", "#identity", title).dataset.role = key;
    fields.get("text_model").el.onchange = () => {
        const m = model.text_models.find((m) => m.name === value("text_model"));
        if (m?.context) fields.get("max_context_length").set(m.context);
        if (m) fields.get("max_length").set(512);
        update();
    };
    const list = $("#steps");
    for (const name of stepNames) list.append(node("li", name));
    $("#begin").disabled = false;
    $("#begin").onclick = () => move(0);
    $("#back").onclick = () => move(step - 1);
    update();
}
function update() {
    for (const el of $$("[data-role]")) el.hidden = !value(el.dataset.role);
    $("#sharing").hidden = !(value("dreamer") && value("scribe"));
    $("#content").hidden = !value("dreamer") && !value("scribe");
    $("#token").hidden = model.demo || ["essentials", "keep"].includes(form.elements.preset.value);
    const managed = model.demo || value("text_backend_managed");
    $("#text-model").hidden = $("#model-note").hidden = !managed;
    $("#text-note").textContent = model.demo
        ? "The simulation uses a sample text model."
        : managed
          ? "The worker downloads the model you choose and the program that runs it."
          : "The worker connects to your existing text service. Check its address in Settings.";
    const m = model.text_models.find((m) => m.name === value("text_model"));
    $("#model-note").textContent = model.demo ? "" : m
        ? m.footprint_mb
            ? "Measured to need about " + (m.footprint_mb / 1024).toFixed(1) + " GB of memory at " + m.context + " tokens of context."
            : "The memory needed by this model has not been measured yet."
        : model.text_models.length
          ? ""
          : "The list of models did not load. Check your internet connection, or set up a model you already have in Settings.";
}
function move(i) {
    step = i;
    showMessage("");
    $("#welcome").hidden = i >= 0;
    form.hidden = i < 0;
    steps.forEach((s, n) => (s.hidden = n !== i));
    $$("#steps li").forEach((item, n) => {
        item.classList.toggle("done", n < i);
        if (n === i) item.setAttribute("aria-current", "step");
        else item.removeAttribute("aria-current");
    });
    $("#next").textContent = i === 2 ? "Review" : "Continue";
    if (i >= 0) $("h2", steps[i]).focus();
    window.scrollTo(0, 0);
}
// Throws with a sentence for the volunteer when the current step is not ready to leave.
function validateSetupStep() {
    if (step === 0 && !Object.keys(roles).some(value)) throw Error("Choose at least one way to help.");
    if (step === 2) {
        // The server checks these again. Checking here lets the message use the page's label for the
        // field, and moves the cursor to it.
        const missing = (key, message) => {
            const item = fields.get(key);
            if (item.el.disabled || value(key)) return;
            item.el.focus();
            throw Error(message);
        };
        if (!model.fields.find((f) => f.key === "api_key").configured)
            missing("api_key", "Paste your AI Horde API key to continue.");
        for (const [key, [label]] of Object.entries(roles))
            if (value(key)) missing(key + "_name", "Give your worker a name for “" + label + "”.");
    }
    if (step !== 1) return;
    if (value("alchemist") && !value("forms").length) throw Error("Choose at least one kind of image processing request.");
    if (value("dreamer") && !form.elements.preset.value)
        throw Error("No image preset is available. Check the model list and disk space, or choose a different way to help.");
    if (value("scribe") && (model.demo || value("text_backend_managed")) && !value("text_model"))
        throw Error("Choose a language model.");
}
// Settings that follow from the volunteer's choices and are not shown as controls.
function setupDerived(changes) {
    if (changes.scribe && model.demo) changes.text_backend_managed = true;
    if (!changes.text_backend_managed) delete changes.text_model;
    if (changes.alchemist) changes.alchemy_caption_enabled = (changes.forms || []).includes("caption");
}
function setupSummary(summary, pending) {
    const line = (title, text) => {
        const p = node("p");
        p.append(node("strong", title), " " + text);
        summary.append(p);
    };
    if (value("dreamer")) {
        const p = model.presets.find((p) => p.id === pending.preset);
        const selection = p.id === "keep" ? "Keep your current image settings." : "Use the " + p.title + " preset. " + p.disk;
        line("Generate images", "as “" + value("dreamer_name") + "”. " + selection);
    }
    if (value("alchemist")) {
        const field = model.fields.find((f) => f.key === "forms");
        const tasks = value("forms").map((task) => field.choice_labels[field.choices.indexOf(task)] || task);
        line(
            "Process images",
            "as “" + value("alchemist_name") + "”. " + tasks.join(" · ")
        );
    }
    if (value("scribe")) {
        const m = model.text_models.find((m) => m.name === value("text_model"));
        const size = model.demo ? "" : m?.on_disk ? " Already installed." : m?.size_bytes
            ? " Model download of " + formatBytes(m.size_bytes) + "." : " Download size unknown.";
        const service = pending.changes.text_backend_managed
            ? "the worker-managed model " + value("text_model") + "." + size
            : "your existing text service.";
        line("Generate text", "as “" + value("scribe_name") + "” with " + service);
        line("Text limits", value("max_context_length") + " tokens of context and up to " + value("max_length") + " tokens per response.");
    }
    if (value("dreamer") || value("scribe"))
        line("Generation requests marked as adult", value("nsfw") ? "are accepted." : "are off.");
}
