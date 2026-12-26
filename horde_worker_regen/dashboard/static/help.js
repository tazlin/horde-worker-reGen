"use strict";
// Builds a support bundle on the worker's computer and offers it as a download.
(() => {
    const button = $("#make-bundle"),
        link = $("#bundle-link"),
        note = $("#bundle-note");
    if (!button) return;
    button.onclick = async () => {
        button.disabled = true;
        link.hidden = true;
        note.textContent = "Gathering the logs. This can take about 15 seconds.";
        try {
            const bundle = await api("/native/api/support-bundle", {});
            link.href = "/native/api/support-bundle/" + encodeURIComponent(bundle.name);
            link.download = bundle.name;
            link.hidden = false;
            note.textContent =
                bundle.name +
                " · " +
                formatBytes(bundle.size_bytes) +
                " · saved in " +
                bundle.folder +
                ". Attach it to your message when you ask for help.";
        } catch (error) {
            note.textContent = error.message;
        } finally {
            button.disabled = false;
        }
    };
})();
