"use strict";
// A page that could not open because the worker had not responded yet reloads once it does.
window.addEventListener("worker-state", ({ detail }) => {
    if (detail.connected && detail.lifecycle_resolved) location.reload();
});
