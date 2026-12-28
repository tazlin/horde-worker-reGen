# Dashboard parity

Every worker task available in the browser must also be possible from the terminal dashboard.
A terminal user can work entirely over SSH. Opening the browser, editing YAML or using a separate
CLI is not a substitute for a missing TUI control. Aim to offer terminal features in the browser too.

Use **Ctrl+P** in the terminal to find tabs and commands. Config and some advanced tools require
access to the worker's own files. Compare the two interfaces with the same permissions and mode.
For setup and key bindings, see [Use the dashboard](../how-to/use-the-dashboard.md).

| Browser page | Terminal destination | Tasks to verify |
| --- | --- | --- |
| `home` | Overview, Control | Read progress, contributions and recovery guidance. Start, stop, pause, resume or take a timed break. |
| `activity` | Overview, Live, Control | Follow requests and process states. Change detail level. Toggle maintenance for one worker name or all names. |
| `setup` | Getting started | Choose roles, models, processing tasks, content permissions and public names. Review, save and start or save for later. |
| `settings` | Config | Search, compare, review, validate and save. Manage favorites, defaults, drafts, overrides and models. |
| `history` | Config → Find / history | Save a version, compare, restore selected fields, export or import a portable profile. |
| `control` | Control, Downloads, Config | Start, stop, restart, auto-start, pause or resume. Reload settings, hold intake for downloads, go live and set maintenance. |
| `availability` | Control | Take a break, set quiet hours, manage automatic pauses and limit simultaneous image jobs. |
| `downloads` | Downloads | Inspect progress and failures, pause, resume, change rate or priority and fetch selected missing models. |
| `stats` | Stats, Overview | Inspect totals, card earnings, charts and numeric samples. Toggle export and compare earlier sessions. |
| `gpus` | GPUs, Stats | Inspect memory, activity, available slots and startup measurements. |
| `live` | Live | Inspect processes, host memory and per-role usage. |
| `insights` | Insights, Stats | Review recommendations, evidence and the model pool. |
| `logs` | Logs | Choose a log, search by level or text and follow updates. |
| `diagnostics` | Diagnostics | Analyze recent or all sessions and inspect findings and remedies. |
| `benchmark` | Benchmark | Choose checks, preview, run, cancel, compare reports, apply suggestions or restore known good limits. |
| `help` | ?, Logs | Find explanations and generate a redacted support bundle. |

Browser launch choices live under **Config → Dashboard** in the terminal. Browser-specific actions
such as downloading a file can use an equivalent terminal workflow such as saving the file locally.

## Check the same task in both dashboards

The paired status tests in `tests/tui/test_home_workflows.py` show the same worker in
Chromium and Textual. Check both the explanation and the next action for each state.
The break workflow in `tests/tui/test_native_browser.py` starts a break in one dashboard
and ends it in the other, then reverses the roles. Quiet hours and server maintenance stay in place.
Use these tests as patterns for controls that can be operated from either client.

## Adding a feature

1. Identify the worker decision or projection that both clients can share. Keep authority checks
   and credential handling at the operation boundary.
2. Provide keyboard access in the TUI and a discoverable path in the browser. Include feedback for
   an unavailable worker, a rejected command and a successful change.
3. Update this table and exercise the task in both clients. The inventory test catches new pages
   and command registrations. It cannot prove that controls work or that a new option on an existing
   page is reachable. Use Textual pilot and Chromium tests for those checks.
