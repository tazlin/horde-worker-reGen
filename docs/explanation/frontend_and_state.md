# Frontend and Durable State

- [Frontend and Durable State](#frontend-and-durable-state)
    - [Two ways to run the worker](#two-ways-to-run-the-worker)
    - [The supervisor channel](#the-supervisor-channel)
    - [Terminal, served, and attached modes](#terminal-served-and-attached-modes)
    - [The browser dashboard](#the-browser-dashboard)
    - [Worker-owned stats history](#worker-owned-stats-history)
    - [The Getting started page](#the-getting-started-page)
    - [Worker identity preflight](#worker-identity-preflight)
    - [Durable app state](#durable-app-state)
    - [See also](#see-also)

The inference engine described in the rest of these docs is headless. On top of
it sits an optional supervising **frontend** (the dashboard most users see) and a
small amount of **durable state** the application remembers between runs. This
page describes both and the channel that connects them to the worker.

## Two ways to run the worker

| Entry point | Console script | Role |
| ----------- | -------------- | ---- |
| `run_worker.py` | `run_worker` | The headless worker. Unchanged by the frontend; this is what the TUI launches under the hood and what servers/automation run directly. |
| `tui/app.py` | `horde-worker` | The Textual dashboard. Launches and supervises the worker as a **child process** and renders its live state. |

The headless path is fully self-sufficient; the TUI is purely additive. See
[Run headless](../how-to/run-headless.md) and
[Use the dashboard](../how-to/use-the-dashboard.md).

## The supervisor channel

A supervising frontend launches the worker as a child and holds one end of a
duplex pipe. [`supervisor_channel.py`][horde_worker_regen.process_management.ipc.supervisor_channel]
defines the structured protocol over it:

- The worker pushes
  [`WorkerStateSnapshot`][horde_worker_regen.process_management.ipc.supervisor_channel.WorkerStateSnapshot]
  objects at a steady cadence (the same data the overview, per-process view, and
  Downloads tab render), including an `orchestration_intent` summary (what the
  scheduler/popper is doing next and why), a `work_ledger` of active/recent job
  state (including post-processing stage rows and each active image job's current pop-order),
  post-processing lane counters, a `SystemMemorySnapshot` (machine total/available
  RAM plus per-role worker RSS) and a `per_card` list of
  [`CardSnapshot`][horde_worker_regen.process_management.ipc.supervisor_channel.CardSnapshot]
  (one per driven GPU: VRAM headroom, inference contexts, whole-card residency, and
  per-card fault/unservable-model health) that the GPUs tab and the Overview per-card
  strip render. On a worker that
  [counts intake per card](../how-to/run-multiple-gpus.md#concurrency-and-intake-are-per-card), it
  also holds the card's intake state. The GPUs tab's Intake column shows it at every level, and the
  Overview strip shows it in details density in the same words. Each `ProcessSnapshot` also includes the `device_index` of the card its
  slot is pinned to. A single-GPU host reports exactly one `CardSnapshot`. GPU duty is carried both
  per card (`gpu_utilization_mean_percent_per_card`, `gpu_utilization_busy_fraction_per_card` and
  `gpu_utilization_samples_per_card`, keyed by device index) and as the long-standing worker-wide
  scalars, which are reductions across the driven cards. The snapshot also carries
  worker-owned stats data: the latest one-second `StatsSample`, bounded stats-history backfill for
  reconnecting frontends, model/baseline `StatsRollupRow` tables, `StatsExportState` for the JSONL
  export toggle and disk-size warning, and `card_earning`, the trailing earning window's per-model rates,
  bands and verdicts, each card's time and the window's last restart (see
  [Stats export](../reference/stats.md#card-earning-on-the-supervisor-snapshot)). A scribe worker's snapshot also includes its text flow: jobs in
  flight, the session's submitted and faulted totals, whether the backend's readiness gate has passed,
  and the model, context length and generation length being advertised, with `scribe`, `scribe_name` and
  `text_backend_managed` on the config summary. The summary carries all three role flags (`dreamer`,
  `alchemist`, `scribe`) and owns the worker's display identity: `enabled_worker_names` returns the enabled
  roles' horde names in the order dreamer, alchemist, scribe, and `worker_display_name` joins them. Every
  surface that names the worker reads one of those two, so the status bar, the identity lines, the API
  health row and the browser page cannot disagree about who the worker is, and a role that is switched off
  is never named. Each `RecentJobRecord` names the workload that produced it (a `WorkloadKind`
  value carried as a plain string, so this module stays free of the scheduling package's import chain),
  which is what lets a recent-jobs row tell an image job, an alchemy form and a text generation apart.
  The headline job counters (`num_jobs_popped`, `num_jobs_submitted`, `num_jobs_faulted`,
  `jobs_in_progress`, `seconds_since_last_pop`) are the whole worker's across every workload, summed once
  in the snapshot builder rather than per renderer, so a scribe-only or alchemist-only worker's header, hero
  and Stats tab do not read zero while its own counters climb. Each flow contributes its delivered submits
  plus its fault reports, matching what the image job tracker's movement counter means; the same totals feed
  the stats sample and the durable `WorkerRunRecord`, which is what judges a session productive.
  Horde maintenance is per logical worker: each enabled role registers under its own name with its own
  flags, carried in `worker_details_by_workload`, and `SET_SERVER_MAINTENANCE` names the workers it
  addresses through `server_maintenance_workloads` (None for all); the aggregate flags are any-of.
  `num_jobs_popped` is cumulative, counted at each flow's pop site; `jobs_in_hand` is the work held at an
  instant, every image job from pop to submit plus the other flows' in-flight work, which the per-stage
  fields split for the image part only.
  `num_process_recoveries` counts the child processes the session has replaced and only ever rises, so
  `last_process_recovery_time` and `last_process_recovery_lane` travel beside it: without them a frontend
  cannot tell a lane cycling now from one replaced once at startup, and the bounded event ring below has
  evicted a startup recovery long before the session ends. The dashboard's health checklist reads the pair
  to warn while a replacement is recent and report the count as information afterwards.
  `pop_gate` and `pop_gate_since` include the gate that ended the image popper's last cycle and when it engaged.
  The Now line and the overview show them, and the overview's pipeline strip marks the Safety stage while the
  gate is `no_safety_process`, which the popper records when no safety process is serving and no deliberate
  safety rebuild is in progress. The
  whole-worker `seconds_since_last_pop` is the youngest flow's figure, so a text pop seconds ago would hide an
  image intake silent for an hour. `seconds_since_last_pop_per_workload` carries each flow's own figure, read
  from the `last_pop_time` every registered `FlowCoordinator` exposes. On a worker serving several flows the
  overview's activity line names each served flow's last pop and the phone hero shows the flow furthest
  behind. A single-role worker keeps the one figure. `pop_liveness` is the pop-liveness sentinel's verdict on
  the image intake: a level (`warn`, `error`, or none), the seconds since a pop attempt last concluded against
  the horde, and the line the sentinel logs. The worker applies its own bounds and exemptions, logs from this
  value and publishes it. The health checklist's Pop intake row renders it, and a verdict leads the headline
  as "Image intake held for ..." ahead of the serving headline, with any work that goes on without the image
  intake named after the sentinel's line. The dashboard holds no pop-liveness bound of its own.
  `post_processing_offered` is the `allow_post_processing` value the last image pop request carried, and
  `post_processing_offer_withheld_reason` names the first condition that forced it off (config, per-card
  advertising, the fault breaker, the arbiter's headroom ruling, the paused lane, readiness or commitment
  depth). The configured flag alone does not say what the horde was told. The health checklist warns while
  the config enables post-processing and the offer is withheld for a reason other than the fault breaker,
  which has its own row, and the headless status line appends the effective offer when it differs.
  The snapshot is versioned by `SUPERVISOR_PROTOCOL_VERSION`
  (currently 36) so a frontend can detect a mismatch with a worker built from different code.

### The event ring

`recent_events` is a bounded ring of
[`WorkerEvent`][horde_worker_regen.process_management.ipc.supervisor_channel.WorkerEvent] entries, oldest
first, capped at `RECENT_EVENTS_IN_SNAPSHOT` (40). Each entry is one transition the worker made: a pop, a
preload starting and becoming resident, a job finished or faulted, the text backend launched, ready or
restarted, a process recovered, a download finished, maintenance and pop backoff beginning and ending. The
whole ring rides every snapshot, so the bound is the payload's bound and no consumer slices it.

Three rules make it readable:

- **Every event is recorded where its transition happens**, by the site that already made the decision, so
  the ring is a history rather than a difference between sampled snapshots. The finished-job kinds are
  recorded in `WorkerRunMetrics` beside the per-job record, which is why the ring and `recent_jobs` cannot
  disagree about a job.
- **A state's edge is the event.** Maintenance, pop backoff and a model's residency are all reported
  repeatedly by their own sites, so each one records only a change of value: a worker refused every pop for
  an hour of maintenance contributes one entry and one exit, not one per pop.
- **`sequence` is monotonic per worker session**, starting at 1. A frontend keeps the highest sequence it
  has shown; an event at or below it has been shown, and a ring whose lowest sequence is above it proves
  events were evicted before that frontend saw them, which is what lets a reconnecting dashboard show what
  arrived instead of repeating or silently skipping work. A benchmark level boundary clears the ring with
  the records it describes and deliberately does not restart the sequence.

One payload class (`WorkerEventPayload`: `process_id`, `device_index`, `count`, `detail`) serves every kind
rather than a subclass per kind, so a consumer reads the ring as a list of one model and a kind it does not
recognise still renders what it can. The Simple home's feed and the browser page's Recent section both
render `event_sentence`, so one transition reads the same wherever it is shown; pops and first backend
launches are on the ring but have no sentence, because one line per accepted request would crowd out every
kind that explains a session.

### One work ledger for three workloads

`WorkLedgerEntry` has a `workload`, and the ledger holds every unit of work the worker has in hand:
image jobs first in pop order, then an alchemist's active forms, then a scribe's in-flight generations.
The alternative, a list per workload, would give every surface that shows work a second data path for
each new one, and each of them already renders one list.

What a row's progress figures count is not the same across the three, so the row says so through
`progress_unit`. An image job counts sampler steps, which is what the column has always meant and what a
reader assumes, so `steps` renders without a unit word. A text generation counts tokens where its
backend has a per-request statistics route, measured against the generation length the request asked
for, and otherwise the stream records that have arrived, which is not a token count and has no total:
that row renders an indeterminate bar rather than a fraction nothing supports. `iterations_per_second`
is the same field carrying whichever rate the row's own unit implies, and stays unset where the flow has
no measured figure rather than being derived from the text.

A text row has no `process_id` and no `device_index`. Its generation runs in a separate program reached
over HTTP, so there is no lane holding it, and naming one would point an operator at a process doing
something else. `progress_age_seconds` is filled only where the flow watches work arrive continuously,
which is what lets a dashboard tell a generation that stopped from one that is slow; an image job's
staleness is read from its process's heartbeat instead.
- The worker drains
  [`SupervisorControlMessage`][horde_worker_regen.process_management.ipc.supervisor_channel.SupervisorControlMessage]
  commands each loop tick (start/stop intent, download pause/resume and rate
  limit, stats JSONL export enable/disable, etc.). Server-side maintenance is reported separately from local pause: the
  dashboard shows horde maintenance as a distinct **MAINTENANCE** phase, labels the
  API connectivity row as maintenance instead of disconnected, and treats a pending
  Maintenance (horde) command as active until the worker-details poll confirms it or
  a later successful job pop proves the horde is sending work again. The worker-side
  maintenance latch follows the same rule: a real popped job clears the latch immediately
  and suppresses any stale worker-details `maintenance=True` cache until the poll catches up.

### Supervised external processes in the process list

Most `ProcessSnapshot` rows are projections of a `ProcessMap` entry, built by `from_process_info`. A row
with `is_external` set comes from somewhere else: a program the worker launched and supervises but holds
no pipe to, which produces its own row through the one-method
[`SupervisedProcessSnapshotSource`][horde_worker_regen.process_management.ipc.supervisor_channel.SupervisedProcessSnapshotSource]
protocol. The snapshot builder concatenates the map-derived rows with the supervised ones, so the process
table, the Live tab and the native page each render one list and need no second data path. Today the only
such process is the managed text backend.

These processes stay out of the map deliberately. A map entry is a pipe-bearing child with torch allocator
readings and an image-and-alchemy state vocabulary, and the map is walked untyped in many places (crash
reaping, hung checks, the committed-VRAM ledger, per-card counts); an entry with none of those facts would
be misread by each of them, and the alternative, splitting the map into children and supervised processes,
was assessed at 25 to 40 files for one row. What an external process can honestly say instead rides on the
row as typed detail: `os_pid`, a free-form `display_state` its supervisor writes, and a
[`TextBackendDetail`][horde_worker_regen.process_management.ipc.supervisor_channel.TextBackendDetail] with
the model, port, caps, launch count, measured VRAM footprint and load-time buffer sizes. `device_index` is
`None` when the process runs on no card. Its `last_process_state` is its supervisor's own state name, kept
disjoint from `HordeProcessState` so a reader that tests a state against an image-state set cannot match
it, and every dashboard reader that reasons about inference lanes skips `is_external` rows outright. Their
ids come from a reserved range (`SUPERVISED_PROCESS_ID_BASE`) that the map's slot ids and the download
process's reserved id cannot reach.

This mirrors the worker's own internal IPC (see
[IPC and Messaging](ipc_and_messaging.md)) and is the structured upgrade of the
[`.abort` sentinel](shutdown_and_faults.md#the-abort-file) external-supervision
hook. The models are deliberately pure-data and JSON-round-trippable: the default
transport is a `multiprocessing` pipe (pickle), but the same models serialize
cleanly for the localhost-socket fallback the launcher uses in served mode.

## Worker-owned stats history

The dashboard renders trend graphics, but the worker owns the underlying statistics samples. During snapshot
construction the process manager appends at most one `StatsSample` per second from counters it already has in
memory: submitted/faulted jobs, kudos/hr, GPU duty, queue and in-progress counts, no-work time, process
recoveries, slowdowns, and alchemy totals. Finalized image jobs update incremental model and baseline rollups
inside `WorkerRunMetrics`, so the Stats tab does not recompute those tables from the full job list on every
frame. Alchemy forms remain in run metrics but are excluded from the image model/baseline tables.

Reconnects receive a `StatsHistoryBackfill`: exact recent samples for the largest finite trend window plus a
decimated all-session series. Both the operator Overview and the Simple Home hydrate their client-side
pace/trend buffers from that backfill once per worker incarnation, so closing and reopening a browser does
not restart the graphs' apparent session. A changed worker `session_start_time`, rather than a new frontend
process, is what clears them. Consumers still bucket and render locally. Finite trend windows are interpreted
as fixed spans from `now - window` to `now`; empty early buckets render as no activity, which keeps a 5m or
60m graph visually spanning the selected duration even while the worker is warming up. Changing the selected
window is only a view change over retained history; it does not move the trend epoch. `All` spans from the
worker session start to now, while the explicit reset shortcut starts a new display epoch.

The Stats tab can toggle worker-side JSONL export for the current session. Export writes typed `stats_sample`
and `job_completed` events under `.horde_worker_regen/stats/`, uses version-and-session-stamped filenames,
rotates at 5 MiB, and only warns when retained stats files exceed 50 MiB. IO failures disable export and appear
in `StatsExportState`; they do not affect worker operation. Retained files can be operated on later via
`horde_worker_regen.stats_operations`: compressing older JSONL files to `.jsonl.gz`, or downsampling
`stats_sample` events to a caller-selected interval while preserving finalized-job events. The `horde-stats`
CLI uses the same functions.

## Terminal, served, and attached modes

The same app runs in a terminal or in a browser, with one important wrinkle:
`textual-serve` runs a fresh TUI subprocess per browser session, so the worker
cannot live inside any one session. The frontend therefore has two supervisor
implementations behind a common `SupervisorLike` interface:

- **Owning supervisor** (`worker_launcher.WorkerSupervisor`): spawns and owns the
  worker directly. Used in terminal mode.
- **Attached supervisor** (`attach.AttachedWorkerSupervisor`): connects to a
  persistent [`WorkerHost`][horde_worker_regen.tui.worker_host.WorkerHost] over a
  localhost socket, reflects its streamed snapshots, and forwards commands. Used
  in served/browser mode.

When a local launcher opens a browser, the new host handles a saved auto-start request once,
after it owns the socket and setup is complete. Reopening a tab or switching interfaces leaves a
deliberately stopped worker stopped. The host status frame includes the latest fatal configuration
error, the supervisor protocol version and, for a real file-backed worker, the absolute path of
the configuration file. Both dashboards check that the socket peer is on loopback, the host PID and
process creation time match a local process, and the protocol version and absolute file path agree
before allowing edits to an attached worker's configuration. The process check guards against
accidental edits through a forwarded port. It does not authenticate an untrusted host.
Those pages stay closed for an older host, another working
directory or a worker configured from the environment. A simulated worker opens guided setup, Settings and
Insights and leaves the other file-backed pages closed. The file path and process identity stay on the
host connection and are not sent to a browser.

The terminal status bar and browser header display the public worker name alongside the connection
type. A narrow terminal abbreviates the first name and counts additional roles. The host retains
the last enabled names in memory for stopped workers and sends them in status frames. The dashboards
mark these names as previous until a new snapshot arrives. Browser access labels describe the
listener, since even a local address can be forwarded. For a verified local connection the dashboard also shows the computer name when space
allows. Network and remote administration pages use the address already in the browser.
They do not send the private computer name. A direct remote terminal uses its connection target.
Automatic pauses check the worker computer's battery and applications. Windows idle time refers
to the session running the worker host, independently of the device used to open the dashboard.

When the attached host reports fake mode, `dashboard/server.py` creates a temporary
configuration on first use and removes it when the server closes. Every tab of that web server
shares it. `dashboard/configuration.py` supplies sample models and credentials and applies the normal
revision and validation rules. Simulation mode does not check the account or save a durable preference,
and its tool pages accept only the pause, resume and restart commands. The shared start and stop
controls and the Schedule page also work. The simulator runs a fixed workload
regardless of the saved settings.

The terminal dashboard keeps a separate simulation file per TUI session. In `tui/app.py`,
`_editor_source` selects that temporary file for Config and Getting started. For a real worker it
selects the local settings file only when file configuration is in use and the TUI owns the worker
or the attached local host confirms the file. Config rechecks this choice before saving.
Getting started and benchmark apply and restore also check for unsaved edits and recovery drafts.
Benchmark changes require a confirmed real file and the revision last loaded in Config.

Lifecycle changes are cooperative state-machine intents owned by the same thread
that calls `WorkerSupervisor.tick()`. Stop sends `SHUTDOWN` and returns; later
ticks keep draining progress until the old PID exits or the 150-second outer
deadline tree-kills it. Restart is the same stop followed by a spawn only after
the old PID is confirmed dead. The blocking `stop()` that runs when the
dashboard closes also drains snapshots between short joins, so the worker's
final frames are still read, and it tree-kills at once when `SHUTDOWN` cannot be
sent. The worker reads commands independently of its own snapshot sends, so a
send parked on a pipe the dashboard no longer reads does not hide the
`SHUTDOWN`. For both stop and restart the supervisor drops the outgoing
worker's snapshot and liveness stamp immediately and pins a status of its own,
`STOPPING` or `RESTARTING`, so late frames from the draining process cannot
change the display back to `RUNNING` or age into `UNRESPONSIVE`. The presentation
therefore follows the supervisor's own intent and does not depend on the worker
reporting `shutting_down` before it goes quiet. A repeat stop request re-sends
the shutdown but keeps the original force-kill deadline, so pressing stop again
cannot defer the backstop that ends a stop the worker is ignoring. A restart
requested mid-stop upgrades that stop in place rather than starting a second
teardown. Start carries one intent, "have a worker running", and the supervisor
resolves it against its own state: it spawns when nothing is running, becomes the
replacement the stop already plans when a drain is under way, and does nothing at
all (beyond one explanatory log line) when the worker is already healthy. Callers
therefore never have to inspect the lifecycle first, and the host forwards a
client's start unconditionally instead of guessing from liveness; replacing a
healthy worker is the separate `restart` intent. Terminal and served modes use
this same supervisor transition; socket
clients merely enqueue the intent on the host's single owner thread and present
`STOPPING` locally until the host reports a status of its own.

An attached client also treats the interval before the host's first status frame as unresolved, not
stopped. Its constructor's stopped-looking values are only placeholders. The launch flow waits through
that short interval, then skips the worker-start choice modal when the authoritative status says the
worker is already running. The title clock likewise uses the snapshot's worker `session_start_time`
once available, so it measures the contribution session rather than the age of the current browser tab.

### The wedge backstop and its budgeted forgiveness

An exit-only supervisor never relaunches a worker that does not exit, so the
supervisor also watches the *value* of the worker's reported loop stamp. While the
worker is alive and no cooperative stop is under way, a stamp that has not advanced
for `WEDGE_LIVENESS_TIMEOUT_SECONDS` (180 s) means the control loop is frozen: the
tree is force-killed and the ordinary crash path relaunches it.

A tree kill is normally visible as process death on the following tick. If the same
PID survives (for example, while stuck in an uninterruptible kernel/driver state),
the supervisor retries the orphan-proof tree kill every ten seconds. The attempt is
rate-limited rather than one-shot: a failed kill cannot permanently disarm the only
observer outside the wedged worker, but it also cannot trigger a process-tree walk on
every UI tick. Real loop progress or a new worker incarnation clears the retry state.

That measurement only holds while the supervisor is itself ticking. A gap of more
than 30 s between two ticks is time it could not observe (the host slept, it was
descheduled under load, a debugger paused it), so it moves the wedge baseline
forward instead of charging the gap to the worker. Forgiveness is bounded by a
rolling hour: at most three re-graces, or five minutes of already-forgiven time,
whichever comes first. Only what the window already holds is weighed, so an
overnight sleep is one forgiven event however long it was, while a host that
starves the supervisor repeatedly stops being excused. Past the bound the gap
accrues normally and detection proceeds, which is the point: unbounded forgiveness
is the detector's off switch, since a supervisor starved faster than the detection
window can never accrue one. Charging a gap is not a restart on its own; a worker
that resumed alongside its supervisor advances its stamp on the next drain and is
untouched. Every re-grace is logged at INFO with a running counter, the spent
budget is logged once on its edge, and the counters are published on the
supervisor's `stall_stats` so a starved supervisor is visible as its own condition. Served mode relays the
complete record, not just the alarm fields: lifetime forgiven resets/seconds, refused resets, rolling-window
resets/seconds, the allowance, the largest gap, and whether the budget is spent all cross the host socket.
An attached dashboard therefore describes the host supervisor that actually watches the worker with the same
figures as a local dashboard; absent fields from an older host still parse as the quiet state.

In served mode (`tui/web.py`, the default for non-technical users) a single
`WorkerHost` owns one worker independently of any browser session, so closing a
browser tab detaches the client but **leaves the worker running**. Network
exposure is conservative: the web server and the worker host both bind
`127.0.0.1` by default. The worker host is loopback-only always; the web server's
address is a deliberate power-user choice, resolved from `--host` / `--port`, then
`HORDE_WORKER_WEB_HOST` / `HORDE_WORKER_WEB_PORT`, then `dashboard_web_host` /
`dashboard_web_port` in the bridge data. The launcher reads those two keys through
`config_form.load_config` rather than `reGenBridgeData`, keeping the SDK import chain
out of a process that may only ever run the terminal fallback.

The resolved web port is also forwarded to a newly spawned `WorkerHost`. The host retains it for its
Windows tray action, so **Open dashboard** probes and, when needed, relaunches the server on the configured
or command-line port rather than assuming 8000.

Binding anything but loopback exposes an unauthenticated dashboard, which the launcher
both prints a warning about and reflects into each session: `_build_served_command`
appends `--remote-exposed`, and the app stamps that as a Screen class so the stylesheet
withholds the fields tagged `secret` in the config catalog. The Textual editor disables these
inputs and refuses credential edits at save time. The widget keeps its loaded value so editing
another field preserves the key. Getting started is also unavailable in an exposed terminal session. Native Settings lets any visitor
replace credentials and never fills in saved values.

That middleware also repairs the page's own addressing. textual-serve builds every URL it
emits (the session websocket above all) from its `public_url`, which defaults to the bind
address, so binding every interface yields the literal `http://0.0.0.0:<port>`. No client can
route to that: the page loads, its websocket never opens, and the browser sits on the splash
screen indefinitely. `_rewrite_page_origin` therefore swaps that origin, per request, for the
scheme and host the request actually arrived on. It runs only for a wildcard bind, so an
explicitly addressed server (or a deliberate `public_url` behind a reverse proxy) is left alone.

### The browser dashboard

The standard server mounts the browser dashboard under `/native`, beside the terminal dashboard at
`/`. The two are peers. Both attach to the same worker host, and each works without the other. `/open`
redirects to the dashboard named by the saved `browser_dashboard` choice, which the launcher and the
tray both use. A direct URL opens a dashboard without changing that choice. The browser dashboard is called
*native* in the code, because its pages are native HTML where the terminal dashboard is a terminal drawn
in a canvas. The URL, the `--dashboard native` flag and the module names still use that word.

Everything lives in the `horde_worker_regen/dashboard/` package:

| Module | Contents |
|--------|----------|
| `pages.py` | The page table. Each `PageSpec` holds a page's title, navigation label and section, its one-sentence purpose, its template, whether it needs the worker's files and whether simulation mode can show it. Routes, navigation, titles, the quick search and the access rules all read this table. |
| `server.py` | `DashboardServer`: the single `AttachedWorkerSupervisor` for the aiohttp application, the request guard, every route, and template rendering. |
| `live_state.py` | `NativeDashboardState`, the bounded projection of the worker snapshot that pages poll, and the start, stop, pause and maintenance controls shared by every page. |
| `configuration.py`, `presets.py` | The setup and settings forms: field descriptions, the preset plans, and revision-checked saves. The terminal dashboard uses the same rules. |
| `operations.py` | The tool pages. `view` builds one page's values, and `perform` runs one operator command from the `_COMMANDS` table. |
| `assessment_controls.py` | The benchmark choices and explanations shared with the terminal dashboard. |
| `history.py` | Settings history and portable profiles. |
| `wording.py` | Plain wording for identifiers. Sizes, durations and process states use `tui/formatters.py`, so both dashboards word them alike. |
| `admin.py` | The optional authenticated HTTPS listener. |
| `templates/`, `static/` | Jinja templates, and the CSS and JavaScript they load. The assets are not built, and a page does not load anything from another origin. |

**Access.** `DashboardServer.access` returns, per page, whether it can open for the attached host. Home,
Activity and Help always open. A page whose spec has `needs_files` opens only in simulation mode or when
`AttachedWorkerSupervisor.can_edit_config` confirms the host reads this dashboard's file. The other
pages work from the snapshot, so they open for any resolved host, including a worker configured from
the environment. A page that cannot open renders `unavailable.html` with the reason, and an API route
returns 403 or 503 in plain text. `GET /native/api/state` lists the pages that can open, and `shell.js`
shows and hides links to match, since that can change while a tab stays open.

**The request guard.** A loopback listener accepts only requests addressed to the listener's port on a local
name. A network listener accepts its configured host or the destination IP of the connection, and a
wildcard bind accepts the destination IP. Every write needs a matching `Origin`, the server's CSRF
token in a header, and a JSON body. Standard network listeners serve both dashboards without
authentication. The optional [HTTPS listener](../reference/cli.md#authenticated-native-administration)
authenticates the whole browser dashboard and omits the terminal dashboard and its websocket.

**Live state.** Pages poll `GET /native/api/state`. Home and Activity poll it themselves once a
second, and `shell.js` polls it for every other page. Browser Home and Simple in the terminal use
`tui/health.py:home_status` to explain the same health report. Advanced keeps the detailed report.
The latest check for work is an attempt across any enabled workload. A fresh empty image offer
explains a quiet period. Cumulative session time without offers cannot, by itself, establish that
a worker that just checked for work has stopped asking. Accepted work takes precedence over a quiet
period until delivery. When the worker is stopping, the remaining count comes from the last snapshot.
A manual pause is informational. An automatic cooldown after failures can overlap that pause, and
both have to end before intake resumes.

The per-workload completed counters leave out faults. For the Activity image pipeline,
`WorkerStateSnapshot.image_jobs_running` removes all outstanding text jobs and image processing
forms from the combined in-progress count. `image_jobs_waiting` subtracts running image jobs
from the inclusive pending count. Download progress comes from the downloads snapshot.
`contribution_summary` links the suggested help topic and drops the link when the page
cannot open for the attached host. Start, graceful stop, pause and per-role maintenance go to
`POST /native/api/action`. A command only requests a change, and a later state confirms it. Closing a
page does not release anything on the worker. Closing the server detaches its observer and ends any benchmark
started from it. The launcher still shuts down a host it owns on a clean exit.

Home and Activity wait for the requested state and never replay a timed-out write. After 20 seconds
a fresh, stable reading releases the controls with an unconfirmed notice. The browser keeps
checking for late state changes and retires the notice after 90 seconds on a stable connection.
`GET /native/api/config?live=1` requires Settings access and returns reported non-secret values,
session restart reminders and the temporary limit indicator. The editor keeps a single read in
flight and discards stale readings without replacing the operator's inputs.

**Forms.** `GET /native/api/setup` and `GET /native/api/config` return field descriptions, saved
non-secret values and whether each credential is present. Their POST handlers preview or commit a
partial edit against a file revision. See [save rules](bridge_config.md#config-tab-save-checks-and-presets).
The settings categories come from `config_form.CONFIG_SUBTABS`, with Multi-GPU and Dashboard added.
`form.js` contains the controls, the review step and saving for both pages. `setup.js` contains guided
setup's three steps and their wording, and `settings.js` contains the editor's categories, search and draft.
`settings.js` keeps one control per field mounted across category switches, search and detail levels.
A field's last saved value drives its Undo, the category's edit count and the pending-changes view.
Model lists and hardware presets load on demand.

**Tool pages.** Each has a template under `templates/tools/`, built on `_layout.html`. The
layout separates controls, which keep their state, from readings, which `operations.js` replaces on a
timer by fetching the page again and swapping that one region. The browser does not receive the worker
socket or the whole snapshot.

**Restart reminders.** The web process remembers, for the current worker session, which saved keys
take effect only after a restart. The reminders are lost when the web process restarts. Comparisons
with live values use only the settings reported by the worker snapshot.

**Schedule.** A `MSG_AVAILABILITY` frame holds an `AvailabilityRequest` for the worker host. The host ticks
`Availability` and publishes its status through the attach channel. A standalone terminal ticks the
same scheduler. An attached viewer only sends requests. Real dashboards save daily quiet hours and
device preferences in `WorkerAppState`. Simulations, timed breaks, manual overrides and the session
that owns a pause stay in memory. The `scheduled_resume` flag on `SupervisorControlMessage` keeps
automatic resumes local even if `remove_maintenance_on_init` is enabled.
`DevicePausePolicy` stores the opt-in checks in `device_pauses`. The owning scheduler collects
`device_activity.detect_holds` results off the control thread, with at most one outstanding sample
per scheduler. A changed policy discards results for the previous rules. Only the selected executable
names and the reasons for a pause reach attached clients. The process inventory and input history
are never included.
See [the schedule page](../how-to/use-the-dashboard.md#schedule-a-break-or-limit-image-jobs).
`_build_worker_state_snapshot` supplies `WorkerConfigSummary.max_threads_ceiling` for live
`SET_CONCURRENCY` commands. The mock worker applies the limit, reports local pause, and reports
per-workload totals.

**Settings history.** `dashboard/history.py` limits [settings profiles](../how-to/native-history.md)
to validated switches, numeric values and catalogued choices. A successful save from either dashboard
records both versions in a bounded, locked journal, merging consecutive duplicates.
`POST /native/api/history` compares against the current file revision and routes the chosen changes
through the editor's checks. The terminal uses the same operations directly from
`tui/widgets/config_tools.py`. Its local favorites contain only field keys. A recovery draft in
`.horde_worker_regen/<config filename>.draft.json` beside the configuration includes base and edited
values for validated numbers, switches, fixed choices and public worker names, plus a count of
omitted edits. This local draft is separate from portable profiles, which never include names.
Recovery and conflict resolution change only the form and require a subsequent save.

**Support bundle.** `POST /native/api/support-bundle` builds the same redacted bundle as the terminal
dashboard's Logs tab, in the server's working directory. `GET /native/api/support-bundle/{name}` sends
a bundle that this server process created and refuses every other name.

**Activity** at `/native?view=overview` shares `base.html` with every other page. `activity.html` adds
the live panels, `activity.css` lays them out, and `activity.js` polls the state and sends per-role
actions with the shared CSRF token. `/native` and `/native/` open Home, which sends a worker that
still needs setup to guided setup.
The page's persisted **Compact view** (`body.glance` in the styles) also changes only the presentation. It uses the same response and DOM, removes
secondary session/model/message panels, and compacts the headline, pipeline, active-work, and process panels
into one visual viewport. On a phone it becomes a fixed dynamic-viewport application shell: compact app bar,
three-control dock, 2×2 metric grid, five-stage pipeline, and compact multi-line cards for every active job
and process. Each live panel uses one column for a single entry and a two-column matrix for larger inventories.
JavaScript publishes each matrix's row count as a CSS variable, and the remaining viewport height is divided
between the job and process panels in proportion to those rows. Very short screens can scroll to
keep room for the controls. Safe-area insets keep the shell clear of notches and home
indicators, and a short-height rule sheds ornamental text before shrinking the live data. A short derived
sentence calls out the most actionable current posture
(disconnect, maintenance, self-throttle, an offline process, queued work, or the busiest active stage)
without creating a second health-rule engine.

On Windows the two process roles deliberately retain different asyncio capabilities. The served parent uses
Python's default proactor loop because textual-serve launches one terminal subprocess per browser session.
The worker's historical selector-loop compatibility setting is applied only when `run_worker.main()`
actually begins in the worker process. Merely importing `WorkerLaunchOptions`, the attach supervisor, or the
native adapter must not change the parent process's global loop policy; a selector loop cannot create the
subprocess transport textual-serve needs.

The served page is also fitted for a phone. `_build_server` subclasses textual-serve's
`Server` to add an aiohttp middleware that injects a `width=device-width` viewport tag,
a script sizing the terminal font toward `MOBILE_TARGET_COLUMNS` (52 columns, with a 12px readability
floor), visual-viewport sizing, and touch handling. The viewport and font fitting only work
as a pair: without the tag a phone lays the page out at a notional desktop width and
scales it down to nothing, and with the tag alone the default 16px cell leaves roughly
40 columns. The page still permits native two-finger pinch zoom. xterm.js disables its native touch scroll
while Textual mouse reporting is active, so the injected handler translates a one-finger vertical drag anywhere over the
terminal into wheel events Textual already understands. It also suppresses the irrelevant
xterm scrollback bar; users no longer have to target either narrow right-edge scrollbar.
The injection is marker-based and passes unrecognised markup through, so an
upstream template change degrades to desktop behaviour rather than breaking the page.
`?fontsize=` remains the manual override.

All Textual controls are terminal cells painted into xterm.js's canvas, not browser form controls.
xterm.js routes every key through one hidden textarea and focuses that textarea when the terminal is
tapped; on a phone that normally opens the software keyboard even when the painted control was a tab.
The served page makes that textarea read-only with `inputmode=none` on coarse-pointer devices and adds
a real 48-pixel browser button to opt into typing. The button re-enables and focuses the transport
textarea without changing Textual's currently focused widget. On coarse pointers the page reserves a
52-pixel browser dock below the terminal, so its controls cannot cover content or toast notifications. A
hamburger button (`☰`) opens Textual's command palette, while a separate up/down triangle collapses or
restores the main tab strip without changing its active destination. Both send private application commands
through xterm. The terminal Footer and its cramped built-in affordances are hidden throughout the phone band;
the dock is the browser-native palette entry point. Both dock and terminal follow the reduced visual
viewport while the keyboard is open.

Mobile browser chrome makes CSS `100vh` unreliable: it can describe space behind the address or toolbar.
The injection tracks `window.visualViewport`, gives the terminal its current pixel dimensions, and asks
xterm to refit when the viewport resizes or moves. This keeps the final rows inside the visible area as
browser chrome or the software keyboard changes height. A keyboard-sized height reduction also schedules
`scroll_visible(top=True)` for the focused widget after layout, because preserving focus alone does not
bring an input above the keyboard's new top edge; ordinary browser-chrome movements do not repeatedly
snap the page back to its focused control. Every phone viewport hides the redundant title/clock header; a
phone viewport below 28 rows additionally reduces the tab height. Modal bodies become vertically scrollable
at the same breakpoint. Config additionally
changes from a pinned preamble plus nested
field scroller to one page-level phone scroller; its actions, summaries, and sub-tab strip can all leave
the reduced viewport while the operator reads or edits later fields.

The same touch handler axis-locks a drag once it clears a small movement threshold and accumulates pixel
movement into terminal-line wheel steps rather than sending sub-row deltas that xterm may discard.
Vertical movement continues to emit ordinary wheel packets for the active page. Textual's `Tabs`
deliberately hides its internal overflow, so Ctrl-wheel cannot move that strip reliably through xterm.
A horizontal gesture instead sends an application-only modified ArrowLeft or ArrowRight through xterm's
normal hidden-textarea keyboard path. The first six terminal rows select the fixed main strip; a lower
gesture selects Config's nested strip. Priority App bindings invoke the named `Tabs` widget's supported
previous/next action without changing focus or first clicking the tab under the finger. Textual activates
and reveals exactly one adjacent tab per gesture; a modal screen has neither target and ignores the command.
No private Textual tab internals are involved.

Phone action toolbars use a shared two-column grid rather than retaining desktop-sized rows or stacking
every action into a single tall column. Inputs, selects, buttons, and tabs receive four-row touch targets;
selection-list rows and collapsible headings receive extra padding. Config preference controls and Benchmark's
advanced rows stack when their labels need the full width. Logs use `RichLog`'s native wrapping below the
phone breakpoint and restore unwrapped lines at desktop width.

Overview uses responsive renderers rather than relying only on Rich to squeeze desktop grids. Its hero is
part of the phone page's single vertical scroller instead of remaining pinned above a nested body scroller.
Health checks wrap their name and explanation together; GPU, worker, alchemy, and residency facts collapse
from four columns to two; pipeline stages stack; and each trend places its summary over a full-width
sparkline. The existing multi-column grids and sticky hero remain unchanged at desktop widths.

The host's lifetime is decoupled from the launcher that started it. `tui/web.py`
spawns a host only when one is not already listening, and on a *clean* exit it
sends `LIFECYCLE_SHUTDOWN` so the host drains and stops the worker. The launcher passes a unique
identifier in `HORDE_WORKER_HOST_LAUNCH_ID` to the child. The host removes it from the environment
and includes it as an optional `launch_id` in the socket's `hello` frame. The launcher's automatic
shutdown only sends the command when its child is still alive and the greeting matches. This
prevents a competing launch that lost the socket race from stopping the winner. The identifier
does not authenticate clients. Explicit operator shutdown with `--stop` still works for a detached host.

Two cases
break that tidy ownership: a launcher that is *hard*-killed (the window's close
button or `taskkill`) skips that shutdown and orphans the host, and a host
started directly (`horde-worker-host`) has no launcher to stop it at all. In both,
the worker keeps running with nothing on screen. Two affordances keep it
discoverable and stoppable: `horde-worker-web --status` / `--stop` (the same
status frame and `LIFECYCLE_SHUTDOWN` the host already speaks), and, on Windows, a
**system-tray icon** the host itself shows (`tui/tray.py`). The tray lives on the
host rather than the launcher precisely because the host is what survives, so an
orphaned worker surfaces as a visible icon with *Open dashboard*, a one-hour break, resume,
start, stop and *Stop worker & exit*. The host control thread applies these actions. Exit starts a
graceful stop, ignores later starts and keeps the tray and dashboard available until the worker exits.
The launcher passes the resolved web port when it starts a
host and sends a `dashboard_port` frame when it reuses a surviving host, so *Open dashboard* follows
port changes without restarting the worker. The tray is best-effort and
import-guarded (`pystray`/`Pillow`, Windows-only), so its absence never affects
the worker.

The coupling runs the other way too. The launcher tells the host to stop on its
own clean exit, but the host can also exit *first*: the tray's *Stop worker &
exit* ends the host after the drain, and a host can crash. A launcher blocked in
`textual-serve`'s `serve()` cannot otherwise notice that, so it would keep serving
a dead host as exactly the kind of invisible orphaned console this whole design
fights. So the launcher holds a **liveness leash**: a background thread keeps a
connection to the host's control socket and, the moment that socket drops (a clean
close, an explicit `host_shutdown` farewell frame, or a reset), winds the launcher
down. The normal path schedules `textual-serve`'s graceful exit on its owning
asyncio loop; aiohttp closes the session WebSockets and each `AppService` asks its
TUI subprocess to quit. That cooperative drain is bounded. Every TUI session shell
is explicitly registered when `textual-serve` spawns it, and on Windows it is also
assigned to a launcher-owned kill-on-close Job Object. If graceful shutdown wedges,
the launcher identity-checks and terminates only those registered session trees,
then hard-exits after one final bound. Browser processes are never registered, so
the fallback cannot close the user's other browser windows even when the dashboard
launcher originally opened that browser. The socket is the authoritative signal,
immune to the pid-reuse hazard a pid-file leash would carry, and it works whether
this launcher spawned the host or merely attached to a pre-existing one.

Discoverability is not enough on its own: a worker the host spawns is a child
process tree (the worker and its own inference/safety processes), and on Windows
a child outlives its parent, so a host that *itself* dies the hard way would
leave that tree resident on the GPU with nothing left to stop it. Two guards make
the tree's lifetime track the host's. First, the supervisor binds the worker to a
Windows **Job Object** created with kill-on-close (`tui/job_object.py`); because
the host holds the only handle and a job member's children join the job
automatically, the OS terminates the whole tree the instant the host process
ends, however it ends. Second, the host records the worker pid it owns in a
dedicated registry
([`OwnedProcessRegistry`][horde_worker_regen.process_management.lifecycle.owned_process_registry.OwnedProcessRegistry],
in `host_owned_pids.json`) and, on startup, reaps any tree a previous host
orphaned before serving (`reap_orphans_from_previous_run(kill_tree=True)`). The
job object is the immediate guarantee; the registry sweep is the backstop for
when it could not apply (a job-assignment that lost the spawn race, or a host from
an older build). Both verify process identity against pid reuse, and both are
best-effort and Windows-centric, so neither can wedge startup.

## The Getting started page

When `bridgeData.yaml` is unconfigured
([`is_setup_incomplete`][horde_worker_regen.dashboard.configuration.is_setup_incomplete]), the
TUI opens the Getting started page
([`GettingStartedScreen`][horde_worker_regen.tui.wizard.GettingStartedScreen]). Both dashboards let
a volunteer choose roles, one public name per role, processing tasks, text models and token limits.
They share task labels and enabled-role checks in `dashboard/configuration.py` and image presets in
`dashboard/presets.py`. A fresh setup starts with adult requests off. LoRA stays off without a
Civitai token. When setup reopens, a saved image list and its feature choices are retained by
default. Both dashboards use `can_keep_image_settings` on the saved file before editing. The installer's
unchanged `top 2` selection and default features on an incomplete setup still require a priced preset
or an explicit custom choice. Selecting another preset replaces both. The choice to attach to a separate text service
is preserved unless the volunteer changes it. The terminal model picker supplies a verified catalogue
selection, and the terminal also accepts an existing local file.

An attached terminal checks the host's authority over the same file before opening, before reviewing
and before committing. Environment-based configuration has no setup file. A synthetic terminal
session shares a temporary file between Getting started and Config. It uses sample credentials
and has no credential input or settings history. The real settings file stays untouched.

An attached TUI waits for the first host status before warming the model catalogue. When the host
confirms the settings file, the TUI reads the model cache location and beta opt-in defaults from it
before checking the model volume. Explicit environment values still take precedence.

The three presets pair a model selection with a feature stance. Each is priced
against the disk its models will really need: the entries are expanded exactly as
the worker expands them
([`resolve_effective_models`][horde_worker_regen.tui.model_resolution.resolve_effective_models])
and the resulting models are costed with
[`compute_download_plan`][horde_worker_regen.model_download_plan.compute_download_plan].
A preset the volume cannot hold is shown disabled with the shortfall rather than
hidden, so the constraint is legible instead of surfacing as a failed download
later.

The terminal review holds the validated draft unchanged until confirmation. Credentials stay out of
the review and saved values stay out of inputs. Saving checks the file revision again, records both
versions in settings history and starts the worker only when requested. It writes role choices, identity,
task selection and captioning, text settings, `models_to_load`, `nsfw` and the preset's feature flags through
the config editor's comment-preserving YAML path. Nothing
the page does depends on the network being up: key validation, the name-taken
check and the model catalog all degrade to a quieter page, and closing without
saving leaves the worker stopped and every tab available for manual configuration.

## Guarding unsaved config edits

Config edits live only in the form widgets until **Save** writes them to
`bridgeData.yaml` (a running worker then hot-reloads the file on its own). Because
switching tabs does not destroy the form, leaving the Config tab does not lose the
edits outright, but it is an easy way to forget to save them. The app therefore
gates navigation away from a *dirty* Config tab: Textual switches the tab before
the app sees it, so the guard snaps back to Config and shows a modal offering to
**leave** (keep the edits live in the form), **discard** (revert the form to
disk), **stay**, or **never** warn again for the rest of the session. Dirty
detection is a best-effort comparison of the raw widget values against a baseline
captured on mount/save/reload, so a malformed in-progress entry never raises and a
detection glitch can never trap the operator on the tab. The "never" choice is
intentionally session-scoped (not persisted): it is a per-sitting convenience, not
a durable preference.

## Worker identity preflight

Worker names are unique horde-wide and tied to the API key that first registers
them, and each worker *type* (the image "dreamer", the alchemy "alchemist" and
the text "scribe") registers as a separate, uniquely-named worker. Getting this
wrong otherwise surfaces only as a late, cryptic "Wrong credentials to submit as
this worker" at
pop time. [`worker_identity.py`][horde_worker_regen.process_management.config.worker_identity]
fails fast *before* any process spawns:

1. A **local** check (no network): the name of every enabled role must be set,
   must not be its reserved template default, and must differ from the other
   enabled roles' names. A role that is off is not checked, because its name is
   never sent: a text-only worker may leave the dreamer placeholder in place.
2. A **network** check: each enabled name must be either unregistered (a
   brand-new worker) or already owned by the configured API key. The name is
   resolved through the single-worker-by-name endpoint, not the all-workers list:
   the list only returns workers that are currently *active*, so an idle worker
   registered under the name would be invisible there and a collision would slip
   past the check. The endpoint's `WorkerNotFound` response is the one signal read
   as "name is free"; every other error is treated as a failure to verify. Per the
   chosen policy this hard-fails on any such failure, including the API being
   unreachable (after a small bounded retry), so the worker never silently runs
   under a name the horde will reject.

The dashboard applies the same local rules before it writes the file, in
[`config_form.py`][horde_worker_regen.tui.config_form]'s `validate_identity_names`:
a save is blocked while an enabled role's name is blank, is still the reserved
template placeholder, or matches the name another *enabled* role registers under.
Every role is checked only while it is on, so a placeholder left in a role the
operator does not serve blocks nothing, and a name shared with a role that is
switched off is not a collision.

## Progressive experience levels

The dashboard serves two audiences whose needs pull in opposite directions: a
contributor who wants to donate GPU time without learning what a sampling lane is,
and an operator tuning throughput. Rather than averaging them into one surface that
serves neither,
[`ExperienceLevel`][horde_worker_regen.app_state.ExperienceLevel] selects how much
implementation detail each destination renders.

The load-bearing constraint is that the level changes *depth*, never *navigation*.
Every tab exists and is reachable at every level. Overview, Live, and Downloads each
host both presentations and swap which is displayed; the rest keep their operator
widgets and gain only an explanatory line. Consolidating destinations by level was
considered and rejected: hiding tabs makes the dashboard's shape depend on a setting
the user may not know they changed, and someone who learns where a thing lives in
Simple would have to relearn it on promotion.

Withholding is deliberately reversible and non-destructive. Config fields are gated
through the stylesheet rather than skipped during composition, so a withheld widget
stays mounted holding its value and is written back on save; skipping composition
would silently drop those keys from `bridgeData.yaml` the next time an unrelated
setting was saved. The Config editor's Dashboard page is never withheld, so the
control that changes level cannot be hidden by the level.

The level reaches a widget through the stylesheet. `HordeWorkerTUI._apply_experience_level`
sets one of `level-simple`, `level-advanced` or `level-developer` on the screen, and
`horde.tcss` shows a widget classed `level-simple-only`, `level-operator-only` or
`level-developer-only` under the matching screen class. A widget with two presentations
mounts both and classes each one, so a level change does not rebuild anything. The Stats
tab's card earning section is built this way. A test that mounts such a widget in a small
host app loads `horde.tcss` and registers the dashboard's themes first, because the
stylesheet reads theme variables.

The seven destinations that keep their operator widget at every level are framed in
Simple by a [`TabPrimer`][horde_worker_regen.tui.widgets.simple.TabPrimer]: one line
on what the page is for, plus a collapsible callout saying what the live figures mean
right now. Each [`PrimerCallout`][horde_worker_regen.tui.widgets.simple.PrimerCallout]
is conditional and renders only while its condition holds, so the callout carries the
worker's current anomalies and nothing else; with no condition holding it is hidden
outright and the framing line stands alone. Conditions are drawn from sticky signals
(session counters and latched flags) so a callout does not flicker between frames, and
the sentences quote the snapshot's own numbers. Stats, Control, Logs and Insights carry
callouts; GPUs, Diagnostics and Benchmark keep the framing line alone, since their
widgets already name and explain every figure they show. Relabelling the columns
themselves was rejected: it would fork the vocabulary by level, so a contributor who
learned a term in Simple would meet a different one on promotion. Several observations
at once run longer than a short terminal has rows, which is why the callout folds; it
opens expanded so it is read before it is dismissed.

Config audience is decided at two granularities, which answer different questions.
The sub-tab list decides which *pages* a level offers, and
[`ConfigField.risk_level`][horde_worker_regen.tui.config_form.ConfigField] decides
which *fields* within an offered page it shows. The `dangerous` tier is what
distinguishes Developer from Advanced: it includes the worker's self-policing settings
(hung-process timeouts, the VRAM and RAM budget, whole-card residency, the fault
breakers), which fail differently from a setting that merely trades throughput. A
section whose fields all share one tier carries that tier on its heading as well, so a
withheld group does not leave a titled empty block behind.

The level and the F6 density mode both narrow the Config editor's sub-tabs, so a
single arbiter reads both and decides visibility. Letting each setter write that
state directly made the result depend on which ran last: cycling density in Simple
re-showed every tuning page Simple had withheld.

Shortcuts follow the same rule as tabs, with one narrow exception. Customising the
Overview layout, revealing elements hidden from it, and cycling its density all act on
a widget Simple replaces with its own view, so `check_action` withholds those three
keys at that level: a footer hint for a control that is off screen offers something
with nothing to act on. The exception extends no further. Every destination, and every
other shortcut, remains available.

Because the default is Simple, an installation that predates the levels would
otherwise appear to have lost its detail. A state file stamped before schema 2 sets
`needs_experience_introduction`, and the notice is answered before the setup and
start prompts, so the changed default is visible rather than inferred. This is the
one thing the schema version is used for: reads never reject an older file, since
every field has a default.

### Liveness that the failure cannot satisfy

Simple's indicator exists to distinguish a working worker from a wedged one, which
constrains what may drive it. A spinner advanced by the render loop keeps turning over
a dead worker, so it carries no information (see
[Liveness proofs must be failure-independent](resilience_and_recovery.md)). Only
signals the worker itself produces may advance it, and which of those is truthful
depends on whether there is work in hand.

While a job is in hand, the frame advances on the child processes' own reporting:
their sampling counter, or their heartbeat timestamps. The supervisor's snapshot
timestamp is excluded in that state. A supervisor whose loop is healthy goes on
stamping snapshots over a wedged child, so admitting it would let the failure supply
its own proof of life. With nothing in hand the snapshot timestamp becomes the correct
signal: the worker is alive with nothing to do, and no child is reporting.

Both child signals are read, because they answer different questions. The worker
resets `heartbeats_inference_steps` to zero on every heartbeat that is not a sampling
step, so alone it reads a model load or a post-processing pass as a wedge, and those
routinely run for tens of seconds. The heartbeat timestamp advances on any heartbeat,
which separates a busy non-sampling stage from an absent process.

A text generation has no child at all: it runs in a separate program, and what it produces
arrives as a stream the flow counts onto its work-ledger row. That count is the same kind
of signal as a sampling counter and is admitted on the same terms, so while a scribe has a
generation in hand the frame advances on the text arriving and never on the snapshot
timestamp. The case the rule exists for is exactly this one: the worker's own loop stays
healthy over a backend that stopped mid-generation, so its timestamps would otherwise
animate over a wedge in a program the worker does not control. The two text health
findings, a backend that will not become ready and a generation that has stopped, are
reworded in Simple from the report rather than decided again there, so the two surfaces
cannot disagree about whether a scribe is in trouble.

Whether a stall amounts to a *fault* is settled by
[`derive`][horde_worker_regen.tui.health.derive], against tuned, download-aware
thresholds the whole dashboard shares. Reaching a second verdict here, from a subset
of the same evidence, would put the Simple view at odds with every other surface. The
indicator supplies the animation and takes its alarm state from the health report.

Progress percentages come from the worker's own reported values and fall back to its
step counters; when it reports neither, the view shows an indeterminate state rather
than inventing a number.

### Trends that can show a stall

The same constraint governs Simple's headline trends. The figures they sit under are
cumulative session counters, and a sparkline drawn from a counter can only rise: it
plateaus at whatever the session reached and goes on reading as a full chart right
through an outage, which is precisely the state a contributor most needs to see. Both
Home trends therefore chart the per-interval *delta* over a fixed recent window,
through the same [`trends`][horde_worker_regen.tui.trends] helpers the operator
Overview uses, so a worker that stops finishing work draws a flat baseline while its
totals stay where they are. The window is fixed rather than selectable here: the
question Home answers is whether the worker is earning *now*, and a span long enough to
average a stall away would defeat it.

Rates the worker measures itself are quoted rather than recomputed, and named as
unmeasured when it has not reported one, on the same grounds as an unreported progress
percentage.

The attention card follows the inverse convention to the rest of the view: it renders
only for a health finding or a posture that explains a running worker earning nothing
(maintenance, pop backoff, processes restarted recently), and is absent
otherwise, so its presence is the signal and a nominal worker pays no visual cost for
it.

Identity and offered features sit in the status hero rather than in a card of their
own. The home view already fills the terminal it is designed for, and another card
would push the action buttons past the bottom of it.

## Durable app state

[`app_state.py`][horde_worker_regen.app_state] is the structured, on-disk
counterpart to the in-memory [`WorkerState`](architecture.md#the-shared-state-pattern):
it records what the application needs to remember *between* invocations: the last
benchmark and where its results live, the last worker run, the last-known-good
settings, which worker version last ran (so a version bump can mark a stale
benchmark for re-running), and the operator's durable UI preferences (the experience
level, the theme and display density, the Overview density mode, the trend window,
and which Overview panels are hidden). It also keeps the GPU list the dashboard last
saw (`known_gpus`), so the Per-GPU config tab can list cards before the running worker
or the accelerator probe has answered. That list may be stale, so the tab labels any
card it knows only from the saved list, and its banner never calls those cards detected.
A probe replaces the list; a live worker only
adds to it, because the worker reports the cards it drives, not every installed card.
A probe that finds no cards leaves the saved list as it was, and the banner reports the
empty result. The probe runs once per dashboard session, so the running worker is then
the only live source.
A hidden-panel key that no longer names a live
element is dropped on load, so a stale preference can never block the Overview from
rendering; a `theme_name` this build cannot restore falls back to the default for the
same reason. The known theme names are duplicated in `app_state` rather than imported
from the TUI, because the worker reads this module too and it stays free of Textual.

The store lives in a grouped working-directory folder
(`.horde_worker_regen/state.json`), alongside `bridgeData.yaml`, `logs/`,
`benchmark_results/`, and the [action ledger / owned-PID
registry](resilience_and_recovery.md). Reads never raise (a missing or corrupt
file yields fresh state, so it cannot block startup) and writes are atomic. The
module is dependency-light so it can be imported early in startup and by the TUI.
Each targeted update holds a file lock from read through atomic replacement so browser and
terminal sessions can change independent preferences concurrently. The `browser_dashboard`
choice is independent of the experience level. The terminal dashboard stores its starting tab in
`terminal_first_tab` and per-tab display intervals in `terminal_refresh_seconds`. A freeze lasts
only for this session. The supervisor, status bar and controls keep updating, including Stats export.
Changing the experience level or using F6 redraws the held GPU and Live readings without
advancing them to the latest snapshot.
See [browser launch options](../reference/cli.md#horde-worker-web-served-dashboard-host-control).

## Assessment controls and application

The Benchmark tab runs selected checks without an overall time limit by default. Advanced options
include an optional time limit, **Per-card settings** for single-GPU runs, and **Confirm combined
settings**. Confirmation tests the suggested settings together before enabling Apply. See the
[CLI reference](../reference/cli.md#assessment-controls-and-results) for control behavior and result
interpretation.

Live updates show waiting and active jobs, sampling steps and rates, card memory, and GPU activity
when available. Finished counts and rates remain visible even when a job completes between updates.
Missing readings display "Not reported". Every selected check stays visible, including unavailable
and untested checks. The header reports why the run stopped.

The finished view shows model-loading measurements and a Models panel with per-card family results
and serving advice. `BenchmarkRunState.model_guidance` receives the advice through `RampFinished`.
Apply and Restore preserve the operator's global and per-card model lists. Applying global limits
removes conflicting fields from the tested card's overrides. The known-good record retains that
removal list so Restore applies settings consistently. Other card policies remain unchanged.

Supervisor protocol v35 includes `RESIZE_CAPACITY`, correlated `capacity_change` acknowledgments
that indicate whether a refusal can be retried, and `config_revision` after a normal config reload.
Capacity changes require paused intake and finalization of accepted work. See
[Architecture](architecture.md#operator-capability-assessment) for the worker control flow.

## See also

- [Use the dashboard](../how-to/use-the-dashboard.md): the dashboard from a
  user's perspective
- [Model Downloads and Availability](model_downloads.md): the Downloads tab and
  the controls the supervisor channel carries
- [Resilience and Recovery](resilience_and_recovery.md): the owned-PID registry
  and action ledger that share the `.horde_worker_regen/` state directory
- [Telemetry](telemetry.md): the separate observability layer
