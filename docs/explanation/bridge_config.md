# Bridge Configuration

- [Bridge Configuration](#bridge-configuration)
    - [How configuration loads](#how-configuration-loads)
    - [Config tab save checks and presets](#config-tab-save-checks-and-presets)
    - [Critical sections](#critical-sections)
        - [Image models and model stickiness](#image-models-and-model-stickiness)
        - [Queue sizing](#queue-sizing)
        - [Performance modes](#performance-modes)
        - [Memory modes](#memory-modes)
        - [Very fast disk mode](#very-fast-disk-mode)
        - [Custom models](#custom-models)
        - [Post-processing overlap](#post-processing-overlap)
        - [Dormant experimental flags](#dormant-experimental-flags)
        - [Worker roles](#worker-roles)
        - [Alchemy](#alchemy)
        - [Text generation (scribe)](#text-generation-scribe)
    - [Configuration flow at a glance](#configuration-flow-at-a-glance)
    - [See also](#see-also)

`bridgeData.yaml` is the single configuration file that controls every aspect of
the worker's behavior. This page explains what each section does and how
configuration flows through the system at runtime.

## How configuration loads

At startup, `BridgeDataLoader` reads `bridgeData.yaml` (or
`bridgeData_template.yaml`) and validates it against the pydantic
[`reGenBridgeData`][horde_worker_regen.bridge_data.data_model.reGenBridgeData]
model. The validated model is stored in
[`RuntimeConfig`][horde_worker_regen.process_management.config.runtime_config.RuntimeConfig].

During normal operation, [`BridgeDataReloader`][horde_worker_regen.process_management.config.bridge_data_reloader.BridgeDataReloader]
runs the `bridge_data_loop` asyncio task, re-reads the file every second, and
applies valid changes through the process manager. The apply step updates
`RuntimeConfig`, then components read `RuntimeConfig.bridge_data` whenever they
need the current values; no locks, no notifications. The hot-reload is best-effort; there is no atomicity guarantee
across multiple reads.

The `max_threads` on the dashboard snapshot is the live concurrent-inference cap
(`RuntimeConfig.effective_max_threads`). It can differ from the file's value. A reload re-derives it from the
file, within the session's ceiling. The supervisor's concurrency and capacity commands move it between reloads.
A reload or one of those commands that changes a
[capacity or workload setting](../how-to/use-the-dashboard.md#capacity-and-workload-settings) marks the
dashboard trends as stabilizing and restarts the
[persisted card earning](../reference/stats.md#persisted-card-earning) window.

A file reload is applied live, including the download subsystem: the pause /
bandwidth / parallelism controls, the queue order (`download_priority_policy`,
also switchable from the Downloads tab), the download-gating flags
(`allow_lora`, `allow_controlnet`, `allow_sdxl_controlnet`, `nsfw`,
`purge_loras_on_download`) and the derived auxiliary fetch needs are forwarded
to the running download process, which queues whatever a newly enabled category
is missing (see the feature reconcile in
[Model downloads](model_downloads.md#feature-reconcile-queueing-what-is-missing)).
The fetch needs say whether post-processing,
background-removal and caption models are wanted at all; they are derived from
`allow_post_processing`, the `alchemist` role and its configured `forms`, and
the `dedicated_post_processing` and `enable_image_utilities` lane switches, so
an operator who takes up or drops a kind of work gets the matching models
fetched or left alone. None of these require a worker or download-process
restart. The set of fields that genuinely cannot change live (worker identity,
GPU selection, and other structural choices) is small; those need a restart.

If configuration was provided via environment variables, the `bridge_data_loop`
is **not started** and the config is **restart-only**: change the environment
variables and restart the worker to apply them. This reflects the typical use
case of env var config (e.g. Docker), where dynamic updates are less common and
file-watching would add complexity for little benefit. Operators who want live
config changes should run from `bridgeData.yaml` rather than environment variables.

Each field maps to an environment variable named for the field in upper case
under either the documented `AIWORKER_REGEN_<FIELD>` prefix or the historical
`AIWORKER_<FIELD>` prefix (both are accepted; the `AIWORKER_REGEN_` form wins if a
field is set under both). For example, `AIWORKER_REGEN_HORDE_URL` and
`AIWORKER_HORDE_URL` both set `horde_url`.

## Shared dashboard configuration

The terminal and native browser use the same field catalogue, name validation, preset planning,
interlock checks and YAML writer. The setup check uses the names of the enabled roles only. An
alchemy-only or text-only worker can leave the image worker name at its template value. Each enabled
role needs a unique name. New workers start with the adult-request switch off in guided setup.
A choice here covers both image and text generation.

The native editor reads a limited view of the configured fields. Credentials have a presence flag
and an empty replacement field. A blank field leaves the stored value alone. A preview validates
the pending changes and identifies settings that require a restart. It leaves the file untouched.
The native setup form accepts only the role, identity, image preset, content, processing and text
settings needed for guided setup. The full editor also offers the existing hardware presets,
the model catalogue and per-card settings.

Each dashboard records the revision of the YAML file when it opens the file. Writers take a per-file lock under
`.horde_worker_regen/locks/`, check that revision and atomically replace the file. If another tab
or editor saved changes since the form opened, reload the form before editing again. This check
also applies to a change made by the terminal while the browser is open.

The Recommended and Showcase setup presets work without a Civitai token. Both leave LoRA off
until you supply a token and enable it. An existing saved token counts and is preserved.
A model selected through a popularity rule may still require a login to download.

## Config tab save checks and presets

The dashboard's **Config** tab is the preferred editor for operator-facing
settings. It keeps advanced and restart-locked fields away from the everyday
pages, preserves comments and untouched YAML keys, and shows a persistent summary
of what the current form serves (roles, model rules, major feature flags, and
rough process count). A separate unsaved-change strip names the edited fields and
calls out which ones require **Save + restart worker**. A plain **Save** writes
only fields that actually changed; **Save + restart worker** is only needed for
fields marked with the restart marker.

The editor also runs import-light interlock checks while the form is being edited
and again before writing the file, so configuration mistakes are caught even when
no worker process is running. Persistent warnings stay visible above the tabs;
blocking errors still stop the save and jump to the relevant tab. The guarded
combinations include inpainting without img2img, SDXL ControlNet without
ControlNet, post-processing enabled while the post-processing lane is off, LoRA
without a CivitAI token, all three worker roles disabled, extra-slow mode combined
with incompatible throughput settings, and exact model names present in both
load and skip lists. A `TOP`/`BOTTOM`/`ALL` model rule without a CivitAI token is
a warning: the worker downloads without one, and only a selected Civitai-hosted
model that requires a login fails. The token checks apply only while the dreamer
role is on, since LoRA and the image model list serve image generation alone.

Only an error the pending edits introduce blocks the save. An error already in
the saved file is reported beside the warnings, because refusing the save cannot
fix it and would strand an operator who cannot fix it from the editor, such as a
missing token on a remote dashboard that withholds credential fields.

The **Apply preset** action offers built-in hardware starting points (for example
4090/64 GB SDXL balanced, 4090/64 GB large-model, 2080/32 GB SD1.5-safe, and
midrange 12-16 GB balanced). Applying a preset does not save immediately. The
operator sees every setting the preset would change, grouped by category, each
change is individually checkable, and changes such as enabling LoRA are left
unchecked when their precondition (a CivitAI token) is missing. Advanced sections
have an explicit warning banner because their defaults are meant to be left
alone unless a log message, benchmark, or support instruction points there.

## Critical sections

### Image models and model stickiness

`image_models_to_load` is the list of model names the worker will accept jobs
for. `horde_model_stickiness` (0.0-1.0) controls how likely the worker is to
prefer models already loaded in VRAM when popping. Higher stickiness reduces
model-switching overhead on slow disks at the cost of occasionally missing jobs
for other models.

An explicit `models_to_load: []` and an absent key both load the top 2 models on a worker that serves image
generation. The SDK substitutes `top 2` for the empty list. Pydantic does not validate a field's default,
so for an absent key the config loader applies the same default when no card sets its own list, and logs
"No models_to_load in bridgeData.yaml; loading the default top 2 models." Hot reloads that keep applying the
default do not repeat the line; it is logged again only after a reload that set the key. A worker with
`dreamer: false`, or a CPU-only install, keeps an empty list.

Stickiness only activates when the number of configured models exceeds
`max_inference_processes` (`queue_size + max_threads`) **and** every inference
process already has a model loaded. When it fires, the pop is restricted to
models already loaded on idle processes.

`only_models_on_disk` (default `false`) constrains the served set to models whose
weights are already present. The load rules are resolved as usual (literal names
plus any `TOP n` / `ALL` expansions), then any resolved model that is not on disk
is dropped rather than downloaded. This pins the worker to what you already have
without curating an explicit list, and guarantees a config edit never triggers a
large download. Presence is resolved against the configured weights root
(`cache_home` / `AIWORKER_CACHE_HOME`), the same location the worker downloads to.
The HuggingFace hub cache follows it too: once the cache root is known, the worker sets `HF_HOME` to
`<cache_home>/hf_transformers` (replacing any ambient `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE`) before
spawning children, so the transformers-backed ControlNet annotators resolve through one cache shared by
the download, inference and safety processes. The directory is the one `horde_safety` has always used
for the safety models' transformers cache, so existing workers already hold those weights there; the
CLIP/BLIP folder (`<cache_home>/clip_blip`) is fixed by the cache root and never follows `HF_HOME`. The
utilities process keeps its own isolated location under its own policy.

The download process copies the annotators' hub entries once, on its first start under the
current cache, from wherever this install's annotator verify marker says they were fetched: an ambient
cache (`HF_HUB_CACHE`/`HF_HOME`, or the hub's default under the user's cache directory) when the marker
predates the location key, or the directory a previous worker version named. It copies rather than
moves, because an ambient cache may be shared with other applications. A stamp under the cache records
that the question was settled, so it is never revisited, and a fresh install settles it without copying
anything. hordelib's verify marker is keyed on the cache location, so the verify re-runs once against the
new location before any job can need a detector from it.

#### The `disagg_optimized N` model rule

`disagg_optimized N` is a worker-local model rule (listed in `models_to_load`
like `top N` or `all`) that resolves to the `N` image models best suited to the
disaggregated stage pipeline. The candidate pool is every model that passes the
static disaggregation-eligibility check (an SD1.5/SDXL-family baseline, not an
inpainting variant) and is known-downloadable. Candidates are ranked by two
signals, in order:

1. **Shared-VAE cluster size.** Disaggregated jobs decode on a shared VAE lane,
   so models that carry byte-identical VAE weights let one materialised VAE serve
   many models from a warm in-RAM copy. Models in a larger shared-VAE cluster are
   preferred, largest cluster first. Clusters are derived from each model's
   component content hashes, merging the reference record's declared hashes with
   any local on-disk component-identity sidecar (the local value wins on
   conflict), so the ranking improves as real checkpoints land on disk without
   depending on the reference having complete hash coverage.
2. **Popularity.** Within a cluster tier, the more-used model comes first, using
   the same monthly usage ranking `top N` reads from the horde stats API.

When no hash data exists at all (neither record nor sidecar), the rule degrades
to pure popularity order, identical to `top N` filtered to the
disaggregation-eligible pool. The chosen set and the shared-VAE cluster sizes
that drove it are logged once at startup. Pair this rule with
`disaggregation_optimized_mode` (below) to serve the models that share a VAE lane
most effectively on a small-VRAM card.

### Queue sizing

`queue_size` controls how many jobs the worker will hold in its internal
pipeline at once (pending + in-progress + pending-safety + pending-submit). The
pop gate checks `queue_size + max_threads`, summed across every driven card's
effective config, as the ceiling; the `max_threads` share accounts for the fact
that jobs "in progress" still occupy the pending stage (dual presence), so the
budget reads as "running plus buffered" per card.

`standby_job_when_busy` (default `true`) lets a card whose inference processes
are all busy take one job to wait behind them, even past that budget. While
every inference process of a card runs a job and the card does not have a job
waiting, the worker requests one more job when the running job closest to
finishing is expected to end within a pop request's round trip plus the pop
interval. The card then starts its next job when the process frees. This matters most on a card with
one inference process or with `queue_size: 0`, which otherwise sits idle for a
request's round trip after every job. Set it to `false` to request the next job
only after a process is free. See
[Performance and backpressure](performance_and_backpressure.md#the-standby-job).

In the dashboard, use **Throughput → Request a standby job** to change this worker-wide setting.
The process preview shows the base job budget before GPU overrides and whether standby can add
one waiting job. This adds no process. Extra-slow mode and zero-queue presets leave standby
unchanged. Turn it off if a slow job makes the next job wait too long.

### Process count

How many inference processes the worker spawns is not a single setting; it is
derived from the concurrency fields, and the result is easy to under- or
over-estimate. Per card the worker runs:

```
inference processes = queue_size + max_threads
```

with these adjustments:

- **Single-model collapse:** a worker offering exactly one concrete model at
  `max_threads: 1` collapses to a single inference process (a `top N`/`all` meta
  command counts as many models, so it does not collapse).
- **Queue cap:** `queue_size` is capped to `3` once `max_threads >= 2`.
- **Extra-slow clamp:** `extra_slow_worker` forces `max_threads` to `1` and
  `queue_size` to `0` first, so the count becomes `1`.
- **Alchemist-only:** a worker with `dreamer: false` (or a CPU-only install)
  runs a single inference process regardless of the above; image concurrency is
  what the process pool exists for.

There is always **one additional safety process**. The formula above is an **upper bound**: two
plan-time caps can lower it, each only ever reducing a card and never below one context per card.
First, a **per-card VRAM-fit cap** bounds every card (single-GPU included) to the inference contexts
its VRAM physically holds: each planned context's idle CUDA/runtime baseline plus one copy of a
single typical (SDXL-class) working set, within the card total net of the proportional admission
noise buffer. A very large model (Flux, Cascade, Qwen, Z-Image) does not raise this bound: it never
co-samples with another very large model, shares the card with a smaller job only when the arbiter
confirms room, and is otherwise paid just-in-time by the whole-card residency machinery when one
actually dispatches, not reserved at spawn, so the spare contexts stay free to preload the next
model. Second, a **shared-RAM cap** (`cap_card_process_counts`) applies to every host, single-GPU
included, and lowers the count so the worker-wide resident set fits the single system-RAM pool (each
resident context retains system RAM that no card's VRAM offsets; a second card doubles VRAM, not
RAM, and one card's plan can over-commit the pool alone). Both are spawn-time bounds; the running
worker's runtime governor down-regulates live concurrency further under memory pressure. The default
`horde-benchmark run` assessment obeys both caps, including runtime capacity changes after all
accepted work has finished. The explicit `--exhaustive` developer harness bypasses these startup
caps to probe higher concurrency. When a cap reduces the configured count the worker logs the
arithmetic so the smaller spawn is explained.

When the resolved plan contains more than one inference process, the lifecycle
manager also divides the host CPU count among the planned inference processes,
the safety process, and each enabled GPU lane. Every such child receives the same
floor-of-two OpenMP/MKL thread cap, computed once from the startup plan, before
device pinning or any other torch/hordelib import. This avoids
host oversubscription from torchsde's CPU-side Brownian-tree work and preserves CPU
capacity for off-GPU safety checks. Explicit operator `OMP_NUM_THREADS` or
`MKL_NUM_THREADS` values are retained; a single-inference-process worker is left
unchanged.

The **Config tab** shows a live estimate of this count under the Throughput
fields, updating as you edit, so the consequence of a concurrency change is
visible before you save.

### Performance modes

Three boolean flags set timings and intake. High performance mode wins when both
performance modes are set.

| Effect | Normal | `moderate_performance_mode` | `high_performance_mode` |
| ------ | ------ | --------------------------- | ----------------------- |
| `process_timeout` | 300 s (the default) | 1/2 of the default | 1/3 of the default |
| Megapixelstep intake budget, per card | 15 | 60 | 80 |
| Megapixelstep pause | full length | shortened, see [Megapixelstep backpressure](performance_and_backpressure.md#megapixelstep-backpressure) | shortened further |
| Concurrent-overlap headway scale | 1.0 | 0.75 | 0.5 |
| Idle-fill small-job ceiling | 100 megapixelsteps | 200 | 400 |

`extra_slow_worker` disables both performance modes and forces `queue_size=0`,
`max_threads=1`, and `preload_timeout` to at least `150`.

On a multi-card host the megapixelstep budget is the sum of each card's figure,
so two cards in normal mode have a budget of 30. The modes do not change
`post_process_timeout`, the pop frequency (1 s in every mode), safety-check
timeouts or preload admission. `very_fast_disk_mode` governs preloading. A
config can hold a `post_process_job_overlap` key. It is not a setting, and the
worker ignores it, since the config model accepts unknown keys.

### VRAM and RAM budget

Because several inference processes share one GPU, a large model set or a deep
`queue_size` can over-commit the device and crash with an out-of-memory error.
The VRAM/RAM budget guards against this by gating model preloads on **measured**
free VRAM and available RAM rather than process counts. It also decides when to
keep a model resident versus evict it, so the worker no longer needs a manual
"keep models resident" switch. See
[The VRAM and RAM budget](performance_and_backpressure.md#the-vram-and-ram-budget)
for how it works.

| Field                | Default | Effect                                                                                                                                                                  |
| -------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enable_vram_budget` | `true`  | Gate preload and dispatch materialisation (including leased-child clearance) on measured free VRAM/RAM, and evict idle resident models under pressure. `false` restores availability-only placement while retaining readiness, co-residency, and other non-budget safety gates (not recommended on a shared/consumer GPU). It also makes every budget-dependent feature inert; see below. With the budget off, a post-processing chain the arbiter would not admit takes the cheapest reclaim rung that acts, then dispatches on the same tick. |
| `vram_reserve_mb`    | `2048`  | Co-residency safety margin: free VRAM (MB) kept in reserve on top of a job's estimated peak while a model samples *beside* others. Covers transient spikes such as tiled VAE decode and sizes how many models co-reside and how deep a whole-card teardown goes. It is *not* a hard load-feasibility floor: whether a model's weights can load at all is governed by ComfyUI's own streaming threshold (`minimum_inference_memory`), so a large checkpoint whose weights fit the drained card (e.g. an ~11.5 GB Flux on 16 GB) still loads via whole-card residency even when this margin exceeds the leftover headroom. Larger trades co-resident throughput for safety.                |
| `vram_admission_noise_mb` | `None` | The VRAM admission margin (MB) subtracted from the measured free reading before a load or dispatch is judged to fit. Unset derives it from the card (5 % of the total on Windows/WDDM, 2.5 % where the NVML reading is device-wide, never below 512 MB). The one margin the admission keeps, so a whole-card model on a card at its edge is refused by exactly this much; lower it (or set 0) for a model you have seen run with the card to itself. Does not move the device-free governor's pressure floors. Per-card under `gpu_overrides`. |
| `measured_load_probe_seconds` | `10` | Seconds the head must have starved at a card with nothing left to reclaim before one real load is admitted to see whether it fits. Reclaim rungs and the idle-context teardown run first; 0 probes as soon as the ladder is empty. A job that misses the free-VRAM reading by more than 1024 MB waits at least 60 s, unless the worker has already measured that job's peak or the job is staged under the clearance lease, which takes this delay at any shortfall. A staged job does not wait for this delay when its model holds the card's teardown residency, its process is the card's only inference process, other work on the card and rungs applied for the job cannot still free room, and the driver is not paging the worker's allocations. A staged job's probe also comes once it has waited at clearance for the lease-acquire timeout less the longer of this delay and the card's measured load seconds. Per-card under `gpu_overrides`. |
| `starved_head_lane_reclaim` | `true` | Whether a head starved past the teardown grace, with every cheaper reclaim exhausted, may stop an idle service lane (post-processing, safety off-GPU, the image-utilities lane) to make room, cheapest first and one at a time. The lanes are restarted once the card has room again. Per-card under `gpu_overrides`. |
| `starved_head_utilities_pause` | `true` | Whether the image-utilities lane is among those lanes. It is the last lane stopped, and it has to be restarted afterwards. Per-card under `gpu_overrides`. |
| `whole_card_models` | `[]` | Models (by reference name or baseline id) the worker must treat as needing the card to itself regardless of what its footprint store measured; keeps the whole-card claim the measured rule would otherwise retire. Per-card under `gpu_overrides`. |
| `whole_card_residency_max_hold_seconds` | `180` | The longest the worker asks the horde only for the model that holds the card, measured from the grant, and the longest the card is kept for that model once its work drains. Past it the worker asks for every model again. It does not end the hold while a job for the model is pending or running, including jobs that arrive after it. `0` turns off both this cap and asking for one model only. |
| `whole_card_claim_policy` | `when_it_pays` | Config tab label **Hold the card for low-earning models** (Always / Only when it pays). With `when_it_pays` a model that earns clearly less per card second than the rest of the card's work does not get asked for alone while it holds the card. The worker asks for the other models instead, and asks for that model again `whole_card_low_earning_return_seconds` after its jobs finish. A model with too few jobs measured is asked for alone as before. `always` asks for the holding model alone whatever it earns. The cost of `when_it_pays` is that a job for another model can arrive and wait while the low-earning model holds the card. The cost of `always` is the kudos given up while the card serves the low-earning model alone. A change restarts the measured earning figures. Single-card hosts only. |
| `whole_card_claim_always_models` | `[]` | Config tab label **Always hold the card for these models**. Models, by reference name, that are asked for alone while they hold the card whatever they earn. A model pinned to a seat of the enabled model pool, and a model the card fits only at a reduced size, are treated as listed. |
| `whole_card_low_earning_return_seconds` | `180` | Config tab label **Seconds a low-earning model stays out after its jobs finish** (Advanced). At least 1. While `whole_card_claim_policy` does not hold the card for a low-earning model, the worker stops asking the horde for it. Its jobs already taken finish, and it is asked for again this many seconds after the last one. It is asked for sooner when the horde answers a pop without it with no job, or when the worker has no work. A longer value gives more card time to better-paid models and serves fewer of that model's jobs. A shorter value serves it more often, and jobs for other models can wait behind its jobs again each time. It does not change the earning figures. Single-card hosts only. |
| `ram_reserve_mb`     | `4096`  | Host RAM kept available after every admitted and incoming allocation lands; overlaps the hard floor and never sets the soft hold.                                                                           |
| `ram_pressure_pause_percent` | `85.0` | Absolute whole-host RAM danger floor, evaluated every scheduling tick. At/above this usage percentage the worker degrades (refuses new model loads, sheds idle resident processes, recycles an over-ceiling process, pauses pops) until RAM recovers, rather than loading weights through an out-of-RAM host and being OS OOM-killed. The default leaves ~15% free because a resident process can allocate several GB in a single step. |
| `ram_pressure_min_free_mb`   | `1024` | Free-RAM (MB) companion floor: the worker also degrades below this many MB free. The effective floor is `max((100 - ram_pressure_pause_percent)% of total RAM, this)`, so the percentage protects large-RAM hosts and the absolute floor protects small ones. |
| `ram_per_process_max_mb`     | `18432` | Private RAM (MB), falling back to RSS, one inference process may hold before it is a reclaim candidate; the effective ceiling is raised to fit the largest offered context seed with slack *while the host is under the danger floor*. Over it, an idle process is recycled immediately and a busy one is drained (fed no new work) then recycled once its job finishes, so a single process's balloon cannot drive the summed footprint into an OS OOM kill. Consulted only under the floor, so a roomy host never recycles. `0` disables. |
| `component_cache_budget_mb`  | `None`  | Host-RAM budget (MB) for each GPU child's in-process model-component cache. Unset (the default) keeps the legacy single-slot cache (one component resident at a time); a positive value keeps as many loaded checkpoints/components warm in RAM as fit within it, so a swapped-away model reloads from RAM instead of disk. `12288` was validated in testing on a 16 GB card. Size yours against the host RAM left beside `ram_per_process_max_mb` and the other programs on the host. `0` is equivalent to legacy. |
| `post_processing_fault_breaker_enabled` | `true` | Disable post-processing on this worker after repeated post-processing over-commit faults, so it stops feeding the horde's forced-maintenance spiral (see below). |
| `post_processing_fault_threshold` | `4` | The breaker trips when *more than* this many post-processing over-commit faults occur within the window (tolerates 4, trips on the 5th). |
| `post_processing_fault_window_seconds` | `1800` | Rolling window (seconds) over which `post_processing_fault_threshold` is counted. |

`enable_vram_budget: false` disables more than the budget itself. Several placement
features are driven by the budget's arithmetic and are simply never consulted while
it is off: `whole_card_exclusive_residency`,
`whole_card_residency_safety_off_gpu`, and `overbudget_exclusive_mode`. Setting one
of them to `true` alongside a disabled budget does nothing, with no symptom to
notice. The worker therefore names any of them the operator set explicitly in a
startup warning, so the dependency is visible rather than inferred; the remedy is to
enable the budget. Two more effects follow. Retention is denied for every job
(`budget_inactive`), so a lane does not keep its weights between jobs. A whole-card grant of either rung is also not made, so the pop claim that advertises one model
while it holds the card does not engage, and the model switch rate follows what the
horde sends for the whole offer.

A card sized to one inference context (by `max_threads`, or by the VRAM-fit and
RAM-fit caps on the process count) does not have a spare context to preload the next model,
so every model switch loads with the card idle. A
[standby job](performance_and_backpressure.md#the-standby-job) can overlap the request with
the running job, but its model still has to wait for that context. On such a
card the offer narrowing (the whole-card pop claim and the residency advertising
bias) is what keeps consecutive jobs on one model.

The host-RAM gates share one headroom model. `ram_reserve_mb` has one meaning: an additive
reserve above marginal work. It overlaps the absolute `ram_pressure_*` floor, so the larger of
reserve and floor is protected once. A checkpoint swap is charged from checkpoint bytes plus
feature RAM; a restored context uses private working-set bytes or the context seed before a
measurement exists. Requirements are ordered from hard floor through soft hold and preload to restore.

The soft hold tracks the sum of in-flight feature allocations that could push available RAM below
the hard floor. It evicts idle models in the same governance tick and releases when that risk clears.
Raising the reserve does not widen this band or estimate a context's size. Below the hard floor,
idle models and contexts are shed, with drain/recycle reserved for processes above the effective
model-aware ceiling. `ram_per_process_max_mb` is compared to private bytes when reported, otherwise
RSS, and is protected by the largest offered context seed plus slack. Config load warns about an
undersized ceiling. A SIGKill below the floor remains classified as an OS OOM kill, rather than a
slot crash.

On a host running several worker roles together (a dreamer plus an alchemist
and/or a scribe), the plan-time process-count sizing additionally reserves RAM for
those co-tenants up front, so the resident image-context count is sized against
what is actually left of the shared pool rather than the whole of it.

When the budget evicts resident models to reclaim VRAM/RAM under pressure, it
logs prominently; frequent eviction/reload churn is a signal to reduce the model
set or the queue depth.

`component_cache_budget_mb` is the lever that lets a small-VRAM card serve diverse
traffic without paying a full disk reload on every model switch: each GPU child
(the inference processes and the VAE/component lanes) keeps recently loaded model
components warm in RAM up to the budget. The worker exports the budget to those
children as the `HORDE_COMPONENT_CACHE_MB` environment variable at start, tracks
which checkpoints each child holds staged, and offers that staged set alongside
the VRAM-resident one when it narrows its pop advertising under a model-swap
backlog. Under host-RAM pressure the worker first evicts only the idle, staged
components no queued or in-flight job needs (a targeted reclaim that leaves a
queued job's staged model warm) before falling back to the coarser whole-RAM
unload, so opting in trades host RAM for far fewer disk reloads.

### Very fast disk mode

`very_fast_disk_mode` tells the scheduler that model loading from disk is
essentially instant. When enabled, the scheduler allows more concurrent model
preloads and is less aggressive about keeping models in VRAM.

### Custom models

`custom_models` allows the worker to accept jobs for model names not in the
standard horde model reference. Each entry contains `name`, `baseline`, and
`filepath`. At startup the parent validates that the name does not shadow the
public/beta reference and that the path is a readable regular file, then
atomically materializes hordelib's custom-model registry before any inference or
download child starts. The same validated record is merged into the parent's
model metadata, so scheduling and child loading agree on its baseline. Invalid
entries are withheld from the pop offer and reported in the log and dashboard.

Baseline vocabulary comes from `horde_model_reference`; the worker subtracts
hordelib's split-UNet and Stable Cascade families because this configuration
shape represents one fused checkpoint. Thus dependency updates add newly
supported checkpoint baselines without a copied worker/TUI allowlist. The Config
tab's **Add custom model...** builder and its YAML validation use the same typed
definition as startup.

Defining a model does not implicitly offer it: its name must also resolve into
`image_models_to_load` (the builder can add it to the Offer list). Changes are
restart-only. A hot reload retains the running registry and model offer until the
restart rather than letting the parent advertise a definition its existing
children never loaded.

On Windows, `filepath` accepts native backslashes when the YAML value is a plain
(unquoted) scalar. The dashboard normalizes newly entered paths to forward slashes
when writing the file, so its output is also safe if an operator later quotes it.

### The dedicated post-processing lane

Post-processing (upscalers, face-fixers, background removal) runs on a dedicated
process lane rather than inside the inference processes, controlled by
`dedicated_post_processing` (`auto`/`on`/`off`; `off` also stops the worker
offering post-processing, since the lane is the only place it runs). The lane
keeps the post-processing models resident (no per-job reload), frees the
inference slot the moment sampling and VAE decode finish, and reports its VRAM
telemetry into the same device-free budget view as inference processes. The
budget charges the lane's fixed CUDA context through the normal process-count
forecast and charges each active post-processing job's estimated upscale/face-fix
peak through the shared committed-reserve ledger until its result returns. Under
pressure, the scheduler can evict idle inference models and ask an idle
post-processing lane to unload its modules from VRAM/RAM before starting more
work; the whole lane is a pause candidate only while post-processing is enabled
and still offered. A pending chain that fits the card once drained gets the next drain window before a fresh sampler that
would be unable to co-reside with it, and speculative model preloads yield to the same drain window so they
do not recreate the pressure the lane is waiting to clear. The lane is one card's tenant, so on a multi-GPU
worker both holds apply to that card's dispatches and loads only, and the other cards go on serving. Only structurally unhostable chains become
no-image faults. See
[Process lanes and job chaining](process_lanes_and_chaining.md) for the full
picture, including how lane failures are reported as no-image faults rather than
silently submitting raw images for jobs that requested post-processing.

When the worker already has two accepted jobs that still need post-processing,
the image popper temporarily withholds `allow_post_processing` but continues
popping ordinary generation work. This count includes jobs still queued or
running inference, not only jobs already at the lane, and graph-backed alchemy
forms waiting for or running on the same lane. The shaping is separate from the
fault breaker: it clears automatically as the commitments drain and does not
mean the worker is unable to serve non-post-processing jobs.

`post_processing_fault_breaker_enabled` is the self-protective backstop, and it
works two ways. Reactively, if post-processing peaks keep failing to host (more
than `post_processing_fault_threshold` over-commit faults within
`post_processing_fault_window_seconds`), the worker stops advertising
post-processing so the horde stops sending it upscale/face-fix jobs it cannot
host, ending the fault-to-forced-maintenance spiral. It re-enables on its own
once the window passes with no further over-commit fault. Proactively, the worker
withholds post-processing at pop time while the VRAM arbiter rules a
representative post-processing peak out on every driven card, which happens only
when the peak exceeds what an emptied card could offer. A card that is merely full
defers, and the dispatch-side reclaim ladder makes room for the real chain when it
arrives, so free-VRAM swings never close the offer. That ladder can unload the
coldest idle model no queued or running job needs, one model per step. With
`enable_vram_budget: false` the dispatch verdict is advisory. Its cheapest
reclaim rung still runs, and the chain dispatches on the same tick. See
[Resilience and recovery](resilience_and_recovery.md) for how it sits alongside
the other self-protective throttles. A separate, session-latched suppression is
used when a whole-card model cannot fit beside even the post-processing lane's
bare GPU context; that structural case does not auto-recover, so the worker logs
an operator warning and the TUI health view shows post-processing as disabled
until restart.

### Recovery from horde-forced maintenance

| Field                             | Default | Effect                                                                                                                                              |
| --------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auto_clear_server_maintenance`   | `true`  | Let the worker clear *horde-forced* maintenance itself once it is fit to serve again. Attempts widen (10 min, 30 min, then hourly) and only go out while an inference slot is free, no pop pause stands, and nothing has faulted recently. Maintenance an operator or a supervisor guard set deliberately is never touched. |

The horde force-sets maintenance on a worker that drops too many jobs, and it
never lifts that again: the worker's pop is rejected on every retry, and the local
latch that mutes its status output is only cleared by a successful pop. Left to
itself a worker therefore sat rejected and silent until a human intervened, even
long after the local remedy (a model quarantine, a fault-rate pause) had removed
the cause. With this on, the worker asks the horde to clear the flag on a widening
backoff, gated on being able to serve, and it never stops retrying. Set it to
`false` to keep a forced pause standing until you clear it yourself. See
[Rejoining after horde-forced maintenance](resilience_and_recovery.md#rejoining-after-horde-forced-maintenance).

### Pipeline disaggregation (experimental)

`enable_pipeline_disaggregation` opts the worker into the disaggregated stage
pipeline. It is experimental and off by default. When on (in `bridgeData.yaml`
or through `AIWORKER_REGEN_ENABLE_PIPELINE_DISAGGREGATION`), an eligible job is
split across processes rather than run whole: a dedicated text-encode service
produces the conditioning, the inference processes run UNet-only sampling, a
dedicated VAE lane handles encode and decode, and post-processing is forced onto
the dedicated post-processing lane. A job is only eligible when it is an
SD1.5/SDXL txt2img, img2img, or remix job with no ControlNet; anything else falls
back to the whole-job path. The config editor exposes the toggle under the
Advanced catalog, and changing it needs a worker restart.

`pp_overlap_margin_mb_disaggregated` is an experimental tuning lever for the
post-processing co-residency gate under disaggregation. When the static
co-residency check withholds an overlap, the worker gives its measured
device-free reading a second say and admits only when the free (net of the VRAM
reserve, the sampling peak, and any pending chain reserve) clears a fixed margin
(1024MB by default). A disaggregation-class-eligible job holds only its UNet-only
sampler peak, so setting a positive value here applies that margin in place of
the default for those jobs only. Monolithic-path jobs always keep the 1024MB
default. Leave it unset (the default) to keep today's behavior. Only meaningful
when `enable_pipeline_disaggregation` and the VRAM budget are on. The `512` value
in the preset below is not arbitrary: it ran gate-clean over a multi-hour soak on
the reference 16 GB card, and is bundled with that provenance as operator
guidance.

#### `disaggregation_optimized_mode`

`disaggregation_optimized_mode` is a one-switch operator preset for a
disaggregation-tuned worker on a small-VRAM card. Off by default. When on, it
applies a bundle of measured-good settings to any of the bundled fields the
operator **left at their default**:

| Bundled field                        | Preset value | Rationale                                                                 |
| ------------------------------------ | ------------ | ------------------------------------------------------------------------- |
| `enable_pipeline_disaggregation`     | `true`       | Turn the pipeline on (the whole point of the preset).                     |
| `pp_overlap_margin_mb_disaggregated` | `512`        | Ran gate-clean over a multi-hour soak on the reference 16 GB card.        |
| `component_cache_budget_mb`          | `12288`      | ~12 GB warm-component cache validated on the reference 16 GB card.        |

An explicit operator value always wins over the preset, and every application or
override is logged (never silently applied or dropped). In particular, setting
this mode true while `enable_pipeline_disaggregation` is explicitly `false` keeps
disaggregation off and logs a warning, since the preset then does nothing.

The `12288` cache figure is **lane-first, not cache-first**. A larger budget is
not better: raising it to `24576` (~24 GB) measured **~23% slower** sampling on
the reference card, because keeping several UNets resident in RAM competes with
the sampling working set. The throughput win of disaggregation comes from the
stage **lanes** (a shared VAE lane, a shared encode lane), not from holding more
whole models resident. Raise `component_cache_budget_mb` above the preset only
against measured host-RAM headroom (sized beside `ram_per_process_max_mb` and any
co-tenants), never on the assumption that more cache is faster. Pair this preset
with the `disagg_optimized N` model rule so the served set shares VAE lanes well.

### Worker roles

Three independent flags decide what a worker serves, and any combination of them is valid:

| Field       | Default | Effect                                                                            |
| ----------- | ------- | --------------------------------------------------------------------------------- |
| `dreamer`   | `true`  | Serve image generation. The historical worker; deselect it to run other roles only. |
| `alchemist` | `false` | Serve alchemy forms (see [Alchemy](#alchemy)).                                     |
| `scribe`    | `false` | Serve text generation (see [Text generation](#text-generation-scribe)).            |

With all three off the worker has nothing to serve and logs a warning. A CPU-only install cannot serve
image generation regardless of `dreamer`, so only the other roles run there.
[`capabilities.enabled_workloads`][horde_worker_regen.capabilities.enabled_workloads] is the single
derivation of served workloads from these flags, and it drives process sizing and the dashboard's mode
identity.

### Alchemy

`alchemist: true` opts the worker into **alchemy** jobs (`/v2/interrogate/pop`) in
addition to image generation. Alchemy work reuses the existing child processes
rather than spawning its own: graph forms (upscalers, face-fixers, background
removal) run on the inference processes; CLIP/caption and other text-output forms
(interrogation, NSFW, caption, `vectorize`, `palette`, `describe`, `aesthetic`) run
on the safety process. The forms the worker offers come from the `forms` field;
`forms` is left empty by default, which advertises the default set (caption, NSFW,
interrogation, post-process, and the text-output forms `vectorize`/`palette`/
`describe`/`aesthetic`). A newly-added text-output form is withheld until the
server advertises it, so a worker can ship ahead of the server go-live without
risking a rejected pop.

The text-output forms return their result inline (no R2 upload): `palette` extracts
a dominant-colour list, `describe` bundles a blurhash + perceptual hashes + geometry,
and `aesthetic` returns a LAION 0-10 quality score (reusing the CLIP embedding the
safety process already computes).

| Field                       | Default | Effect                                                                                                     |
| --------------------------- | ------- | ---------------------------------------------------------------------------------------------------------- |
| `alchemist`                 | `false` | Enables alchemy popping/processing at all.                                                                  |
| `alchemy_caption_enabled`   | `false` | Opts into caption forms. Off by default because captioning loads BLIP into the safety process; BLIP remains in RAM but is returned to CPU between forms so it is not fixed GPU residency. |
| `aesthetic_scoring_enabled` | `true`  | Opt into attaching a LAION aesthetic score to **every** image generation as `gen_metadata` (computed for free from the safety pass's CLIP embedding). Independent of offering the `aesthetic` alchemy form. The worker still withholds the score until it detects the server accepts the `aesthetic_score` metadata type (the server rejects a submit carrying an unknown type), so leaving this on is safe ahead of the server's go-live. Set `false` to skip it entirely (and the one-time predictor-weight download). |
| `alchemy_allow_concurrent`  | `true`  | Allow alchemy to run alongside image jobs. When `false`, alchemy is strict **backfill**: it pops only when the image queue is empty. |
| `alchemy_max_concurrency`   | `1`     | Maximum alchemy forms in flight (dispatched, awaiting result) at once. Raise it on machines with spare compute/VRAM. |
| `alchemy_vram_headroom_mb`  | `2000`  | The lowest VRAM cost (MB) the worker assumes for one alchemy form. A form is popped only when the card's free VRAM, less what in-flight work has already claimed, covers the larger of this and the median measured cost of recent forms. |

Image jobs always win contention for a process; in concurrent mode, alchemy only
uses a process lane no waiting image job needs **and** only when the VRAM-headroom
gate passes. See
[Performance and Backpressure → Alchemy backpressure](performance_and_backpressure.md#alchemy-backpressure).

### Text generation (scribe)

`scribe: true` opts the worker into **text** jobs (`/v2/generate/text/pop`). The generation itself runs
in a separate program, the text backend (koboldcpp today; sonar and others planned). The worker launches
and supervises it when `text_backend_managed` is true (the default), and otherwise reaches one the operator
runs over HTTP at `kai_url`. Text jobs do not run in the worker's inference processes. Nothing
is popped until that backend reports a loaded model and describes itself, and each figure advertised is
the lower of the operator's and the backend's. See [Text generation](text_generation.md) for the flow's
behaviour and its current limitations.

| Field                            | Default                   | Effect                                                                                                                                                                                                                       |
| -------------------------------- | ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scribe`                         | `false`                   | Enables text popping/processing at all. Read when the worker builds its flows, so turning it on takes a restart.                                                                                                              |
| `scribe_name`                    | `"An Awesome Scribe"`     | The worker name this role registers under. Unique horde-wide, and cannot reuse `dreamer_name` or `alchemist_name`.                                                                                                             |
| `kai_url`                        | `"http://localhost:5000"` | Where a text backend you run yourself listens. Only used when `text_backend_managed` is `false`; a backend the worker runs is reached on `text_backend_port`.                                                                 |
| `max_length`                     | `80`                      | Ceiling on tokens generated per job. Advertised as the lower of this and the backend's limit, and, unless `text_generation_timeout_seconds` is set, the figure the per-generation deadline is derived from.                    |
| `max_context_length`             | `1024`                    | Ceiling on prompt-plus-generation tokens. Advertised as the lower of this and the backend's limit.                                                                                                                            |
| `text_model`                     | unset                     | Which model a worker-run backend loads: a catalogued model's name, as the text model reference spells it, or the path to a model file of your own. An existing path is that file; anything else is looked up as a name. Required when `scribe` and `text_backend_managed` are both true; the config is refused without it. |
| `text_models_dir`                | unset                     | Where model files the worker fetches are kept. Unset means `<AIWORKER_CACHE_HOME>/text_models`. The worker chooses that location because the model reference publishes no folder for text models. A `text_model` naming a path is read where it sits. |
| `text_model_name`                | unset                     | Override the advertised model name, as the text model reference spells it (`author/Model`, plus any quant suffix). Unset follows the resolved model: the record's name, the file's stem, or what an attached backend reports. Give the plain name: the backend prefix is derived, and a prefixed name is rejected. |
| `text_threads`                   | `1`                       | How many generations the backend runs at once; also the flow's in-flight ceiling and the thread count advertised on a pop. The parallel generations share one context, so a managed koboldcpp is launched with `text_threads` × `max_context_length` of it, at a VRAM cost in proportion; a backend you run needs `--contextsize` sized the same way. Unrelated to `max_threads`, which sizes GPU inference lanes. Bounded 1-16. |
| `text_generation_timeout_seconds` | unset                    | Per-generation deadline. Unset derives it from `max_length` at a slow tokens-per-second floor (`max_length / 2 + 10`, the legacy scribe bridge's convention).                                                                  |
| `text_stall_seconds`             | `30`                      | Seconds with no text arriving before a generation is abandoned and the job faulted. The answer streams, so silence tells a wedged backend from a slow one, which the deadline above cannot. The first token after the backend starts is exempt: a cold backend takes seconds to produce anything. |
| `text_backend_kind`              | `koboldcpp`               | Which backend program serves text, in the horde's naming. Decides how it is launched, which driver talks to it and how the advertised name is prefixed. koboldcpp is the first supported backend. For one the worker cannot launch yet, no backend is started and the worker logs an error listing the ones it can launch. |
| `text_backend_managed`           | `true`                    | The worker launches and supervises the backend itself: obtains the executable and the model file, starts it on `text_backend_port`, relaunches it if it exits, stops it on shutdown. `false` attaches to a backend you run at `kai_url`. |
| `text_backend_executable`        | unset                     | A backend program to launch instead of the one the worker provisions (your own build, a newer release, a backend the worker cannot yet download). A `.py` path is a source checkout's entry script, run under the worker's Python interpreter.                                                                               |
| `text_backend_password`          | unset                     | The password a backend you run yourself (`text_backend_managed: false`) requires, sent with every request. A refused credential is reported as such and stops the flow asking for jobs, because waiting cannot fix it; a corrected value is picked up on reload. |
| `text_backend_accelerator`       | `auto`                    | Which compute path the managed backend runs on: `auto`, `cuda`, `vulkan` or `cpu`. `auto` follows the backend this install was set up for (`HORDE_WORKER_BACKEND`, then `bin/backend`): NVIDIA runs text on CUDA, AMD on Vulkan, a CPU build on the CPU, and an install that recorded nothing is detected. The same answer picks which koboldcpp build is downloaded. See [Run a text worker](../how-to/run-a-text-worker.md). |
| `text_backend_port`              | `5001`                    | Loopback port the managed backend listens on. A port something else still holds defers the launch rather than guessing another.                                                                                                 |
| `text_gpu_layers`                | `99`                      | How much of the model the managed backend puts on the card, in the backend's unit (layers for llama.cpp-based backends). Large means all of it; `0` keeps it on the CPU.                                                    |
| `text_gpu_device_index`          | unset                     | Stable device index of the card the managed backend uses. Unset shares the driven card with the most free VRAM at launch, preferring one without the safety process when two are within one model file of each other. On a multi-GPU host, naming a card removes it from the image device map so text owns it; a single card stays shared.               |
| `branded_model`                  | `true`                    | Append the horde alias behind the API key to the advertised model, so no other worker can claim to serve it. Keeps it out of the shared pool.                                                                                  |

On a host running a scribe beside image generation, the plan-time process-count sizing reserves a coarse
fixed RAM allowance for the backend's weights, because the worker cannot see how large the text model is.
See [Process count](#process-count).

### Log retention

The worker's `logs/` directory holds several families of files: the rotated, zipped
`bridge*.log` and `trace*.log` archives (written by the loguru sinks in hordelib),
plus one-per-run `stdout`/`stderr` redirections, `bridge_*_startup.log` crash
backstops, the supervised `bridge_main_console.log`, and `*.faulthandler` dumps. The
loguru sinks keep a bounded *count* of each rotated family, but nothing ages files
out over time or bounds the directory as a whole, so a long-lived install would grow
it without limit.

At each startup the orchestrator runs a single cleanup sweep of `logs/` before any
child process is spawned: it first deletes files older than the age limit, then, if
the directory still exceeds the size budget, deletes the oldest files first until it
fits. The currently active logs are always the newest files, so the age-out never
touches them and the size trim reaches them last. The sweep is best-effort: a file it
cannot delete (an actively-held handle on Windows) is skipped rather than failing.

The sweep is deliberately incapable of removing the wrong file. It only ever considers
a **direct child** of `logs/` (non-recursive, so a nested `logs/remote_support/` tree
is never inspected), only a **regular file** (symlinks are skipped, never followed to a
target elsewhere), and only a file that
[`log_file_registry`][horde_worker_regen.log_file_registry] **positively recognizes** as
a worker log. That registry is the single declared source of truth for the worker's
log-file families (the hordelib `bridge*`/`trace*` sinks, the per-child `stdout`/`stderr`
redirects, the supervisor sink, the startup-crash backstops, and the faulthandler dumps).
It is **fail-closed**: a file the registry does not describe is left untouched, not
guessed at. A CI check introspects the loguru sinks the worker and hordelib actually
register at runtime and asserts every one is described by a registry entry, so the
registry cannot silently drift out of step with the code that writes the logs.

| Field                    | Default | Effect                                                                                             |
| ------------------------ | ------- | -------------------------------------------------------------------------------------------------- |
| `log_purge_max_age_days` | `30`    | Delete any log file older than this many days at startup. `0` disables the age-out.                |
| `log_purge_max_total_gb` | `5`     | After the age-out, if `logs/` still exceeds this many GB, delete oldest-first until it fits. `0` disables the size cap. |

Both limits are independent; set both to `0` to keep all logs indefinitely (only the
loguru per-sink rotation count then applies).

### Stats export and retention

Alongside the human-readable logs, the worker can write a machine-readable per-session
**stats stream** (`stats-v*.jsonl`) under `.horde_worker_regen/stats`, for offline analysis
of a run: session boundaries with a resolved config snapshot, one record per finished job,
periodic samples, and coalesced admission/dispatch/reclaim decisions and device-state
transitions. See the [Stats export reference](../reference/stats.md) for the file format and
event schema.

This export is **opt-in**. It is normally toggled per session from the dashboard;
`stats_export_enabled` makes it automatic on every start instead. It is off by default, so
upgrading never begins writing extra files unprompted; the dashboard toggle still overrides
the setting for the running session.

The stats directory gets the same startup lifecycle as `logs/`: with `stats_autozip_enabled`
the orchestrator first gzip-compresses inactive prior-session files to `.jsonl.gz` (leaving
the file it is about to write untouched), then ages out and size-caps the directory. The purge
shares the same fail-closed guard as the log purge: it only ever considers a direct child of
the stats directory, only a regular file (symlinks skipped), and only a file recognized as a
`stats-v*.jsonl`/`.jsonl.gz` the exporter itself writes, so a foreign file, a leftover `.tmp`,
or a nested folder is never touched.

| Field                      | Default | Effect                                                                                          |
| -------------------------- | ------- | ----------------------------------------------------------------------------------------------- |
| `stats_export_enabled`     | `false` | Export the per-session stats stream on every start, without the dashboard toggle.               |
| `stats_purge_max_age_days` | `30`    | Delete exported stats files older than this many days at startup. `0` disables the age-out.     |
| `stats_purge_max_total_gb` | `5`     | After the age-out, if the stats dir still exceeds this many GB, delete oldest-first until it fits. `0` disables the size cap. |
| `stats_autozip_enabled`    | `true`  | Gzip inactive prior-session stats files to `.jsonl.gz` at startup before purging.               |

As with logs, the retention limits are independent; set both to `0` to keep stats indefinitely.

### Dashboard bind address

Two keys are read by the dashboard launcher (`horde-worker-web`) rather than by the worker. They live
here so the address survives between launches and is editable from the Config tab's **Dashboard** page,
and each is overridden by the matching flag and environment variable
(`--host` / `$HORDE_WORKER_WEB_HOST`, `--port` / `$HORDE_WORKER_WEB_PORT`).

| Field                 | Default     | Effect                                                                    |
| --------------------- | ----------- | ------------------------------------------------------------------------- |
| `dashboard_web_host`  | `127.0.0.1` | Address the browser dashboard binds. Loopback keeps it on this machine.   |
| `dashboard_web_port`  | `8000`      | Port the browser dashboard binds.                                          |

Setting the host to anything but loopback serves an **unauthenticated** dashboard: anyone who can reach
the port can start and stop the worker, change this configuration, and read the worker's logs. The
launcher warns on startup and withholds the credential fields from the config editor, which is the only
protection it adds. See
[What a network-bound dashboard exposes](../how-to/use-the-dashboard.md#what-a-network-bound-dashboard-exposes).

## Configuration flow at a glance

```
bridgeData.yaml ──(BridgeDataLoader)──► reGenBridgeData (pydantic)
                                              │
                    ┌─────────────────────────┘
                    ▼
             RuntimeConfig (hot-reloaded every 1 s)
                    │
     ┌──────────────┼──────────────────┐
     ▼              ▼                  ▼
  JobPopper   InferenceScheduler   JobSubmitter
  (pop gates) (model loading,      (timeouts,
              VRAM management)     kudos tracking)
```

Every sub-manager that needs config simply reads
`self._runtime_config.bridge_data`; there is no config-propagation machinery to
understand.

## See also

- [Architecture](architecture.md): where `RuntimeConfig` fits in the
  shared-state pattern
- [Performance and Backpressure](performance_and_backpressure.md): how config
  fields drive throttling and scheduling
- [`BRIDGE_CONFIG_FILENAME`][horde_worker_regen.consts.BRIDGE_CONFIG_FILENAME]
- [`reGenBridgeData`][horde_worker_regen.bridge_data.data_model.reGenBridgeData]
- [`RuntimeConfig`][horde_worker_regen.process_management.config.runtime_config.RuntimeConfig]
