# Run multiple GPUs

One worker now drives **every GPU on the machine** under a single horde identity, queue, and download
path. You no longer need to launch a separate worker per card. By default the worker auto-detects all
accelerators and spreads jobs across them; each card can optionally take its own config.

> The older "one worker process per GPU" approach still works and is documented at the end as an
> alternative, but it is no longer the recommended default.

## The default: drive every card

Start the worker normally. It enumerates every GPU (stable PCI-bus order, indices `0`, `1`, …) and serves
jobs from all of them. The GPUs tab in the dashboard shows per-card VRAM, contexts, throughput, and
residency. Nothing extra is required for the homogeneous case.

## Choosing which cards to drive

To pin or subset the cards this worker owns, set `gpu_device_indices` in `bridgeData.yaml`. Indices are
stable across reboots:

```yaml
gpu_device_indices:
  - 0
  - 2
```

Leave it unset to drive all detected cards.

In the dashboard, the **Config → Per-GPU** tab does this for you with a card strip:
`All GPUs (auto)` keeps the list empty (drive everything), while the numbered chips (`GPU 0`, `GPU 1`, …,
plus `+ card` for higher indices) pick an explicit set. A chip is green when the card is confirmed present
this session and blue when you have selected it, so you never have to type an index. Selecting a chip
changes which cards the worker drives, and the line under the strip says so. Each card's settings are in
its own section below the strip, which opens expanded.

The tab learns which cards exist from three places. The running worker reports the cards it drives.
Opening the tab for the first time in a session also runs the accelerator probe, which lists every installed
card, including one given to a text backend. The probe briefly takes a GPU context on each card and can take
a few seconds per card. Until either answers, the tab shows the card list a previous session saved and says
so in its banner and in each card's title, because that list may be out of date after a hardware change. If
the probe finds no cards, the banner says so. The probe runs once per dashboard session, so start the worker
and its cards appear as it reports them.

## Per-card overrides

A heterogeneous box (say a 24 GB card alongside a 12 GB card) can give each card its own settings without
standing up separate workers. Each card sets only the fields that should differ from the global config;
everything else inherits.

Per-card overrides work the same whether the worker reads `bridgeData.yaml`, JSON, or environment variables;
the YAML parser's private state is not carried into the resolved per-card runtime configs.

The easiest path is the **Config → Per-GPU** tab: each driven, known, or selected card gets a
collapsible section (two laid out side by side on a wide terminal, so comparing a pair of cards is easy).
Every section starts expanded, and its title collapses it. A header row names the columns: *Override*,
*Setting*, *Value* and *Source*. The *Override* switch at the left of each row is off (the disabled control
shows the inherited global value, and the *Source* column reads `inherited`) until you turn it on
(`custom`). Only toggled-on fields are written, so a single-GPU or homogeneous machine never grows an
override block. On a single-GPU machine the tab shows a banner reminding you the per-card rules only apply
once multiple cards are driven.

An inherited *Models to load* shows what the worker makes of the global list. It reads `top 2` when the
global `models_to_load` is an empty list. It also reads `top 2` when the key is absent, image generation is on
and no card sets its own list: the worker then loads the default and logs "No models_to_load in
bridgeData.yaml; loading the default top 2 models." A card that sets its own list counts as configured, so
with the global key absent the other cards inherit an empty list and load no model from it.

To configure a card before the worker or the probe has reported it, press `+ card section` under
*Per-card settings*. It adds a section for the lowest card index without one and leaves the drive set
alone, so the worker still drives the cards the chips select. Selecting a numbered chip is what limits the
worker to a card.

The equivalent YAML is a `gpu_overrides` map keyed by device index:

```yaml
gpu_overrides:
  0:                         # the 24 GB card
    max_threads: 2
    high_performance_mode: true
  1:                         # the 12 GB card
    allow_lora: false
    models_to_load:
      - "Deliberate"
```

The worker downloads models needed by any driven card. In this example only card 1 requests
`Deliberate` unless card 0 inherits it from the global list. Use literal model names under
`gpu_overrides`. The worker logs and ignores per-card meta commands such as `top 3`.

Overridable per card: `max_threads`, `queue_size`, `high_performance_mode`, `moderate_performance_mode`,
`extra_slow_worker`, `preload_timeout`, `models_to_load`, `models_to_skip`, `dynamic_models`, `allow_lora`,
`allow_controlnet`, `allow_sdxl_controlnet`, `allow_post_processing`, `allow_painting`, `allow_img2img`,
`nsfw`, `max_power`, `max_batch`, `safety_on_gpu`, `enable_vram_budget`, `vram_reserve_mb`,
`whole_card_exclusive_residency`. `vram_to_leave_free` is also accepted per card and has no effect. Global-only fields (API key, downloader settings,
alchemy, …) cannot be overridden per card and are rejected if you try.

A card's `models_to_skip` removes those models from that card's served models. Pops for that card do not
request them from the horde, and a job for one of them is not dispatched there. The other cards keep serving
them. A card that sets both `models_to_load` and `models_to_skip` uses only its own skip list, so repeat any
global skips that the card should keep. Use literal model names in both per-card lists. The worker ignores
meta commands such as `all sdxl` there and logs a warning naming the GPU, field and ignored entries when
it resolves the card plan at startup or reload. Global lists support meta commands.
A card with one thread and one model left after its skips runs a single
inference process.

`max_batch` is a per-card ceiling on the images one request may ask for: the pop asks for the offered card's
own ceiling, and a job arriving above a card's ceiling is not dispatched there.

`nsfw` is enforced at the offer rather than per card: a popped job carries no NSFW marker, so the worker
cannot tell which returned job was NSFW. Cards that disagree on `nsfw` therefore advertise SFW for the
combined offer and for every card-scoped offer; NSFW work is only requested when every card permits it.

`safety_on_gpu` is a per-card *permission to host*, not a request. The safety check is one process on one
card, so the worker places it on a card that permits it (the one with the most measured headroom) and runs it
off-GPU when no card does. Turn it off for a card you want kept clear of safety's CUDA context; on a
single-GPU worker with no override it means exactly what the global flag has always meant.

The auxiliary lanes (post-processing, and the image-utilities lane when it is enabled) are one process each
for the whole worker, not one per card. Each is placed at its first spawn onto the card best able to host
it: safety's card is skipped when safety is on a GPU and another card is available, and among the rest the
worker prefers a card that is not already carrying another auxiliary lane, then the one with the most
measured free VRAM. That placement is then pinned. Stopping a lane to free VRAM (whole-card residency, or
the reclaim ladder relieving a saturated card) and restarting it does not re-shop the cards: the lane comes
back on the card it held, so a temporary pause cannot land it on top of a card already hosting safety or a
large model. Only removing that card from `gpu_device_indices` re-places the lane. If safety later moves
onto a card an auxiliary lane holds, the bridge log says so once; nothing moves automatically.

When cards advertise different models, features, policy, resolution ceilings, or batch ceilings, the worker
rotates complete card-scoped offers. This preserves the relationship between those fields; separately unioning them could ask
for a model from one card with a feature or size supported only by another. `gpu_pop_balance_threshold`
(default `0.5`) lets local queue imbalance prioritize the most under-fed card ahead of that fair rotation.
If several open cards tie for that priority, they take turns even when one gets no jobs or
its models are withheld locally. A card with a strictly greater imbalance still takes priority.
Cards with equivalent externally visible offers can safely share a combined request.

## Concurrency and intake are per card

Every driven card runs **its own pool of inference processes**: the plan is `queue_size + max_threads`
processes per card (VRAM-fit and RAM-fit sizing may reduce a card's count, never below one). `max_threads`,
`queue_size`, and the performance modes are therefore per-card values, and the worker-wide intake scales as
their sum:

- The **job intake budget** (how many jobs the worker holds at once, running jobs included) is the sum of
  every driven card's `queue_size + max_threads`. Four cards at `queue_size: 1` / `max_threads: 1` hold 8
  jobs, not 2.
- The **megapixelstep budget** (how much work-in-magnitude may be pending before pops pause) is the sum of
  every card's performance-mode figure (15 normal / 60 moderate / 80 high), each card contributing per its
  own effective mode.
- When the cards differ in models, features or limits, each card's part of both budgets counts only the
  work charged to that card. When a card is at its job budget, or paused for its megapixelstep figure,
  pops are not scoped to it, and the other cards keep receiving pops. Cards with equal
  profiles share one offer and keep the summed budgets.
- A card whose inference processes are all busy takes one standby job shortly before a running job
  finishes, even past its job budget, so a card with one inference process or with `queue_size: 0`
  starts its next job when the process frees. `standby_job_when_busy: false` turns this off (see
  [the standby job](../explanation/performance_and_backpressure.md#the-standby-job)).
- Where the cards differ, the GPUs tab's **Intake** column shows each card's state at every level,
  when the tab is wide enough: `open` or `full` with the jobs held against the card's job
  budget, `standby due` when the next job can be requested early, `no available lane`, or `paused` with the seconds left and the card's megapixelsteps against
  its megapixelstep budget. `open` means that no per-card gate holds the card. A worker-wide gate can
  still hold every pop. The log has a line each time a card's pause of more than two seconds starts and ends. To
  let a paused card hold more work, raise that card's performance mode in `gpu_overrides`. To let a full
  card hold more jobs, raise its `queue_size`, which also starts one more inference process on that card.
- The worker's **concurrent-sampling ceiling** sums the cards' live limits. A supervisor adjustment
  from a global `max_threads` of 2 to 1 subtracts one thread on every card. Cards configured for 1 and 4
  therefore have limits of 1 and 3. Each card stays between one and its provisioned ceiling. A smaller
  explicit `gpu_sampling_lease_slots` can further restrict grants. The GPUs tab shows live/provisioned
  under **Max jobs** when they differ.
- Pop requests advertise provisioned threads for the cards in the offer. The intake budget uses each
  card's configured `max_threads` plus `queue_size`. Lowering concurrency leaves both unchanged.
  A paused, drained capacity resize changes the chosen card's provisioned capacity and configured
  thread count, and sets the live global cap to the largest provisioned card. Reloading the file
  reapplies its thread settings within the new ceilings. Gates, lease slots and process targets
  keep their resized capacities.
- A model busy sampling on one card may be **loaded a second time onto an idle card** when queued demand
  warrants it; the VRAM budget and displacement guards still gate the load. The second copy goes to a card
  that can run it now: a card already serving the model and sitting at its `max_threads` ranks last, since a
  copy on its sibling lane could not sample until the running job ends. Copies are capped at the model's own
  outstanding jobs and at one per card, so a burst of one model cannot take the whole pool and leave the next
  model's job reloading from disk wherever it lands.
- The displacement guard counts a model as **wanted while it is resident on any lane**, whichever card that
  lane is on, so a worker holding a distinct model per lane protects every lane and ordinary target selection
  finds a backed-up model nowhere to put a second copy.
- **Copies follow demand** where that leaves a queued job no lane at all: a job whose model is resident only
  where it is busy may displace one idle lane whose resident model has strictly fewer outstanding jobs than
  its own, taking the least demanded of them, then the one whose model has gone longest without work. The
  lane must be on a card under its `max_threads` (a copy that cannot sample buys nothing), must not hold a
  model a running job is using, and is never the queue head's own copy. The displaced model keeps its
  host-RAM copy, so its next job pays a weight upload rather than a disk read, and the total number of copies
  is still capped at the model's outstanding jobs and at one per card. Single-card workers are untouched.
- Separately from that guard, a **residency grace period** keeps a finished job's weights on the card for a
  window derived from the horde's recent job ttl, so a follow-on job for the same model is served without
  re-uploading. That window governs eviction, not which lane a load may displace; the two are independent.

Dispatch selection follows the same rule. The head of the queue can only be seated on a card that can serve
it, so a head whose card is at its own `max_threads`, whose resident lane is busy, or whose model is not
loaded anywhere yet is a fact about **one** card. The scheduler carries on down the queue and seats the
first job another card can run immediately; the head keeps its queue position and its claim on the card it
is waiting for. The card the head waits on is left alone, so nothing takes the capacity it is queued for,
and where the head is cold with a load already in flight, the card carrying that load is left alone too.

Five more worker-wide behaviours are per card for the same reason:

- A scheduling cycle **preloads and dispatches**. Staging a model onto one slot of one card no longer costs
  every other card a control-loop tick; one preload per cycle is still the ceiling.
- The **pending post-processing hold** applies to the post-processing lane's own card. A load or a dispatch
  aimed at another card proceeds while the lane waits for its drain window.
- The **preload pass** continues past a stop that names a card (its growth hold, an exclusive job on it, its
  load-serialization gate, the post-processing hold) and considers jobs that would load elsewhere. A stop
  about the host (the RAM danger floor) or about the head's own escalation still stops everything.
- The **head-priority barrier** withholds dispatch only onto the card the starved head's load is aimed at,
  and a **degraded retry** waits for its own card to empty rather than for the whole worker.
- A **dispatch a gate withholds** stops that job's card, not the cycle. The withheld job keeps its queue
  position and its card is left to it, while the dispatch loop goes on seating work the other cards can run
  now. This matters most at an aggressive `max_threads`, where a card has a second lane free for a hold to
  strand.

At startup the worker logs how the per-card figures compose ("Driving N cards, each with its own inference
process pool …" and the megapixelstep budget line), so the effective worker-wide appetite is always stated
rather than inferred.

## Memory

Driving several cards needs plenty of RAM (32 to 64 GB+). Both `queue_size` and `max_threads` multiply
memory use **per card**, so account for them across every driven card, not once for the machine. See
[Configure for your GPU](configure-for-your-gpu.md) and
[Performance and backpressure](../explanation/performance_and_backpressure.md).

## Watching each card

Every duty signal is measured per card. The periodic `GPU duty cycle` log line states each card's own
figure beside the worker-wide one, the dashboard's Trends row and GPUs panel show per-card duty, and
the near-idle alert names the card it means. The worker-wide number is a mean across the driven cards,
so treat it as a summary and read the per-card figures when it looks middling: one saturated card
beside a starved one produces exactly the same average as two evenly-fed ones. See
[GPU duty cycle](../explanation/duty-cycle.md).

## Alternative: one worker per GPU

You can still run a separate worker instance per card, each pinned to a device and given its own name.
This trades the unified queue/identity for full process isolation.

### Linux

```bash
CUDA_VISIBLE_DEVICES=0 ./horde-bridge.sh -n "GPU-0"
CUDA_VISIBLE_DEVICES=1 ./horde-bridge.sh -n "GPU-1"
```

Run each command in its own terminal (or as its own service). Each instance needs its own
`bridgeData.yaml` and a distinct worker name.
