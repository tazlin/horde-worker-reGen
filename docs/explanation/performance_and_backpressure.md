# Performance and Backpressure

- [Performance and Backpressure](#performance-and-backpressure)
    - [The pop gauntlet](#the-pop-gauntlet)
    - [Megapixelstep backpressure](#megapixelstep-backpressure)
    - [Post-inference (safety) backpressure](#post-inference-safety-backpressure)
    - [Post-processing offer shaping](#post-processing-offer-shaping)
    - [Model stickiness](#model-stickiness)
    - [Pop-rate throttling](#pop-rate-throttling)
    - [Queue sizing and the hold-back gate](#queue-sizing-and-the-hold-back-gate)
    - [Inference scheduling priorities](#inference-scheduling-priorities)
        - [Performance-model scoring](#performance-model-scoring)
        - [Model affinity (high-throughput regime)](#model-affinity-high-throughput-regime)
        - [The line-skip cache](#the-line-skip-cache)
        - [Concurrent-overlap gating](#concurrent-overlap-gating)
        - [Idle-thread diversity scheduling](#idle-thread-diversity-scheduling)
    - [Model eviction (LRU)](#model-eviction-lru)
    - [Keeping a model resident between same-model jobs](#keeping-a-model-resident-between-same-model-jobs)
    - [The VRAM and RAM budget](#the-vram-and-ram-budget)
        - [Per-context overhead and the effective idle floor](#per-context-overhead-and-the-effective-idle-floor)
    - [Alchemy backpressure](#alchemy-backpressure)
    - [The LoRA cache and its disk floor](#the-lora-cache-and-its-disk-floor)
    - [LoRA download stalls: backoff, cap, and deadline](#lora-download-stalls-backoff-cap-and-deadline)
    - [Multi-GPU pop shaping](#multi-gpu-pop-shaping)
    - [See also](#see-also)

The worker sits between two external systems: the AI Horde API (which can flood
it with jobs) and the GPU (which has finite VRAM and throughput). This page
explains the throttling, scheduling, and backpressure mechanisms that keep the
worker stable under load.

## The pop gauntlet

Before [`JobPopper`][horde_worker_regen.process_management.jobs.job_popper.JobPopper] makes any network
call, it runs a series of gates, in this order:

1. **Worker-wide holds**: intake paused (shutdown, an operator or self pause, a download-only hold, a
   terminal-recovery park), the soft RAM hold, an unusable torch build or accelerator, and image generation
   not served each skip the pop.
2. **Consecutive failure backoff**: if ≥ 3 consecutive failures, pause for
   `CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS` (180 s). Only *generation/submit* failures
   count here. A job faulted by scheduling recovery (a save-our-ship give-up
   reissuing a wedged backlog, tagged `JobFaultOrigin.SCHEDULING_RECOVERY`) is a
   recovery action with its own escalation ladder, so the submit path excludes it
   from this counter: a give-up batch must not manufacture the pop pause on top of
   the recovery it is already performing, compounding one outage into a longer one.
3. **Queue full**: if the intake budget's worth of jobs is in the pipeline,
   skip. The budget is `queue_size + max_threads` summed over every driven
   card's effective config; a single card with no overrides reduces to the
   original `queue_size + 1 + (max_threads - 1)`. The count is
   `jobs_pending_inference`, which includes running jobs and jobs waiting for
   auxiliary files.
4. **Post-inference backpressure**: if the safety backlog cannot clear within
   the job deadline, or finished jobs are piling up unsubmitted, skip (see below).
5. **Hold-back gate**: if jobs are pending inference but no jobs have been
   completed yet this session, skip. This is a warm-up guard: let the very first
   job complete before pulling more.
6. **Safety process**: a safety process must be serving, or the pool must be
   in a deliberate rebuild.
7. **Inference process**: some inference process must be able to accept a job
   now, meaning it is idle or holds only a preload, and has no dispatched job.
   While every inference process holds a job the worker pops only the
   [standby job](#the-standby-job).
8. **Models configured**: an empty `models_to_load` skips with an error.
9. **Megapixelstep backpressure**: while pending megapixelsteps exceed the
   threshold, popping pauses for a time scaled by the backlog (see below). An
   idle-fill pop is exempt.
10. **Pop-rate throttle**: if less than `current_pop_frequency` seconds have
    elapsed since the last pop, skip. An urgent pop is exempt.

If any gate says "no," the pop is skipped for this cycle. The popper retries on
the next 1-second tick. A pop that passes every gate then builds its offer
through a fixed order of narrowing stages, listed with their owners under
[Pop intake](../reference/responsibility-map-runs-and-residency.md#pop-intake) in the runs and residency map.

Model selection within an allowed pop is further constrained by **on-disk
availability**: `_select_models_for_pop` filters the advertised models down to
those actually present on disk (`ModelAvailability.filter_present`), so the worker
never accepts a job for a model that is still downloading. While availability is
not yet known (no download process, or before its first scan) every configured
model is treated as present. See
[Model Downloads and Availability](model_downloads.md#model-availability-and-the-pop-gate).

### The standby job

A card whose inference processes all run a job cannot start another one, so the
inference-process gate holds its pops. With `queue_size: 0` the queue-full gate
holds them too. Without the standby job, the card requests its next job only
after a process frees, and it sits idle for the request's round trip after
every job. This happens after every job on a card with one inference process or
with `queue_size: 0`.

With `standby_job_when_busy` on (the default), the popper lets such a card take
one job to wait behind its running jobs, even past its budget.
`JobPopper._standby_job_due` allows it when all of these hold:

- The card does not have an inference process that can accept a job.
- The card does not have a job waiting for it. The allowance is one job.
- The running job closest to finishing is expected to end within the lead. The
  estimate is `InferenceScheduler.soonest_lane_free_seconds`, the job's own
  step rate over the steps it has left. A job that has not reported enough
  steps does not have an estimate and does not count.

The lead (`JobPopper.standby_pop_lead_seconds`) is the smoothed send-to-response
time of the worker's own pop requests plus the pop frequency interval. The job
therefore arrives about when the process frees, and it does not wait in the
queue for the length of the running job. The queue-full gate, the
inference-process gate and the megapixelstep pause do not hold a standby
request. Every other gate still does. The standby job is not preloaded, because
every process is busy, so a job for a different model still loads
after the process frees.

On cards with different profiles the rule applies per card, and the pop is
scoped to a due card unless the queue imbalance already targets another card.
Each due card gets one priority selection. Repeated attempts join the rotation so an empty
offer leaves turns for idle siblings. A standby job waiting above the normal depth keeps
its slot in the summed limit until dispatch or removal. A stickiness roll can only narrow
the eligible offer to idle copies in scope. With none available the eligible offer stands.
On one card, or on cards with equal profiles,
it applies to the whole worker. The first standby request of a session logs
`Requesting a standby job` at INFO and later ones log at DEBUG. The dashboard's
Overview shows the setting as "Standby job".

## Megapixelstep backpressure

"Megapixelsteps" are a rough measure of GPU work:
`width × height × steps / 1,000,000`. The
[`JobTracker`][horde_worker_regen.process_management.jobs.job_tracker.JobTracker] sums the megapixelsteps of
pending jobs; when that sum exceeds a threshold,
[`PopThrottler`][horde_worker_regen.process_management.scheduling.pop_throttler.PopThrottler] pauses popping
for a set time. The pause is a timer and does not wait for the backlog to drain. On every pop check the
pause length is recomputed from the current sum, and popping resumes once the time since the pause began
reaches it. A frequency hold or a request for a different card leaves that turn available.
After a request goes out, a fresh pause can start if the backlog is still over budget. The threshold is **not** a config field; each driven
card contributes its effective performance mode's figure, `15` (normal), `60`
(`moderate_performance_mode`), or `80` (`high_performance_mode`), and the
worker-wide threshold is the sum. A single card with no overrides keeps the flat figure.
How long popping pauses also scales with the backlog and performance mode.

On a worker whose cards have different profiles, three intake gates are checked per card: the job
count against `queue_size + max_threads`, a free inference process, and the megapixelstep pause. Each
held job is charged to one card (`gpu_pop_shaping.card_intake_loads`). A running job is charged to
the card running it. A waiting job is charged to the least-filled eligible card that has its model on
a lane, since dispatch prefers a lane that holds the model, and otherwise to the least-filled
eligible card. Each card has a separate pause timer, standby rule (read from the card's `queue_size`)
and pause length (read from the card's `max_threads` and performance mode). The summed job budget
caps the whole queue with the standby and idle-fill allowances described above. Below it, a pop cycle ends at one of these gates only when every
card is held, and otherwise the pop is scoped to an open card, so the work charged to one card does
not pause the pops for another. One card, and cards with equal profiles, use the worker-wide form.
Cards with equal profiles share one union offer, which cannot be scoped to the card that has room.

When local queueing is enabled, the megapixelstep gate preserves the first
standby inference slot before it starts pausing pops. Pending megapixelsteps
include the active inference job, so a single large SDXL job can exceed the
normal-mode threshold by itself; without this exception, the worker can finish
that job and then discover it has no already-popped successor to preload or run.
After one non-running inference job is queued, the usual threshold applies again.

Only a job that could be dispatched now counts as that standby job. A job that
is waiting for its LoRA or textual-inversion files is skipped by dispatch
selection, so it does not hold intake: with only such jobs queued and nothing
running, the worker keeps popping. The megapixelstep sum, the pause length and
the queue-size cap still count every queued job, including those waiting for
files. The queue-size cap is what bounds how many of them can accumulate.

This prevents the worker from accepting a large number of high-resolution jobs
that would take hours to complete, starving smaller jobs behind them.

## Post-inference (safety) backpressure

Megapixelstep and queue-size backpressure bound the *pre-inference* queue. The
*post-inference* queue - jobs that have finished generating and are waiting for
the safety stage - has a different throughput constraint: safety is often a single
process, and CPU-bound when `safety_on_gpu` is off. When inference is faster than
safety, the post-inference backlog grows until jobs exceed the horde-supplied `ttl`
("seconds before this job is considered stale and aborted") and the horde aborts
them as "too slow", counting each as a dropped job.

The popper applies backpressure against this stage too: it measures the safety
stage's average wall-clock cost and stops popping while the current backlog cannot
drain within the job deadline. The tolerated backlog is

```
max(2 × num_safety, int(ttl × 0.5 × num_safety / avg_safety_seconds))
```

where `avg_safety_seconds` is an exponential moving average of measured safety
checks ([`WorkerState.record_safety_duration`][horde_worker_regen.process_management.config.worker_state.WorkerState.record_safety_duration])
and `ttl` is the most recent horde-supplied deadline (falling back to conservative
constants before either is known). The cap is self-tuning with no config knob: a
faster safety stage or longer deadline raises the tolerated backlog; a slower one
tightens it. The practical effect is that throughput settles at the slowest pipeline
stage's rate rather than at the rate the GPU produces images.

The gate is **hysteretic**, so it does not thrash. It engages the moment the backlog
reaches the cap, then stays engaged until the backlog drains **below half the cap**
(`_SAFETY_BACKLOG_RELEASE_FRACTION`), rather than releasing the instant a single job
clears. Without the gap, a backlog sitting at the cap would re-admit one job on every
safety completion and re-engage on the next inference completion, popping the worker in
and out of backpressure each tick and never letting the slow stage make headway. The
same latched verdict is read by the pop gate, the fast-pop ("hungry") path, and the
orchestration-intent readback, so all three agree within a tick. Each withheld pop
records a `safety_backlog` reason in `last_pop_skipped_reasons` (surfaced in the
dashboard and support bundle) and a throttled `WARN` naming the depth, the self-tuned
cap, and the oldest waiting safety job. The contract is a bound, not a fault: intake
stops and resumes, and nothing is aborted. On a box where safety runs on CPU behind
two GPU producers this is what keeps the in-flight backlog from climbing without limit
until jobs age out.

The **submit stage** sits at the same post-inference tail and gets the same treatment:
when finished generations pile up unsubmitted past a cap scaled to the worker's
concurrent-inference ceiling (`_submit_backlog_cap`), the identical pop hold engages
until the backlog drains. This latch logs its own engage and release lines and records
a `submit_backlog` skipped reason, so a hold caused by a slow or stalled submit
endpoint is attributed to the submit stage rather than to safety. Brief engagements are
normal when a batched job finishes (several generations land in the submit queue at
once and drain within seconds); only a latch that stays engaged indicates a genuinely
stalled submit path.

Safety placement also yields to this backlog. Any pending or active safety work protects
an already-on-GPU safety process from being demoted for sampling headroom. If safety has
already been moved off-GPU and the backlog grows deeper than two jobs, the runtime
placement policy treats restoration as urgent: once the chosen card reports the normal
measured-headroom streak (and no whole-card residency or device-free governor still
blocks growth), safety is restored to GPU service instead of leaving the backlog on the
slower CPU path. On multi-GPU workers the same headroom-aware card choice is used, so a
second card with room can take the safety context; on single-GPU workers the same rule
applies to the one card.

Sustained memory pressure on safety's card demotes in two steps. The first dwell of pressure demotes the
safety process's weights to host RAM in place. The process and its CUDA context stay on the card, and each
later check re-stages the weights, which costs a small fraction of a CPU check. Only pressure that outlasts
another dwell with the weights already demoted moves the process off the card. The weight demotion needs only
`safety_on_gpu`. The `whole_card_residency_safety_off_gpu` setting governs whether the process may leave the
card for a whole-card residency and does not gate this step. Demoted weights return on the first cycle the card is unpressured and the
VRAM arbiter admits safety's load, with no restore dwell, because the demotion dwell already bounds how often
the weights can flip. A whole-card residency or the reclaim ladder still moves the process directly.

A check needs more of the card while it runs than the safety process holds at rest. That growth is booked
before the check is sent, and a check whose growth does not fit waits with the booking standing, which keeps
new samplers out of that room until the check has run (see
[VRAM arbiter](vram_arbiter.md)). A check that has waited as long as a CPU check takes is sent to the CPU. A
check that finds the card full anyway releases what it holds on the device and reruns on the CPU without
ending the process (see
[Resilience and recovery](resilience_and_recovery.md#a-safety-check-that-runs-out-of-device-memory)). A CPU
check's duration enters the measured safety average the backlog cap above is derived from.

Throttling belongs to this backlog gate alone. The `no_safety_process` pop gate counts a safety process
that is busy with a check as serving, so intake continues behind it up to the
cap above. The gate also stays open while the lifecycle manager rebuilds the safety pool on
purpose (`ProcessLifecycleManager.safety_rebuild_is_deliberate`): a placement move ends the
on-GPU safety process before its CPU replacement is up, and a CPU start can take tens of
seconds, during which a held gate would let the queue run dry with the GPU idle. The
deliberate window closes when the replacement reaches readiness, when any safety child
dies or is reaped inside it, or when the start-failure streak trips. A pool that is absent
without a deliberate rebuild (first boot, a crash, a start that keeps failing) holds pops
at `no_safety_process`, and the recovery coordinator reads that hold as a broken pool.

### Safety-recovery admission hold

The placement policy above yields safety onto a card that has room; it cannot help when the card has **no**
room and the safety process is dying on every start. A safety child that crashes is reaped and respawned, but
when the card is saturated the device-free governor defers its GPU start, so a safety child that keeps
crashing respawns straight back into a start that keeps deferring. The crash-loop signal
(`ProcessLifecycleManager.safety_pool_failing`) trips, yet on its own nothing makes the inference side give
the card back, so the card stays full of inference work and the safety pool never comes up.

The **safety-recovery admission hold** closes that. When the safety pool is crash-looping *and* a safety GPU
start is deferred for want of headroom, the scheduler holds new preload admissions on that card (the same
`_admit_preload_under_budget` seam every other admission gate runs through) and nudges the existing idle
reclaim toward the card, so it drains enough for the deferred safety start to succeed. The hold is
edge-triggered: it announces once on engage (with a ledger event), and releases the moment the safety pool
starts (its pending start satisfied) or its crash-loop signal clears. On a multi-GPU worker the hold is scoped
to the card whose safety start is deferred, so a preload bound for an unrelated card is not held; a
single-GPU worker holds worker-wide.

It is bounded by a TTL (`_SAFETY_RECOVERY_HOLD_TTL_SECONDS`, 120s): if safety still cannot start that long
after the hold engaged, holding inference longer only starves the card without helping, so the hold releases
and logs `CRITICAL` plus a ledger event to surface the stuck condition. It does not itself escalate further,
because the give-up machinery already watches safety-pool health. The expiry **latches the episode**: while the
same crash-loop condition persists the hold does not re-engage, so a permanently stuck safety pool admits
inference normally rather than re-holding one preload per TTL window (and re-logging the `CRITICAL`) forever.
The latch clears only when the condition clears (the release path runs), so a later recurrence is a fresh
episode that may hold and expire again. This composes with every other admission gate: a preload must clear the
safety-recovery hold and the VRAM/RAM budget alike before it is admitted.

## Post-processing offer shaping

The post-processing lane is also downstream of inference, but its pressure is not a reason
to stop all image intake. When the worker already has two or more accepted
post-processing commitments, the next image pop keeps ordinary generation enabled and
temporarily stops advertising `allow_post_processing`. The depth counts the jobs the
post-processing lane will serve: a queued or running inference job whose requested chain
includes an upscaler or face fixer, a job already waiting for or running on the PP lane,
and graph-backed alchemy forms waiting for or running on that same lane. A job counts once
however many forms it requested. Background removal runs on the image-utilities lane, so a
strip-only job does not count, and a job waiting for its strip has already left the PP lane.
This means a burst of large batched PP jobs is counted before the first one finishes
inference, and alchemy cannot hide lane occupancy from image-job offer shaping. The single
lane gets a chance to drain without blocking non-post-processing jobs that the inference
pool can still serve.

The post-processing fault breaker's trigger is VRAM over-commit alone: a chain faulted with
a resource-class failure, a chain whose peak never fit the card within the admission
patience, a lane reaped silent mid-pass, and a chain whose result never returned. Every
site that faults post-processing or a background strip reports a typed
`PostProcessingFaultCause`, and `JobTracker.note_post_processing_overcommit_fault` counts
only `VRAM_OVERCOMMIT`. The breaker clears on a VRAM probe, and the horde has one
`allow_post_processing` flag for every form, so a latency or configuration fault that fed
it would withhold the upscales and face fixes the PP lane can still serve. A strip that
runs slowly is bounded by its own budgets on the image-utilities lane instead (see
[strip_background rerouting](image_utilities_lane.md#strip_background-rerouting)): 180 s for a dispatched pass, 180 s at the
head of the strip queue, and a stage cap of one pass per job the worker admits to intake
plus its own.

This shaping applies only while the dedicated post-processing lane is enabled. It composes
after the normal feature-readiness checks and the post-processing fault breaker: if
post-processing models are missing, the operator disabled post-processing, or the breaker
latched the feature off, the feature remains unadvertised regardless of backlog. Unlike
safety backpressure, this does not record a skipped-pop reason because the pop still goes
out.

A lane held **off the GPU** withholds the capability too, on the same reasoning and by a live
read rather than a latch: see
[Advertising follows the lane, not a latch](process_lanes_and_chaining.md#advertising-follows-the-lane-not-a-latch).

## Whole-card model offer narrowing under VRAM pressure

The same "never advertise what cannot be served" rule applies to models. While *every* governed
card sits below the device-free governor's soft floor, the pop drops the whole-card
(`EXTRA_LARGE`) models: Flux, Cascade, Qwen, Z-Image, Krea2, MOSS-Image, and the named
VRAM-heavy checkpoints. A model that requires the whole card cannot run on a card already
under pressure, so offering it only earns work that waits on a reclaim which may never arrive.

The signal is the governor's own committed state, which requires two agreeing NVML samples, so
the offer does not flap on a single dip. One healthy card answers "no pressure" for the whole
worker, because the offer is worker-wide (a popped job is routed to whichever card can serve
it), and a host with no device-free reading yet never narrows.

Two rails bound the narrowing, and both exist because an advertised set that reaches empty is
unrecoverable: a worker offering nothing is sent nothing, so it never generates the activity
that would relieve the pressure it is waiting on.

- The offer is never narrowed to the empty set. A worker configured exclusively with whole-card
  models (an all-Flux or all-Qwen box) keeps offering them.
- No narrowing happens while the worker holds no work locally, mirroring the large-model pop
  limiters' idle escape.

## Serviceability: what a card can host, and the constrained lane

Before any of the narrowings above, each offered model is judged against the card it would run on
(`resources/model_serviceability.py`). The first test is the card's weight budget, ComfyUI's static
`maximum_vram_for_weights()` as hordelib mirrors it (`check_card_weight_budget`). Core weights above it
cannot be resident even with the card to themselves, so every step would stream them from host RAM. Such a
model is never advertised on that card, whatever its recommended minimum card says. Dispatch eligibility
(`gpu/gpu_eligibility.py`) calls the same function for each accepted job, so the offer and the dispatch
verdict agree. For a whole-card model both subtract a fixed safety residency from the card's total first. The
scheduler supplies that figure per card (`InferenceScheduler.fixed_reserved_vram_mb_by_card`). The pop offer,
the pop claim's checks and the card snapshots pass it to `model_serviceability_verdicts`. A pop scoped to a
card that hosts fixed safety therefore does not list a whole-card model that the card cannot hold beside
safety, and the dashboard lists the model as unserviceable on that card. The model stays in the worker's
offer while another card can host it. The preload gate does not subtract the reservation, so a job popped
before the reservation applied is not faulted as unserviceable, and dispatch eligibility routes it. A model whose smallest legal job
cannot fit `total - baseline - noise` is never advertised. A model whose smallest job fits but whose `max_power` job does not is
*constrained*: it is still offered, at the largest `max_power` it fits. A baseline whose core weights
alone exceed the card's capacity is never resident on that card at any size (ComfyUI streams it and the
worker gives it the whole card), so it is judged by the baseline's recommended minimum card instead of the
resident inequality, and its job size is left to runtime admission. A whole-card model (the extra-large
size tier: Flux, Krea, Qwen, Cascade) is judged the same way whatever its smallest job does: the worker
establishes a whole-card residency for it at runtime and hordelib partial-loads past what stays resident,
so the resident co-fit at `max_power` is not the question. Its recommended minimum card is compared with
the card's total, and a 16 GB card offers a Krea-class model at the configured `max_power` rather than at
the reduced size the co-fit would allow.

A model the card's dominance verdict places on rung 2 (it cannot sample beside one context with the foreign
floor charged), or one the operator pins, is judged by its partial-load seat against the card's achievable
ceiling instead, since after the teardown that seat is how the card serves it (see
[The partial-load seat](vram_arbiter.md#the-partial-load-seat)). This holds whatever the recommended minimum
card says, so a card below that recommendation still serves a model whose seat fits. For the offer the ceiling
includes the learned foreign floor, so such a model leaves the offer while a tenant does not leave room for the seat,
and returns when the tenant goes. The preload gate checks the same seat against the total net of the admission
margin only, so a job accepted before the floor rose is not faulted for it. The offer and the preload gate do not
read the WDDM paging verdict. Paging describes what is on the card at this instant, and an offer is a promise
about a later dispatch. A whole-card model's dispatch takes the card before its load, so the allocations paging
now are gone by then. The seat is therefore priced as a property of the model and the card, and a model whose
seat fits stays in the offer while the card pages. Paging stays an input at dispatch. Clearance does not seat a
job partially on a paging card (`pricing.partial_seat_mb`), so the job is priced at its whole weights. A staged
waiter that is still refused past its attempt deadline while the paging verdict is active is faulted for
reissue, and its lane is replaced (`InferenceScheduler._terminal_refusal_evidence`). Its unpriced sample at the
lease-acquire timeout would crash natively. Core weights over the card's weight budget still fault at the gate
in every case.

### Dominance verdict

Whole-card residency is a ladder of two rungs, decided for each card from its total, its offered set, the
learned sampling footprints and the foreign floor
([VRAM arbiter](vram_arbiter.md#the-four-layers), "The dominance verdict"). Rung 1, a model no offered model
can sample beside, stops no context, and the concurrent-overlap gate lets nothing sample beside it. Rung 2, a
model that cannot sample beside even one context, costs the teardown, which stops idle siblings and keeps safety
and the service lanes off the card until the pool regrows. The same checkpoint can sit on different rungs on two
cards, or on one card before and after its tenant arrives or its measured peak moves, though a held rung moves
only once a figure crosses its threshold by more than one 256 MB bucket. The size tier names the models the
offer narrowings above treat as large. The verdict decides the teardown and which pairings may sample together.

The verdict is cached per card and recomputed only when one of its inputs changes: the offered set and pins,
the total, the context constants, the admission margin, the foreign floor's bucket and the observation counts of
the offered baselines' sampling keys. WDDM demand paging is not one of them, and the partial-load seats stored on
the verdict are priced without it, so a paging edge does not change a verdict or a seat. Keying the verdict on
paging would recompute it on each paging edge, which on a small card follows most jobs.

The horde's pop carries one `max_pixels` for every model in it, so a constrained model cannot share a pop
with the others without capping them all. The popper lanes it instead
(`decide_constrained_offer`): a bounded run of full-size pops includes the unconstrained models at the
configured `max_power`, then one pop carries only the constrained models at their shared cap, and the
cadence repeats. An offer made only of constrained models goes out capped as one pop. An idle-fill pop
requests the quickest work of any model, so it includes the unconstrained models at full size and leaves the
constrained ones for their own pop. A whole-card residency's pop claim pins its model through the lane: a
claimed constrained model takes the constrained pop at once, so the claim never lands on a full-size pop
that excludes it and empties the offer. The TUI reports a reduced-size pop's "no work" answer on its own
line, with the size it asked at, beside the regular lane's answer, only while such a pop stands unanswered.

## Model stickiness

When the worker has more configured models than inference processes, every new
job might require unloading one model and loading another. On slow disks, model
loading can take minutes, during which the GPU is idle.

Model stickiness (0.0-1.0) is the probability that a pop request will only ask
for models currently loaded in VRAM. A sticky worker stays "locked" to its
loaded models, trading job variety for throughput, and automatically disengages
when no jobs are available for the loaded models.

The `bridgeData.yaml` key is **`model_stickiness`**. (The field is read
internally as `horde_model_stickiness`, but that is the *alias*, not the YAML
key: because the config model accepts unknown extras, writing
`horde_model_stickiness:` is silently ignored and the value stays `0.0`.) In
practice this is mainly a slow-disk lever: on a card with a fast disk and diverse
demand it gives little or no throughput gain, because reload churn already
overlaps across the spare inference processes. See
[GPU duty cycle → Tuning levers](duty-cycle.md#tuning-levers-and-what-they-cannot-do)
for the measured analysis.

**Superseded by the fixed model pool.** `model_stickiness` is deprecated. It
biased a single pop toward the already-loaded models; the
[fixed model pool](model_pool.md) commits the worker to a standing logical set of
seated models and narrows its pop advertisement toward them (its **fixed lane**),
and reports cold seats separately, making this the durable version of the same
swap-avoidance intent. Seats do not change residency in the built worker (see
[Residency protection](model_pool.md#residency-protection-and-the-pressure-yield-precedence)). A worker still
carrying a positive `model_stickiness` with the pool off is mapped onto a modest
pool automatically (ranker on, a 30-minute rotation) wherever the `model_pool`
fields were left at their defaults, and a one-time deprecation notice is logged.
With the pool enabled the sticky roll does not run. The pool lane replaces the
offer only while the pool holds at least one seat, so an enabled pool with no
seated model does not apply either narrowing.

## Pop-rate throttling

`PopThrottler` manages two pop frequencies:

| Frequency               | Used when         | Default |
| ----------------------- | ----------------- | ------- |
| `default_pop_frequency` | Normal operation  | 1.0 s   |
| `error_pop_frequency`   | After a pop error | 5.0 s   |

On a successful pop (even if no jobs were returned), the frequency resets to
default. On an API error, the frequency slows to `error_pop_frequency` to avoid
hammering the API.

When no jobs are available, `PopThrottler` tracks cumulative idle time. If idle
time grows too large, the worker logs a diagnostic.

## Queue sizing and the hold-back gate

The hold-back gate (`_is_queue_full` logic) deserves special attention:

```python
sum(queue_size + max_threads for each driven card)   # per-card effective configs
```

Each card's term is "running plus buffered": the card may run its `max_threads`
while `queue_size` more jobs wait behind them (jobs in `INFERENCE_IN_PROGRESS`
still count in `PENDING_INFERENCE`, the [dual-presence
rule](job_state_machine.md#the-stage-dual-presence-rule)). On a single card with
no overrides this is exactly the original `queue_size + 1 + (max_threads - 1)`;
summing per card is what lets an N-card worker keep popping while one card's
jobs run, instead of one running job counting against a budget sized for the
whole worker.

## Inference scheduling priorities

[`InferenceScheduler`][horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler]'s
`run_scheduling_cycle` runs (when there are pending jobs and capacity) and makes decisions in this order.
Resource governance is *not* part of this cycle: the process manager drives `run_governance_tick` every
control-loop iteration regardless of queue depth (see
[Resource governance](resource_governance.md#the-governor-tick)), so the RAM pop hold and shed/restore
response stay live even when the queue is empty.

1. **Preload models**: for the first pending job whose model isn't loaded, pick
   a free process and send `PRELOAD_MODEL`, subject to the
   [VRAM and RAM budget](#the-vram-and-ram-budget), which defers the preload (and
   reclaims idle resident models) when the device cannot absorb the new model.
   The scheduler records the model as `LOADING` as soon as the command is sent;
   stale-entry cleanup must keep that entry while the child is in early preload
   states, including the short `WAITING_FOR_JOB` first-report race and the
   `UNLOADED_MODEL_FROM_RAM` -> `DOWNLOADING_AUX_MODEL` ->
   `DOWNLOAD_AUX_COMPLETE` aux-model download path. This is opportunistic: when
   the queue head is already resident on an idle process, dispatch is attempted
   before later models are preloaded; when pending post-processing has an idle
   lane and a known peak, preloads onto that lane's own card also yield so the
   lane gets the drain window.
   "Already loaded" is judged per job on a multi-GPU worker: a resident (or
   loading) copy counts only where it sits on a card eligible for *that* job, so
   a job whose model is resident on a card its resolution or features exclude is
   staged its own copy on a card that can serve it. A single-GPU worker keeps the
   card-blind membership test.
2. **No single-inference hold**: nothing worker-wide serializes launches. A
   controlnet workflow's extra weights, a batch's multiplied activation peak, and
   a card-demanding model are each priced per-card by the admission and
   concurrent-overlap gates below, so a second lane runs whenever the card has
   the measured room for it and waits only when it does not.
3. **Start inference**: send `START_INFERENCE` with the job payload. The
   dispatch path applies the concurrent-overlap gate below, so heavy models,
   batches, and extra-large models are serialized only when their progress,
   tier, or measured headroom requires it; a scheduling-cycle pre-gate does not
   hold them back merely because another thread is busy. A
   per-dispatch *expected sampling time* is computed and attached to the process
   (see [Performance-model scoring](#performance-model-scoring) below) so a
   running job can later be graded as "slow".
4. **Unload models**: evict models not needed by the upcoming queue
   (LRU-informed), subject to **model affinity** (below).

### Performance-model scoring

The worker has no way to tell a genuinely stuck job from a merely large one
without a reference for how fast a job of that shape *should* sample. The
[`PerformanceModel`][horde_worker_regen.process_management.scheduling.performance_model.PerformanceModel]
supplies that reference as expected sampling iterations-per-second, keyed by a
coarse `JobSignature` (baseline + resolution/steps/batch buckets +
controlnet/hires flags). It is seeded from a prior benchmark `report.json` and
then **self-calibrates** from every completed job's observed it/s, persisting the
learned table to `.horde_worker_regen/perf_model.json`. Nothing is enforced until
a signature has a seed or enough samples, so a cold start raises no false alarms.
The scheduler attaches `expected_sampling_seconds` to each dispatch; this module
only *measures*, the grading happens elsewhere (see
[Resilience and Recovery](resilience_and_recovery.md)).

The same store learns a second figure per signature: the seconds from a job's dispatch to its first sampler
step (graph build, component loads and the weight upload), kept apart for a lane that already held the model
in VRAM at dispatch and for one that loaded it, under `dispatch_overhead_samples` in the same file.
`expected_overhead_seconds` answers the median once a signature has enough samples and has no seed, since the
figure is per card. It is the lead a dispatch needs ahead of the running window's end if the core is not to
idle between samplers; sampling seconds deliberately exclude it.

### Model affinity (high-throughput regime)

When the worker serves at least as many inference processes as distinct models,
every model can have a permanent home process and never needs reloading. The
default preload-target picker, however, can fall back to displacing a still-wanted
model when no empty process is free, forcing a needless disk reload.
[`model_affinity.compute_protected_processes`][horde_worker_regen.process_management.scheduling.model_affinity]
identifies the processes holding the *last remaining copy* of a still-wanted
model and marks them off-limits as displacement targets. Surplus copies and
processes holding no-longer-wanted models stay displaceable, so spare capacity is
still usable. It is pure and table-testable, with no scheduler imports.

A model counts as *wanted* while it is resident on an inference slot or while a pending or
in-progress job names it. The lane count `affinity_active` compares that set against is the worker's
whole pool, summed across every card, because a model's home is a lane anywhere on the host.

On a multi-GPU host the guard has a bound: a pool holding a distinct model on every lane protects
every lane, and a job whose own model is resident only where it is busy then finds no preload target
at all. The queue head escapes through its own room fallback; a follower has none. Copies therefore
follow demand. When such a job is owed a copy (`duplicate_copy_may_serve`, so no eligible copy can
start it now and the copy bound is not yet met; an idle copy beside a sibling running a job on a card
capped at one waits out that job, so it does not count),
[`select_follower_room_target`][horde_worker_regen.process_management.scheduling.admission.preload]
may displace one protected idle lane, choosing among lanes whose resident model has *strictly* fewer
outstanding jobs than the loading one: the least demanded, then the one whose model has gone longest
without work, then the lowest slot id. It never takes a lane carrying live work, a lane on a card
already at its sampling cap (a copy there could not run), or a head's own copy. The displaced model
keeps its host-RAM copy, so what it loses is a weight upload rather than a disk read, and the ceiling
on how many copies the loading model ends with is `duplicate_copies_permitted` and nothing further.

### The line-skip cache

`get_next_job_and_process` is called twice per cycle: once to peek and once to
launch. It can let a later job skip ahead of the queue head for four healthy
reasons: the head's model is still loading (or is resident only on a
disaggregation-pinned lane it is waiting to reuse), so an already-resident
distinct-model job runs on the free process in the meantime (`resident_bypass`);
the head's own process is busy sampling, so a distinct already-resident model
fills the otherwise-idle slot (`diversity`); on a worker driving several
cards, the head's card cannot seat it at all and another card can run a later job
right now (`cross_card`); or the head is held for the post-processing lane and a
later job fits beside the lane's work (`post_processing_hold`). All four depend on transient process state, so the
chosen skip is cached in `_pending_line_skip` and returned on the launch call.
Without this cache the launch call could pick a different job and waste the
peek's decision. The head keeps its queue position and dispatches once its
process frees.

Only `resident_bypass` spends the head's affinity skip budget, which bounds how
long a head may be passed for the lane it is waiting on. A `diversity` fill and a
`cross_card` dispatch both leave the window untouched: neither takes capacity the
head is queued for, and `cross_card` lands on a different card entirely, so the
head's own card is left free for it.

### Staging a pin-waiting head ahead of its sampler

A head whose model is resident only on a disaggregation-pinned lane cannot be
dispatched: seating it anywhere else funds a second copy of the same weights.
Waiting is right for the *sample* stage, which needs that lane, and wrong for
everything before it. A disaggregation-eligible head in that position is
therefore admitted into the disaggregated pipeline with the sampler unresolved
(`InferenceScheduler._stage_head_ahead_of_pin`), so its text encode runs on the
component lane against the in-flight sample instead of after it. It books the
encode charge against that component lane and no slot ownership; the orchestrator binds the lane in
`_resolve_sampler` when the pin releases, and the slot-side dispatch records
(ownership, control flag, retention verdict) are made at that bind
(`InferenceScheduler.note_disaggregated_sampler_bound`), which also returns the
encode charge: from the bind the job is priced as any disaggregated dispatch is,
carrying no dispatch reservation until clearance books its full materialisation
peak against the sampler. A staged head that never binds (released, re-routed, or
faulted at the pin-wait patience bound) drops the charge through the dispatch
flow's reconcile-by-omission, the same seam a finished dispatch uses.

Two consequences follow from owning no slot before the bind. The
orphaned-in-progress watchdog would read such a job as unowned, so it is
exempted while unbound, bounded instead by the orchestrator's own stage
patience: the wait is held clear of the no-role fault clock only while sample
results keep arriving somewhere, and ages into the ordinary patience fault once
they stop. And the staged job counts against the in-progress concurrency cap
exactly as a dispatched one does, so the cap's staging relaxation (which admits
extra staged jobs only while measured free VRAM covers the encode working set)
is what bounds how many heads can be staged ahead.

A line-skip is not the genuine head of queue, so it dispatches as a non-head
request (`is_head_of_queue=False`): it is priced against measured physical VRAM
but may not consume the room the true head needs, and it routes any reclaim
through the non-head eviction path, so a skipper never displaces the head's
claim on the card.

A job whose LoRAs or textual inversions are not yet on disk is prepared before it is dispatched, and the
pop-time prefetch pipeline is the only preparation path. At pop the parent asks the dedicated download
process to place the files on disk while the job stays `PENDING_INFERENCE`, off the inference lanes, so
dispatch finds them already cached (see
[pop-time auxiliary prefetch](model_downloads.md#pop-time-auxiliary-prefetch)). While unprepared, the job is
invisible to dispatch selection: it is never chosen as the dispatch head and owns no inference-concurrency
slot or future sampling reservation. Nothing prices around it, so a fitting sibling behind it is preloaded and
sampled while it waits rather than the card idling. When no runnable sibling competes and a process is wholly
empty, the gated job may stage its checkpoint there without displacement, overlapping model load with the
remaining download; this still grants no sampling admission. Its dispatch gate clears via the prefetch outcome
onto the normal `START_INFERENCE` path, where it then passes every ordinary VRAM, concurrency, and
post-processing gate like any other job. See
[pop-time auxiliary prefetch](model_downloads.md#pop-time-auxiliary-prefetch) for the full restraint rules.

Two mechanisms keep this live. A per-job prefetch deadline (derived from the configured download timeout and
checked in the periodic scheduling scan and capped at 0.35 of the job's ttl from its pop) dispatches a job
whose files have not landed without them, so it is not left pending forever. The inference
child makes its own fetch attempt, and the prefetch never faults a job at a deadline. A reconcile sweep in the same periodic step re-requests any pending auxiliary-bearing
job with no request in flight (a retryable-failure requeue, a lost result, or a restarted download process),
and marks a job prepared outright when every file was already reported present for it. This is the liveness that heals. Save-our-ship
recovery defers to this: while the head-of-queue job is auxiliary-gated with its prefetch still in flight (its
deadline present and unexpired), give-up holds off exactly as it does for a head whose model is still
materialising, bounded by that deadline so the coordinator resolves the head the moment it lapses (served
without the missing file, whether the transfer never started or stalled) rather than deferring give-up forever.

On the pop side, the same prefetch gate is what keeps an all-LoRA queue from starving the GPU. The job
popper stops advertising LoRA support once the queue already holds its allowed share of LoRA jobs (the
per-queue LoRA cap). Because a LoRA job stays `PENDING_INFERENCE` until its files finish prefetching,
capping the LoRA share keeps non-LoRA work poppable while those jobs wait, so the card is never left with
only prefetch-gated work it cannot dispatch.

#### Idle-fill: over-popping a quick job up a size ladder when a card would idle

A card can idle behind a main-model download or an empty queue: the head is parked on a device with a free
sibling but its checkpoint is not yet resident. The head-starvation clock runs while nothing is sampling or
conservatively unclassified as in-progress. On a multi-GPU worker it runs while a card eligible for the head has
no job in progress, whatever the other cards run. Mapped jobs that are only downloading auxiliary files do not
suppress it because they occupy concurrency without feeding the GPU; any actual sampler still resets it.
The clock holds a job only while that job is queued and not in progress. The control loop reconciles it
against the queue on every iteration, since a scheduling cycle runs only while the queue holds work. A timed
job that was dispatched, finished, faulted or dropped stops the clock, and the arm, which is read from the
clock, disarms with it. Arm and
disarm are each logged once at INFO; the arm line names the head's model and how long it waited.
Once it passes `idle_fill_threshold_seconds` with a free inference sibling, the scheduler arms
`WorkerState.wants_idle_fill_candidate` and the popper over-pops a small no-LoRA **fill** job to run in the
meantime. The fill climbs a smallest-fastest-first **ladder** so the card is fed the quickest work the horde
currently has: (light=sd15, small) → (light, large) → (light and heavy=sdxl, small) →
(light and heavy, large), narrowing both the offered models (by size tier, dropping the
whole-card EXTRA_LARGE tier that can never quick-start) and the `max_power` per rung.
A heavy rung keeps the light models, so each climb widens the offer and the top rung is
every quick-start model at full size.
Rungs whose baseline the worker has no model for are skipped, and when model metadata
is unavailable the fill degrades to a single flat small pop. The ladder advances one
rung each time a fill pop finds no job at the current rung (so it tries the
next-heaviest quick-start work only when the horde has nothing lighter) and resets to
the smallest rung once a fill job is obtained or the card is fed. The fill pop is admitted one slot past the
configured queue depth and is treated as **urgent**, so the inter-pop cadence gate and the megapixelstep
wait do not hold it, while the protective gates (shutdown, RAM/safety backpressure, a free process) still
hold. It is armed only when a head is genuinely starved with a free sibling, so it is inert in steady
state. Set `idle_fill_threshold_seconds` to unset to disable it.

Idle fill yields to a whole-card residency's pop claim. While a claim holds, the popper ignores the arm. The
offer carries no fill slice, the attempt is not urgent, and an empty answer does not climb the ladder, so the
ordinary pop goes out narrowed to the claimed model. The fill slice holds small models only and the claim one
large model, so applying both would empty the offer and the worker would not ask for any work for the whole hold.

The pop time the deadlock detector reads (`WorkerState.last_job_pop_time`) is stamped only when a request is
sent to the horde. An attempt that ends at a pop gate leaves it unchanged, so a run of gated attempts does
not hold the detector's queue-deadlock latch open, and the inter-pop cadence gate measures from the last
sent request.

Already-popped post-processing work has priority over a speculative dispatch while a head waits on its load.
The post-processing overlap gate waits for active sampling on the PP lane's card, not for the broader
in-progress job stage, so a lane that is not sampling does not make the PP lane idle. Under the clearance
lease a lane holds the card against a chain once it is cleared to sample. A lane holding only a two-phase stage
grant does not, because its sample grant waits for the pending chain. The chain's measured admission prices the
weights that lane has staged. The control loop drains pending PP work first; a line-skip or fill job is then
free to use the card once the lane has no
immediately admissible image post-processing work. When pending PP chains cannot co-run with sampling, the
next sampler that would also be non-co-resident waits, including just after the current sampler finishes, so
the lane gets the next drain window instead of extending the PP backlog. Speculative preloads yield to that
pending chain as well; otherwise a later model load can consume the very headroom the chain is waiting for.

The lane and a job that cannot share the card with a chain take the card in turns. A job a running chain held
is owed the turn after that chain (`DispatchHoldLedger.pp_turn`): the lane takes no pending chain
(`InferenceScheduler.post_processing_lane_yields_turn`) until that job has its sampling window, and the pending
chain's claim on the drain window does not hold that job again. From the sampling window on, the lane's own
co-residency check keeps the next chain off the card until the job finishes, and the next held job waits for
that chain. A lane that took each chain as the last one released would hold such a job for its whole backlog.
The lane stops waiting once it has waited on the job as long as the job waited on the lane, with a floor of
`DISPATCH_STALL_MIN_SECONDS`, because a job given the card that still has not started is waiting on something
else. While the head is held for a running chain, later jobs that fit beside the chain are loaded and
dispatched behind it (see [Admission pipeline](admission_pipeline.md)).

A chain's patience window (`_ADMISSION_PATIENCE_SECONDS`) counts time the card could not host it. Time the lane
spent on another chain or waiting out a turn is taken off the clock of a chain that was only queued, while a
chain the arbiter has refused on its own price keeps aging, so chains flowing past it cannot park it.
Both holds are the lane's card's, matching each other: on a multi-GPU worker a load whose target lands on
another card proceeds (the gate ladder's `DEFER_POST_PROCESSING` names the lane's card), and only a single-GPU
worker sees the hold stop every preload, because there the lane's card is the only one.

### Concurrent-overlap gating

`max_threads` caps how many jobs may be *in flight* at once, but it only counts jobs; it does not look at
what those jobs are or how far along they are. That count-only cap will happily let two heavy SDXL jobs
(plus a speculatively-staged third) stack their weight loads and activation peaks on the same card at the
same moment, thrashing a sampler badly enough to trip its step-timeout watchdog into a teardown.

`InferenceScheduler._concurrent_overlap_allowed` adds the missing dimension (the rule itself is the pure
`concurrent_overlap_permitted` in `scheduling/concurrent_overlap.py`; the scheduler only gathers its inputs):
a new job may join work that is already sampling only when the in-flight work can tolerate it. Models are classed into size tiers
(`_model_size_tier`): a model in the VRAM-heavy list or carrying an extra-large baseline is
**extra-large**; SDXL and Anima are **heavy**; SD1.5/SD2 are **light**; an unknown baseline falls back to light so a
missing reference does not starve dispatch. The rules, scaled by tier:

- The first job (nothing in flight) always starts.
- Two extra-large jobs never share a card, whether two copies of one model or two different ones. A
  pairing with exactly one extra-large side needs the arbiter to confirm room, an unpriced verdict refusing,
  and then waits for the strictest (both-heavy) headway. Both sides of such a pairing are priced at their
  sampler-only footprint: ComfyUI loads a job's text encoders, UNet and VAE separately and frees its own idle
  components when short, so beside an extra-large co-tenant a job's peak is its UNet and activation while it
  samples, not the whole-job figure.
- A batched candidate or a batched in-flight job blocks overlap on a tight card; with ample measured
  headroom (below) the batch instead imposes the strictest (both-heavy) headway.
- Otherwise the running job must have made size-appropriate **headway** before a candidate joins: none for
  light + light (they thread freely), modest when one side is heavy, and considerable for two heavy jobs.
  Progress is read live from the running slot's step counters (a freshly dispatched job that has not yet
  reported a step reads as `0.0`, which is exactly when a heavy overlap is most dangerous).

The heavy fractions are sized for a tight card and would otherwise price a high-VRAM card identically: on
a heavy-only queue (an all-SDXL worker) a 75% both-heavy headway converges two configured threads to
roughly one effective thread. So the gate conditions its strictness on measurement
(`_overlap_memory_verdict`, the arbiter's answer): when the device's live free VRAM absorbs the candidate's full predicted
sampling peak plus the configured reserve (the same verdict the VRAM admission budget uses, and doubly
conservative here because a dispatchable candidate's weights are already resident), the heavy headway
drops to a small constant that still gives the running job its memory-hungry startup beat. No measurement
(cold start) or a disabled VRAM budget keeps the strict fractions.

Under the clearance lease a dispatch only stages the job, and its weights land at clearance, which prices the
full job. The verdict then charges the staging cost (`pricing.overlap_staging_charge_mb`), the same charge the
dispatch residency gate uses, but only while clearance is expected well inside the lease-acquire timeout:
every running sampler's remaining seconds must be known, and the longest of them plus the card's measured
weight-load seconds must fit the timeout twice over. A staged child that waits out the timeout samples without
a grant, so behind a longer sample, a sampler with no trusted rate yet, or a card with no measured load, the
full price stands. Without the lease the dispatch is the VRAM moment and the full price always stands.

Under two-phase clearance (`gpu_sampling_lease_two_phase`, on by default with the lease) the headway is not
applied to a leased dispatch. The dispatch only stages the job's encode working set. Its weight upload waits for
the stage grant and its denoise onset waits for the sample grant, and each grant prices its part against
measured free VRAM (see the next section). The stacking the headway exists to prevent is therefore priced at
clearance, so the scheduler passes `headway_priced_by_clearance` to `concurrent_overlap_permitted` and the
progress test is skipped. The extra-large pairing rule, the confirmed-room requirement for an extra-large or
batched side, and the arbiter's memory veto still apply. They read only the lanes that are sampling, as does
the staging charge's remaining-seconds term. A lane counts while it holds a sampling slot on its card's
clearance controller and its progress is below 1.0. A staged lane holds no slot until its sample grant, and a
lane at full progress has released its slot and is decoding. The clearance and the lease price both, so neither
holds an extra-large head under the pairing rule or keeps the full price on the memory verdict. The scheduler
logs once per session on a card that the headway is not applied, so a reader of the `overlap_headway` slot-duty bucket can tell that its zero
share means the gate stood aside. With the lease off or two-phase off, the headway applies as described above.
Under the lease with two-phase off, the headway and the staging charge leave out a dispatched job that is still
waiting for its clearance grant: its lane holds no sampling slot, the clearance admission has held the job for
less than the lease-acquire timeout, and it reports no progress. Such a job has not started loading or sampling,
and it may be waiting for room an idle lane holds for the next job. A headway read at its zero progress would hold
that next job behind it until the lease-acquire timeout. A lane held past that timeout has sampled through it
unpriced, and a lane reporting progress is in its denoise loop, so both are read as running samplers whatever the
grant record says. Without the lease every in-flight job is read.

The required headway is finally scaled by the worker's performance mode
(`performance_mode_headway_scale`): high-performance mode multiplies it by `0.5` and moderate-performance
mode by `0.75`, so an operator who has provisioned the card for aggressive co-sampling brings the next
job's sampling into the tail of the current one sooner. The scale only moves *when* an admissible overlap
begins; the arbiter's memory verdict still independently decides *whether* the card can hold it, so a
shrunk headway never admits an over-committing overlap.

A blocked candidate is never dropped; it keeps its queue position and dispatches the moment the in-flight
jobs progress past the headway threshold or finish.

### GPU denoise clearance lease

The overlap gate above governs whether a *new sampler* may join a busy card. The optional GPU denoise
clearance lease (`gpu_sampling_lease_enabled`) governs the finer seam *inside* a job: a job's pipeline is
GPU-light everywhere except its diffusion-weight VRAM load and its denoise loop, which hordelib brackets
around `comfy.sample.sample`. The lease lets a spare inference process **stage** its next job (checkpoint
disk load, prompt encode) while another process samples, then hold at the sample call until the parent
clears it into the weight-load-plus-denoise window. Left to grab a freed slot autonomously (the earlier
shared per-card semaphore), a staged child would load 8-10GB of weights while the outgoing job's weights were
still resident and tip a heavy pair into WDDM demand-paging; the per-process clearance handshake gives the
parent a checkpoint at the true VRAM moment. Two-phase clearance (below) keeps that guard, because its stage
grant is priced against measured device free like any admission, so a tight card refuses it and the child
waits for the single clearance as before.

Two admission consequences follow. First, staging is cheap: a staged job's device footprint is only
its encode working set (`pricing.staging_charge_mb`: the family's text-encoder and VAE weights from
hordelib's `vram_support_weights_mb` plus a fixed allowance for the latents and conditioning, never
below SDXL's 2048 MB), because its weights have not loaded yet. So `_max_jobs_in_progress_allowed`
admits a spare process to stage ahead whenever measured free net of the reserve covers the encode
charge of the job it would dispatch, rather than gating on a flat multi-GB device-free floor that
mid-sampling rarely cleared (which stranded the spare process idle through nearly every sampling
window despite queued work). When it does hold the cap at the concurrent-inference ceiling it
records why (no device reading yet, or free net of the reserve short of the encode charge), logging
the reason on its edge and tallying the shares onto the duty-cycle summary line, so spare processes
sitting idle beside a queue name the measurement that kept them there. The dispatch reservation
books only the encode charge while staged; siblings staging ahead therefore never reserve the head's
full-materialisation room. Second, the full-price fit-or-evict moves to **clearance**: before
clearing a child the scheduler prices its job's full weights-plus-activation peak against measured
device truth through the same `MONOLITHIC_DISPATCH` admission identity the dispatch residency gate
uses, running the single reclaim owner's eviction on a non-fit and upgrading the reservation from
the encode charge on a grant, to the peak net of what the slot already reports, the figure the admit
priced. Weights the target slot already holds are credited out of that price: a slot carrying a
retention grant for the model its next job needs never left those weights on the card, and the
device-free reading already excludes them, so charging the whole peak would hold a same-model streak
for room the card has already given it. Only the weights are credited; the activation peak and the
noise buffer are charged in full. The parent's own retention record is what says the weights are
there, which is the only truth that covers a disaggregated sampler: its sample stage reports no
model-load transition, so the model map never shows a pinned sampler's UNet VRAM-resident however
long the slot holds it. The post-processing co-residency mutex is applied at clearance too, since
clearance, not dispatch, is now the VRAM moment for a leased job. A grant also includes the measured
device free the admission priced against. The controller writes it to a shared float beside the
child's clearance semaphore before releasing the permit, and the child's `ClearanceLeaseProxy` hands
it to hordelib once, on the acquire that obtained the permit. hordelib then rebases the run's
free-VRAM clamp on it (see [VRAM arbiter](vram_arbiter.md)). The figure is the card before this
child materialises, since the clamp subtracts the child's own growth from it. Until the child takes
the permit the controller rewrites the figure from each step's reading, because the child reaches
its sample call seconds after the grant, after it has moved its own encoder off the card. The parent
stops refreshing device free VRAM once the child takes its stage permit. A later reading includes
uploaded weights that hordelib's clamp also subtracts as allocation growth since the reading.
Counting those weights twice would cause ComfyUI to unload them immediately. A timed-out or
passed-through acquire does not have a reading, a job start unsets the figures until the next step
rewrites the device free and the reserve of a grant still unconsumed, and a grant that retires with
its permit never taken has that permit taken back by the controller, so a leftover permit never lets
the next job on the slot sample unpriced. A clearance held for VRAM fit is attributed to the
`clearance_hold` slot-duty bucket (see [GPU duty cycle](duty-cycle.md)). Liveness always wins over
pricing: a child whose clearance is starved past hordelib's bounded lease-acquire timeout samples
anyway, and the parent logs that unpriced window once rather than ever wedging the pool. A lone
waiter that nothing else on its card can help earns its one measured load before that timeout, on a
clearance clock of its own (see the staged-waiter bullet in [VRAM arbiter](vram_arbiter.md)). The
lease brackets a disaggregated sample stage exactly as it brackets a whole job: the sampler resets
its per-job grant when a sample control message arrives, so each stage waits for its own clearance
and a multi-slice batch consumes one grant between them. Without that reset a pinned sampler blocks
once, for its first stage, and passes straight through afterwards, which shows up as grants far
outnumbered by unpriced sampling windows and a tail-overlap handoff that never fires for want of a
waiter. When `gpu_sampling_lease_tail_overlap` is set the controller clears one extra child early so
the next sampling window opens before the current one closes (one early clear per outgoing sampler).
The trigger is time-based: the early clear fires when the soonest-finishing sampler's estimated
remaining seconds drop to the incoming child's measured RAM-to-VRAM load estimate plus a small pad,
and measured free clears a margin. A progress-fraction trigger cannot do this job, because a fixed
fraction opens a window whose width scales with the job's own duration, starving the handoff on
exactly the fast jobs whose loads dominate their wall time. Every tick the handoff is applicable and
does not fire records a denial reason (no staged waiter, paging, progress not yet estimable,
remaining time above the window, headroom short), tallied on the duty-cycle summary line so a
starved handoff names its binding clause. Where two-phase clearance is on, the controller does not
run the tail-overlap pass. The stage grant hides the incoming job's weight load behind the running
job on measured fit, which is the work the time-based handoff did on an estimate. With the lease
disabled the whole-job inference semaphore is the sole denoise gate and dispatch is the VRAM moment
exactly as before.

**Two-phase clearance** (`gpu_sampling_lease_two_phase`, on by default when the lease is enabled) gives each
child two permits the parent holds empty. The stage permit lets hordelib upload the job's diffusion weights
early, with the same `load_models_gpu` call ComfyUI's `prepare_sampling` makes, so the sampling call later finds
the model loaded. The sample permit lets the child enter its denoise loop. A single clear releases both at once,
so a child never waits longer at the stage than it would have waited for the one clearance, and the
lease-acquire timeout and the unpriced-window fallback are unchanged. While a job samples on the card, the
controller runs a second pass after the sample pass and offers at most one stage grant per card, to the head
waiter. The scheduler prices it at the job's predicted diffusion weights, zero where the target slot already
holds them, through the same `MONOLITHIC_DISPATCH` identity with the running job's outstanding reservation still
in the overlay, so a stage is never priced against room the running job will still take. A fit re-books the
job's dispatch reservation from the encode charge to the weights. A refusal runs no eviction and logs its hold as
`Clearance held for process N (model): stage <disposition>; ...`, and the waiter is asked again on the next
step. The sample grant that follows prices the activation alone, since the child's report already carries the
landed weights. The next denoise therefore starts one grant latency after the running one ends where the
weights fit beside the running peak. On a card where they do not fit, every stage is refused and the behaviour
is the single clearance's. The stage grant includes its own measured device free, which hordelib rebases its
clamp on before the upload. The duty-cycle summary line includes the session's stage grants and refusals (see
[GPU duty cycle](duty-cycle.md)). `horde-log diagnose` reports `stage_outlived_sample_grant` when a staged
child got no sample grant within the lease-acquire timeout, and `stage_refusals` for the share of waiting jobs
refused an early load.

On a multi-GPU worker both this gate and the in-flight **count** cap (`_max_jobs_in_progress_allowed`) are
scoped to the card the candidate would run on: each card is its own sampling and VRAM domain, so the count
is taken against that card's own in-progress jobs and its own concurrency ceiling, and the headway check
compares the candidate only against jobs already sampling on the same card. A heavy job on the big card
therefore never holds back a job destined for an idle small card, and a one-thread small card never borrows
the big card's headroom to admit a second concurrent job. A single-GPU worker has one card, so every
comparison is worker-wide exactly as before.

### Idle-thread diversity scheduling

When the head-of-queue job's process is busy sampling the head's own model, the naive choice is to wait,
leaving other inference processes idle, or to load a second copy of the head's model onto a spare process.
Both waste the card. `InferenceScheduler._select_idle_thread_diversity_job` instead looks for a *later*
pending job whose (distinct) model is **already resident on an idle process** and dispatches that
concurrently. Preferring a distinct model means a run of several same-model jobs followed by one different
model processes the different model "for free" alongside the run, rather than idling a thread and tacking
it on at the end as its own load.

The diversity pick still respects the [concurrent-overlap gate](#concurrent-overlap-gating) (two heavy
models are not stacked without headway), skips degraded-retry jobs that must run isolated, and records a
[line-skip](#the-line-skip-cache) for the displaced head so it keeps its queue position and dispatches the
moment its process frees.

## Model eviction (LRU)

When the scheduler needs to free VRAM for a new model, it uses the `LRUCache` to
decide which loaded model to evict. The LRU tracks which models were most
recently used. Models that are `IN_USE` are never evicted. Models needed by
upcoming jobs in the queue are also protected.

Eviction happens in two stages:

1. **Unload from VRAM**: the model stays in system RAM, enabling fast reload.
2. **Unload from RAM**: the model is fully evicted; next use requires a disk
   read.

`very_fast_disk_mode` makes the scheduler more aggressive about RAM eviction
(since reloading from disk is cheap) and less aggressive about VRAM eviction
(since keeping models in VRAM is the real win).

## Keeping a model resident between same-model jobs

The eviction above is *scheduler*-driven and happens when a different model needs the space. There is a
second, finer eviction underneath it: the engine force-loads a job's model fully into VRAM to sample it,
then by default evicts it from VRAM the moment the job finishes. That blanket post-job eviction is what
lets N inference processes share one GPU without their resident footprints colliding, but it also means
the *next* job re-streams the same weights from RAM back into VRAM, a per-job RAM→VRAM cost that dominates
non-sampling time on small jobs and shows up as the `vram_transfer` loss in the
[duty-cycle report](duty-cycle.md). It is paid even when the very next job uses the *same* model on the
*same* process.

The scheduler suppresses that eviction for one dispatch under a governed live gate. Because eviction is now
both on-demand and *proven* (the [device-free governor](vram_arbiter.md) reads the truthful NVML device-free
figure, and the verified reclaim ladder takes residents back rung by rung with each free confirmed at the
device level), retention no longer has to be preemptively stingy about *fit*. What it does have to be
stingy about is *evidence*: a copy nothing comes back for occupies the card, prices every later grant's
static fit against itself, and is handed back having saved nothing, and on a wide model offer that is most
copies. It grants when all three hold:

- **Card healthy**: the device-free governor's committed state for the card is `HEALTHY`. A `PRESSURE` or
  `SATURATED` card is one the ladder is or may soon be reclaiming from, so it is handed no new resident. This
  reads the one figure a WDDM driver cannot misreport under demand-paging (NVML device-free), so it holds
  precisely in the regime where measured free VRAM lies.
- **Repeat evidence on the slot**: the dispatched model appears among that slot's previous three
  dispatches. Retention only ever pays off through a same-model successor on the same slot, so a slot whose
  recent traffic has never repeated this model is being asked to hold weights on no prediction at all. This
  adapts to whatever the operator offers rather than encoding an assumed mix: a pool-locked slot supplies the
  evidence on every dispatch after its first, while a slot rotating more models than the window holds earns
  close to nothing. The one cost is warmup, since a slot's first dispatch has no history behind it.
- **Static fit**: the card's reported *total* VRAM (a constant the driver cannot misreport under pressure)
  must absorb the job's sampling peak plus the measurement noise buffer and any committed reserves, after
  charging the sibling CUDA contexts (at their truthful per-context marginal) and the job's own
  post-processing that share the card while the weights are held. The margin added on top of the peak is the
  admission noise buffer, **not** the operator's configured `vram_reserve_mb`: that configured reserve is a
  sampling / co-residency headroom term, and enforcing it as a hard static-fit floor stacks it on an already
  activation-inclusive learned peak and denies retention on a small card by a few dozen MB, forcing a weight
  re-transfer every job (and re-crossing the dispatch gate as a fresh materialisation). The de-stacked fit
  grants where the card genuinely holds the weights; the engine's force-load overflow guard remains the hard
  backstop if a grant is ever wrong.

The [VRAM budget](#the-vram-and-ram-budget) measured-free check is deliberately *not* re-applied in this
seam: it is the admission/dispatch gate's job, and retaining already-materialized weights adds no new bytes
to the card, so a measured veto here only reintroduces the never-fires problem via committed-figure noise.
Nor is sole residency required: a second idle resident is safe because it is a first-class candidate of the
verified reclaim ladder, so retention may keep weights warm even while a sibling holds its own resident
model.

The evidence is **trailing**, never a queue lookahead, and that distinction is why the gate can exist at all.
The pop cycle refills the queue immediately *after* a dispatch drains it, so at the dispatch instant a
same-model successor is almost never visible in the pending set even when one arrives milliseconds later; a
gate reading the queue would refuse a pool-locked worker every grant and make retention structurally
unreachable. What the slot has already been asked to run is under no such timing.

Reclaim of a hold that does go unused is just-in-time, by the parties that can actually see the demand: a
cross-model preload that no longer fits because idle retained residents hold the card defers while the ladder
evicts them (the head-of-queue reclaim targets the idle resident, newest-idle-first), and the under-pressure
reclaim overrides retention outright. A card that simply stays off `HEALTHY` sweeps holds nothing has come
back for within the falsification horizon, without waiting for either
([the revoke sweep](vram_arbiter.md#a-hold-nothing-comes-back-for-is-revoked-under-sustained-pressure)). An
unused hold therefore costs only the interval until the next dispatch. The sweep spares the resident copy of a model still in the queue lookahead, but only when the card
can statically afford that copy alongside the head-of-queue job's sampling peak; on a card where they cannot
coexist, keeping the copy warm would force silent driver demand-paging during sampling, which costs far more
than the one reload the protection saves. A ready seat outranks both: an idle lane holding the model a pending
job will start on this cycle keeps its copy, since unloading it only for the job to reload it a tick later is the
worst exchange the sweep can make. The head escalation keeps only the head's own seat. A job the post-processing
gate is holding claims none, and neither does a job held on room the permitted reclaim rungs cannot close, since
neither will start whatever its lane holds. A job held on room the rungs can close keeps its seat, because the
sweep that frees that room is what would otherwise take its copy. Ahead of every one of these, a copy that
belongs to a rung-1 run with a next job it can seat is spared outright, the head escalation included, since the
run's next job would reload what the sweep took. A head for another model that needs the room waits for the run
to end. One rule owns all of this
([`sweep_spares_idle_copy`][horde_worker_regen.process_management.scheduling.admission.pricing.sweep_spares_idle_copy]).

Underneath the scheduler's retention lever sits ComfyUI's own model management. ComfyUI's *smart memory*
keeps a just-used model resident in VRAM across executions; disabling it (`--disable-smart-memory`) makes
ComfyUI unload every model the instant an execution finishes and turn every internal `free_memory` call into
a free-everything. Both run below anything the worker can suppress, so a child launched with that flag can
never honour a retention grant: a same-model back-to-back job re-uploads the full UNet, CLIP, and VAE even
when the scheduler and the parent model map agree the model is still resident, and residency does not even
survive the job's own decode load.

Inference children therefore no longer include the flag. Returning the card at the end of a job is instead an
explicit hordelib eviction, which the scheduler's grant (`defer_vram_unload`) suppresses and nothing else
does, so an ungranted job ends exactly as before and a granted one keeps its weights. The parent keeps every
lever it had: the device-free governor reads truthful NVML device-free, and the verified reclaim ladder
forces an actual VRAM free on any idle child in either ComfyUI memory mode. Component-lane, VAE-lane, and
safety children take no grants and keep the flag, so they return the card every job unconditionally. The
`legacy_comfy_vram_unload` field restores the flag on inference children for one release, as a rollback for
an operator who needs the old regime; `comfy_smart_memory` is deprecated and inert.

The support processes are additionally held to allocator-enforced VRAM quotas on CUDA hosts: the
dedicated post-processing lane and the on-GPU safety process cap their own caching allocators. The parent
can schedule when work runs, but only the allocator can bound how much a process *keeps*: freed tensors
stay in a process's pool, and under WDDM an over-committed card silently demand-pages every process
instead of failing. On non-CUDA backends the quota is a logged no-op.

The post-processing lane's quota is a *runaway guard*, not a per-job limiter. It is sized to the card:
above the largest realistic upscale/face-fix working set where the card has room, so legitimate chains
run in VRAM, while still bounding a pool that would otherwise squat the whole card between chains (a
small card keeps the guard tight and leaves the inference pool its share). Because the guard sits above
real jobs, three cooperating behaviors keep it from faulting work the card can host:

- **Gate reconciliation.** The dispatch gate checks the lane's effective cap. A chain whose estimated
  peak exceeds it can never run in the lane no matter how idle the card becomes, so the gate faults it
  without images at admission (the horde reissues it to a larger worker) rather than dispatching it into
  a guaranteed out-of-memory.
- **Self-reclaim and retry.** If a chain does hit an out-of-memory (typically a previous chain's pool
  still resident), the lane evicts its own post-processing models, empties the cache, and retries the
  chain once before reporting a fault. Only a second out-of-memory becomes a no-image fault.
- **Crisp attribution.** A genuine overstep still becomes an out-of-memory inside the offender, on a
  path that degrades deliberately (the faulted chain is reported without images).

The safety process's quota is also a runaway guard, but its **idle fixed residency is CLIP only**. The anime
classifier (DeepDanbooru) is held in system RAM, staged onto the GPU only for the conditional anime evaluation,
and returned immediately. Lazy BLIP caption weights and the aesthetic head are likewise returned to CPU after
their form; every safety/form completion empties transient allocator blocks before publishing `WAITING_FOR_JOB`.
On roomy cards the quota still grows to a bounded ceiling so those active evaluations can transiently allocate
above CLIP without faulting. A faulted safety evaluation still recycles the process.

On Windows the worker also watches the per-process `GPU Process Memory` counters (the data behind Task
Manager's "Shared GPU memory" column) for demand-paging of its children. A worker child's *shared*
(system-backed) GPU usage over a threshold is not proof of a demotion. A process can register
host memory with the driver, as ComfyUI does for offloaded weights. That memory counts in the same counter
while the card has gigabytes of dedicated memory free. The driver demotes only when dedicated memory runs
out, so a child counts toward the verdict only while the card's device-wide free reading is at or under the
card's admission margin. Without a device-wide reading for the card (from NVML or an adapter counter), the
two cannot be told apart, so the shared usage counts alone. Two consecutive counted samples set the
verdict. It is measured, PID-attributed demand-paging by the worker itself, as opposed to external VRAM
pressure from another application's process. That verdict denies retention outright while active and
triggers one under-pressure sweep of idle resident models on its rising edge. The telemetry is WDDM-level
and vendor-neutral. On Linux, or any host where the counters are unavailable, the monitor does not collect
anything and the verdict stays off. Each sample is logged with the process's local usage and the card's free
and total beside the shared figure ([WDDM paging figures](../reference/logs.md#wddm-paging-figures)).

### The truthful signal hierarchy and the device-free governor

Not every "free VRAM" number is the same number, and under WDDM they disagree exactly when it matters.
The per-process view (`mem_get_info` inside a child, or the per-PID shared-segment counters above) is
unreliable near the ceiling: the driver demotes the *least-recently-touched* allocator to system memory,
so the process that goes slow and the process whose memory was demoted are usually **different** process
ids, and the per-PID shared magnitude read for a given process varies run to run for the same physical
state. The one figure that stays truthful throughout is the **NVML device-level** used/free total, read
from the torch-free parent (outside any CUDA workload). Throughput does not degrade gradually as that
figure falls; it falls off a hard cliff the instant device-free reaches roughly zero, then plateaus, so
the depth of an over-commit past saturation barely matters. The whole defense is therefore to keep
device-free from ever reaching zero.

The **device-free governor** turns that one truthful figure into a small hysteretic state machine, sampled
once per monitor tick per card:

- **HEALTHY** — device-free is above the *soft floor* (`max(1024MB, 2x` the proportional admission noise
  buffer`)`); nothing to do.
- **PRESSURE** — device-free is below the soft floor. The scheduler **holds new VRAM growth**: no new model
  is brought to VRAM on a process that does not already hold it, no safety process is restored to the GPU,
  and no paused lane is restarted. Lifecycle also holds new GPU-bearing process starts, including respawns
  after a hung slot, until the card has the soft floor plus one CUDA-context cost available. Work already
  sampling is left alone, because it is not the active sampler the driver demotes. Held preloads and deferred
  starts simply re-ask on later cycles and proceed once the card recovers.
- **SATURATED** — device-free is below the *hard floor* (`max(256MB, 0.5x` the noise buffer`)`). The card is
  at or past the cliff, so a reclaim pass runs immediately on the same tick.

The GPU start check reads device-free net of the card's outstanding reservations, the figure the preload,
dispatch and clearance admissions read (`InferenceScheduler.gpu_start_outstanding_reservations_mb`). A child's
CUDA context forms some time after its start, and a reading taken in between still counts that room as free.
Each admitted start on a card (inference, safety on a GPU, and every auxiliary lane) therefore books one context
in the reservation ledger under `GPU_START_FLOW`, keyed by its process id. The booking decays as the child's own
reported reservation grows and is dropped once the child leaves `PROCESS_STARTING`. A second start, a preload
or a dispatch on the card prices the forming context before it shows in the reading. A start deferred on
reservations says so: its reason includes the reserved figure.

The floors scale with card capacity through the same proportional noise buffer admission uses, so a large
card keeps proportional headroom and a small card is never starved below an absolute floor. State changes
are debounced over two consecutive samples: NVML is stable, but the confirm removes any chance a lone
transient (an allocator mid-materialisation, a foreign app's momentary spike) flips the state, at a cost of
one tick of latency. The governor's latest device-free reading and its PRESSURE/SATURATED transition counts
are surfaced on the run-metrics snapshot (`device_free_mb`, `governor_pressure_events`,
`governor_saturation_events`), and its committed per-card state is carried into the VRAM arbiter's device
snapshot so admission can see the same truth. On any host without NVML the free read returns nothing and no
card is ever governed.

### The verified LIFO reclaim ladder

When the governor calls a card SATURATED, a single parent-side engine owns the reclaim so there are never
two mechanisms evicting the same card by different rules. It differs from a naive "unload something" in two
ways that the WDDM physics demand.

It reclaims **LIFO** (most-recently-materialized tenant first). The driver demotes the least-recently-touched
allocator, so the newest idle resident is both the likeliest squatter and the cheapest to give back (its
weights are still warm in RAM). The rung order is fixed: unload the newest idle resident model, then release
the reclaimable allocator caches on idle processes (reserved-minus-allocated at or above the release
threshold), then evict the older idle residents, then pause the enabled lane rungs in order
(post-processing, VAE, then component), then move safety off the GPU when the operator has allowed safety
to leave the GPU for whole-card/reclaim pressure. A disabled post-processing lane, a worker that is not
offering post-processing at all, a non-idle `POST_PROCESS` process, or queued shared-lane work (image
post-processing or graph-backed alchemy) is not a pause candidate. An **actively-sampling process is never a
rung**: it is the one process the driver did not demote, and tearing it down would trade a slow job for a
faulted one. A VAE, component, or post-processing service lane doing live work is likewise never a pause rung.
Both candidate assembly and the targeted action re-check liveness, so immunity holds at two layers. The lane
pauses and the safety move are also held until the saturation has persisted for the teardown verification
base (twelve seconds): a sampler's activation peak can cross the hard floor and end within a sample or two,
and stopping a lane for that frees nothing in time while still paying the cold start. The cheaper rungs act
on the first saturated sample. The rungs are built once, when the episode opens, so each spent rung's promised
and realised free are judged against one topology; the one exception is the tick that would spend a lane
pause or the safety move, when the candidates are read again and any idle resident or cache release that
appeared since the cliff (a sampler that finished during the dwell) is spent ahead of it. Stopping a lane
beside an idle copy would trade a process exit and a cold start for memory an in-place unload returns.

SOS recovery adds one further protection when it borrows this ladder for a structural wedge: models demanded
by accepted pending work are not idle-resident unload candidates. In particular, it never unloads the model
already held by the idle process that should serve the pending head; that action would recreate the wedge
instead of changing it. Ordinary device-pressure reclaim does not apply this blanket pending-demand protection,
because it may need to evict queued lookahead to make room for the actual head.

It **verifies**. After issuing a rung the engine compares the realized device-free gain against the rung's
promised figure (the tenant's measured reservation) on every following governor sample. A rung that yields
half its promise is verified; a rung that has realized nothing further for its whole **verification budget** is
logged against the tenant it named, recorded as a calibration event, and the engine escalates to the next rung
rather than trusting the estimate.

The budget is wall-clock rather than a sample count, because no rung frees synchronously: an unload is an IPC
the child services between its own allocations and the driver then returns the block over the following
seconds, and a lane or safety pause returns nothing until the OS has torn its process down. Counting samples
grades a working multi-gigabyte release as a failure whenever the control loop ticks faster than the driver
frees, which walks the whole ladder down to moving safety off the card inside the window the first rung's
memory was going to arrive in. Each budget is a fixed latency allowance (larger for the teardown rungs, which
pay a process exit first) plus a term scaled by the megabytes the rung promised, so the same judgement holds on
an 8GB card and a 24GB one instead of being tuned to whichever card it was measured on. Observed progress
extends it: a new high-water of realized free restarts the clock, so a release still arriving keeps its rung
and only a rung that has genuinely moved nothing runs out.

The **safety-off-GPU rung has a dwell**. It ends the safety process and the placement policy rebuilds it
once the card fits again, so the rung and its restore together are a process cycle that stalls result
submission; a card under recurring pressure that spends it every episode rebuilds safety for relief the
previous cycle already failed to hold. Inside the cooldown of a card's previous safety actuation the rung is
refused and skipped exactly as an inactive rung is, and an episode with nothing else left is unresolved rather
than relieved by a cycle that would not have held. Its restore is earned symmetrically: a `RECLAIM_LADDER`
safety pause is only undone after the same sustained-fit streak the runtime placement policy requires, counted
from the pause itself, since the headroom that makes the instantaneous gates pass is the pause's own relief.

One rung is issued per tick; a rung whose target has already gone
away frees nothing and is skipped immediately. When the whole ladder is exhausted and the card is still
SATURATED, the episode is marked **unresolved**: nothing the worker can give back relieved the card, the
signal a later, harder rung reads. The rung count, cumulative verified frees, and shortfall count are
surfaced on the run-metrics snapshot (`ladder_rungs_issued`, `ladder_verified_frees_mb`,
`ladder_verification_shortfalls`). The arbiter's deferred actuations from preload admission, dispatch
reconciliation, and post-processing lane admission run through this same engine, so the governor's SATURATED
ladder and every per-cycle DEFER path share one reclaim execution surface. The dispatch gate's own activity is
surfaced separately (`dispatch_reconciliation_holds`, `dispatch_reconciliation_conflicts`,
`dispatch_reconciliation_hold_seconds`, and the reclaim-versus-natural-free release split) so a soak can
attribute the re-transfer cost of holding a dispatch to reconcile co-resident weights.

The verification window is **wider for teardown-class rungs**. A model unload or cache release frees its memory
synchronously as the actuator returns, but a lane pause and a safety off-GPU cycle free their memory only once
the *process has exited*, which takes longer than one governor sample: a lane pause has been measured returning
almost none of its promised context one sample later, then the full figure a sample or two after that. Teardown
rungs are therefore given one extra verification sample before a shortfall is declared, so the engine does not
falsely grade a pause that is still tearing down as short and escalate past a rung that is in fact working.

It also **restores what it took**. A paused lane, unlike safety, has no recurring placement reconciler to bring
it back. Each lane pause is therefore tagged with an **owner** so the whole-card residency and the reclaim
ladder can never clear each other's hold: the residency's completion loop restores only residency-owned pauses,
and the ladder restores only ladder-owned pauses. Safety's reclaim rung instead files a one-shot request with
the scheduler's sole safety-placement reconciler. That reconciler applies the pause, waits for the CPU-only
replacement to reach readiness, then reconsiders GPU placement against all residency and runtime-policy vetoes.
When a card's episode ends and it returns fully **HEALTHY**
(the actions are held through the intermediate PRESSURE band, since restarting a CUDA context while the card
is still tight would risk re-crossing the cliff), the ladder **unwinds** its own **restore obligations** in
reverse order (LIFO): the last thing taken is the first given back. Safety is excluded from the unwind on
purpose, because the placement reconciler owns its restore. The post-processing and image-utilities lane
restores stand down while a whole-card residency holds the card, since a context restored between two of its
jobs is reclaimed again before the next clears. They proceed under the residency once post-processing is
waiting for or on the lane, because that backlog is the residency's own and cannot drain without it.

The **live-context reduction** the per-cycle admission path takes (the arbiter's `REDUCE_LIVE_CONTEXTS`
actuation, which stops idle inference processes so the VRAM a live process retains for its context returns to
the card) is booked as a restore obligation on the same list. It is the one reclaim action that shrinks the
worker's serving capacity, and it has no external restore trigger either: without the obligation a card would
keep whatever depth one episode of pressure left it at for the rest of the session. So the same
debounced-HEALTHY unwind grows the pool back toward its configured size, interleaved in LIFO order with the
lane restores. The regrowth stands down while that card holds a whole-card residency, because the residency's
own completion loop owns the pool then and growing it underneath a held residency would re-add the very
contexts the residency cleared. A head that re-asks every scheduler cycle books one obligation, not one per
ask, so the pool is grown back once.

That ownership closes a liveness gap. Pending post-processing work behind an off-GPU lane suppresses its
patience clock only for a **residency-owned** pause, which has a bounded, self-restoring hold. A **ladder-owned**
pause offers no such guarantee (a card stuck saturated may never recover to HEALTHY, so the lane may never come
back), so a job stranded behind one runs the normal admission-patience countdown and, if the lane has not
returned within the window, takes the existing raw-image fallback (faulted without images so the horde reissues
it) rather than sitting in `PENDING_POST_PROCESSING` forever and wedging the drain.

The post-processing drain uses a fresh arbiter snapshot. The control loop refreshes the frozen device picture
immediately before asking the lane admission gate to run, then refreshes it again before the normal governance
and inference-scheduling pass. Admission compares the chain's marginal candidate with measured device-free
VRAM minus outstanding (not-yet-materialized) reservations and the proportional noise margin. It does not add
the configured reserve to the candidate or subtract already-realized commitments a second time.

When the scheduler is holding sampling so a pending chain can drain, that chain is the head of the drain queue.
Its first non-fitting verdict keeps service-lane borrowing disabled while the existing idle-cache, idle-model,
context-count, and policy-permitted safety plan runs through the shared reclaim owner. Within that plan safety
remains ordered after the softer actions. If a fresh device sample still does not fit and no softer action is
available, a later verdict may borrow **one** verified-idle disaggregation service context, in the existing
VAE-then-component ladder order. The loan is capped at one lane for the entire PP drain episode; if that is not
enough, the worker leaves further teardown to the existing aging and recovery systems. Active sampling still
blocks admission, a busy service lane is never eligible, and post-processing cannot pause its own lane.

The drain records the actuator's applied-action receipt and restores only a service-lane pause it actually
acquired. It holds that pause across adjacent queued or active post-processing chains, then unwinds it in
reverse order once both the pending and active PP sets are empty. This composes with the existing pause-owner
fence: it cannot clear a whole-card-residency pause or a reclaim-ladder pause acquired by another episode.
Safety off-GPU remains the final lane-specific action only when the operator's existing policy permits it; this
drain path neither enables nor bypasses that policy. If no safe reclaim can make the chain fit, queue scanning,
bounded admission aging, and ultimately SOS remain the liveness backstops.

Whole-card release ordering preserves that priority. Accepted post-processing prevents a residency completion
from restoring safety onto the GPU until the lane drains. Separately, once the residency model has no pending
or active inference, a queued head of another model ends the speculative residency cooldown. On a host with
one card the head need not have its model loaded, and the minimum hold keeps it out only while the residency
has not run a job. On a host with more than one card, where the re-entry cooldown does not pace the released
model's return, the head must have its model loaded on a free lane of the residency's card, and the minimum
hold runs for its whole window. The cooldown still batches an imminent repeat of the heavy model while the queue is
otherwise empty. The release leaves the residency model's retained copy on its lane. When that copy holds the
card under the governor's soft floor, the growth hold declines the head's preload. On a host with one card the
scheduler then unloads the copy, so the head loads once the card reads healthy, without waiting for the
stale-hold sweep.

### The per-step floor: fast crawl detection

The whole-job elapsed-ratio [grading](#performance-model-scoring) is slow to fire: a job only reaches its
WARN rung once its *total* elapsed sampling time is a large multiple of expected, which for a long job is
minutes. The per-step floor detects a crawl within seconds instead. On each `INFERENCE_STEP` heartbeat the
parent compares the slot's observed per-step time (the interval since its previous beat) against its expected
per-step time (the performance model's expected sampling seconds divided by the job's payload steps, with
every division guarded and the detector skipping rather than guessing when a term is missing). A demand-paged
step runs at system-memory bandwidth, measured at 3x-13x its healthy pace with nothing between on the
reference card, while a legitimately heavy job crawls uniformly near its own expected pace; three times
expected cleanly separates them. Two consecutive steps at or above that floor, with the card's governor at
PRESSURE or SATURATED, mark the slot crawling and force the reclaim ladder to run this cycle without waiting
for the elapsed-ratio rungs. The first step of a job is skipped (its inter-beat gap includes the one-time
cold load/encode work), and a single step back at healthy pace clears the crawl, so a slot that recovers in
place the instant a squatter frees is no longer flagged. The trigger count is surfaced on the run-metrics
snapshot (`per_step_floor_triggers`); the elapsed-ratio grade stays as telemetry alongside it.

### The kill as the last reclaim rung

The hung-process watchdog reaps a slot on **heartbeat silence**: a job that stops emitting progress past its
step timeout is torn down and requeued. That detector is blind to a specific, expensive failure. When the
driver demotes a sampling process's VRAM to system memory, the job does not go silent: it keeps emitting
steps, each one crawling at system-memory bandwidth. Every step refreshes the heartbeat, so the silence
timeout never trips, and the card is effectively lost for minutes while the job limps to completion.

Replacing that slot is the **terminal rung of the reclaim ladder**, reached only after every softer rung has
failed, and it gates on device-level truth rather than per-PID attribution. Three conditions must all hold:
the card has been continuously SATURATED (device-free below the hard floor) for at least the kill horizon;
the verified reclaim ladder has exhausted itself on that card without relieving it (its idle-model unloads,
cache releases, lane pauses, and safety off-GPU all ran and the card is still over the cliff); and the slot
is crawling (its per-step floor tripped, or its whole-job elapsed grade reached WARN). Only then is the
crawling sampler the last thing left to give the card back.

The per-PID PDH paging-victim map is deliberately **not** a gate here. The measured LRU physics make it
structurally unsatisfiable: WDDM demotes the least-recently-touched allocator, so the process that goes slow
(the active sampler) and the process whose shared memory grows (the idle squatter) are usually different
pids. Requiring the slow slot's own pid to appear in the victim set almost never held. The map is retained
only as a logging hint. The killed job faults as a **resource** failure, so it earns the single degraded,
isolated retry that clears the card for it rather than a plain re-dispatch onto another over-committed slot.
The crawl signals reset at the next job boundary, so each job is acted on at most once. The count of such
last-rung replacements is surfaced on the run-metrics snapshot (`paging_victim_replacements`, the counter's
name retained), alongside the in-flight WARN-slow grading count (`job_slowdown_events`). This is a
Windows/WDDM path: where NVML device-free is unavailable no card is governed, so the SATURATION gate never
holds and the kill never fires.

When granted, the dispatch has a "keep resident after" hint to the engine, which skips the post-job
VRAM cleanup so the following same-model job samples immediately with no reload. Retention is granted on
evidence, never assumed: a disabled budget, an unreported card total, or a card the governor has not
graded `HEALTHY` all fall back to eviction, and even a granted retention is a soft hold. The engine's force-load overflow guard and the worker's under-pressure
reclaim can still evict it, so a wrong call degrades to a reload rather than an out-of-memory. This is the
mechanism that lets a sticky or homogeneous workload realise back-to-back sampling on its hot model
without paying the [structural reload](duty-cycle.md#the-structural-ceiling-on-vram-constrained-cards)
every job.

## The VRAM and RAM budget

Each inference process loads models into the **same** GPU independently. Without a
shared accountant, their combined resident footprint can exceed device VRAM,
producing an out-of-memory crash (and, for system RAM, paging to disk that
collapses throughput). The eviction rules above are *count*-based. They assume
that if the working set fits the process count it fits the device, which only
holds for SD1.5-class weights. The budget makes the worker decide on **measured**
resources instead. (The *structure* those decisions run in, one snapshot per
decision, pure policy functions, a single per-cycle governor tick, is described
in [Resource governance](resource_governance.md).)

[`VramBudget` and `RamBudget`][horde_worker_regen.process_management.resources.resource_budget]
predict a job's peak VRAM and RAM cost from hordelib's per-job burden estimate
(`hordelib.feature_impact.estimate_job_burden`, the same estimate the benchmark
pre-flight trusts) and compare it against:

- **measured device-wide free VRAM**: the conservative minimum across
  GPU-bearing child-process memory reports (inference and the dedicated
  post-processing lane)
  ([`ProcessMap.get_free_vram_mb`][horde_worker_regen.process_management.lifecycle.process_map.ProcessMap.get_free_vram_mb]),
  plus
- **measured available system RAM**: read live from the parent via psutil.

A job is admitted only when free VRAM and available RAM each cover the prediction
plus a reserve (`vram_reserve_mb`, default 2048; `ram_reserve_mb`, default 4096).
The reserve absorbs transient spikes the steady-state estimate misses, most
notably tiled VAE decode (the phase that produced the observed live OOM).

When a resource does not fit, the scheduler **defers** the preload for that cycle
and starts **reclaiming** the resource from idle resident models, overriding the
count-based residency protection (`under_pressure`) so an idle copy is evicted
even in the affinity regime but never an in-progress or next-up model. This is
the "auto-throttle" behavior: it evicts resident models the worker would
otherwise keep staged for fast reload, and logs prominently when it does so.

Cold start (no VRAM telemetry yet) and a missing burden estimate both **admit**,
so the budget never wedges a worker that has not yet reported memory. Set
`enable_vram_budget: false` to restore availability-only behavior (not recommended
on a shared or consumer GPU). The switch bypasses measured VRAM/RAM admission at
both preload and dispatch materialisation, including the leased-child clearance
point. It does not disable model availability, process readiness, post-processing
co-residency, queue ordering, or other non-budget safety gates; those rules solve
different problems and remain active.

The system-RAM side of that marginal check has a **staging credit** so a
reload onto a warm slot is not priced as a cold one. An inference process that
unloads a model keeps the freed weights' pages resident (its RSS does not drop),
and a subsequent preload onto that same idle slot reuses those pages: the measured
net RAM growth of such an in-place swap is a fraction of a cold successor's cost.
Charging the full per-job estimate against system-available RAM ignores this and
defers a swap that would in fact fit, and the deferral's own last resort then
cycles the retaining process, forcing the very cold reload the swap avoided. To
break that defer-cycle-cold-load loop, when the staging target is a reusable
(idle) slot the RAM verdict credits the prediction with a conservative fraction of
the target's retained resident RSS above a fresh child's baseline. The credited
charge is floored (a swap is never priced below a hard minimum that covers the
worst measured in-place growth) and gated on the danger floor below: a credit is
honored only if the credited charge and a transient load-spike headroom still leave
available RAM above the floor, so the accounting never credits a load into an
OOM-adjacent breach. A busy or fresh target retains nothing reusable and earns no
credit, collapsing the check to the ordinary full charge. When even the credited
verdict cannot fit, the reclaim cycle still runs, but it **spares the staging
target** (cycling it would destroy the pages the credit priced against) and cycles
a different allocator-stuck idle slot instead. Cycling is retargeted, not removed:
an idle slot whose RSS climbs past a creep ceiling (above any single resident model
plus its runtime) is cycled regardless of its unload state or resident model, since
that footprint is per-job creep the allocator will not otherwise return and reusing
it would only preserve the leak. Each credited admission is reconciled against
measured truth once the target settles: a target that grew past the charge by a wide
margin logs that the credit was too generous, the signal for retuning the credit
constants against field data.

A **disaggregation-class** job is charged its **UNet-only** component cost on that
same RAM check, for the same reason the VRAM side charges it sampler-only: its
sampler process stages only the UNet, while the text encoders and VAE the whole
checkpoint bundles run in the encode service and the image lane, never in the
sampler. The whole-checkpoint prediction therefore over-counts by those support
weights, and deferring on that inflated figure wrongly holds a UNet stage the host
has room for. The budget instead reads the checkpoint's **component-identity
sidecar** (a small JSON written beside the checkpoint, torch-free, so the
orchestrator never imports hordelib to consult it) for the UNet-ish residual
(`total tensor bytes − embedded VAE − embedded text encoders`) and charges that,
floored so a degenerate residual is never priced near zero and clamped never to
exceed the whole-checkpoint charge. When the residency map shows the checkpoint
already staged on the target the charge is zero (the stage materialises nothing,
the RAM analogue of the resident-weight credit), and a missing sidecar or
unresolved checkpoint path falls back to the unchanged whole-checkpoint charge, so
the optimization is fail-safe. This is a **charging-honesty** correction, not a
residency strategy: it exists to stop the old checkpoint-sized price from deferring
a stage that fits, and it deliberately does **not** assume keeping several UNets
resident at once pays (a UNet reload off the page cache is cheap, and multi-UNet
residency was measured to *slow* sampling on a tight card). The class predicate is
the stable one the VRAM side shares, so a job's RAM and VRAM accounting agree
within a cycle rather than flip-flopping between the whole and component footprint.
A job re-routed back to the monolithic path is no longer disaggregation-class, so
its next admission re-prices whole-checkpoint through the same seam, with no
separate code path to keep in sync. Each UNet-only admission is reconciled like the
reuse credit: measured RSS growth below the component charge is the expected mmap
page-sharing outcome and stays silent, and only growth past it by a wide margin
logs that the residual under-priced the stage.

Separately from the *marginal* fit check above, an **absolute system-RAM danger
floor** guards against the kernel OOM-killer. It is evaluated **every scheduling
tick**, not only when a new model needs preloading: a steady-state worker whose
queued jobs all target already-resident models would otherwise never reach the
check (the preload routine returns early when nothing needs loading) and could
grow its resident set into an OOM with the governor asleep. When measured available
RAM falls below the floor (default: 15% free, `ram_pressure_pause_percent`) the
worker pauses job pops (the self-throttle, auto-resumed on recovery), evicts idle
resident models, and **reduces the resident inference-process count** so each idle
context's pinned weights return to the OS. On a single-GPU host this reduction is
incremental: one idle context is stopped per governance tick, the host is measured
again, and the smallest idle context that can plausibly clear the current RAM
shortfall is preferred before a larger model-holding process. The worker records the
pre-pressure process target and grows the pool back one context at a time once RAM
has headroom, the pop-pause has lapsed, and no over-ceiling process is draining. On
a multi-GPU host the reduction is applied **per card**, leaving at least one context
on every driven card: a worker-wide collapse would let the victim search empty a
whole card of contexts and idle that GPU until something restored it. Each card the
reduction shrank is then grown back to its planned per-card process count once RAM
clears the floor and the pop-pause has lapsed (a card a whole-card residency is
deliberately holding down is left to that residency's own restore).

Idle-shedding cannot help when *every* process is busy, so a single process whose
resident RAM has ballooned past a **per-process ceiling** (`ram_per_process_max_mb`,
default 18 GB) is reclaimed directly while the host is under the floor: an idle
over-ceiling process is recycled immediately (its allocator-retained pages return to
the OS on respawn), and a busy one is **drained** (fed no new work by the preload
target selection) so its in-flight job finishes before it is recycled. The largest
over-ceiling process is acted on first, one per cycle, so a multi-GPU host never
empties every card at once. New drains are *initiated* only under the danger floor, so
a roomy host never recycles needlessly, but an already-placed mark **follows through**
even after the floor clears: the degrade response itself (pausing pops, shedding
footprint) routinely lifts the pressure before the drained process finishes its job,
and the mark holds the popper closed and blocks shed restore until it resolves.
Once the drained process goes idle it is recycled on the recovered host too; a mark
whose process shrank back under the ceiling or exited is simply cleared. This bounds
the per-process balloon that a generous residency policy accumulates (weights the
allocator will not return without a respawn), which is what a shed-idle-only response
cannot reach.

A softer, **pre-floor pop hold** sits above the hard floor: once available RAM is
within the marginal RAM reserve of the danger floor while work is in flight (or a
process is mid-drain) the popper stops accepting new jobs, so a job does not start
its time-to-live clock on a worker too degraded to serve it promptly and then get
aborted by the horde as too slow. In-flight work is unaffected; the hold clears as
soon as RAM recovers, the in-flight work finishes, or the drain resolves. An idle
worker whose steady-state resident footprint merely sits inside the margin is not
held: nothing on an idle host frees RAM on its own, so a hold there could never
clear, and a popped job is served immediately (no time-to-live risk) with the hard
floor still guarding actual overgrowth.

The reductions above are the runtime backstop; the **plan-time process count** is
sized to the hardware up front so the worker rarely has to reach for them. The
resolved per-card plan is `queue_size + ceiling` processes. Two plan-time caps can
lower it, each only ever reducing a card and never below one context per card.

First,
[`cap_card_processes_to_vram_fit`][horde_worker_regen.process_management.process_manager.cap_card_processes_to_vram_fit]
bounds **every** card, single-GPU included, to the inference contexts its VRAM
physically holds: solving `contexts * idle_overhead + working_set <= total -
noise_buffer` for the context count. It charges each planned context the idle
CUDA/runtime baseline plus **one typical working set** (a single SDXL-class model
actively serving), net of the same proportional admission noise buffer runtime
admission keeps. It closes the single-GPU over-configuration gap where one card is
asked to spawn more contexts than it can hold.

Crucially, a very large model (Cascade, Flux, Qwen, Z-Image) does **not** raise this
bound. Two such models never co-sample, and one shares the card with a smaller job only when
the arbiter confirms room at sampler-only prices; otherwise whole-card residency tears down
or pauses sibling contexts just-in-time when one dispatches, so their footprint is paid at
*their* dispatch, not reserved at all times. Charging
the largest offered model here instead would pay flux's cost continuously and delete
the spare contexts a worker needs to preload the next model ahead of the dominant
typical-model traffic, starving the card between model switches. Sizing to one typical
working set keeps those preload-ahead contexts and leaves the just-in-time whole-card
machinery to reclaim for a large model only when one actually runs.

Second, every resident context retains system RAM that no card's VRAM offsets, and the
RAM pool is shared across all cards, so the resolved plan can over-commit it: summed
across a multi-GPU host (a second card doubles VRAM, not RAM), and on a single card
whose plan alone exceeds the pool.
[`cap_card_process_counts`][horde_worker_regen.process_management.process_manager.cap_card_process_counts]
therefore applies to **every** host and lowers each card's spawned-process count so the
worker-wide resident-context count fits system RAM. It is deliberately kept as a
separate, orthogonal cap from the VRAM-fit bound above, because a runtime RAM
over-commit is a fatal OS kill the worker cannot reclaim, whereas VRAM pressure is
recoverable. Both caps use conservative footprint estimates (no model reference or
measurement exists at startup); the measured runtime budget then refines the live count
downward under real pressure. The `horde-benchmark` path provisions an elevated
concurrency ceiling to probe higher parallelism than steady-state operation keeps, so
it is exempt from **both** caps (capping it would forbid the levels it exists to
measure); the runtime governor still enforces real residency during the run.
Post-processing VRAM is split across two budget paths: the lane's fixed CUDA
context is part of the resident-process forecast, while each active
post-processing job's estimated upscale/face-fix peak is entered in the shared
committed-reserve ledger until the result arrives or orphan recovery clears it.
The lane reports VRAM into the same `get_free_vram_mb` view as inference, and an
idle lane can receive the same unload-from-VRAM/RAM commands used for pressure
reclaim (see [Process lanes and job chaining](process_lanes_and_chaining.md)).

On a multi-GPU worker the whole admission decision is scoped to the card a preload
would land on (the slot chosen for it). A device-pinned child reports only its own
card's VRAM, so [`get_free_vram_mb`][horde_worker_regen.process_management.lifecycle.process_map.ProcessMap.get_free_vram_mb]
and the total/live-context counts take a `device_index` and read just that card;
the budget compares the job against *that card's* free VRAM plus its own committed
reserve, eviction reclaims only that card's idle residents, and a whole-card
exclusive residency claims (and later restores) one card's process pool
independently of the others. The residency reduces the live process count to the
largest the card's VRAM proves can co-reside with the heavy model (its weights plus
the activation-inclusive reserve, against the measured per-context cost), not a blanket
collapse to one: on a high-VRAM card a small-fraction heavy model (an fp8 Flux
checkpoint on a 24 GB card) keeps an idle sibling context so the next job pipelines
without a respawn, while on a card with no such room (the same checkpoint on a 16 GB
card) it collapses to sole residency. The whole-card *intent* still governs that the
model never co-*samples* (the concurrency overlap gate), so only the teardown depth is
hardware-relative. The teardown deliberately stops idle siblings even when their model
is still queued *behind* the heavy head: the head owns the card's sampling, so those
queued jobs wait and their models reload once it drains.
The generic scale-down spares any queued-model process, which would otherwise pin the
count above the target and wedge both the initial residency establishment and later
convergence forever; the residency instead tells the scale-down it is a whole-card
collapse so it spares only the head's holder. The holder test is based on the model
being staged or resident on a live process, so a pre-staged head still converges after it finishes loading and returns to
`WAITING_FOR_JOB`. A fresh preload also chooses *which* eligible card to
load onto by the same sticky-then-least-loaded policy dispatch uses: a card already
holding the model first (no duplicate load), then the eligible card running the
  fewest jobs. An exclusive admit is likewise recorded against its planned card once routing knows it, so
  its preload/dispatch hold does not serialize an independent GPU. An admit that has not yet been attributed
  remains worker-wide. The single safety process is moved off-GPU only for a
  residency on the card it is actually pinned to (chosen from current headroom), and only after
  already-pending or active safety checks have drained; this avoids interrupting a
completed job's safety pass and paying a full safety-process restart in the
middle of the pipeline. System RAM stays a single shared pool sized from the
*total* process count across all cards. A
single-GPU worker passes `device_index=None` throughout, so every reading is
worker-wide exactly as before. (The per-context CUDA overhead the residency
forecast assumes is a runtime/architecture constant and stays worker-wide; per-card
overhead probing is a hordelib-side follow-up.)

> Static hordelib estimates remain the floor. The worker raises a checkpoint's resident footprint only from
> an allocator report attributable to one idle resident model after its settle window; it never folds a
> device-wide view into a per-model price. Sampling peaks are keyed separately by baseline, resolution band,
> platform, and execution stage, and measured per job class (batch size, hires fix) within the band. The marginal additional-context cost remains platform-split and comes only
> from its dedicated probe/clean-floor evidence, not by decomposing per-child device views.

While a residency is held, the original forecast remains immutable for diagnostics and its admission
guarantee. The unconditional governance tick re-forecasts the held model and may lower a separate effective
process target when new raise-only allocator evidence or a committed reservation makes the old depth too
roomy. Convergence and dispatch use that stricter target, and the reduction is filed with the verified reclaim
ladder as a `ContextReduction` restore obligation. A later smaller estimate never grows the pool mid-hold;
the residency's normal release restores it. Foreign VRAM growth after the job has dispatched stays outside
this pricing loop: the device-free governor sees the physical fall and owns the verified reclaim response.

To keep measurements fresh, GPU-bearing processes emit an interval-driven memory
report (every `_memory_report_interval`, 5 s) in addition to the event-driven
reports at model load/unload, as a staged child begins waiting on its clearance
lease (clearance prices the job net of that reservation), and ahead of each
inference result (so the dispatch decision the result triggers reads the lane
after hordelib's end-of-run unload),
and a dead process's stale VRAM figure is cleared on
recovery so it cannot be counted as either used or free. That interval report runs
on a dedicated reporter thread, not the main loop: the main loop is blocked for the
entire duration of a GPU operation (a 20-150 s sample), so a main-loop report would
only ever be an idle-boundary snapshot taken after post-job cleanup, with the
multi-GB mid-job working set systematically invisible. The thread reads only
allocator/`mem_get_info` statistics (safe cross-thread once the device context is
initialised) and never touches compute state; it withholds the VRAM read until the
main thread has initialised the device, so it never triggers a device init off the
main thread. Each report includes the wall-clock instant it was sampled, and the
attribution reconciler treats a contributor whose report has aged past a staleness
bound (3x the report interval) as an UNKNOWN, incomparable tenant: it skips the
drift computation for that card rather than raising a false alarm or a false
all-clear against a ledger it can no longer trust.

A committed figure can also detach from device truth while its reports stay perfectly
fresh. The ledger sums each lane's `torch.cuda.memory_reserved()`, which counts an
unloaded model's cached-but-unreturned blocks and reservations the WDDM driver has
already spilled to host RAM, so a card that is physically near-empty can still carry a
multi-GB committed sum long after its models left VRAM. The staleness guard does not
catch this (the reports are current), so the physical-overcommit check reconciles
against device truth before it acts. Because the worker cannot hold more device VRAM
than the card reports used, a committed sum that exceeds the parent-side NVML
device-used reading by more than a tolerance is a **phantom**: an accounting figure no
eviction can reduce (there is nothing resident to evict). The worker treats that as a
calibration event, not a reason to go quiet. Rather than unloading a model that is not
there and latching suppressed on a figure that can never fall (which would defer every
admission forever), it asks each idle lane to release its allocator cache and re-report,
driving committed back to device reality; the unload path fires only for a *corroborated*
over-commit the device-used reading also shows. The unload path itself now emits a fresh
memory report the moment it empties its cache, so a real eviction's release lands in the
ledger at once rather than at the next interval report. The invariant is that committed,
as admission sees it, tracks NVML device-level truth within a stated tolerance; when the
two diverge persistently the worker recalibrates or escalates and never wedges admission
on its own bookkeeping.

### The achievable ceiling: a model that can never fit this card

A fresh preload that does not fit the current device-free reading normally **defers** and drives reclaim:
the arbiter evicts idle residents and the head re-asks once the room frees. But some demands cannot be
served however much the worker reclaims, and deferring them forever is a wedge, not patience. The arbiter
separates the two with an **achievable ceiling**: the most VRAM this card could *ever* offer one load, which
is the card total minus the admission noise buffer minus the **sustained foreign floor** (the VRAM the
OS/desktop/other applications hold, which no eviction of the worker's own residents can reclaim). The foreign
floor is measured outside the arbiter, once per control tick, as `total - device-free - worker-committed`
(the device VRAM used that the worker's own committed footprint does not explain), then smoothed into the
minimum over a trailing two-minute window. Taking the minimum makes a transient spike (a game or browser
briefly allocating) unable to raise the floor and so unable to wrongly condemn a servable model, while the
window warm-up withholds any floor until a full window is observed, so the pre-foreign behaviour is preserved
at cold start.

When a candidate exceeds the achievable ceiling it cannot fit even an emptied card *at the card's current
foreign usage*. Two things soften that before it becomes terminal. A candidate clearing the ceiling by less
than the attempt allowance (10% of the ceiling, capped at 1024 MB) is more likely a conservative prediction
than a genuine misfit, so it earns one real measured load instead. And that load is judged only from a card
that has actually converged: while the worker still holds anything reclaimable, such a head **defers** and the
reclaim is routed, because a card mid-teardown has not yet shown what it can offer. Denying there would make
servability depend on the pool's shape rather than on the card, faulting a head that the same card serves once
its idle contexts have exited.

Past that allowance, or once the card has converged and the demand still does not fit, the verdict is terminal.
For the true head of queue with no other card that could seat it (a single-device worker, or
every other card equally impossible), the arbiter's verdict is a terminal **DENY**, not a defer: the
scheduler faults the head so the horde reissues it to a worker that can serve it now (a job is time-bound, so
faulting it while it cannot fit is correct), and places the model on a **conditional ceiling hold** so pop
advertising and dispatch stop offering it while the ceiling holds. The fault is classified as a
scheduling-recovery action, so it is excluded from the consecutive-failure pop pause: it is a card-fit
verdict the scheduling path owns, not a generation failure. Because the head is resolved rather than parked,
head protection releases and the queued siblings dispatch on the next cycles. Deferring instead would tear
down every resident to make room the model still cannot use, idle the card, and wedge the whole queue behind
a head no reclaim can admit and no reroute can rescue. On a multi-GPU worker where another card could seat
the demand, the ordinary reroute path still applies.

The hold is **conditional and self-lifting**, not a session-permanent quarantine, because the shortfall is a
property of the box's *current* foreign usage rather than of the model: the same card that cannot fit a Flux
fp8 checkpoint under a heavy desktop can fit it once the desktop's VRAM is released. The hold records the
candidate demand it was taken under and is re-evaluated against the card's *current* achievable ceiling on
every pop/dispatch check: it lifts automatically, with no operator action, once the candidate fits the
current ceiling with a small hysteresis margin (256 MB, so a ceiling hovering at the demand does not flap the
hold on and off). Reads project that fit without changing the stored hold.
`_control_loop_tick` calls `JobTracker.release_recovered_ceiling_holds` even when intake pauses.
A recovery seen only between ticks leaves the stored hold intact if capacity falls again.
When the foreign floor recedes (the operator closes other GPU apps, or safety is demoted
off-GPU), the sustained floor falls as its high samples age out of the trailing window, the ceiling rises,
and the model becomes advertisable again; a later shortfall re-arms the hold and re-warns (edge-triggered on
each arm). The operator warning names the arithmetic (the model's demand, the card's current achievable
ceiling, and the foreign VRAM held by other processes) and the remedy (free the other-process VRAM, or remove
the model from this worker's config).

One honest limitation: the verdict prices the model's *predicted* candidate footprint, so a model whose
prediction over-prices its true footprint can be held even though a real load would have fit. A
measured-attempt escape hatch (letting a bounded real attempt correct an over-priced prediction) is future
work; today the hold rests on the same estimate arithmetic the rest of admission uses.

### Per-context overhead and the effective idle floor

The job-burden prediction above is *per job*. Sizing residency across several processes that share one
card needs a second, *per-process* quantity: how much VRAM each inference context costs **on top of** its
model weights. The scheduler holds two figures: the **first-context** cost, which sizes the free VRAM under
sole residency, and the **marginal** cost of each additional co-resident context. Charging too much per
context would phantom away most of the card and force needless teardowns. Ignoring the marginal entirely
would over-promise reclaimable VRAM. The scheduler needs both figures to forecast what is actually free
once idle models are evicted.

It derives them from two measurements, preferring hard data and erring conservative:

- **The startup accelerator probe** (`utils/accelerator_probe.py`) runs in a subprocess before any child
  starts and takes three device-wide NVML readings per card: before any context, after creating its own
  context, and after starting a second process that holds a context on the same card. The first-context
  figure is the second reading less the first. The marginal is the third less the second. Both are the cost
  of one context, and a clean launch reads them within a few tens of MB of each other on every card sampled.
  Because the readings are device-wide, another program that allocates on the card between two of them is
  counted in the figure that spans that window, and the figures are held for the whole session. The probe
  therefore compares the two per card. When they differ by more than a quarter of the smaller figure (at
  least 64 MB), it runs again, up to three runs in all, and the card takes the first run whose figures agree.
  When no run agrees, the card takes the run with the median first-context figure, and a WARNING lists every
  run's readings. Another program can move a reading either way. An allocation inflates it, and a release
  deflates it down to a clamp at 0. Work that does not fit is admitted when the figure is too low. The median
  therefore drops a single low run, and an even count resolves to the larger figure. A figure clamped to 0 is
  passed over while another reading exists. A card without a baseline reading
  or a measured marginal is not checked. The startup log has one `Accelerator N context cost` line per card
  (see [Logs](../reference/logs.md)). The marginal is available from the first scheduling tick, so it also
  covers the startup window where sibling processes have not yet reached idle. `vram_per_process_overhead_mb`
  (config) can override the first-context figure when an operator knows their card.
- **The idle floor** is derived from the worker's bare-context total observed when every inference process
  is up, idle, and holding no model. The reading is supplied by the parent's attribution tick as truthful
  NVML device-used **minus the reconciled shared baseline minus every GPU tenant's byte-exact allocator
  reservation**, so what remains is only the contexts themselves, counted across every GPU tenant (safety
  and the lanes included), never the device baseline or resident weights. Decomposing a per-child VRAM view
  instead would fold the baseline and one tenant's weights into the "cost of one extra context" and multiply
  that fiction across the process count (on Windows the per-child `mem_get_info` view is a per-process
  artefact, which is exactly how a 16 GB card was once priced into a 15.9 GB committed ledger while holding
  5.2 GB). A real inference context can still retain runtime VRAM the torch allocator cannot see (emptying
  the cache does not return it); that retention survives the reservation subtraction and legitimately
  refines the probe upward. The scheduler takes the **max** of the probe and the idle-floor derivation, so
  it never believes in headroom the device will not give back.

Both figures are held **per card** as well as worker-wide. The probe measures each device in turn (its own
first context on that device, then a sibling context pinned to it through hordelib's device mask), and the
idle-floor readings already arrive scoped to one card, so a heterogeneous host prices each card from its own
measurements instead of applying one card's context cost to all of them. Card-scoped consumers (the
streaming forecast, the co-residency depth, the arbiter's per-card device snapshot, the whole-card retention
grant, the post-processing co-residency gate) pass the card they are reasoning about. A card the probe could
not measure, an older probe payload with no per-device figures, and every caller with no card in hand all
read the worker-wide reduction, which is the **maximum** across the cards: the conservative direction for an
overhead charge, and exactly what the model returned before the figures were separated.

The risk in that `max` is a *transient* spike: a clean all-idle reading taken before a freed runtime
allocation actually returned reads high and, kept as the worst-ever floor, would pin an inflated per-context
cost for the whole session and route ordinary models into needless teardowns. The floor is therefore kept
honest by **invalidation**: any later bare-context reading below the latched floor (with at least as many
tenants live) proves the device runs below that level, so the retained VRAM was reclaimable and the floor is
lowered to the demonstrated reading. A *sustained* retention is never contradicted and stands; a transient
spike is corrected down toward the minimum the device has actually shown. (Resident weights are netted out
via the byte-exact reservations, so a reading with models loaded only makes the correction conservative and
the invalidation does not need the clean all-idle precondition the capture does.)

The streaming-forecast log reports the chosen marginal alongside its inputs (`marginal/ctx=…MB(src=…,
probe=…,idle_floor=…)`), so a bundle shows which signal won and the value the (corrected) idle floor settled
on.

These feed two decisions. The streaming forecast uses them to size `free_after_model_evict` (the VRAM
achievable once idle resident models are gone) without multiplying the one-time cost by the process count.
And when an over-commit is due to retained per-context cache rather than resident model *weights*, the
scheduler computes the largest live-context count that still fits the job's peak plus reserve
(`_max_coresident_for_peak_mb`, sized from the *same* burden peak the admission verdict rejects on) and
**reduces live contexts** (stops idle sibling processes) to that depth, instead of evicting every resident
model and forcing a full reload storm. This is the structural remedy for the `threads > 1` co-residence
thrash: it fires exactly when the admission verdict would otherwise reject the head every tick and route
it into an evict-all admit.

The same arithmetic guards the preload- and dispatch-time starvation escapes. Finding an idle sibling is not
enough to claim whole-card residency: the computed maximum must be lower than the number of live inference
processes. If the target is equal to or above the live pool, inference-context pruning cannot relieve the
measured shortfall, so neither path marks the job exclusive or cycles service lanes through the residency
machinery. The reduction actuator checks the target against the current live count again before any side
effects, preserving idempotence when a command becomes stale after an earlier tick already shrank the pool.
The streaming forecast's own reduction branch is held to the same rule, with one addition: it is refused only
when the shortfall is *also* within the charges an inference teardown cannot reclaim (safety's footprint, the
service lanes' contexts, the disaggregated image lane's decode spike). That keeps a genuine context
over-commit on a card carrying none of those charges on the residency path, while a deficit made of them
takes ordinary admission, since the teardown would only delete the charges the deficit was made of.

Both of those teardown paths (the streaming forecast's `needs_process_count_reduction` and the
verdict-driven context reduction) are gated on the demand being **trustworthy** before the worker engages
the disruptive whole-card machinery (reserve the device, move safety off-GPU, hold through a cooldown). A
teardown is trusted when the model is genuinely **card-demanding**; its weights-plus-floor occupy a
meaningful fraction of total VRAM, or
its baseline wants the whole card on intent **or** when the per-additional-context cost was actually
*measured* (a probe delta or a clean idle floor), so the contention it rests on is real. When neither holds,
a model whose weights are a small fraction of the card on a host that could not measure the marginal. The
per-context overhead is the conservative first-context fallback, which over-counts contexts and can manufacture
a teardown demand a model that physically co-resides never needs. The scheduler **declines** the reservation
there and serves the model by ordinary eviction (whose terminal admit still gates on real free VRAM), logging
why. This keeps a small-weight model on a large card (an SDXL checkpoint on a 24 GB device, say) co-resident
rather than reserving the card for it; on a smaller card the same checkpoint *is* card-demanding, so a teardown
there remains available. It is the difference between a teardown justified by measured contention and one
conjured by an unmeasured over-count.

### The head-priority dispatch barrier

The RAM branch's only escape from an indefinite defer is the best-effort admit, and it is gated on *no live
job holding memory anywhere on the card*. That gate is exactly right for a genuinely over-committed host, but
it leaves a gap: a head-of-queue preload whose system-RAM verdict keeps failing while a **sibling job is in
progress** can never reach the escape on its own. Reclaim frees nothing (the idle residents are gone, or are
other queued jobs' models), a sibling holds the memory the head needs, and the head defers every cycle. The
head-starvation clock cannot see this either. It is forced to zero while every card the head may use has a job
in progress, so without help the head waits until the horde faults its job.

The **head-priority dispatch barrier** resolves it without blind over-admission. When a head-of-queue preload
has been continuously RAM-deferred behind live work past `_HEAD_RAM_DEFER_BARRIER_SECONDS` (60s) with reclaim
freeing nothing, the scheduler latches a barrier: `start_inference` withholds new dispatch to every slot but
the head's own, so the running siblings drain rather than being immediately refilled with fresh work. As each
sibling finishes and none is dispatched to replace it, the card empties; when the last one completes the
existing no-live-consumer best-effort admit seats the head. The barrier changes only *what may start*, never
what is already sampling: in-flight work is left alone to finish.

The barrier is edge-triggered and its continuous-defer clock starts at the head's first such defer, restarting
on reclaim progress or a change of head (only a head that keeps deferring with nothing freed is starving). It
releases the moment the head is admitted, dispatched, faulted, or departs the queue front, so it can never
outlive its head. It is suppressed while a deliberate RAM-reclaim process cycle is still inside its bounded
grace (`ram_reclaim_cycle_grace_active`), so an actively-resolving defer is never mistaken for starvation. And
it is hard-capped: barring dispatch normally drains the siblings well inside the window, but if one never
completes the barrier would otherwise hold forever, so a barrier that has held past
`_HEAD_RAM_DEFER_BARRIER_CAP_SECONDS` (180s, three times the engage bound) without admitting the head declines
it, faulting the head for reissue through the existing retryable, resource-classed fault machinery (no model
quarantine or ceiling hold, since the block is transient host-RAM pressure, not an unroutable model). Failing
fast beats leaving the head to rot. Engage, release, and hard-cap decline each emit a distinct log line and a
ledger event. This composes with the safety-recovery hold and the VRAM/RAM budget: a job admitted must clear
every gate, and the barrier gates *dispatch* while those gate *admission*, so the two never contend for the
same decision.

### Large-model pop limiters

Whole-card residency is disruptive even when correctly sized: a queue that *alternates* distinct very-large
models (Flux → Z-Image → Flux → Flux → Z-Image) makes every switch tear the pool down and stream a fresh
multi-GB checkpoint from disk, so the worker spends most of its time loading rather than generating. Two
optional limiters act at the only point the worker controls what work it takes: the set of models it
*offers* in the horde pop request. Because they shape the offer, no job is ever popped and then dropped
(dropping is what trips the horde's "too many drops" maintenance). Both classify "very large" from the same
`EXTRA_LARGE` tier the residency machinery uses
([`is_extra_large_model`][horde_worker_regen.process_management.models.model_sizing.is_extra_large_model]:
the Flux/Cascade/Qwen/Z-Image baselines and the named VRAM-heavy checkpoints), so the set they throttle is
exactly the set that would claim the card.

- **The switch throttle** (`large_model_switch_min_seconds`): once a very-large model is loaded or queued,
  a *different* very-large model is withheld from the offer until that many seconds have elapsed since the
  last distinct large model was introduced. Jobs for the large model already in play stay offerable; only
  churning to a new one is throttled.
- **The re-entry cooldown** (`large_model_reentry_cooldown_seconds`): once the whole-card residency lease is
  up *and* no very-large model remains loaded or queued, *any* very-large model is withheld for the
  cooldown, so the worker does ordinary work for a beat instead of immediately re-thrashing. `-1` inherits
  `whole_card_residency_cooldown_seconds` (the lease it complements); `0` disables it. A rung-1 run counts as
  a held lease, so the cooldown opens between runs as it does between teardowns. A restore does not unload the
  resident model. On a single-card host the copy left on a lane by a released teardown residency does not
  count as loaded, because a job for that model would tear the card down again. The cooldown opens at that
  release and paces the model's return. A model that can serve a job in place, such as a rung-1 run's model,
  stays in play while it is loaded (see [Resource governance](resource_governance.md)).

- **The paced return** (`whole_card_low_earning_return_seconds`, default 180): a model whose whole-card pop
  claim is withheld, because it earns below the rest of its card, leaves the offer. It keys on the withheld
  claim, not on the size tier. Its jobs already taken finish. It stays out while the claim is withheld and then
  until the interval has passed since its last job finished. An answered pop that came back with no job for an
  offer that left it out returns it early, until a job for another model is popped. See
  [The whole-card pop claim](#the-whole-card-pop-claim) for why.

All three yield to an idle escape: when the worker holds no local work at all (an empty queue, nothing in
flight), nothing is withheld, so a limiter never leaves the worker idle when the only work it could take is
a large model. The timing state lives in a pure, worker-wide
[`LargeModelPopGovernor`][horde_worker_regen.process_management.jobs.large_model_pop_governor.LargeModelPopGovernor].
The switch throttle is off by default. The re-entry cooldown is on by default, since its `-1` inherits the
residency cooldown (45 s unless changed). Both are independent of `whole_card_exclusive_residency`. The paced
return runs whatever the two durations are, and only on a host with one card, since only that host has a claim.

### The whole-card pop claim

The limiters above shape which very-large models the worker will *take on*. Once one of them is actually
holding the card, the offer stops being a preference at all: while a whole-card residency stands, the
advertised model set is exactly the resident model, and every other model leaves the offer. The worker has
already paid for that residency (idle sibling contexts stopped, safety cycled off the card, several gigabytes
of weights loaded), and each foreign job accepted while it stands forces those weights to page back to host
RAM or be re-read from disk, so continuing to advertise the rest of the pool is the worker manufacturing its
own contention.

Unlike the other narrowings, this one is unfloored: if an earlier offer stage has already withheld the
resident model, the claimed offer is empty this cycle, so the pop is withheld and the cycle ends at the `whole_card_pop_claim` gate. Advertising the rest of the pool instead would bring the card the work that the claim is there to keep away. Many stages can withhold it, the VRAM-pressure narrowing and the model
pool's lanes among them (the full list is under
[Pop intake](../reference/responsibility-map-runs-and-residency.md#pop-intake)). A withheld pop is not sent, so
it does not count toward the empty-pop release, and a claim whose offer is emptied on every cycle withholds
every pop until its maximum hold, a terminal fault or the residency's release.

A rung-1 run claims the offer the same way. A model no other offered model can sample beside gains nothing
from a teardown, but each foreign job accepted beside it still costs its weights, so the run's grant
(see [The VRAM arbiter](vram_arbiter.md#the-four-layers)) narrows the offer to the model once its first job
reaches its first step, and the worker keeps earning on the loaded weights instead of swapping to another large
model and back. The claim does not engage at the dispatch commit, since it would then narrow intake for the
whole load and for a load that never lands. The run lasts while its jobs keep arriving and no head for another
model has waited past the anti-starvation bound. It ends once its own work has drained and the cooldown has
passed, a head for another model waits, or the claim has ended. It also ends with its own work still queued once
a different-model head ages past the anti-starvation bound (`InferenceScheduler._restore_siblings_after_whole_card`),
and when a teardown residency for another model takes the card (`_end_run_superseded_by`).

The claim is bounded by `whole_card_residency_max_hold_seconds` and released early when a run of pops comes
back with no work for the resident model, or when a job for the claimed model faults terminally (the
process manager's terminal-fault observer calls `InferenceScheduler.note_terminal_job_fault`), since a
narrowed offer would feed the card more of the failing work. It is skipped entirely on a host driving more
than one card. Those ends, and why each is shaped the way it is, are in
[Resource governance](resource_governance.md).

A claim changes what the worker *asks* for rather than what it does with what arrives, so it leaves no trace
in the job stream: a stretch where one model served everything looks the same whether that was the demand or
the claim. Three surfaces close that gap. The scheduler states each engage and release once, the release
naming which of the ends fired. The residency status snapshot includes the standing claim (its model and the
time left on the maximum hold) and, for a short window after a release, which end fired, so the Overview's
residency panel and hero banner explain both the narrowed offer and its widening back out. And `horde-log`
pairs the edges into episodes: an informational
[`detect_whole_card_pop_claim_episodes`][horde_worker_regen.analysis.detectors.detect_whole_card_pop_claim_episodes]
rollup of how long each claim held and how it ended, plus a warning-grade
[`detect_whole_card_pop_claim_monopoly`][horde_worker_regen.analysis.detectors.detect_whole_card_pop_claim_monopoly]
when claims repeatedly have to be ended by the maximum hold while another model's head sits parked, which is
a mixed queue being squeezed rather than a burst that ran its course.

A claim holds the whole offer to one model, so whether it pays depends on what that model earns per card second
against the rest of the card's work. The engage line states both figures from the
[card-time attribution](duty-cycle.md#card-time-attribution-which-model-each-card-second-went-to), the claimed
model's job count and a verdict. The verdict is unmeasured until 20 of the model's jobs are counted on the card
and both rates have readings from two 15-minute buckets. Each rate has a 95% band whose width follows the
number of buckets behind it. The band is 12.7 standard errors at two buckets, 3.2 at four, 2.4 at eight and
close to 2 from thirty. A wide gap is therefore ruled after a few buckets, and a narrow one only after many.
The claim earns below the rest when the two bands do not overlap and the model's band is the lower one.
Otherwise it pays, which means only that the model is not shown to earn below the rest. A model near the
rest is not ruled below on noise. The residency status and every stats sample report the same verdict beside the
standing claim (see [Stats export](../reference/stats.md#standing-pop-claim-on-stats_sample)).

A model that earns below the rest does not get the claim under the default `whole_card_claim_policy`
(`when_it_pays`). The grant still holds the card for the model, and the worker asks the horde for the other
models while it does. A foreign job can then arrive while the model holds the card, and it waits until the
model's jobs drain or the model's weights leave the card for it. If the model stayed in the offer, its own jobs
would keep arriving, keep the grant held and pass the queued foreign jobs. So the large-model governor's paced
return takes the model out of the offer as soon as its claim is withheld. Its jobs in hand finish, and it is
asked for again `whole_card_low_earning_return_seconds` after the last one finishes. It returns sooner when the
horde answers an offer without it with no job, or when the worker has no work. An unmeasured model keeps the claim, so a
model's first readings are taken with the card held for it. Setting the policy to `always` keeps every claim.
Listing a model in `whole_card_claim_always_models` keeps its claim alone. A model pinned to a seat of the enabled
model pool, and a model the card fits only at a reduced size, keep it too. The second is offered on its own
reduced-size pop, one in several, so without the claim its jobs rarely arrive while it holds the card. The
scheduler reads the claim at one point (`InferenceScheduler._standing_pop_claim`), so the offer, the resident
bypass and the retention of a run's copy drop a withheld claim together. The worker logs the decision once per
model, and the Overview's residency panel names the model the card is not held for and why. The paced return
logs when the model leaves the offer and when it returns, with the cause, and the residency panel shows the paced
model with the time left.

### Governor observability

These limiters, whole-card residency, and the other conditions that hold back or reshape pops (post-inference
backpressure, post-processing offer shaping, the unservable-model holdback, the consecutive-failure and
self-throttle pauses, pop error-backoff, the LoRA pop backoff, the megapixelstep wait, model stickiness) are
all *governors*. They funnel
into one
[`PopGovernorRegistry`][horde_worker_regen.process_management.scheduling.pop_governor_registry.PopGovernorRegistry],
fed once per control-loop tick, which tracks each governor's current *spell* (when it engaged, why, how much
longer it is expected to last) and its session totals (how many times it engaged and how long in aggregate).
This makes every governor visible the same way:

- **Logs.** The registry emits a grep-friendly `Pop governor ENTER: <name> (<reason>); expected ~<N>s` at each
  spell start and `Pop governor EXIT: <name> after <N>s (<count>x, <N>s total)` at each end, independent of
  whether a TUI is attached, so the boundaries are always in `bridge.log`.
- **TUI.** The Overview shows a *Pop governors* strip naming whatever is engaged with a live countdown; the
  Stats tab shows a per-governor table (engagements, total time, % of session).
- **Tooling.** `horde-log` ingests the ENTER/EXIT lines and a
  [`detect_pop_governor_dominance`][horde_worker_regen.analysis.detectors.detect_pop_governor_dominance] finding
  flags a governor that consumed a large share of the session; `horde-duty-report` attributes per-epoch
  engaged time to each governor alongside the duty-band shortfall, so idle/non-pop time has a named cause.

The grep-friendly boundary format is the contract between the worker and the log/duty tooling; the regexes live
in [`governor_signatures`][horde_worker_regen.analysis.governor_signatures].

### Self-throttle pause ownership

The `self_throttle_pause` governor is a single shared pop-pause deadline
([`WorkerState.self_throttle_paused`][horde_worker_regen.process_management.config.worker_state.WorkerState] with
`self_throttle_paused_until`), but four independent backstops arm it: the resource/OOM-fault self-maintenance
throttle, the [terminal-fault-rate breaker](resilience_and_recovery.md#the-terminal-fault-rate-breaker), the
host-RAM-pressure governor, and the safety soft-pause. The two fault backstops share the
`PopPauseOwner.FAULT_THROTTLE` label and are told apart by the pause reason they carry. There is one
effective deadline, and
whichever site sets the later one holds the pause; no site shortens a deadline it does not own, so a short
RAM-pressure reading arriving under a longer fault throttle leaves the fault throttle's deadline (and its
attribution) standing. The subsystem that set the standing deadline is recorded as the pause's
[`PopPauseOwner`][horde_worker_regen.process_management.config.worker_state.PopPauseOwner] alongside a truthful,
owner-specific reason (the RAM-pressure reason includes the measured free and floor MB it acted on). That owner
and reason are what the governor reading reports, what the resume log line names when the pause lapses, and what
the action ledger records: an arm event ([`POP_PAUSE_ARMED`][horde_worker_regen.process_management.ipc.action_ledger.LedgerEventType])
carrying the owner, duration, and numeric context, and a matching `POP_PAUSE_LAPSED` when it clears. An
overlapping arm that supersedes a different owner's still-standing pause names the transition it made.

## Alchemy backpressure

When `alchemist: true`,
[`AlchemyCoordinator`][horde_worker_regen.process_management.jobs.alchemy_popper.AlchemyCoordinator] runs
its own pop loop (≈ every 1 s, popping at most every 4 s) independent of the image pop gauntlet.
Because alchemy
shares the inference and safety processes with image work, it has its own gating
so it never starves image jobs:

- **In-flight cap**: at most `alchemy_max_concurrency` forms may be dispatched
  and awaiting a result at once.
- **Spare-lane gate**: in concurrent mode (`alchemy_allow_concurrent: true`), a
  graph form pops only when an inference lane is idle beyond what the undispatched
  image queue needs. Image jobs always win contention for a process.
- **VRAM-headroom gate**: a form pops only when some card's *effective* free VRAM exceeds
  `alchemy_vram_headroom_mb`, where effective free is that card's measured free
  VRAM minus what the shared
  [`CommittedReserveLedger`][horde_worker_regen.process_management.resources.resource_budget.CommittedReserveLedger]
  charges against it from in-flight image and alchemy work. Image generation
  reads the same combined figure, so the two flows cannot independently admit against
  the same free VRAM. An `AlchemyHeadroomEstimator` tracks the rolling median VRAM cost
  of recent forms and raises the requirement toward it; free VRAM is read from the
  worker's per-process memory reports. With no VRAM telemetry yet (cold start /
  CPU-only), it falls back to backfill.
    - **Per card on a multi-GPU host**: every alchemy-capable process is pinned to one card, so
      each candidate card is judged on its own free reading and one starved card cannot withhold
      alchemy from the rest. Dispatch then places the form on the card that admitted it. The ledger
      itself is worker-wide, so another flow's commitment is charged against every card, while an
      alchemy form's own hold is charged only to the card it was dispatched to. The estimator keeps a
      baseline and low-water mark per card, so an observed cost is attributed to the card the form ran
      on. On a single-card worker this is the same judgement as the worker-wide one.
- **RAM-headroom gate**: because graph forms keep weights resident in system RAM, a
  form also pops only when effective available RAM clears `alchemy_ram_headroom_mb`,
  keeping alchemy from pushing a memory-resident worker into paging. When RAM cannot
  be read, this gate does not apply.
- **Backfill fallback**: with `alchemy_allow_concurrent: false`, all of the above
  collapses to the legacy rule: pop only when the image queue is fully drained.

Each in-flight form's shared-ledger reserve is charged by what it actually allocates:
a graph form reserves the predicted VRAM cost (and an `alchemy_ram_headroom_mb` RAM
hold for its resident weights), while a CLIP form runs on
the safety process's already-resident model and reserves nothing, so it never holds image
generation back. The reserve is reconciled to the in-flight set each cycle. A form whose
process dies hard before reporting a result (so no faulted result is ever sent) is detected
by the lost-form reaper (its owning process launch is no longer active) and dropped, so its
reserve is released rather than leaking and starving image generation.

Periods where only alchemy forms are in flight do **not** count as "idle" for the
no-jobs-available accounting (`WorkerState.alchemy_forms_in_flight` gates it).

## The LoRA cache and its disk floor

When `allow_lora: true`, the worker downloads CivitAI LoRAs on demand into a size-bounded local
cache (hordelib's `LoraModelManager`). Two independent bounds keep that cache from filling the disk:

- **Byte budget** (`max_lora_cache_size`, in GB): the primary bound. Ad-hoc LoRAs beyond it are
  evicted least-recently-used. This is the figure you tune for steady-state cache size. (Internally
  it reaches the manager as the megabyte env var `AIWORKER_LORA_CACHE_SIZE`.)
- **Free-space floor** (`min_lora_disk_free_gb`, default 1 GB): a safety net for when the byte budget
  is not enough on its own, e.g. a cache volume shared with other data, or weights larger than
  expected. Below the floor, every weight write risks an `ENOSPC` that can take co-located worker
  data down with it, so the worker treats the floor as a hard constraint.

The floor is enforced in two places, split across the processes that can act on it:

- **In the inference process** (which owns the live LoRA manager),
  [`constrain_lora_cache_to_disk`][horde_worker_regen.process_management.models.lora_disk_guard.constrain_lora_cache_to_disk]
  runs before each LoRA-bearing job: it shrinks the effective ad-hoc budget to fit free space and
  evicts least-recently-used ad-hoc LoRAs until the floor is clear, *making room for the job's
  LoRAs*. It relies only on measured free space and LRU eviction, so it self-limits correctly even
  if the byte-budget arithmetic is off.
- **In the main process** (which has no LoRA manager),
  [`is_lora_disk_exhausted`][horde_worker_regen.process_management.models.lora_disk_guard.is_lora_disk_exhausted]
  decides whether to stop advertising LoRA support at all. Crucially, it suppresses LoRAs **only**
  when evicting every ad-hoc LoRA (read from the persisted `lora.json`) still would not clear the
  floor, so a *recoverable* shortfall is left to the inference-side eviction rather than latching the
  worker out of LoRA work. When the shortfall is structural (non-LoRA data filling the disk), it sets
  `WorkerState.lora_disk_exhausted`, which folds into `effective_allow_lora` so new pops stop
  advertising LoRA support, and the TUI's health panel raises a prominent "LoRA disabled: disk full"
  alert. Both clear automatically once free space recovers above the floor.

This division means a tight-but-recoverable disk quietly trims the cache and keeps serving LoRAs,
while a genuinely full disk stops the worker accepting LoRA jobs it could not fulfil, instead of
crashing on a failed write.

## LoRA download stalls: backoff, cap, and deadline

A full disk is not the only way LoRA work goes wrong. The ad-hoc download source itself can be slow or
flaky (CivitAI `ReadTimeout`s, an over-loaded mirror). Because every auxiliary file is fetched by the
dedicated download process at pop time, a choking download never occupies a sampling lane: the affected
job simply stays pending and invisible to dispatch (it holds no lane and no VRAM reservation) while
non-LoRA and already-prepared work keeps flowing through ordinary admission. Three mechanisms bound the
damage a bad download path can do to the jobs that depend on it:

- **Per-job prefetch deadline**: the prefetch coordinator arms a deadline derived from the configured
  download timeout when it requests a job's files, checked in the periodic scheduling scan. It bounds how
  long a job waits, not the job's fate: a job whose outstanding references have no in-flight download by
  the deadline (a starved lane, a cooling reference, a dead downloader) is served without them rather than
  waiting forever, since the inference child fetches the file itself and the prefetch lane's own
  unavailability must not manufacture a fault. Only a stalled in-flight transfer is faulted at the
  deadline, and the download process bounds each individual fetch as well. The deadline is a backstop, not
  the primary detector, so an expiry that finds the job's file still in flight defers the fault by one
  download-timeout budget rather than faulting a slow-but-alive transfer. Deferral is bounded at two extra
  budgets (three total), and short-circuits sooner once the download reports byte progress that stops
  advancing between expiries, so a genuinely wedged transfer still faults on time.
- **Escalating pop backoff**
  ([`AuxDownloadBackoff`][horde_worker_regen.process_management.models.aux_download_backoff.AuxDownloadBackoff]):
  a failed prefetch download (or a stalled in-flight transfer faulted at its deadline) registers a
  *strike* on that file's per-class backoff, once per failed download rather than once per waiting job, and
  only while at least
  one requesting job is still pending, so a shared failure or a late result does not compound into several
  strikes. The LoRA class backoff also gates advertising: while its window is active the popper stops
  advertising LoRA support (folded into `_lora_disk_permits` alongside the disk guard), so the worker stops
  feeding jobs into a failing download path. The textual-inversion class backoff has no advertising flag to
  withhold (the pop request carries no textual-inversion analogue to `allow_lora`), so it influences fault
  classification only. Each window starts at 60 s and doubles per consecutive strike up to 30 min, then
  resets after a trouble-free stretch - a brief blip pauses briefly, a sustained outage for a long time.
- **Concurrent-LoRA cap** (`JobPopper._lora_queue_cap_reached`): independent of any stall, the popper
  withholds LoRA support once the local queue reaches
  `min(2, max(1, inference_processes - 1))` LoRA jobs. The process-relative term preserves at least one
  slot's worth of room for a non-LoRA job on small pools, while the absolute ceiling prevents wide pools
  from accumulating a long serialized auxiliary-download backlog behind one slow source.

Fault retryability follows the backoff state: a lone transient failure (no active incident) keeps its
retry and the reconcile sweep re-arms a fresh prefetch, while a failure during an active outage is
dropped (handed back to the horde) rather than requeued straight back into the same failing download.

Together these turn an all-LoRA queue facing a flaky source into a graceful degradation: LoRA intake
pauses and escalates, the affected jobs are served without the unfetchable file (or, for a genuinely
stalled transfer, fault at a bounded deadline), and the sampling lanes never see any of it - the GPU keeps
working the whole time.

Two named soak mixes exercise this behaviour under sustained load. The **`lora_storm`** mix is the
adversarial download-pressure probe: roughly two thirds of its pops carry LoRAs, cycling a broad pool of
distinct references so first-time resolutions keep flowing while a small repeated pool interleaves cache
hits, proving the dedicated download process (not the sampling lanes) absorbs the fetch cost and that plain
jobs keep clearing the gate. The **`production_replay`** mix is the cadence-faithful acceptance probe: its
template weights reproduce the shape of a real pop stream measured over thousands of pops (SDXL-family
dominant with a small SD1.5 and a rare Flux minority, batch sizes and job magnitudes matching the observed
distribution, LoRAs on a realistic minority of pops rather than the storm's majority, post-processing on
about a third), so a worker is soaked under the traffic it will actually meet rather than a worst case. The
storm answers "does the download path degrade gracefully under a flood"; the replay answers "does the
configuration hold up under production's real mix".

Both mixes draw each job at random by template weight, from a fixed seed, among the templates accepted by the
pop request. A template is left out of that draw when the worker does not offer its model or withholds its size
or feature. The same seed therefore gives the same jobs only while the worker's offers match. A setting that
changes the worker's offer also changes the traffic under which the worker is measured.

A third mix, **`whole_card_streak`**, is for changes to how a whole-card model keeps its weights between its
jobs. It serves streaks of 8 to 12 jobs for a model that takes the whole card, each followed by 3 or 4
jobs of an SDXL checkpoint, so a 20 minute run takes and releases the whole-card residency several times.
Its jobs come in a fixed, repeating order rather than a weighted draw
(`SequencedJobSource` in `process_management/simulation/_canned_scenarios.py`). When the next job's model
is not offered, the pop does not get a job and the order does not advance, so both arms get the same
sequence. The empty pop counts toward the standing pop claim's release, as an empty pop from the horde does.
The large-model limiters' idle escape opens once the local queue is empty, so the wait ends. Half the
whole-card jobs have one LoRA from a small shared pool. The pattern places a LoRA job after a LoRA-free job
and the reverse, and two LoRA jobs in a row with the same LoRA and with different ones. The SDXL jobs do not
have a LoRA.

A fourth mix, **`scripted`**, takes its jobs and their order from a JSON file. Use it for a defect that appears only
when certain jobs follow one another. It serves them in a fixed, repeating order, as `whole_card_streak` does, so the
order likewise does not move past a job whose model or feature is withheld. For example, a file with three jobs of a whole-card
model, one SDXL job and five more whole-card jobs shows what a single break costs. The
[CLI reference](../reference/cli.md#the-sequence-file-of-the-scripted-mix) gives that file in full.

Any of the four mixes runs standalone through `horde-benchmark soak`, which is the before/after vehicle for a change
like these: it sustains one mix for a fixed period against the operator's own throughput settings, exports
stats, and prints the duty attribution for the session it just wrote. It never talks to the horde, so two
arms differ only in the setting under test rather than in the traffic they happened to be offered. See
[CLI reference](../reference/cli.md#soak-the-standalone-before-and-after-soak).

## Multi-GPU pop shaping

A worker driving several cards presents one identity and pops one job stream, so per-card capability
differences become pop-side shaping. A union of each independent field is not generally safe: it can pair a
model from one card with a feature, NSFW policy, or resolution ceiling contributed by another card even though
neither card supports the combined job. Heterogeneous cards therefore rotate complete **card-scoped offers**
in stable order. Cards whose models, canonical feature profile, NSFW policy, and `max_power` are equivalent
may safely share one combined offer and summed thread count
([`requires_card_scoped_pops`][horde_worker_regen.process_management.gpu.gpu_pop_shaping.requires_card_scoped_pops]).
The worker then routes each returned job to an eligible card (the same
[`eligible_card_indices_for`][horde_worker_regen.process_management.gpu.gpu_eligibility.eligible_card_indices_for]
that preload, dispatch, and placement share) and never dispatches a job to a card that cannot serve it.
The head-of-queue make-room fallback may override affinity and queued-model preservation to prevent starvation,
but it retains that eligible-card set. A busy or restarting eligible card therefore makes the head wait; it does
not permit the scheduler to strand the head's model on an idle card that cannot execute the job.

A model resident only on cards that cannot serve the head is not a missing model. Dispatch finds no target,
but the model map and the holding process are both telling the truth, so the missing-model recovery (which
expires the map entry and releases the job for a fresh preload) is reserved for the genuine inconsistency: the
map records the model as loaded and no process is tagged with it. In the ineligible-card case dispatch simply
yields and the preload pass stages the head its own copy on an eligible card. That recovery's suppression latch
also expires on `preload_timeout`, so one such episode cannot bar every later attempt or keep reporting a load
in flight to the recovery coordinator.

Feature compatibility is not re-derived from worker-local booleans. The SDK converts each accepted pop response to
`ImageGenerationFeatureFlags`; each card adapts its effective config and hordelib's torch-free execution vocabularies
to `ImageWorkerFeatureFlags`; and the SDK's directional comparator checks exact samplers, schedules, ControlNet types,
source modes, workflows, post-processors, auxiliary sources, and baseline restrictions. The worker then composes model
assignment, weight fit, pixel limit, and NSFW policy. Unknown forward-added feature values fail closed instead of being
treated as supported by a broad operator opt-in. Dynamic download, utilities-lane, breaker, and queue gates still
narrow the resulting coarse pop offer after static support is selected.

The pop protocol cannot express every exact sampler, scheduler, workflow, or baseline restriction. A stale offer or
server-side mismatch can therefore still return a job outside the canonical profile. Before preload or inference, the
scheduler evaluates the full job against every configured card. If no card is eligible it records one terminal
scheduling fault with per-card reasons, removes that head from runnable work, and continues to a valid follower rather
than repeatedly trying an impossible placement.

For each card, [`under_fed_cards`][horde_worker_regen.process_management.gpu.gpu_pop_shaping.under_fed_cards]
counts held jobs it cannot serve. A positive share reaching `gpu_pop_balance_threshold` (default
0.5) qualifies for priority. Of the cards tied for the highest share, the popper considers those
open for intake and still eligible for priority under the standby rule. A sole candidate takes
priority directly. Tied candidates share the ordinary card rotation cursor. The turn is spent when
the offer is scoped, even if a later model gate withholds it or the horde has no job for it.
This keeps one empty offer from blocking an equally under-fed sibling.

The "locally unservable" breaker (above) is likewise **per card**: a model's over-budget fault streak is
keyed to the card it faulted on, so a model the small card cannot run is still advertised and dispatched to a
larger one, and the popper holds a model back only when *every* card that serves it has flagged it
unservable within the current offer. A targeted offer reads just the target card's breaker.
Pool ranking and the worker-wide governor consider every serving card, while each card snapshot
shows that card's own holds. A single-GPU worker has one scope, no pop is ever targeted, and the streak is worker-wide. That
scope uses the card's canonical profile rather than a separate global-config feature path.

## See also

- [Resource governance](resource_governance.md): the decide/act structure the
  memory protections on this page run in
- [Bridge Configuration](bridge_config.md): the config fields that drive
  throttling behavior
- [GPU duty cycle](duty-cycle.md): how the reload churn and hand-off gaps from
  this page show up as measured GPU idle, and the tuning levers
- [The Fixed Model Pool](model_pool.md): the committed seat set and pop lanes that
  supersede model stickiness
- [Job Lifecycle](job_lifecycle.md): where popping and scheduling fit in the
  pipeline
- [Job State Machine](job_state_machine.md): the stages and the dual-presence
  rule the queue accounting depends on
- [Process Lifecycle](process_lifecycle.md): model preloading lifecycle
- [`PopThrottler`][horde_worker_regen.process_management.scheduling.pop_throttler.PopThrottler]
- [`InferenceScheduler`][horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler]
- [`LRUCache`][horde_worker_regen.process_management.models.lru_cache.LRUCache]
- [`VramBudget` / `RamBudget`][horde_worker_regen.process_management.resources.resource_budget]
