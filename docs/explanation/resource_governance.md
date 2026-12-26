# Resource governance

How the worker decides, every scheduling cycle, whether the host can afford what it is about to do:
load another model, keep another process resident, start another job. This page explains the structure
of those decisions; the individual policies (the VRAM/RAM budget, the RAM danger floor, whole-card
residency) are described in [Performance and backpressure](performance_and_backpressure.md).

## Why governance is separated from scheduling

Resource incidents share a repeating shape: a protective check existed, but it was fused into one
scheduling path (a preload attempt, a dispatch), and the incident arrived through a different path
where the check never ran. A steady-state worker that never loads a new model can still grow its
resident RAM into an OS OOM kill; a model already resident on a card can still be dispatched into VRAM
another decision reserved. Protections tied to *how the work happens to flow* go dormant exactly when
the flow changes.

The worker therefore separates three roles that used to live in single methods:

- **Measurement**: reading live state (free VRAM per card, available host RAM, per-process resident
  RAM, process counts) happens in one place per decision and produces an immutable *snapshot*. A
  decision never re-measures midway, so one decision acts on one consistent picture of the host.
- **Decision**: pure functions over a snapshot return typed values (remedy *actions*, outcome enums).
  They touch no live state, so every policy is unit-testable by constructing a snapshot and asserting
  on the returned decision, with no process pool, no monkeypatching.
- **Execution**: a single dispatcher applies the returned actions to the live worker (pause pops, evict
  a model, shrink or grow a process pool, recycle a process). Multi-tick bookkeeping is mutated only
  here, with the measured result of each remedy, so what the governor believes always reflects what
  actually happened.

The decision layer lives in the
[`governance`][horde_worker_regen.process_management.scheduling.governance] package; the
[`InferenceScheduler`][horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler]
provides the measurement and execution surfaces.

## Tenancy no job boundary returns

Two things hold a card outside every ledger that tracks jobs, and neither is returned by a job finishing:

- a lane's **component cache**, whose entries outlive every job boundary (the parent sees them on each
  memory report as that lane's held components), and
- a slot **parked on a completed preload** whose dispatch never came. `PRELOADED_MODEL` counts as busy so
  nothing races that dispatch, which also meant every reclaim sweep skipped such a slot indefinitely; past
  the retention staleness horizon the prediction that a dispatch follows is falsified and the ladder may
  take the residency back. The slot stays busy for dispatch and lease purposes throughout.

Neither is a resident checkpoint, so the arbiter's eviction description names neither, and a dispatch
residency-reconciliation hold over a card held by them waited for a fit nothing was producing. The hold now
asks for that tenancy back through the single reclaim actuator (`unload_idle_model`), one lane per hold,
once the hold has stood past the dispatch-stall horizon and nothing is in flight on the card. Both
conditions matter: a card that is merely busy resolves its own holds when the running job finishes, and
taking an idle lane's cache to buy room the finishing job is about to return trades a warm cache for
nothing. A preload placement is likewise refused on the slot holding the queue head's own copy whenever
another idle slot can take it, and refused outright while the head is inside its anti-starvation window,
so a later job's staging cannot make the head cold and then pin it.

## The governor tick

[`ResourceGovernor.tick`][horde_worker_regen.process_management.scheduling.governance.governor.ResourceGovernor.tick]
runs once per control-loop iteration, unconditionally, driven by the process manager (via the scheduler's
`run_governance_tick`) rather than as a step inside a scheduling cycle. That placement is the structural
fix for the dormant-check shape above: governance does not depend on any particular scheduling path
executing, nor on the inference queue being non-empty, so a worker that never attempts a preload, or one
whose queue a pop hold has drained to empty, is governed exactly as often as one actively serving work.
Gating the tick on a non-empty queue would let the soft pop hold self-latch: the hold blocks pops, the
queue drains, and the only thing that clears the hold (the tick) would never run again.

All host gates use `resources.resource_budget.ram_headroom`, which returns a frozen `RamHeadroom`.
Its absolute requirements obey `hard_floor <= soft_hold <= preload <= restore`. The single additive
`ram_reserve_mb` protects the same free pages as the danger floor, so the retained headroom is their
maximum, not their sum.

The available reading every floor and hold compares against is admissible host RAM: physical
available RAM, lowered to the host's available commit where the host reports one
(`GlobalMemoryStatusEx` on Windows, through `scheduling/host_commit.py`; POSIX reports none and
physical RAM stands alone). A child maps its checkpoint as a copy-on-write view, which Windows
charges in full to commit at map time, so a host whose commit limit binds before its physical memory
fails the mapping while pages are still free. Windows reports the limit at the current page-file
sizes and can extend a page file when a charge reaches that limit. The reading therefore adds the
space available for page-file growth (`page_file_growth_room_mb`). A file with a configured maximum
may grow to it, as far as its drive's free space allows. A system-managed file may grow into all of
its drive's free space, because Windows extends it on demand without regard to the worker's low-disk
floor; the disk monitor and download guard handle disk safety. The `PagingFiles` registry value is
read once per process and the current sizes and free space on every reading. A failed growth-room
read leaves `ullAvailPageFile` alone. The danger-floor verdict (`assess_ram_pressure`) carries both
figures, and its reason names the bound (`available 8000 MB (commit-bound; physical 30000 MB) above
danger floor ...`). The soft pop hold, the degrade response with its process reduction and
over-ceiling reclaim, the shed restore headroom, the head-of-queue reclaim and the idle-lane warm's
room all read the admissible figure. The preload admission prices the job's own mapping against
commit separately, on the same measured commit figure. That commit charge is the checkpoint's file
size plus the job's feature RAM, with no retained-page or component credit, because a new mapping
charges the whole file to commit whichever of its pages are cached. The physical-RAM charge can be a
learned resident-set peak, which does not see the mapping, so it does not price commit
(`decide_commit_admission`). A retained-page credit therefore lowers only the physical-RAM charge,
and the `RAM credit admitting` line says so beside the commit charge it left whole (or `commit not
priced` where the host reports no commit figure, the checkpoint's file size is unknown, or the
target already holds the checkpoint). The credit counts a slot's retained pages only from a memory
reading sampled at least one report interval after its last RAM unload. An earlier reading still
includes the released model.

Every requirement counts outstanding RAM: work already admitted whose allocation the available
reading does not yet show. Preload requires `max(floor, reserve) + outstanding + incoming`, and
restore the same with a context in place of the incoming load. An accepted admission therefore keeps
`max(floor, reserve)` even if every modeled allocation lands before the next reading. The soft hold
line is the hard floor plus outstanding RAM, never the reserve. A soft hold also evicts idle models in
that tick, so reclaim does not depend on another job being popped or preloaded. There is no RAM dwell
or extra release margin: when the outstanding risk clears, intake opens immediately. The threshold
comparison uses the shared `HysteresisLatch`, also used for safety backlog and foreign VRAM ceiling
holds.

Outstanding RAM lives in the `CommittedReserveLedger`, beside the planned VRAM it resembles. Each
allocation is held in exactly one place:

| Allocation | Booked | Released |
|---|---|---|
| A preload's checkpoint stage | When the preload is sent, against the target process | When the process leaves the loading set |
| A job's inference-process feature RAM | At dispatch, against the inference process | When the job leaves inference |
| A job's post-processing feature RAM | When post-processing starts, as a flat entry | When post-processing ends |
| An alchemy form's RAM | Each alchemy reconcile, as a flat entry | When the form leaves the reconcile |

A planned entry decays as its target's private working set grows past its admit-time reading, and the
decay only rises, so pages a load later releases cannot resurrect its charge. Re-booking a dispatch at
clearance keeps the entry's progress. A planned VRAM entry can also hold a floor that growth does not consume
until the entry is booked again. A clearance grant issued while the child still encodes holds the window's charge
there, so the encoder's growth and release do not consume it before the job's encode boundary report arrives
([VRAM arbiter](vram_arbiter.md)). Without a dedicated post-processing lane, post-processing RAM is
booked on the inference process with the rest of the job's features. The post-processing entry stays
flat while it runs, so its RAM is counted twice once the lane's reading shows it.

One tick measures the RAM danger-floor verdict and one
[`HostMemorySnapshot`][horde_worker_regen.process_management.scheduling.governance.snapshots.HostMemorySnapshot],
then decides and executes both regimes:

- **Pressured host** (below the danger floor): the soft pop hold, then the degrade response
  ([`decide_degrade_response`][horde_worker_regen.process_management.scheduling.governance.ram_governor.decide_degrade_response]),
  whose actions run in order. `PausePops` arms the self-throttle pop pause. `EvictIdleModels` asks every
  idle safety and post-processing lane to unload its residents from RAM (a busy lane keeps them until it
  returns to idle), then drops idle staged components no queued or in-flight job needs from the budgeted
  RAM cache, and only when none can be dropped unloads one idle inference model from RAM. `decide_process_reduction` sheds idle inference
  contexts: on a multi-GPU host per card, toward the card's busy count and never emptying a card, and on
  one card one context below the loaded count. `decide_over_ceiling_reclaim` takes the largest inference process whose resident RAM crossed the
  per-process ceiling, recycling it if idle and marking it draining if busy. The idle-model eviction is *not* gated on
  there being queued work: the pop hold drains the queue, so the footprint left to reclaim is exactly the
  idle resident set on an empty queue, and eviction must still reach it. When no idle model remains to
  unload, an idle slot that kept the freed model's allocator pages is cycled to return that RAM to the OS.
  Without this the host would stay pinned under its floor with the pop hold latched on indefinitely. What
  makes a slot "kept its pages" is evidence, not the passage of the unload: a child samples its RSS on a
  fixed interval, so the reading the parent holds right after commanding an unload was taken before it and
  describes the very footprint the unload was sent to release. A slot qualifies only on a report sampled at
  least one report interval after its unload, only above a retention threshold derived from the host (the
  cold-child baseline plus the larger of 2% of total RAM and 512 MB, so a freshly spawned child can never
  qualify and a cycle cannot select its own successor), and at most once per slot every two minutes. Creep
  containment is a separate trigger and none of these bounds apply to it.
- **Recovered host**: the soft pop hold (with `EvictIdleModels` while the hold is engaged), the drain
  follow-through, and the restore response (`decide_shed_restore`). Cards the reduction shed grow
  back toward their planned process count, one context per card per tick, gated on measured RAM headroom
  actually fitting another resident working set. A drain the pressure episode initiated but did not
  finish still resolves here
  ([`decide_draining_followthrough`][horde_worker_regen.process_management.scheduling.governance.ram_governor.decide_draining_followthrough]):
  the marked process is recycled once idle (or unmarked if it shrank under the ceiling or exited), because
  the mark holds job pops and shed restore closed until it resolves. New drains are never initiated on a
  recovered host.

The two regimes are mutually exclusive by construction, so one combined execution never both sheds and
restores. The tick's verdict is retained for the rest of the cycle: per-job gates (such as the preload
RAM-floor defer) read it instead of re-measuring, so a whole cycle acts on one reading.

The single-GPU shed record tracks the *live* shortfall below plan (planned minus loaded), not a running
total of reductions. This matters because the inference-process count is also moved by two other, unrelated
mechanisms: whole-card residency collapses the pool to the residency holder and grows it back when the
residency drains, and the VRAM arbiter's live-context reduction stops idle contexts under admission pressure
and has the verified reclaim ladder grow them back when the card recovers. When either restore regrows the
pool, it reconciles the RAM shed record against the live count, dropping it once the pool is back at plan.
Without that reconciliation the record would linger as a stale claim that the pool is still short, and while
the host stayed under its floor the governor would re-shed the pool the restore just regrew, cycle after
cycle, without ever returning to steady state.

The same unconditional tick re-prices every held whole-card residency. The forecast captured when the
residency was granted is immutable: it remains the evidence and fit guarantee that justified the grant.
Current allocator-derived checkpoint footprints and live reserve commitments instead produce a separate
`repriced_target`. That target may only tighten while the residency is held. If it falls below the live
context count, the scheduler stops idle siblings and records one `ContextReduction` restore obligation with
the verified reclaim ladder; a slot is idle for this purpose only when it neither reports a busy state nor
owns a dispatched job, since a disaggregated sampler is pinned and granted execution ownership before the
sample stage is sent and so reports `WAITING_FOR_JOB` for the whole text-encode lane while its job is in
flight; a roomier later reading never grows contexts back underneath the heavy model.
The residency release owns physical regrowth and discharges the ladder debt. An obligation whose restore
actuator reports it did not act (the context restore stands down for as long as a residency owns the pool) is
kept and retried on a later healthy tick, so the debt outlives the episode that recorded it rather than
leaving the card shrunk with no owner left to regrow it. A foreign application's VRAM
growth after dispatch is not folded into this model price: the device-free governor observes that device-level
condition and drives verified reclaim independently of queue or residency pricing.

## Idle service-lane RAM containment

The degrade response above sheds and cycles inference slots, but the disaggregation service lanes (the
COMPONENT text-encode lane and the VAE decode lane) are a separate RAM source: each keeps its encoders
resident across jobs and, alternating between the hot pool models, ratchets its resident set well past
what its working encoders occupy. The governor tick therefore also runs
[`_contain_idle_lane_ram`][horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler._contain_idle_lane_ram]
every iteration: an idle lane (one accepting a job, so never mid-stage) whose reported resident RAM
crosses `LANE_RAM_CONTAINMENT_RSS_BYTES` (in `scheduling/ledgers/ram_reclaim.py`) is sent `UNLOAD_MODELS_FROM_RAM`. Unlike an inference slot, a
lane self-reloads its encoders on its next stage, so containment is an in-process RAM unload rather than a
process cycle; the only cost is one reload. A control message cannot interrupt a stage (a lane reads its
pipe serially and finishes any in-flight encode or decode first), and a per-lane throttle
(`LANE_RAM_CONTAINMENT_MIN_INTERVAL_SECONDS`) keeps the reload cost negligible against the RAM returned.

Containment runs on every tick whatever the danger-floor verdict, and the ceiling sits well below the host
RAM danger floor, so it actuates as a bounded sawtooth before the floor is threatened. The degrade response
does not act on the lanes, so this per-tick unload is the whole of their containment. Lane processes are
left out of the creep-cycling path, which cycles inference slots only.

Containment covers the COMPONENT and VAE lanes only. Alchemy has two further resident owners: the
post-processing lane retains each upscaler and face-fixer backend, and CPU safety can retain optional BLIP,
interrogation tables and the aesthetic head. Both children honour `UNLOAD_MODELS_FROM_RAM` (the
post-processing process calls the backend's full RAM free; safety discards only those optional companions and
keeps its base CLIP and NSFW stack ready), but neither the governor's action list nor the containment pass
sends it to them. Under host RAM pressure their resident sets are therefore not reclaimed. The one sender is the
benchmark harness's cleanup between warm levels (`request_benchmark_memory_cleanup`).

A complementary release happens inside `hordelib`: when the component cache drops an entry (a budget
eviction or a single-slot replacement), it issues a throttled, best-effort `gc.collect()` plus host trim
so the displaced component's cold pages return to the OS. That trim reclaims only components the comfy
model-management layer has already released; the guaranteed reclaim of every held component is this
worker-driven RAM unload.

### Honest RAM accounting and per-process residency

Checkpoint staging and context restoration have different charges. A whole checkpoint's staging
price is its measured load peak once trusted, else its on-disk bytes, else the context seed when the
file cannot be resolved or statted, never below a marginal charge floor. The price excludes feature
RAM. Admission adds the job's own feature RAM, split by the process that allocates it (hordelib's
`ram_sampling_mb` and `ram_post_processing_mb`), so one checkpoint price serves every feature mix. The
checkpoint and feature figures are captured on the scheduling snapshot; admission never resolves files
itself. A restored context costs the measured private working set, falling back to the largest offered
context seed before measurements exist. The reserve is never a context estimate.

Load measurements feed `LearnedRamStore`. During a preload the child samples its private RAM every
100 ms and sends the highest reading with the memory report that follows the loaded state. The parent
records that report as the process's `LoadCompletionSample`. An admission learns only from the sample
that completed its own load: same launch, same model, sampled after the admission. Until that report
arrives the admission stays pending, so a delayed report is still used. One that never arrives is
dropped unlearned after `LOAD_COMPLETION_REPORT_TIMEOUT_SECONDS`. Periodic reports never train the
store, and the observation is taken before any job runs on the slot, so it holds no feature RAM. The
store keeps the larger of the peak and the settled growth.

Whole, component and retained-page loads have separate identities so a cheap reused load cannot lower
a cold-load price. Five observations unlock a bidirectional estimate: the recent maximum of twenty
measurements plus ten percent. The store is scoped to the current launch.

Each load also counts toward its baseline, as peak growth per megabyte of the staged file (the
checkpoint for whole and retained-page loads, the UNet residual for component loads). A checkpoint
without five loads of its own is priced from its baseline's trusted ratio times its own file size, so
one baseline's checkpoints share evidence across fp16 and fp8 sizes. A checkpoint's own trusted
evidence takes precedence. Cold loads remain rare on resident-heavy traffic, since most loads after
warm-up are swaps onto slots that kept their pages, so the file-size price is still what admission
usually uses for a cold load there.

Swaps are where evidence accumulates. A swap onto a slot that kept its pages is priced at the
checkpoint's trusted retained-page growth (its own, else its baseline's ratio times its file size) plus
the job's features, in place of the retained-page credit and its 3,500 MB floor. Until that evidence is
trusted the credit applies. Only swap evidence prices a swap: a cold load's growth says nothing about
how much of the retained pages a swap reuses.

Children report RSS for the dashboard and private bytes for reclaim and restore. The private reading
is the kernel's counter of private resident pages
([`private_ram_usage_bytes`][horde_worker_regen.utils.private_memory.private_ram_usage_bytes]):
`RssAnon + RssShmem` from `/proc/<pid>/status` on Linux and `PrivateWorkingSetSize` on Windows. It
excludes reclaimable clean checkpoint mappings and includes written copy-on-write pages and pinned host
memory, which on Linux can be shmem. A walk of the process's pages (the `smaps_rollup` anonymous or
private-dirty maximum on Linux, USS from `memory_full_info` elsewhere) measures the same quantity, and the two
differ by less than the finest threshold a parent consumer compares against. The walk is the fallback only, used
where the counter cannot be read and on platforms with no counter, because its cost scales with the working
set and on Windows it holds the GIL for its whole duration. A child reads the figure several times per job
on its report path and on the load-time peak sampler's thread, so a walk there stalls the child's main
thread as an inline read would. Where no private reading is available at all, consumers fall back to RSS. The effective process ceiling is the larger of the
configured ceiling and the largest offered context seed plus ten percent and a cold-child allowance.
Config load warns about a configured ceiling below an offered seed. The same model-aware ceiling
protects the idle creep path. Below the hard floor, idle models and contexts are shed before a busy
process is drained for exceptional growth; healthy fp8 working sets are not mistaken for leaks.

The RAM figures the containment logic reacts to are also what the operator sees, and both must be honest.
The per-role RAM breakdown (the console status block's *Worker* line and the Live tab's *Worker RAM by
role* panel) sums every worker process's resident-set size into its role. Every child on the process map
is bucketed: inference and safety alongside the component, VAE, post-processing, and image-utilities lanes.
A lane's footprint is therefore attributed to the worker rather than being mislabelled as *Other (OS +
apps)*, which stays a genuine remainder (system-used RAM minus the worker subtotal, clamped at zero because
resident-set sizes over-count pages shared between processes). See
[`system_memory`][horde_worker_regen.process_management.resources.system_memory] for the role set and the
derivation.

Each GPU-bearing child also reports which model components it holds resident in its RAM component cache
(identity, kind, and the cache's approximate MB for each entry), carried on every memory report and
surfaced per process on the Live tab. The listing is the cache's own view, so it is approximate: a
process's resident-set size minus the summed listed approximation is a *retained/unattributed* remainder,
the allocator-retained or comfy-held pages the cache no longer lists. Surfacing that remainder makes the
resident-set ratchet the containment logic fights visible rather than hidden inside one opaque RAM total.

## Governance baseline and the healthy-hold watchdog

Because the soft pop hold and the governor's shed/draining bookkeeping live in worker state rather than in
the process pool, rebuilding the pool does not clear them. The scheduler exposes a single
`reset_governance_to_baseline` that drops the RAM pop hold, clears the shed-card / draining / single-GPU
shed records, and forgets the RAM-pressure pop-skip reason, leaving flags owned by other subsystems (the
shared self-throttle pause, the operator supervisor pause, the downloads-only hold, the post-processing
and torch-compat breakers) untouched. It is safe to call at any time: the next governance tick re-derives
whatever the live host warrants. The save-our-ship soft reset calls it so a pool rebuild also returns
governance to a clean slate.

A standalone watchdog in the recovery coordinator (`maybe_reset_stuck_governance_hold`) is the last-resort
guard against a pop hold that stays engaged after the host is healthy. It fires only when the pop hold is
set, the most recent danger-floor verdict is healthy, outstanding job transients also fit above it,
nothing is draining, none of the deliberate
held-queue graces (whole-card establishment, heavy-head load, RAM-reclaim cycle) are active, no inference
is in progress, and the queue is empty, sustained past a grace window. The pop-hold-set term is what
distinguishes a genuine latch from a merely idle worker with no matching jobs. It escalates in tiers: first
a governance-baseline reset, and only if the hold re-latches despite a healthy host does it rebuild the
(all-idle) inference pool. It is deliberately not an `assess_wedge` trigger, because that would apply the
soft reset's unconditional pool churn to a pool that is actually healthy.

The structural-wedge assessment also excuses a head held by the dispatch gate's residency hold, but only while
the hold has a live remedy. Each hold pass records which remedy its verdict left live (`HoldRemedy` in
`scheduling/ledgers/dispatch_holds.py`). A hold with one is excused for `DISPATCH_HOLD_LIVENESS_SECONDS`
(190 s). A hold with none, such as a ceiling DENY on a card with no other card able to seat the job, is not
excused at all, and recovery acts once the dispatcher's 20 s sustained-wedge minimum has passed. The bound is
longer than the 150 s deadline the horde sets on some jobs, so excusing a hold that cannot release would only
lose the jobs behind it. See [the dispatch hold](vram_arbiter.md) for the remedies themselves.

## Decisions are values

Remedies are expressed as inert command objects
([`GovernanceAction`][horde_worker_regen.process_management.scheduling.governance.actions]) and policy
outcomes as enums such as
[`RamReclaimOutcome`][horde_worker_regen.process_management.scheduling.governance.preload_admission.RamReclaimOutcome].
This buys three things:

- **Testability**: target exclusion, load serialization, card ordering, and system-RAM reclaim outcomes are
  pure functions tested with plain value inputs.
- **One execution site per side effect**: every RAM remedy executes through the scheduler's single
  action dispatcher, so there is exactly one place a remedy's log line, bookkeeping, and measured
  result live.
- **Reviewability**: a change to *policy* is a change to a pure function and its table of cases, not to
  a method interleaving measurement, judgment, and process manipulation.

## The admission pipeline

The decide-over-a-snapshot shape every admission decision now takes, and where each one lives, is the
subject of [Admission pipeline](admission_pipeline.md); this section is the preload-side detail.

The preload loop walks the pending queue in placement order and, per job, decides a gate ladder over the
cycle's frozen
[`SchedulingSnapshot`][horde_worker_regen.process_management.scheduling.admission.snapshot.SchedulingSnapshot].
[`decide_preload_gates`][horde_worker_regen.process_management.scheduling.admission.preload.decide_preload_gates]
returns a
[`PreloadGatePlan`][horde_worker_regen.process_management.scheduling.admission.preload.PreloadGatePlan]: an
[`AdmissionDecision`][horde_worker_regen.process_management.scheduling.governance.preload_admission.AdmissionDecision]
(continue, stop, admit, defer by RAM pressure/concurrency/budget, pre-stage, unserviceable), the slot it
chose, and the commands the decision requires (a job fault, a process cycle), which the
[`PlanExecutor`][horde_worker_regen.process_management.scheduling.admission.executor.PlanExecutor] runs. A
plan that faulted a job changes the queue the remaining decisions read, so the pass re-takes the snapshot
behind it. The gates read the snapshot only; the judgment calls they compose live as pure functions in
[`preload_admission`][horde_worker_regen.process_management.scheduling.governance.preload_admission]. The
unserviceable gate judges by the same
[`model_serviceability_verdicts`][horde_worker_regen.process_management.resources.model_serviceability.model_serviceability_verdicts]
the pop offer runs, so a job the worker advertised for is never faulted by an arithmetic the offer did not
see:

1. **Target exclusion**: which slots this preload may not displace (the queued-model guard, model to
   process affinity, slots draining for RAM reclaim), composed by
   [`compute_preload_disallowed_processes`][horde_worker_regen.process_management.scheduling.governance.preload_admission.compute_preload_disallowed_processes].
   On a multi-GPU host every ready seat is excluded as well
   ([`ready_seat_process_ids`][horde_worker_regen.process_management.scheduling.admission.pricing.ready_seat_process_ids]):
   an idle lane holding a pending job's model on a card running fewer jobs than its cap. Dispatch follows the
   preload pass in the same cycle and starts that job with no load, so a preload there would replace a start.
   The guards are exclusions only, never a wedge: the starved-head fallback
   ([`select_head_room_process_id`][horde_worker_regen.process_management.scheduling.governance.preload_admission.select_head_room_process_id])
   deliberately overrides them while still never displacing live work.
2. **Placement**: on a multi-GPU host, which card receives a fresh load
   ([`card_preload_order`][horde_worker_regen.process_management.scheduling.governance.preload_admission.card_preload_order]:
   a card already serving the model first, then the least-loaded card, then the card with the most measured
   free VRAM). The final tie-break keeps an otherwise-idle card that is carrying safety or post-processing
   context from winning a preload that another equally idle card can seat with more headroom.
3. **Load serialization**: whether another checkpoint may load on this device right now
   ([`preload_concurrency_blocked`][horde_worker_regen.process_management.scheduling.governance.preload_admission.preload_concurrency_blocked]).
4. **Budget verdicts**: VRAM admission is owned by
   [`VramArbiter`][horde_worker_regen.process_management.resources.vram_arbiter.VramArbiter]. A non-fitting
   request defers while verified reclaim can still make progress, and a foreign-pressure request admits only
   when it physically fits measured device-free VRAM net of the noise buffer. Before admitting, the scheduler
   reclaims idle system RAM only when the RAM budget judges the incoming load short of available memory: a
   heavy head does route its checkpoint through RAM first, but purging a sibling's warm RAM copy on a host
   with ample headroom only converts that sibling's next job into a disk reload. When RAM reclaim has run,
   [`decide_ram_reclaim_outcome`][horde_worker_regen.process_management.scheduling.governance.preload_admission.decide_ram_reclaim_outcome]
   resolves whether to wait for the reclaimed memory to show up or proceed. The reclaim attempts themselves
   (the idle unload, the head's escalated unload, the stale-slot cycle) are the scheduler's actuators, run in
   `_apply_ram_verdict` behind the pure
   [`decide_ram_admission`][horde_worker_regen.process_management.scheduling.admission.preload.decide_ram_admission]
   verdict, because they touch live process state and operator logging. The RAM charge is marginal-clean: a reload onto a warm slot is credited its reusable retained pages, and a
   disaggregation-class job is charged its UNet-only component cost (from the checkpoint's component-identity
   sidecar) rather than the whole checkpoint the sampler never fully stages. Both are charging-honesty
   corrections that never mix the device-level baseline into a per-job marginal; see
   [Performance and backpressure](performance_and_backpressure.md#the-vram-and-ram-budget).

Two scoping rules keep these last-resort remedies from taxing a healthy host:

- **Exclusivity follows the footprint and the room.** An over-budget admit runs with the device to
  itself (`overbudget_exclusive_mode`) only when the streaming forecast's `admit_requires_isolation`
  holds: the model's persistent footprint dominates the card *and* the card lacks room for a sibling
  model beside it. The footprint charges every component the engine force-loads over a job (core
  diffusion weights plus text encoders and the VAE), not the checkpoint's core weights alone: a
  multi-component model judged by its core weights looks co-residable on a card where its own
  components will in fact evict each other all job long. Isolation protects a heavy checkpoint from a concurrent sibling load spilling its
  weights to host RAM; a card-light model that reaches the admit through reserve arithmetic alone (free
  VRAM depressed by retained sibling contexts) shares the device, and so does a card-dominating model on
  a genuinely roomy card, whose no-co-sampling contract the overlap gate enforces without freezing the
  sibling lane through the admit. Once routing has chosen a card, the exclusive marker carries that planned
  device and suppresses only that card's preload and dispatch consumers. A marker created before attribution
  remains worker-wide until a card is known, so missing routing evidence is conservative rather than permissive.
  If dispatch commits on a different card, that actual card replaces the plan before later consumers run.
  Dispatch suppression additionally requires a live claim on the card: the exclusive job is sampling, or its
  whole-card residency is held or being established. The marker itself lasts the life of the job (it also
  carries fault attribution and the over-budget step grace), so a staged job whose establishment is deferred
  by the residency rate limiter does not hold back unrelated work while it waits.
- **RAM eviction sacrifices the cheapest cache.** When an idle RAM resident must be reclaimed, the
  victim is the smallest size-tier candidate (map order breaking ties), never a card-dominating
  checkpoint whose disk reload costs several times an ordinary model's, unless it is the only candidate.

## Whole-card residency state

A whole-card residency is a grant that gives one model a card. On rung 2 of the card's dominance verdict
the grant tears the card down to that model (siblings stopped, safety and the service lanes moved off). On
rung 1 it is a run, which does not tear anything down and keeps the model's weights between its jobs (see
[VRAM arbiter](vram_arbiter.md#the-four-layers)). This section covers where the grant's state lives, the
refusals on the demand decision, the process target and its tightening, when a residency is retained and
released, the governors that bound how fast a card is cycled, the claim a residency places on the pop offer,
and the one owner of safety placement.

The whole-card exclusive-residency records (which model holds which card, when the hold was
established, its cooldown and restore stamps) live in the
[`WholeCardResidencyMachine`][horde_worker_regen.process_management.scheduling.governance.whole_card.WholeCardResidencyMachine].
It extends the ledger queries (phase, grace windows, model holder lookup, drain backstop) with the pure
transition decisions the scheduler can ask without touching live process objects: whether a head demands
residency, what process count the residency targets, and whether teardown is complete enough for dispatch.
The transitions that touch live processes (establishing a residency, converging it to sole residency,
restoring siblings afterward) remain scheduler methods, but they read and write state exclusively through
the machine. A resident heavy head goes through the same machine-backed readiness gate as a newly-loaded
head, so an already-resident whole-card model cannot co-sample while sibling models still occupy the card.

Two refusals sit on that demand decision, and because they live on the machine's shared seam they cover both
entry points (the preload-time decision and the dispatch-time gate for an already-resident head) identically.

The first is a coherence check on the *partial* remedy. A model that is not weight-dominant can still reach
the residency path because the live inference contexts squeeze its bounded weights off the card, and the cure
there is stopping some of them. That claim is refused when it has nothing to act on: the budget already sizes
at least as many co-resident contexts as are running, *and* the shortfall against the siblings-present floor
is no larger than the charges an inference teardown cannot reclaim (the safety process's footprint, the
service lanes' contexts, and under disaggregation the image lane's concurrent decode spike, carried on the
forecast as its unreclaimable charge). Both conditions are required, so a genuine context over-commit on a
card holding none of those charges keeps the residency path. Where they do hold, the deficit is made of
commitments a teardown removes only by stopping the lanes the work depends on, and whole-card semantics (the
pop monopoly, the retention hold, sibling eviction) would buy the head a topology the card is already in.
Sole residency and whole-card-on-intent claims are decided before this and are never touched by it.

The second is the disaggregation exemption. A disaggregation-class job runs as a UNet-only sampler that
co-resides with the encode lane and the other samplers by design, so it never claims the device. The decision
is made on class-eligibility rather than on the lanes' liveness, which is what keeps a transiently paused lane
from flipping the job to its monolithic footprint and re-demanding the card. On the dispatch-time gate the
exemption also prevents a claim raised *after* the job has been routed as a sampler, which would stop the very
encode and decode lanes that dispatch depends on.

The process target is a *measured* verdict, so it can be absent. When the forecast cannot size the card (no
reported total VRAM, or no per-process overhead to reason about) the machine reports no target rather than
one, and a caller leaves the live process count where it is: collapsing to sole residency there would tear
the pool down on the strength of a figure nobody measured, on exactly the hosts where the measurement is
missing. Readiness then turns on the residency's other legs (safety and the service lanes off the card, the
live weight fit or the drain backstop) instead of waiting forever on a depth that was never named. A
whole-card-intent baseline is the deliberate exception: it still sizes to one when its footprint cannot be
sized at all, since its tier asserts it never shares the card well.

The grant forecast and the target used while holding have intentionally different lifetimes. The former is
captured once and never rewritten. The governance tick derives a separate target from current raise-only,
allocator-attributable evidence and may lower it when the held model now needs more room. Both convergence
and dispatch readiness consult that tighten-only target. They never raise it mid-hold; capacity returns only
after the residency drains, through the normal restore path.

Retention is justified by the residency's own queued work being about to run on it, so it lapses when that
work has lost every route to the card. A held model that is staged and resident nowhere on the card, with
nothing loading it and no exclusive job of its own in flight, while the undispatched head is a different
model, can neither converge nor drain: the preload pass serves the head, and the head is barred by this very
residency. Such a residency releases through the normal restore path instead of being retained by its queued
work, and the pending exclusive admits for its model lose their mark with it, since the claim they held on the
card was for that residency. The release does not wait for the cooldown or the minimum hold. Each pass while the
model was pending refreshed the cooldown, and any job that could use the teardown has lost the route to the card.
The same pass also releases a pending exclusive admit when the admit's card does not hold a residency for the
admit's model, as after a soft reset that rebuilt the lanes. The job is marked again when a demand path grants it
a residency.
The no-holder reading is only trusted past the establish grace, since a residency
legitimately has no holder for as long as its pre-stage preload takes to land.

The dispatch gate also ends a residency inside its establish grace. The gate prices the head only once the
teardown has done all it can. A hold with no remedy, or with a reroute to another card, on the head that the
residency was granted for therefore means that head cannot be seated on the card whatever the residency does.
The gate marks the residency when it notes the hold, and the next release pass restores it through the same
path, ignoring the cooldown. The release clears the grant, which ends the establish grace, so the grace does not
defer recovery for up to 120 s after the hold has stopped deferring it. A head whose latest hold has no remedy
is not granted a new residency. A later pass that leaves a remedy live lets it claim the card again.

The dispatch gate releases the head either on a live free-VRAM reading that genuinely holds the weights, or,
once the bounded drain window is spent, on the forecast's sole-residency guarantee. That guarantee is sized
for a card every other context has left, safety included, so the scheduler passes in the charge of whatever
the residency is leaving on the card: where the operator has not permitted the residency to move safety
off-GPU, the resident safety process's whole device footprint (the one safety price: its seed raised by any
measured `SAFETY` watermark) is priced back out of the alone figure. Without that the backstop admits
the head against room only a departure the configuration forbids would free, and the weights load into a card
short by roughly the safety footprint and stream. Which contexts stay is a configuration and lifecycle fact,
not residency state, so the machine takes the charge as an input and remains a pure state machine.

Without that permission the residency still moves safety off when its model cannot fit beside it
(`_residency_cannot_fit_beside_safety`). The whole weights are checked first. The teardown completes only when
the whole weights and the reserve fit, so a partial-load seat that fits beside safety does not let the head
load while safety stays. Otherwise the head waits on an idle card until the runtime safety placement moves
safety after its pressure dwell.

Safety readiness is card-local as well. The scheduler passes `safety_clear_of_card`, computed from the safety
process's actual/headroom-selected card, rather than the global `safety_paused` flag. A live safety process on
card 1 is already clear of a residency on card 0; only the residency on the card safety occupies waits for it
to move. This avoids parking one GPU behind a service process physically resident on another.

The drain backstop runs from the moment the teardown's structural legs *first all pass*, not from the moment
the residency was granted. A slow establishment (siblings still exiting, safety still cycling off-GPU) would
otherwise spend the backstop before there was any sole-residency guarantee for it to admit the head against,
and the head would load into a card that had not yet cleared. The machine latches that moment when it answers
the readiness question, since that is where the structural legs are computed, and clears the latch on every
fresh grant so a re-established residency starts its own backstop rather than inheriting a spent one.

Past that moment the head waits for the drain to settle, never for a fixed window
(`WholeCardResidencyLedger.drain_settled`). A stopped context's memory returns to the driver some time after
its process exits, so the gate compares free readings one child memory-report interval apart and releases the
head once the reading has stopped rising by more than a deferred GPU start's progress threshold; a rise moves
the reference forward. On a card whose structure is already clear the readings are flat and the head goes
within one report interval. Releasing the head hands any shortfall still on the card to clearance, which
re-prices the load against the live reading and, for an extra-large model, admits it at its partial-load seat.
`WHOLE_CARD_DRAIN_SETTLE_SECONDS` is the upper bound for a reading that never settles or never arrives.

### Bounding residency churn

Entering and leaving sole residency are both expensive: the establishment stops sibling inference processes
and may move safety off-GPU, and the restore respawns each of those siblings (a ~20s spawn apiece, plus the
preload that follows). A demand signal that oscillates can therefore rebuild the pool continuously without
ever serving more work. Three governors, all held in the residency machine and actuated at the scheduler's
call sites, bound that churn. Only the establish-rate limiter defers a head
(`WholeCardResidencyLedger.governor_hold`). The minimum hold and the grace budget shape what a residency
does once taken:

- **Minimum hold.** On a host with one card, a queued head for a *different* model ends a drained residency's
  cooldown, whether or not that head's model is loaded. Its model cannot load while the residency holds the
  card, so holding the card through the cooldown would idle it with an accepted job waiting. The floor keeps
  such a head out for 90 seconds from the grant only while the residency has not run a job of the residency's model,
  since a release then would pay for the teardown and the regrowth without any work in between. Once a job has run
  under the grant and the model has drained, the head releases the residency on the next pass. A head that
  waits for its auxiliary files does not release it. After served work the floor no longer applies, so the
  establishment rate limit below and the large-model re-entry cooldown bound how often the card is torn down
  and restored. The early release is safe only because the re-entry cooldown paces the released model's return.
  On a host with more than one card the re-entry cooldown does not act. There, only a head whose model is
  already loaded on a free lane of the residency's card ends the residency's cooldown, and not before the
  floor's 90 seconds, whatever the residency has served. The floor is shorter than the establish grace window, so it
  can never keep a residency alive past the point the recovery supervisor is watching.
- **Establishment rate limit.** Establishments are counted per card over a short rolling window. Past the
  allowance the head is **deferred** rather than immediately declined, keeping it on the whole-card path so
  it re-asks the next cycle. The window is deliberately far shorter than the pop-gate structural-wedge
  backstop, so a deferred head can never accrue toward a wedge verdict. The limiter gates *new*
  establishments only; a residency already held keeps being driven to convergence every cycle.
- **Grace budget.** Each establish and each restore opens a window in which the recovery supervisor ignores
  a held queue (see [Resilience and recovery](resilience_and_recovery.md)). Those windows are charged against
  a per-card rolling budget, because otherwise repeated cycling re-arms a fresh window faster than the
  previous one expires and the supervisor stays disarmed for as long as the churn continues, which is exactly
  the state in which a real wedge goes unnoticed. The charge follows the *physical* event: a card taking a
  model on when it held nothing or held something else pays one establish charge, and its restore pays one
  restore charge. A further job asking for the model the card already holds is a reuse riding the residency
  the cooldown keeps alive; it costs no teardown, so it is neither charged nor counted by the rate limiter.
  An allowance sized for teardown churn spent on jobs that caused none would otherwise let the card's most
  efficient pattern, a burst of heavy jobs sharing one residency, talk the governors into refusing the next
  legitimate establishment. The budget never refuses the card. Once a card's spend reaches the allowance, an
  establishment or restore still proceeds but does not open a window and does not
  charge the budget (`WholeCardResidencyLedger.grace_seconds_to_open`, the one owner of that rule), and an
  info line quotes the spend and the replenish wait. A window already granted is never withdrawn. The
  teardown it covers is one the scheduler itself commanded, so cutting the excuse short would have the
  supervisor read that deliberate action as the wedge. The liveness bound on a residency that never completes
  is therefore the granted window's own duration. The budget replenishes as old grants age out of the window.

A deferral from the establish-rate limiter is recorded per card (the deferred model and when the deferral
began) and has two consequences beyond the head's own re-ask. The deferred head stops charging its whole-card
demand against the jobs behind it, because it is not asking for the card while the deferral stands (see [head
protection](vram_arbiter.md)); and the recovery supervisor reads the deferral as a deliberate hold rather than
a structural wedge, so it does not answer a rotation brake with reclaim remedies or a pool reset. Both are
bounded by the limiter's window. The record expires with it, and the head takes the card when the window
admits it.

### The residency claims intake

The three governors above bound how fast a residency may be *cycled*. They say nothing about the traffic that
drives the cycling, and the pop offer is where that traffic is decided: while a heavy model holds the card, a
worker that keeps advertising its whole pool keeps being sent foreign jobs, and each one forces the resident
weights to yield the VRAM they were given, at best a demotion to host RAM and a bus read-back per bounce and
at worst a full re-read from disk. The scheduler then spends establish/restore cycles and grace budget on
contention that intake manufactured upstream.

So a held residency claims the offer. For as long as it stands, the advertised model set is exactly the
resident model and every other model leaves the offer, which turns the residency into a deliberate
burst-serving window with a clean entry and a clean exit. The claim shapes what the worker *asks* for and
never what it will serve: work already accepted keeps its queue position and drains after the claim ends. For
the same reason, a foreign job cannot line-skip onto the residency card while the claim stands, since pulling
another model forward there is the very eviction the residency was taken out to prevent; only the resident
model may still bypass, so a burst for it keeps flowing.

That bypass is exempt from the affinity skip budget, on the same ground as a pin-waiting head, for a teardown
(rung-2) residency only. A residency held for some other model bars the head from loading at all until it
drains, and the only work that drains it is the resident model's own queued jobs. Holding them behind the head
does not fund a fresh copy and does not leave any work that can release the card, so the budget does not protect
anything there. A rung-1 run does not tear anything down, so the run's jobs have no such exemption; they reach
the card through the `dominant_run` seat while the run holds it, and the run's own end bounds that seat.

A claim that could stand indefinitely would be a worker that has advertised itself down to one model, so it
has five ends, and the first to arrive wins:

- **The maximum hold.** `whole_card_residency_max_hold_seconds` caps the claim and the residency's retention.
  The clock starts at the grant. For a teardown that is the pre-stage or the establishment, before the weights are on the card. For a run it is the first step of its first job. Later jobs of the same grant do not restart it. Past the cap
  the offer widens and the residency stops being *retained*. The cooldown neither refreshes nor holds, and the
  residency lets go as soon as no job for its model is pending or in progress. The cap does not end the
  residency itself. Jobs for the resident model that the widened offer brings in keep it held, and foreign jobs
  accepted meanwhile wait until the model drains. This guarantees the offer returns to the full pool even while
  the resident model is in continuous demand, and it is deliberately the one operator-facing lever here. Work in
  flight finishes, and a granted establish or restore grace window still runs its own duration, since that window
  covers a teardown the scheduler itself commanded.
- **The empty-pop evidence.** The claim narrows the offer to one model, so the only evidence it can generate
  is whether that model has work. A run of consecutive pops that come back with nothing, spanning a short
  window as well as a count, is the finding that the burst is over, and the claim releases early rather than
  idling out the cap. Both rails are fixed constants: they describe how much evidence is needed to believe a
  reading, which is not an operator preference. The hysteresis is what stops one unlucky pop ending a
  productive burst. A pop the horde refuses because the worker is in maintenance counts as an empty pop.
  Under maintenance that refusal is the only answer a pop with no work receives.
- **A starved head.** A rung-1 run ends once the undispatched head is for a different model and has waited past
  the anti-starvation fraction of its ttl, even while the run model has work queued, because the horde deadline
  outranks run continuity. Work in flight finishes. The run's queued jobs dispatch as ordinary jobs and may
  start a new run at their first step.
- **A terminal fault.** A job for the claimed model that faults terminally releases the claim
  (`InferenceScheduler.note_terminal_job_fault`, fed by the job tracker's terminal-fault observer), since a
  narrowed offer would feed the card more of the failing work. The release ends the claim's retention as the
  empty-pop release does, so the residency lets go once its accepted work has drained.
- **The residency itself.** The claim is derived from the residency and the clock on every ask rather than
  latched, so a residency that drains and restores for any other reason takes its claim with it.

The claim engages only where it cannot do harm. A residency is per-card, so on a host driving more than one
card the claim is skipped entirely: holding the whole worker's intake to one card's model would starve the
others. The maximum hold still caps retention there. A residency held through lulls in a steady stream lets go
once it has passed the hold and its work has drained, and a terminal fault of the resident model also ends its
retention. Setting the maximum hold to zero disables the claim along with the cap that bounds it.

The claim is also withheld when its model earns below the rest of its card. Holding the whole offer for a model
pays only when the model earns at least what the card's other work earns per card second, and the worker
measures both
(see [The whole-card pop claim](performance_and_backpressure.md#the-whole-card-pop-claim)). Under the default
`whole_card_claim_policy` a grant whose model reads below the rest holds the card without a claim. The residency
keeps its own clocks: its cooldown, its maximum hold and its retention end work as above. Only what the worker
asks for changes. The worker asks for the other models, and a foreign job that arrives can wait for the
resident model's jobs to drain. A run's copy is spared only while a job for its model is queued. The operator keeps the
claim for every model with `whole_card_claim_policy: always`, or for chosen models with
`whole_card_claim_always_models`.

The resident model itself leaves the offer while its claim is withheld. If it stayed, its own jobs would keep
arriving, keep the grant held and pass the queued foreign jobs, and anti-starvation does not end a rung-2 grant.
The large-model pop governor owns that paced return. The model's jobs in hand finish, and it stays out until
`whole_card_low_earning_return_seconds` (180 s by default) have passed since the last one finished. It returns
early when the horde answers an offer without it with no job, until a job for another model is popped, and when
the worker has no work at all. The governor reads two things from the scheduler through the job popper: which
model's claim is withheld now (`InferenceScheduler.withheld_pop_claim_model`) and whether the policy or an
exemption holds the card for a paced model (`pop_claim_pacing_exempt`). It does not read the scheduler itself.

The large-model re-entry cooldown sits beneath all of this. It arms once every grant is released and every very-large
model is out of play. A very-large model is in play while a job for it is queued, or while it is loaded on a lane
where a job could run without a new establishment. A restore does not unload the resident model's weights. On a
single-card host the whole-card ledger records the released rung-2 model until the card's next grant, or until
a job for the model is dispatched there without one, and the job popper does not count the copy left on the lane
as in play. The cooldown therefore opens at the release, and
the worker does not request the model again until the cooldown has passed or the worker runs out of work. A job
for the model that was popped before the release re-establishes the residency once, subject to the establish-rate
limiter. A rung-1 run's model can serve its next job in place, so it stays in play while it is loaded, and this
cooldown does not pace its return. Neither the establish-rate limiter nor this cooldown applies to a rung-1 run.

On a host with more than one card the released copy still counts as in play, so the cooldown does not arm while
the weights stay on a lane. The cooldown and its idle escape are worker-wide. A card whose only offered work is
the released model would otherwise wait for the whole cooldown while another card keeps the worker busy. There
the model's next job can re-establish the residency as soon as it reaches the head, subject only to the
establish-rate limiter. The paced return above paces a model whose claim is withheld, on a single-card host.

The rate limiter brakes how fast the card may be rotated; it is never a finding that the head cannot be
served. The held head keeps asking every cycle and is never admitted co-resident. A model whose verdict is
that it cannot co-reside is not served beside siblings because a brake is in force. The deferral is recorded
as `defer_residency_governor`, which ends that job's turn in the preload pass and lets the pass go on to later
jobs, so the card is not parked. The dispatch-time residency check defers the same way, through the same
ledger record, so a head cannot win the card back at dispatch time while the limiter holds. The dispatch pass
steps past a head held there to a different model resident on a free lane (a `diversity` line-skip), so the
card is not parked at dispatch either. Either path clears the record when it lets the head through.

Only one reconciler may change safety placement. Whole-card residency contributes a persistent off-GPU veto,
the reclaim ladder contributes a one-shot request, and runtime placement contributes a demand derived from
sustained measured pressure on safety's own card; none calls lifecycle's safety pause or restore directly. The
reconciler keeps the initiating `PauseOwner` for attribution, waits until the replacement reaches readiness, and
restores only after every request and veto has cleared, the arbiter admits the safety load, and the device-free
governor permits growth. Two opposing wishes cannot chain intentional replacement windows, and no placement
evidence accrues while one is open, so a rebuild cannot decide the flip that follows it. The placement policy
accrues no pressure at all while a residency holds safety's card, since filling that card is what the residency
is; a residency that ends therefore does not promote safety into a demotion the residency itself caused.

Whole-card residency is off unless its config flag resolves to true. A flag that never resolved at all is
disclosed once at the scheduler, because a worker that quietly forgoes the residency simply loads heavy
models co-resident and streams them, which is very hard to attribute after the fact; an explicit `false` is
an operator decision and says nothing.
The pure sizing rule for how many live contexts a rejected peak can co-reside with is
[`max_coresident_for_peak`][horde_worker_regen.process_management.scheduling.governance.whole_card.max_coresident_for_peak].

RAM-pressure shedding owns the process-count shortfall until the RAM governor grants each restore.
Whole-card release and the VRAM reclaim ladder respect that shortfall: a healthy GPU cannot regrow
contexts while the host still lacks the shared restore requirement.

## Extending governance

When adding a new resource protection, follow the same shape:

1. Put the readings it needs into the snapshot (or a new snapshot type) in
   [`snapshots`][horde_worker_regen.process_management.scheduling.governance.snapshots]: measurement
   stays in the scheduler, captured once per decision.
2. Express the remedy as a new action in
   [`actions`][horde_worker_regen.process_management.scheduling.governance.actions] and its execution
   as a new dispatcher case, so the side effect has one home.
3. Write the policy as a pure decide function with unit tests under
   `tests/process_management/governance/`.
4. Wire it into the governor tick, not into a scheduling path, unless it is genuinely scoped to one
   job's admission.

The scheduler-integrated behavior stays covered by the regression suites under
`tests/process_management/regressions/`, which drive real scheduling passes.
