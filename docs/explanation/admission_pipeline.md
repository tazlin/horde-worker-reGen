# Admission pipeline

How the worker decides, each control-loop iteration, which model to stage, which job to dispatch, and which
staged child to clear into its sample window. This page is the map for anyone changing preload, dispatch or
clearance behaviour: where each decision lives, what it reads, what it returns, and who acts on it.

## One shape for every decision

Three layers already decide without acting: the resource governor decides over a
[`HostMemorySnapshot`][horde_worker_regen.process_management.scheduling.governance.snapshots.HostMemorySnapshot]
and returns [`GovernanceAction`][horde_worker_regen.process_management.scheduling.governance.actions]
values; the [`VramArbiter`][horde_worker_regen.process_management.resources.vram_arbiter.VramArbiter]
evaluates a request against its frozen per-card measurement and returns a verdict carrying the actuations
it requires; the clearance lease decides over `ClearanceInputs`. The admission pipelines follow the same
shape, so a reader who has understood one has understood all of them:

1. **Freeze.** `InferenceScheduler.snapshot()` builds a
   [`SchedulingSnapshot`][horde_worker_regen.process_management.scheduling.admission.snapshot.SchedulingSnapshot]:
   every card, slot, queued job, model-map entry, ledger view and effective config field a gate reads,
   as values. The builder is the only place a collaborator is read.
2. **Decide.** A pure function in `scheduling/admission/` takes the snapshot and returns a plan: a
   decision, the slot it chose, the commands the decision requires. It never reads a collaborator and
   never sends a message.
3. **Execute.** The
   [`PlanExecutor`][horde_worker_regen.process_management.scheduling.admission.executor.PlanExecutor]
   runs the plan's commands and the verdict's actuations against the live worker through the
   [`ExecutionHost`][horde_worker_regen.process_management.scheduling.admission.executor.ExecutionHost]
   surface the scheduler implements. Ledger bookkeeping and log lines stay direct calls at the act site.
4. **Re-freeze at a phase boundary.** Where a decision has to act and then decide again against the
   changed card (a fault removed a job from the queue, a whole-card residency scaled the pool down), the
   pass takes a fresh snapshot behind the action instead of reading live state in between.

Parity with the previous inline sequencing is held by the golden traces (see below); the intended
differences are listed in each slice's commit.

## One scheduling cycle

```mermaid
flowchart TD
    loop[process manager control loop] --> gov[run_governance_tick]
    gov --> govd["ResourceGovernor.decide(HostMemorySnapshot)"]
    govd --> govx["PlanExecutor.execute_governance_actions"]
    loop --> begin["begin_scheduling_cycle (arbiter cycle frozen)"]
    begin --> clr["clearance: build_clearance_inputs, decide_clearances"]
    clr --> clra["clearance_admit_process: snapshot, decide_clearance_admit, actuate"]
    begin --> pre[preload_models]
    pre --> hk["housekeeping: whole-card restore and convergence, safety placement, model-map expiry"]
    hk --> snap1["snapshot()"]
    snap1 --> gates["decide_preload_gates per pending job"]
    gates -->|"FaultJob / ReplaceProcess"| cmds["PlanExecutor.execute_commands"]
    cmds -->|"a fault changed the queue"| snap1
    gates -->|ADMIT| budget["budget step: whole-card demand, snapshot(), price_preload, arbiter.evaluate"]
    budget -->|FITS| ram["RAM verdict, then _send_preload"]
    budget -->|DEFER| act["PlanExecutor.execute_actuations"]
    begin --> disp[start_inference]
    disp --> sel["get_next_job_and_process"]
    sel --> holds["dispatch gates, _evaluate_materialization_admission"]
    holds --> send["_dispatch_inference_message"]
```

Both branches off `begin_scheduling_cycle` run every cycle. A preload stages one model onto one slot of one
card, and the lanes already holding resident weights are idle while it does, so dispatch is not withheld for
it; the preload pass's own ceiling of one send per cycle is what bounds the pair. The dispatch branch loops
until nothing more can start, and a gate withholding one selected job is not that: on a multi-card worker the
walk resumes for work another card can take (see [Dispatch selection](#dispatch-selection)).

The clearance branch reads each inference slot against the job it owns. A slot that owns a
dispatched job it has not started sampling is a staged waiter
([`is_staged_short_of_sampling`][horde_worker_regen.process_management.lifecycle.process_info.HordeProcessInfo.is_staged_short_of_sampling]),
whatever state it reports: a child sent its job with a preload reports the preload's states before
it primes, and a grant the controller issued at dispatch has to survive them or the child's onset
reads as an unpriced sampling window. A disaggregated job's pinned sampler is the exception: the pin
binds it at admission, before the encode runs on another lane, so it is a waiter only once its
sample stage reports `INFERENCE_PRIMED`. A slot reporting `INFERENCE_STARTING` for its owned job is
an active sampler. A completion report ends the staging, so a finished sample is never cleared again
while its result is in flight. The device free a grant carries is rewritten from each cycle's
reading until the child takes its permit, because the child reaches its sample call seconds after
the grant, with its encoder already moved to host RAM. The parent stops refreshing device free VRAM
once the child takes its stage permit. Later readings include uploaded weights that the child also
subtracts as allocation growth, so those weights would be counted twice. Until clearance, a staged
job is charged the family's staging figure
([`staging_charge_mb`][horde_worker_regen.process_management.scheduling.admission.pricing.staging_charge_mb]),
hordelib's support weights for the job's baseline plus a fixed encode allowance, never below SDXL's
2048 MB.

Under the clearance lease a third step follows dispatch: `warm_idle_lanes`. A lane holding a model keeps its
weights as views over the checkpoint file, and the host may drop those pages while the lane idles, so the
device load at clearance would read them back from disk inside the job's window. For each job the cycle left
pending, in queue order, the pass sends `HordeWarmInferenceModelMessage` to an idle lane that the model map
records as holding the job's model in RAM, and the child starts hordelib's prefetch of the cached checkpoint
([`select_idle_lane_warms`][horde_worker_regen.process_management.scheduling.admission.preload.select_idle_lane_warms]).
A warm must not evict the pages of the lane that loads next, so the room for one is the host's available memory
less the whole checkpoints of the staged lanes' models and of every earlier pending job's model, and the walk
stops at the first warm whose checkpoint does not fit. Each (lane, job) pair is warmed once. The warm books
nothing: it sets no control flag, leaves the model map alone, and charges no planned RAM or VRAM. Without the
lease a dispatch is the load, and the job-start prefetch already covers the read.

A child reads its control messages one at a time, so anything the parent sends a lane waits behind what it was
sent before, and a job's start waits behind all of it. A lane is therefore committed to work it has been sent
and not yet begun. A lane that owns a dispatched job is committed to that job until its first step, and a lane
the model map records as loading a model is committed to that load until the child reports it or the map expires
the entry. The parent books a preload at the send, while the child goes on reporting idle until it reaches the
message, so without the commitment a later pass could aim another model's preload at the same lane, expire the
first model's entry as displaced, and aim the first model back, filling the pipe with alternating loads ahead of
the job the first load was for. No preload selector takes a committed lane
([`lanes_committed_elsewhere`][horde_worker_regen.process_management.scheduling.admission.preload.lanes_committed_elsewhere]),
and unlike the displacement guards no fallback overrides it. A preload of the model the lane is already loading
is that same load. Reclaim declines a lane that owns a dispatched job whatever state it last reported. No eviction,
cache release or context teardown targets it, and the admission room lists its tenancy as a rung that is not
permitted, so the ladder moves to the next tenant. A ready seat, an idle lane holding the model of a pending job
that can start on it this cycle and is not held by a dispatch gate that reclaim cannot release
([`ready_seat_process_ids`][horde_worker_regen.process_management.scheduling.admission.pricing.ready_seat_process_ids]),
is committed to that job in the same way. The VRAM sweeps spare it unless the head escalation is clearing room and
the seat is not the head's own
([`sweep_spares_idle_copy`][horde_worker_regen.process_management.scheduling.admission.pricing.sweep_spares_idle_copy]).

## Where each decision lives

| Decision | Function | Reads | Returns | Acted on by |
| --- | --- | --- | --- | --- |
| Preload gate ladder (serviceable, quarantined, already resident, RAM floor, target, exclusive hold, pending post-processing on the lane's card, growth hold, model change, load serialization) | [`decide_preload_gates`][horde_worker_regen.process_management.scheduling.admission.preload.decide_preload_gates] | `SchedulingSnapshot` | `PreloadGatePlan`: an `AdmissionDecision`, the target slot, `FaultJob` / `ReplaceProcess` commands, a once-per-episode notice | `InferenceScheduler._run_preload_plan`, `PlanExecutor.execute_commands` |
| Preload target choice (sticky unless that card is at its sampling cap, then least loaded, sparing the head's own copy) | [`select_preload_target`][horde_worker_regen.process_management.scheduling.admission.preload.select_preload_target], [`select_head_room_target`][horde_worker_regen.process_management.scheduling.admission.preload.select_head_room_target] | snapshot | a process id or None | the gate ladder |
| Preload target order on a multi-GPU host (held model, then busy lanes, then measured free VRAM, over the eligible cards, less every slot whose card cannot seat the job at the verdict's price while another eligible card can seat it at its price once free) | [`card_preload_order`][horde_worker_regen.process_management.scheduling.governance.preload_admission.card_preload_order], [`slots_unable_to_seat`][horde_worker_regen.process_management.scheduling.admission.preload.slots_unable_to_seat] | snapshot (`JobSnapshot.eligible_cards`, `JobSnapshot.unseatable_process_ids`, `JobSnapshot.unseatable_when_free_process_ids`) | an ordered list of cards, a set of process ids | `select_preload_target`, `select_head_room_target`, `select_follower_room_target` and the plan's disallowed set |
| Whether a card could ever seat a preload of the job (the preload price on the slot against the card's achievable ceiling, the same comparison as the arbiter's structural DENY), at the verdict's price and at the price once free, without the co-tenant discount | [`preload_slot_can_seat`][horde_worker_regen.process_management.scheduling.admission.preload.preload_slot_can_seat] over [`card_can_seat`][horde_worker_regen.process_management.resources.vram_arbiter.card_can_seat] | snapshot (the card's frozen arbiter state) | a predicate, frozen for each pending job as `JobSnapshot.unseatable_process_ids` and, for a job with an unseatable slot, `JobSnapshot.unseatable_when_free_process_ids`, on a multi-GPU host | the snapshot builder |
| Room for a follower a protected pool leaves no target for: displace one idle lane whose resident model has strictly less outstanding demand (multi-GPU, never live work, a capped card or a head's copy) | [`select_follower_room_target`][horde_worker_regen.process_management.scheduling.admission.preload.select_follower_room_target] over [`select_follower_room_process_id`][horde_worker_regen.process_management.scheduling.governance.preload_admission.select_follower_room_process_id] | snapshot | a process id or None | the gate ladder, after the head-room fallback |
| Which slots a preload may not displace (queued-model guard, affinity protection, RAM draining; on a multi-GPU host also every ready seat, an idle lane a pending job can start on this cycle because its card runs fewer jobs than its cap) | [`compute_preload_disallowed_processes`][horde_worker_regen.process_management.scheduling.governance.preload_admission.compute_preload_disallowed_processes] over [`wanted_models`][horde_worker_regen.process_management.scheduling.admission.pricing.wanted_models], plus [`ready_seat_process_ids`][horde_worker_regen.process_management.scheduling.admission.pricing.ready_seat_process_ids] | snapshot | a set of process ids | `select_preload_target` |
| Whether a model may hold a second copy, and how many (no eligible copy can start the job now, none loading, inside the demand-and-card-count ceiling; a free copy beside a sibling running a job on a card capped at one cannot start it; on one card, only for the head when a cold copy starts sooner than its busy resident lane, see Dispatch selection) | [`duplicate_copy_may_serve`][horde_worker_regen.process_management.scheduling.admission.preload.duplicate_copy_may_serve], [`duplicate_copies_permitted`][horde_worker_regen.process_management.scheduling.admission.preload.duplicate_copies_permitted] | snapshot | a predicate and a count | the gate ladder's already-resident exit |
| Preload budget pricing (predictive verdict, context-reduction depth, arbiter request) | [`price_preload`][horde_worker_regen.process_management.scheduling.admission.preload.price_preload] | snapshot, the frozen arbiter, the streaming forecast | `PricedPreload` | `_admit_preload_under_budget`, which evaluates through the arbiter and runs the RAM verdict or the actuations |
| RAM staging verdict (whole checkpoint, page-reuse credit, or the UNet-only component charge), with the checkpoint mapping judged against available commit | [`decide_ram_admission`][horde_worker_regen.process_management.scheduling.admission.preload.decide_ram_admission] over [`decide_commit_admission`][horde_worker_regen.process_management.scheduling.admission.preload.decide_commit_admission] | snapshot | `RamAdmission` | `_apply_ram_verdict`, which records the accounting on a fit and runs the reclaim sequence on a miss |
| Materialisation request (dispatch, clearance and preload share it) | [`build_materialization_request`][horde_worker_regen.process_management.scheduling.admission.materialization.build_materialization_request] | snapshot, the frozen arbiter | `MaterializationRequest` (the `VramRequest`, the context-reduction depth, the candidate delta) | `VramArbiter.evaluate` |
| VRAM pricing primitives (candidate delta, learned peaks, the streaming forecast, the co-resident maximum, what the card could give back) | [`pricing`][horde_worker_regen.process_management.scheduling.admission.pricing] | snapshot | numbers and predicates | every decision above |
| Clearance admit for a staged child | [`decide_clearance_admit`][horde_worker_regen.process_management.scheduling.admission.clearance.decide_clearance_admit] | snapshot, the frozen arbiter | `ClearancePlan` | `clearance_admit_process` |
| Host RAM governance | [`ResourceGovernor`][horde_worker_regen.process_management.scheduling.governance.governor.ResourceGovernor] | `HostMemorySnapshot` | `GovernanceAction` list | `PlanExecutor.execute_governance_actions` |
| Model serviceability (the pop offer and the preload gate share it) | [`model_serviceability_verdicts`][horde_worker_regen.process_management.resources.model_serviceability.model_serviceability_verdicts] | card runtimes, model metadata, the admission baseline | one verdict per serving card | the popper, the process manager's card report, the snapshot builder |
| Weight budget (the serviceability verdict and dispatch eligibility share it) | [`check_card_weight_budget`][horde_worker_regen.process_management.resources.model_serviceability.check_card_weight_budget] | card total, core weight seed, a whole-card model's fixed reservation | `CardWeightBudgetCheck` | `assess_model_serviceability`, `reasons_card_cannot_serve` |

A child maps a checkpoint as a copy-on-write file view. On Windows, the mapping charges the full
file size to system commit for as long as the lane holds it. The commit charge does not consume
physical RAM, so psutil's available-RAM reading does not reflect it. At the commit limit, the
child's next mapping fails. The snapshot therefore carries `HostRamSnapshot.available_commit_mb`
(`GlobalMemoryStatusEx`'s `ullAvailPageFile` plus the space available for page-file growth, read by
[`measure_available_commit_mb`][horde_worker_regen.process_management.scheduling.host_commit.measure_available_commit_mb];
None on POSIX). A preload whose target does not already hold the checkpoint is judged against it as
well as against available RAM: the charge is the checkpoint's file size
(`JobSnapshot.checkpoint_file_mb`) plus feature RAM, with no page-reuse or component credit, under
the same reserve, danger floor and outstanding planned RAM. The physical-RAM verdict keeps the
staging charge, which is a learned resident-set peak once one is trusted. A resident-set reading
does not see the mapping, so the staging charge does not price commit. The preload fits only when
both verdicts do, and a deferral that commit alone caused says so in its log line (`(commit-bound: N
MB committable)`). The idle-lane warm re-reads pages of a mapping that already exists, so it is not
priced against commit. Where the host reports no commit figure or the checkpoint's file size is
unknown, the RAM verdict stands alone.

Still inline on the scheduler, and the next cuts in order: the whole-card residency demand
(`_decide_whole_card_demand`, which establishes residencies and unloads siblings inside the budget step),
the RAM reclaim sequence behind a RAM miss (`_apply_ram_verdict`), dispatch selection
(`get_next_job_and_process`) and the dispatch holds (`_dispatch_residency_reconciliation_holds`). Each is
actuation over the same collaborators and will take the same shape.

### Dispatch selection

`get_next_job_and_process` walks the pending queue in placement order and returns at most one job and the
process it runs on, plus a `LineSkip` when the job chosen is not the head. The concurrency cap it compares
against is the head's **card**, not the worker: each card has its own process pool, its own inference
semaphore and its own copy of `max_threads`, so the worker-wide ceiling is the sum over driven cards
(`worker_wide_concurrency_ceiling`).

Two kinds of queued job are skipped by the walk because they cannot sample yet: a job whose LoRAs or textual
inversions are still being placed on disk, and an extended-ControlNet job held while the image-utilities lane
comes up to serve its control type (`job_awaits_utilities_lane`, see
[Extended ControlNet](image_utilities_lane.md#extended-controlnet)). Neither holds a lane, so the job behind
takes the slot, and a terminal gate in `_dispatch_withheld_by` keeps either from being seated by any path.

Where a job's model is resident on more than one card, the copy it is routed to is a free lane on a card
running fewer jobs than its cap, then the card with the fewest busy lanes (`_pick_best_resident_process`). A
lane loading or holding a freshly loaded model is busy without running a job, so busy lanes alone tie a card
that is loading with one that is sampling, and the copy beside the sampler cannot start until its job ends.

On one card a head whose model is resident on a lane that is still sampling normally waits for that lane. The
preload gate loads a second copy onto an idle lane instead when the copy reaches its first step sooner
([`single_card_cold_copy_may_serve`][horde_worker_regen.process_management.scheduling.admission.preload.single_card_cold_copy_may_serve]):
the busy lane's remaining sampling seconds (its step heartbeat, `SlotSnapshot.remaining_sampling_seconds`) plus
the learned resident dispatch-to-first-step seconds must exceed the learned cold dispatch-to-first-step seconds
(`JobSnapshot.resident_overhead_seconds` and `cold_overhead_seconds`, from the performance model by the job's
signature). All three figures must be known; the copy must be the only one, not loading, and unable to take the
job; the card's sampling cap must leave room for a second job; and the model must hold no whole-card residency,
need no exclusive residency and sit below the extra-large tier, since the overlap gate never seats an
extra-large job beside another. The copy is an optimisation of a head that already has a lane to run on, so it
loads only where the card has room for it as it stands. It targets an empty idle lane and never displaces
another lane's model (`cold_copy_target`). It is not the head for pricing and takes no head-room fallback, and
the budget step admits it only on a plain fit of VRAM and RAM, with no whole-card demand, measured attempt,
reclaim rung or eviction behind a refusal. A copy that does not fit reads as the already-resident exit, and the
head waits on its resident lane as it would without the rule. Reclaiming for it would spend other lanes' work
to shave seconds off a job that is going to run anyway. Dispatch (`resident_process_for_job`) seats the head on
whichever copy can take it first. Three figures are left out of the comparison. The busy lane's decode tail and
result report are not in the wait, which favours waiting. The copy's disk-to-RAM read is not in the cold
figure, which favours the copy. The retention fit (`_retention_affinity_retainer`) re-prices room at dispatch,
so where it disagrees with the preload budget the head goes back to the busy retainer and the copy is wasted.

On a worker with more than one card, the eligible set's weight-budget check (`check_card_weight_budget`, in
`gpu_eligibility.reasons_card_cannot_serve`) is the same check as the first leg of the serviceability verdict. A
resident copy on a card the offer cannot serve is therefore outside the job's candidates, and the preload pass
loads a copy for the job on an eligible card. The eligible set does not read a card's achievable ceiling or the
learned price, so a card can be eligible for a job it can never seat. The preload target skips such a card when
another eligible card can seat the job once that card is free (`slots_unable_to_seat`). Both halves use the
arbiter's ceiling comparison (`card_can_seat`). The skipped card is priced as `price_preload` prices that slot, so
a skipped card is a card where the arbiter would return a structural DENY. The other card is priced without the
sampler-only discount a busy card gives an extra-large job (`co_tenant_discount=False`). That discount ends with
the card's running job, which is the moment its lane becomes free to take the head, so a card that seats the job
only while busy does not count, and the head is not kept waiting for it. The preload path has no reroute of its own and does not need one. A DENY at
preload leaves no copy behind, so the dispatch gate's reroute (`_retire_copy_for_reroute`) cannot reach it, and the
scheduler does not record the denying card for the next pass. With the seat check the head does not target that
card, so the whole-card demand, which follows the preload target's card, does not reserve it either. The head
waits for a card that can seat it. When the job cannot be seated on any eligible card, the check does not skip a card, and
the preload budget step faults the head as unroutable with a ceiling hold. A head already held on a copy that the
dispatch gate denies for the ceiling is rerouted by that gate when another card can seat it.

A head that cannot be seated therefore blocks only its own card. Where the worker drives more than one, the
walk resumes and the first job another card can serve immediately is dispatched instead
(`LineSkip(reason="cross_card")`). The head's own card is excluded, so nothing takes the capacity it is
queued for. A cold head names no card of its own, but a cycle preloads *and* dispatches, so a card carrying
an in-flight load of the head's model is excluded too: seating other work there could put it at its cap just
as the head's weights land. Cards with no copy of the head's model in flight withhold nothing from it and
stay available.

A head withheld for the post-processing lane is the one case where its own card keeps taking work. That head
waits for a chain to finish, and a later job that fits beside the lane's work delays neither the chain nor the
head's lane, so the walk offers the first such job resident on a free lane
(`_select_job_behind_post_processing_hold`, `LineSkip(reason="post_processing_hold")`). A job for the head's own
model is not offered, since it would be seated on the lane the head is waiting to use. The preload pass reads
the same hold: a head the gate is holding is not about to dispatch, so the loads behind it go ahead
(`_post_processing_hold_frees_preload`), and head protection reserves no room for it while the hold stands.

The five line-skip reasons differ in what they cost the head:

| Reason | When | Effect on the head's affinity skip window |
| --- | --- | --- |
| `resident_bypass` | the head's model is not resident and a resident-model job passes it, unless the job's model is rung 2 on its card and does not hold the card's teardown residency | counted; bounded by the skip budget and the anti-starvation override, except for a teardown (rung-2) residency's own jobs, which pass the head until the residency drains |
| `dominant_run` | the head is withheld for a rung-1 run and a job of the run's model is seatable on the lane holding the run's weights | untouched; bounded by the run's end, which a different-model head past the anti-starvation bound forces |
| `diversity` | the head's own lane is busy sampling its model, or the establish-rate limiter withholds the head at dispatch, and a distinct model is resident and idle. While the candidate's card has a job in progress, a model on rung 1 or rung 2 of that card is not seated. On a card with no job in progress a rung-1 model is seated and starts its run, and a rung-2 model is seated only if it holds the card's teardown residency (`_line_skip_seat_barred_by_rung`) | untouched |
| `cross_card` | the head's card cannot seat it, and another card can run a later job now | untouched: the dispatch takes nothing the head is waiting for |
| `post_processing_hold` | the head cannot share the card with the post-processing lane's work, and a later job can | untouched: the head waits for the lane, which the dispatch does not delay |

A single-GPU worker takes none of the per-card branches: the cap is the worker-wide one it always was, and
`cross_card` never arises.

Two gates that follow selection are scoped the same way. The **head-priority barrier** (armed when the head's
preload has been RAM-deferred behind live work past its starvation bound) withholds other dispatch only onto
the card the barred head's load is aimed at, because the escape it is waiting for (the no-live-consumer
best-effort admit) is judged per card; a barred head that names no card keeps the fleet-wide withholding, as
no single card's draining can be shown to admit it. **Degraded-retry isolation** compares against the jobs
sampling on the card the retry would land on, since the VRAM pressure it is avoiding is that card's.

A gate that withholds the selected job does not end the cycle's dispatch loop. `start_inference` distinguishes
three outcomes: a dispatch, nothing selectable, and a selected job withheld. The third is a fact about one
card, so the withheld job is recorded (which gate, which card, in the dispatch-hold ledger's cycle declines)
and the placement-order walk resumes through the same cross-card path, seating work another card can take
now. The withheld job keeps its queue position and its gate keeps its clocks; it is simply not offered again
until the next cycle re-asks its gate, and the card it was aimed at is excluded for the rest of the cycle on
the same ground as the head's own. The exclusion is discarded in `begin_scheduling_cycle` and never persists.
On one card the resumed walk has no other card to offer, so a withheld head ends the loop, with three
exceptions: work that fits beside the post-processing lane's chain; a rung-1 run's job on the lane holding its
weights when the head is withheld for residency, until the head ages past the anti-starvation bound, which ends
the run; and a different model resident on a free lane when the establish-rate limiter withholds the head (the
`diversity` seat). The walk's bound is the decline record itself: a
selection that offers a job the cycle has already declined ends the loop, so a cached pair that outlives its
decline costs a stalled tick the starvation backstops break, never a loop with no exit inside one tick.

The decline record is what the dispatch-stall explainer reads before reporting an unexplained stall, so a
parked head names the gate that withheld it. Each gate takes a `SlotDutyBucket` member, which is the same
vocabulary the slot-duty accounting and the stall text already use.

### Continuing the preload pass across cards

The pass walks the pending queue and stops at the first job whose gates refuse it. Most refusals are a
statement about the card the load would have landed on, so on a multi-card worker the walk continues over
jobs that would load elsewhere, and any later job aimed at a card already stopped is refused for the reason
already recorded against it. One preload per cycle is still the ceiling
([`stop_is_card_scoped`][horde_worker_regen.process_management.scheduling.admission.preload.stop_is_card_scoped]):

| Decision | Scope | Why |
| --- | --- | --- |
| `DEFER_RAM_PRESSURE` | worker-wide | the host RAM danger floor, and every load routes through host RAM |
| `STOP_PASS` | worker-wide | a preload send failed, so the pool's state is no longer trusted |
| `NO_TARGET` for the head | worker-wide | the head-room fallback is spent, so every remaining slot is one the head still needs |
| `DEFER_BUDGET` for the head | worker-wide | the head's reclaim ladder is evicting on its behalf, and a later load would spend what it frees |
| `DEFER_VRAM_GROWTH_HOLD` | card | the target card sits near its paging cliff. When the declined job is the head, the scheduler unloads the retained copy that a released whole-card residency left on that card |
| `EXCLUSIVE_IN_PROGRESS` | card, held for the exclusive admit | an exclusive job holds the target card to itself, and the pass goes on over that card for that job alone |
| `DEFER_POST_PROCESSING` | card | the post-processing lane's card is owed a drain window |
| `DEFER_CONCURRENCY` | card | loads are serialized per device, not worker-wide |
| `REPLACE_PROCESS` | card | one slot on one card is being cycled for its model change |
| `NO_TARGET` / `DEFER_BUDGET` for a later job | card | this job's own target, which withholds no other card |

A card-scoped stop for the head is still card-scoped: the head is waiting for that one card, and a load onto a
card it is not waiting for takes nothing from it. A single-GPU worker has nowhere to continue to, so the pass
exits at the first stop.

`EXCLUSIVE_IN_PROGRESS` is the exception, on one card or on several. Preload and dispatch both step past a job
whose auxiliary files have not landed, so a card can be granted to a whole-card head queued behind such jobs. When
those files land before the head is preloaded, those jobs come first in the pass and are refused for the head's
claim. The pass then marks the card as held and goes on. Every later job aimed at that card is skipped except
the one whose exclusive admit was planned for it
([`is_exclusive_beneficiary`][horde_worker_regen.process_management.scheduling.admission.preload.is_exclusive_beneficiary]).
An exclusive admit for another card does not pass, and every other stop keeps the scope in the table.

## One job through the preload pass

```mermaid
flowchart LR
    job[pending job] --> gates{decide_preload_gates}
    gates -->|"NEXT_JOB: aux-gated, already resident"| next[next job]
    gates -->|"UNSERVICEABLE / QUARANTINED: FaultJob"| fault[executor faults the job] --> resnap["snapshot() again"] --> next
    gates -->|"DEFER_*, NO_TARGET"| stop[pass stops this cycle]
    gates -->|EXCLUSIVE_IN_PROGRESS| held[card held for the exclusive admit] --> next
    gates -->|"REPLACE_PROCESS: ReplaceProcess"| cycle[executor cycles the child] --> stop
    gates -->|ADMIT| wc{whole-card demand}
    wc -->|PRESTAGE| ram
    wc -->|DEFER| stop
    wc -->|FALL_THROUGH| price["snapshot(), price_preload, arbiter.evaluate"]
    price -->|FITS| ram{decide_ram_admission}
    price -->|"DENY, unroutable head"| hold[fault and ceiling hold] --> stop
    price -->|DEFER| act[execute_actuations] --> stop
    ram -->|fits| send[_send_preload]
    ram -->|miss| reclaim[unload, escalate, cycle a stale slot] --> outcome{decide_ram_reclaim_outcome}
    outcome -->|DEFER| stop
    outcome -->|BEST_EFFORT_ADMIT| send
```

## Reading a preload decision back

Every exit of the pass is recorded once, as the final decision the job ended on:

- **The head-admission ledger** keeps two records of the same shape (decision, model, target process,
  reason). `preload_admissions_by_job` holds each job's decision in the latest pass, keyed by job id, and
  `begin_preload_pass` empties it at the top of every pass, so when a pass returns before reaching a job, that
  job does not have an entry. The dispatch-stall line, the `dominant_run` seat and the status surface read the
  head's entry through `InferenceScheduler.preload_admission_for_job`, and the stall line reports that no
  preload was attempted only when the head does not have one. A multi-card pass goes on past a stop on the
  head's card and decides jobs on other cards, so the pass's last decision is often about another job.
  `last_preload_admission` is that last decision, for any job, and the harness reads the budget defer reason
  from it.
- **The decision sink** receives a `VRAM_ADMISSION` event per job whose verdict is the decision's kind:
  `ADMIT` for a sent preload, `NO_OP` for an already-resident model, `DENY` for a faulted (unserviceable or
  quarantined) job, `WITHHOLD` for a pass that moved on or stopped, and `DEFER` for every hold (RAM floor,
  growth hold, no target, exclusive hold, concurrency, budget). The sink coalesces repeats, so a head declined
  for the same reason every cycle costs one event.
- **Log lines**, each edge-triggered or coalesced: the RAM danger floor notice and the concurrency notice fire
  once per episode. The plan includes the text and the scheduler tracks the episode. The arbiter's deferral gives its
  arithmetic and is coalesced on the stable reason (`VRAM arbiter deferring preload of ...`); the RAM budget's
  defer fires once until a fit (`RAM budget deferring preload of ...`); an unroutable head arms a ceiling hold
  with one warning per arm.
- **Run metrics** count the measured-floor denials (`admission_denials`): a candidate the static free-VRAM
  budget admitted and the measured arbiter refused.

## The state the decisions read

The scheduler's mutable state sits in five ledgers under `scheduling/ledgers/`, each with a frozen view on the
snapshot: [retention](../horde_worker_regen/process_management/scheduling/ledgers/retention.md) (cross-job
VRAM holds), [safety placement](../horde_worker_regen/process_management/scheduling/ledgers/safety_placement.md)
(the safety process on or off the GPU), [RAM reclaim](../horde_worker_regen/process_management/scheduling/ledgers/ram_reclaim.md)
(reuse credits and the stale-slot cycle clock), [head admission](../horde_worker_regen/process_management/scheduling/ledgers/head_admission.md)
(the head's starvation, RAM-defer and barrier clocks, the last preload admission) and
[dispatch holds](../horde_worker_regen/process_management/scheduling/ledgers/dispatch_holds.md) (per-job residency
and utilities-lane holds and their counters). The whole-card residency machine lives in
[`governance/whole_card.py`][horde_worker_regen.process_management.scheduling.governance.whole_card]. A
decision reads the view; the act site updates the ledger.

## Rules that keep the shape

- **One measurement per phase.** The arbiter's cycle is frozen once per control-loop iteration
  (`begin_scheduling_cycle`); a scheduler exercised on its own re-primes a private arbiter, and
  `_ensure_preload_arbiter` runs before `snapshot()` so the card state and the verdict read one freeze.
  A decision never reads live free VRAM beside the arbiter's snapshot.
- **A decision returns values.** Commands
  ([`FaultJob`][horde_worker_regen.process_management.scheduling.admission.commands.FaultJob],
  [`ReplaceProcess`][horde_worker_regen.process_management.scheduling.admission.commands.ReplaceProcess]) are
  the actions a decision has to return; the executor is the only place they happen. Ledger updates and log
  lines are not commands: they stay direct calls at the act site, so the executor does not become a
  dispatch table of one-liners.
- **The decision recorded is the final one.** A gate plan the ladder admits can still defer at the budget,
  lose its target to a whole-card scale-down, or fail its send; `_run_preload_plan` records whichever
  decision the job actually ended on, into the head-admission ledger and the decision sink.
- **Every log line that can fire per tick is edge-triggered or coalesced** through
  [`DiagnosticThrottle`][horde_worker_regen.process_management.scheduling.diagnostic_throttle.DiagnosticThrottle]
  or a once-per-episode flag. The plan includes the notice text and the scheduler tracks the flag.
- **The snapshot is cheap to build and built more than once per cycle.** The preload pass takes one, re-takes
  it behind a fault, and the budget step takes one after the whole-card demand may have acted. Do not cache a
  snapshot across an actuation.

## How to change something

- **Add a gate to the preload ladder.** Add the fact it reads to the snapshot (`snapshot.py`; the builder
  takes collaborators explicitly, and `test_scheduling_snapshot.py` pins each field) and the rung to
  `decide_preload_gates`, returning a plan with the right `AdmissionDecision`. Pin it in
  `test_admission_preload.py` as a plan assertion over `scheduler.snapshot()`. If the gate must act, add a
  command in `commands.py` and its one case in `PlanExecutor.execute_commands`.
- **Change a price.** Edit the `pricing` function; `test_admission_pricing.py` is its specification.
  A prediction a test needs pinned must be monkeypatched on every module that binds the name
  (`inference_scheduler`, `admission.pricing`, `admission.materialization`).
- **Change sequencing.** If a decision needs to see the result of an action, add a phase boundary
  (re-snapshot) rather than a live read inside the decision.
- **Prove parity.** `tests/process_management/liveness/test_golden_traces.py` replays ten dispatch-world
  scenarios and diffs their decision, resource-state, actuation and child-message traces against
  `golden/*.json`. A behaviour change that is intended regenerates them with `-m golden_regen` and explains
  the diff in the commit; anything else the diff surfaces is a regression.
- **Prove throughput.** `test_x_a_bundle_shaped_fleet_keeps_its_cards_busy` in
  `tests/process_management/liveness/test_incident_scenarios.py` runs the multi-card rules together over a
  fleet-shaped workload (eight cards of two lanes, a dozen classes, a deep queue, a post-processing lane) and
  holds it to a concurrency mean, a per-card duty floor and a pop-to-dispatch median, so a regression in any
  one rule shows as throughput lost rather than only in that rule's own row.

## See also

- [Resource governance](resource_governance.md): the governor tick, whole-card residency and the RAM remedies.
- [VRAM arbiter](vram_arbiter.md): the measured admission identity, the verified reclaim ladder, retention.
- [Codebase map](../reference/codebase-map.md): file to responsibility.
