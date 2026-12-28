"""Production failures of the VRAM retention subsystem, encoded as permanent closed-loop scenarios.

Each scenario drives the real scheduler, the real device-free governor and the real verified reclaim ladder
over a conserved card on a virtual clock (see :mod:`tests.process_management.liveness._dispatch_world`), for a
workload whose shape is the one the failure needs. What each asserts is the durable behavior the worker must
show, not the absence of a symptom: weights reused rather than re-uploaded, a card that stays above its floors,
a parent record that matches what the device actually holds.

Every scenario is paired with a *defect reinjection*: a companion that monkeypatches the specific production
decision off and asserts the scenario's load-bearing assertion then fails, in a named shape. A scenario whose
assertion survives its own defect is measuring nothing, so the pair is what keeps these honest.

The failures encoded here:

- **Retention is inert.** Retention is granted, logged and shipped on the dispatch, and for a whole release
  it held no byte on the card, because the child's executor returned the card at the end of every prompt below
  anything the grant could suppress. A same-model streak therefore paid a full host-to-device weight upload per
  job for weights that had never left. That is the ``retained copy`` scenario.
- **No waiter can stage a second copy.** A same-model successor cannot be staged onto a sibling lane while the
  running job holds the model, so no handoff or overlap scheme can hide the per-job re-upload; only same-slot
  reuse of retained weights can. That is a structural claim about routing, and the ``no second copy`` scenario
  pins it, because a diagnosis that attributes the tail-overlap loss to timing sends the fix to the wrong
  layer.
- **A phantom retained resident under the legacy hatch.** Under the escape hatch the child unloads at the end
  of every prompt whatever the dispatch asked for, so a recorded grant is a parent-side record of weights that
  are not on the device. Three other paths then act on that record: the retention static fit charges it, the
  dispatch admission gate holds a load behind it, and same-model routing sends a successor to a slot that holds
  nothing. That is the ``legacy hatch`` scenario.
- **A child that computes its shortfall against its own view craters the card.** A child sees only its own
  allocations, and the process-local free reading runs ahead of the device, so the shortfall its executor
  computes before a load or a sampling window comes out too small: it gives nothing back, allocates anyway, and
  the card's real free figure collapses to the paging cliff. Retention is what makes that reachable, because it
  leaves a footprint standing across job boundaries that the child's own arithmetic is then the last defense
  over. The remedy is a dispatch that includes the parent's device-level reading, which the child clamps its view
  with. That is the ``device truth`` scenario, and its reinjection is a worker whose dispatches carry no reading.
- **Strict queue order evicts the copy the queue was about to reuse.** Retention holds weights on a slot
  between jobs, but placement order is the queue's own: on a model rotation wider than the lane pool the cold
  head's preload target is whichever slot is free, which is routinely a slot retaining another queued model's
  weights. The head loads over them, the job that would have reused them re-uploads onto the other slot, and
  the two models trade places for the rest of the run at a full upload per job. That is the ``rotation order``
  scenario, and its reinjection is the strict order itself. The remedy is a reorder that only ever takes a free
  win, so the scenario runs on a pool with a spare lane: where the head's own load has nowhere to go but the
  retaining lane, the head keeps strict priority and the queue is placed in its own order.
- **A reclaim rung graded on a clock the hardware cannot meet.** Every rung is an asynchronous actuation: an
  unload is an IPC the child services between allocations and the driver then returns the block over the
  following seconds. Graded on a fixed number of governor samples, a working multi-gigabyte release is called a
  failure and the engine escalates through the lane pauses to moving safety off the card, all inside the window
  the release was going to land in. That is the ``slow release`` scenario. Its consequence over a session is the
  ``safety thrash`` scenario: pressure recurs, every episode sprints to the deepest rung, and the safety process
  is ended and rebuilt every couple of minutes, stalling submits each time for nothing the previous cycle did
  not already fail to fix.
- **A record of weights nothing holds hides a model from the preload pass.** The parent keeps two records of
  residency: the slot's own loaded model, and a model map keyed by model. Loading a slot over rewrites the
  first and leaves the second, so the displaced model still reads as loaded. The preload pass counts that map
  in its already-loaded set, so the displaced model's pending job looks served and is never staged again; the
  only dispatchable job left is a line-skip the head-protection hold rightly withholds for that head, and the
  hold then waits on a head no pass will ever load. Both lanes idle with a full queue and a card that is
  almost entirely free. That is the ``displaced residency`` scenario.
- **Idle lanes holding device-warm components starve the head.** A component cache that keeps its entries on
  the device holds VRAM that belongs to no job: it survives every job boundary, no dispatch's footprint
  includes it, and the only thing that returns it is an unload the parent actuates on that lane. A card packed
  with two such lanes leaves the queue head unable to materialise, and the dispatch residency-reconciliation
  hold has nothing it will evict, so it waits for a fit that nothing is producing while both lanes sit idle.
  That is the ``held components`` scenario.
- **A child eviction the parent never learns about.** ComfyUI frees memory on the device to fund an
  allocation and the requirement it frees against is unbounded, so a checkpoint held under a retention grant
  can be gone before the job that was granted it ends. The grant suppresses the worker's own end-of-job
  evictor and nothing else. The parent's retained-resident record is a prediction made at dispatch and nothing
  the parent measures separates a slot whose weights are still there from one whose are not, so the record
  stands over an empty device for the rest of the session, charged by the retention fit, waited on by the
  dispatch gate, and routed to by same-model placement. The child is what closes it: a run granted the
  deferral that ends with an empty device reports the model out of VRAM, and the parent's ordinary unload
  reconciliation drops the record. That is the ``silent eviction`` scenario.
- **An unload the device refused, booked as room.** A full VRAM free is a request: the backend drops what it
  can and skips a model a live reference still pins, and the command reports nothing about the difference. A
  child that reports host-RAM residency because that is what it was asked to do hands the parent gigabytes of
  room the card is still holding, and the queue head is then held "not fitting" against a ledger that shows
  space after every evict. The child judging the unload by what the device still holds, and the parent keeping
  such a slot VRAM-resident and out of a reclaim that would ask it again, is what closes it. That is the
  ``refused unload`` scenario.
- **A selection that outlives the cycle it was derived in.** Dispatch selection may cache the job-and-lane pair
  a cycle chose so the cycle's look-ahead and its dispatch agree, and that pair is valid only while the lane
  still holds the job's model. Applying the children's reports invalidates it, and because every dispatch gate
  below refuses an undispatchable pair without clearing it, selection stays pinned to a job no lane can serve
  while a free lane holds preloaded weights for the head. That is the ``cycle-scoped selection`` scenario, and
  its reinjection is the cycle boundary itself: it pins the scope, which is the only thing keeping the stalled
  pair unreachable, so the harness may never drive a cycle without opening one.
- **A teardown that took the slot a dispatched job was pinned to.** A disaggregated sampler is reserved and
  granted execution ownership before its sample stage is sent, so it reports ``WAITING_FOR_JOB`` for the whole
  encode window. A whole-card teardown that reads idleness off child state alone sees a spare lane there and
  ends it, taking a job that was mid-flight with it. That is the ``pinned sampler`` scenario, and its
  reinjection is the ownership-blind selector.
- **A head that stood down from the card went on reserving it.** A churn governor may defer a whole-card
  head's establishment: a brake on how fast the card is rotated, and explicitly not a finding that the head
  cannot be served, so normal scheduling is supposed to continue around it. Head protection went on pricing
  that head's whole demand anyway, so every smaller ready job behind it was withheld to keep room for a demand
  nobody was making; the card sat empty for the length of the deferral with fitting work already on a lane,
  and the recovery ladder then fired constructive remedies against a governance decision. That is the
  ``governed head`` scenario, and its reinjection is head-protection pricing with the stand-down dropped.
- **A residency that tore down its own pre-stage target.** A pre-staged whole-card head records its model on
  no lane until its load lands, and the model-name protection every residency shrink relies on cannot reach a
  slot with no name. A reprice tightening the target in that window is a shrink whose own target is the first
  idle lane it finds. That is the ``pre-stage target`` scenario, and its reinjection is the shrink called
  without the spare.
- **A copy on a card that cannot serve the job counted as the job's own.** Residency was judged card-blind
  while dispatch was judged per card, so a head whose model sat on a card its resolution excluded had no
  eligible copy to dispatch to and was called already loaded by the preload pass. Neither lane could move it
  and both cards idled against a full queue. That is the ``ineligible-card residency`` scenario, and its
  reinjection is the card-blind gate.
- **A sibling card's peak evicted safety from a card that was serving.** Runtime safety placement was judged
  against the heaviest sampling peak the whole worker was committed to. On a multi-card pool that peak is
  routinely a job this card can never be given, and one whose model it holds no weights for, so its entire
  footprint read as memory this card still had to find. The card's measured free never covered it, the demotion
  dwell was met within seconds, and the safety process was ended on a card comfortably serving its own traffic;
  the restore forecast read the same phantom, so the eviction never reversed. That is the ``per-card safety
  placement`` scenario, and its reinjection is the worker-wide peak.
- **A staged child charged its own staging reservation at its clearance.** Under the GPU denoise clearance
  lease a dispatch only stages a job: it books an encode-only reservation and the diffusion weights land at
  clearance, which is where the job is re-priced at its full peak against measured device truth net of every
  outstanding reservation. That netting left the job's own staging entry standing, so the waiter was charged
  twice and a card with room for the peak read as short by the whole encode charge. Nothing on the card
  changes while a lone waiter waits, so the hold only ended when the child sampled through its bounded
  lease-acquire timeout: every such job paid the full timeout in dead card time for room the card had all
  along. That is the ``own staging charge`` scenario, and its reinjection is the unnetted re-price.
- **A second copy loaded onto a card that could not run it.** Preload placement preferred a card already
  holding the model, which is right while that card can start another copy and wrong the moment it cannot.
  Under a sampling cap of one, the serving card's second lane cannot sample until the running job ends, so a
  duplicate the queue had earned was loaded onto a lane that then sat idle; and because an idle resident copy
  reads as an available one, the next job for the class was called already loaded and waited for that lane
  rather than seeking a card that could serve it. Hot classes drained through a single lane while the rest of
  the pool idled. That is the ``burst placement`` scenario, and its reinjection is sticky placement that
  ignores the serving card's capacity.
- **One card's held head stopped every card.** A dispatch gate that withholds the selected job decides
  against the one card that job would have landed on, but the cycle's dispatch loop read the withheld
  selection as "nothing more can start" and ended. Every other card's already-resident, already-seatable work
  then sat out the cycle, with no line logged and nothing in the queue to explain it. That is the ``held
  head`` scenario, and its reinjection is the loop ending on the first withheld dispatch.
- **A post-processing chain the clearance that followed it could not see.** A finished job's chain was booked
  only as a flat reserve, which the admission identity does not subtract, and its allocations reach the
  device-free reading seconds after its dispatch. A staged job cleared in the same control-loop pass was
  therefore priced against a reading with the chain's room still in it, its load and the chain's upscale then
  shared a card that could hold either alone, and the card overcommitted. That is the ``post-processing
  chain`` scenario, and its reinjection books the chain as the flat entry alone.
- **A waiter nothing can help idles the card.** A staged waiter the ladder could not seat waited the
  diagnostic horizon, clamped to a deadline read on its starved clock, before its one measured load. A lane rung
  restarts that clock, so a waiter still short after its rungs waited past its lease-acquire timeout and
  loaded unpriced on an idle card. That is the ``waiter nothing can help`` scenario, and its reinjection restores
  the horizon and the starved-clock deadline.
- **Idle lanes held allocations no rung returned.** Idle lanes whose models were in RAM still held their split
  text encoder and VAE on the device. The room counted them as a closable rung, so the measured load attempt was
  refused, but no rung could return them, and a staged head short by a few MB waited out its lease-acquire
  timeout. That is the ``unretained components`` scenario.
- **A residency kept safety beside a job it could not seat.** With safety held on the GPU by configuration, a
  residency moved it off only when the model's weights could not fit beside it. A large LoRA job whose weights
  fit beside safety but whose whole need did not was held at clearance with the card idle. That is the
  ``residency safety`` scenario, and its reinjection decides on the weights alone.
- **A chain's static estimate holds the card.** A post-processing chain was booked at hordelib's static
  estimate, gigabytes above what the lane grew by, and the booking decays only as the lane's reservation grows.
  The next job was held off a card that held it beside the chain. That is the ``learned chain`` scenario, and
  its reinjection books every chain at the estimate.
- **A band's batched peaks price its single images.** The learned sampling price was one window per baseline
  and resolution band, priced at its second-highest job, so batched traffic in the band priced every
  single-image job at a batched decode peak. Two single-image SDXL jobs a 24 GB card holds at once were never
  admitted together and the lanes took turns. That is the ``job class`` scenario, and its reinjection prices
  from the pooled window alone.
- **One permit priced the weights and the denoise together.** Under the clearance lease a staged job's weight
  upload and its denoise loop were cleared as one, so the clearance priced the whole sampling peak. Beside a
  running peak the second one did not fit, so the successor waited for the running sample to end and then
  loaded its weights while the card idled. Two-phase clearance grants the weights alone while the running job
  samples, priced against measured free net of every outstanding reservation, and starts the denoise when the
  running peak releases. That is the ``two-phase clearance`` scenario, and its reinjection refuses every stage.
- **The preload gate refused what the offer advertised.** The pop offer checked a rung-2 model by its partial-load
  seat, and the preload gate checked it against its recommended minimum card. On a card below that recommendation whose
  seat still fits, the offer advertised the model and the gate faulted every job for it before any child loaded
  it. That is the ``seat below the recommended card`` scenario, and its reinjection takes the seat from the gate.
- **Jobs passing a cold head took the only card that could seat it.** A job may pass the head onto a card whose
  capacity the head is not waiting for. A cold head whose preload was deferred by the budget has no load in flight,
  so every card qualified, including the one card that can seat the head. Jobs of the model resident there were seated
  on it after each deferral, outside the skip budget and the anti-starvation bound, and the head waited past its
  deadline. That is the ``cold head's only card`` scenario, and its reinjection excludes only the cards with a
  load in flight.
- **A run was judged against a job that could not take its lane.** A rung-1 run ends for a starved head of another
  model. The end read the first job of the whole queue, which was a job of the run's own model waiting for a LoRA,
  so the run stood while the head behind it waited for the run's lane and the other card did not receive any
  work. That is the ``aux-held job of its own model`` scenario, and its reinjection restores the pop-order head.

The last scenario is not one failure but all of them at once: the ``bundle-shaped fleet`` row runs the
multi-card rules together over the workload shape they were diagnosed from, eight cards of two lanes serving
a dozen classes with a deep queue and a post-processing lane, and states what that fleet's throughput has to
be. A regression in any one of the rules above shows there as cards left idle and jobs left queued, which is
what an operator sees, rather than only in the row that isolates it.

The ``same-baseline handoff`` rows state the dynamics of one card serving one baseline across more checkpoints
than it has lanes, under the clearance lease, with host RAM used by other programs as the axis. Each lane holds
a checkpoint in RAM between jobs and idles long enough for the host to reclaim its pages. What they pin: the
device load stays out of the gap between one sample and the next, the next job is staged while the current one
samples, a lane the parent books as holding its model never waits on the disk, and a retention fit does not
charge the card for checkpoints idle lanes hold in RAM.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse

from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger, LedgerEventType
from horde_worker_regen.process_management.ipc.message_dispatcher import (
    _MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS,
    DeadlockSnapshot,
)
from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeControlMessage,
    HordeImageResult,
    HordeInferenceControlMessage,
    HordeProcessState,
    ModelLoadState,
)
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import JobStage
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    SAFETY_READINESS_LATENCY_FLOOR_SECONDS,
    PauseOwner,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.lifecycle.worker_recovery_coordinator import (
    WorkerRecoveryCoordinator,
)
from horde_worker_regen.process_management.resources import reclaim_ladder as reclaim_ladder_module
from horde_worker_regen.process_management.resources.admission_identity import admission_noise_buffer_mb
from horde_worker_regen.process_management.resources.device_free_governor import GovernorState
from horde_worker_regen.process_management.resources.foreign_vram_floor import FOREIGN_FLOOR_WINDOW_SECONDS
from horde_worker_regen.process_management.resources.reclaim_ladder import ReclaimRungKind
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    predict_job_decode_spike_mb,
    predict_job_post_processing_vram_mb,
    predict_job_sampler_only_vram_mb,
    predict_job_sampling_vram_mb,
)
from horde_worker_regen.process_management.resources.run_metrics import DecisionKind, DecisionVerdict
from horde_worker_regen.process_management.resources.vram_arbiter import (
    _FIRST_PARTY_TEARDOWN_GRACE_SECONDS,
    VramArbiter,
    VramRequest,
    VramVerdict,
)
from horde_worker_regen.process_management.resources.vram_footprints import (
    _MIN_OBSERVATIONS_FOR_MEASURED,
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    ResolutionBucket,
    card_total_gb,
    plausible_activation_ceiling_mb,
    sampling_footprint_key,
)
from horde_worker_regen.process_management.scheduling.admission import clearance as clearance_mod
from horde_worker_regen.process_management.scheduling.admission import preload as preload_mod
from horde_worker_regen.process_management.scheduling.admission import pricing as pricing_mod
from horde_worker_regen.process_management.scheduling.admission.snapshot import SchedulingSnapshot
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
    GrantState,
)
from horde_worker_regen.process_management.scheduling.concurrent_overlap import OVERLAP_HEADWAY_AMPLE_VRAM
from horde_worker_regen.process_management.scheduling.dispatch_affinity import (
    _AFFINITY_MAX_SKIPS,
    ANTI_STARVATION_TTL_FRACTION,
    AffinitySkipState,
    affinity_budget_seconds,
)
from horde_worker_regen.process_management.scheduling.governance.preload_admission import (
    AdmissionDecision,
    card_preload_order,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    _ESTABLISH_WINDOW_LIMIT,
    _ESTABLISH_WINDOW_SECONDS,
    DominanceRung,
)
from horde_worker_regen.process_management.scheduling.inference_scheduler import (
    InferenceScheduler,
    NextJobAndProcess,
)
from horde_worker_regen.process_management.scheduling.ledgers.head_admission import HEAD_PROTECTION_MAX_STARVE_SECONDS
from horde_worker_regen.process_management.scheduling.ledgers.ram_reclaim import (
    ReuseCreditDiscrepancy,
    ReuseCreditKind,
)
from horde_worker_regen.process_management.scheduling.ledgers.safety_check_window import SafetyCheckWindow
from horde_worker_regen.process_management.scheduling.ledgers.safety_placement import (
    SAFETY_BACKLOG_PRIORITY_DEPTH,
    SAFETY_PLACEMENT_RESTORE_DWELL_FACTOR,
)
from horde_worker_regen.process_management.scheduling.performance_model import signature_from_job
from horde_worker_regen.process_management.scheduling.workload_flow import POST_PROCESS_RESERVE_FLOW
from horde_worker_regen.process_management.workers import post_process_orchestrator
from tests.process_management.conftest import (
    FakeClock,
    make_job_pop_response,
    make_test_recovery_coordinator,
    moss_card_below_recommended_minimum_mb,
)
from tests.process_management.liveness._dispatch_world import (
    _CARD_10GB,
    _CARD_16GB,
    _CARD_24GB,
    _CHILD_FREE_MARGIN_MB,
    _DECODE_SECONDS_PER_MEGAPIXEL,
    _FILLER_MODEL_CLASSES,
    _FLUX,
    _KREA2,
    _MODEL_CLASSES,
    _POST_PROCESS_LANE_ID,
    _ROTATION_MODEL_CLASSES,
    _SAFETY_PROCESS_ID,
    _SAME_BASELINE_MODEL_CLASSES,
    _SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL,
    _SD15,
    _SD15_C,
    _SD15_D,
    _SD15_E,
    _SD15_F,
    _SD15_G,
    _SD15_H,
    _SD15_I,
    _SD15_OTHER,
    _SDXL,
    _SDXL_C,
    _SDXL_OTHER,
    _SIM_LOAD_PEAK_OVER_SETTLED_MB,
    _UTILITIES_LANE_ID,
    _CardClass,
    _DispatchWorld,
    _JobWindow,
    _model_by_name,
    _ModelClass,
    _PostProcessChain,
)
from tests.process_management.liveness._host_ram import HostRamLedger
from tests.process_management.liveness._world_assertions import (
    FIRST_LANE_TEARDOWN_RUNG,
    LANE_TEARDOWN_RUNGS,
    SAFETY_TEARDOWN_RUNG,
    assert_duty_floor,
    assert_duty_floor_on_card,
    assert_free_floor,
    assert_governor_never_reached,
    assert_ladder_stayed_below,
    assert_never_idle_with_fitting_work,
    assert_no_committed_slot_retired,
    assert_no_duplicate_vram_copy,
    assert_no_unservable_dispatch_hold,
    checkpoint_read_splits,
    dispatch_to_first_step_seconds,
    duty_fraction,
    handoff_gaps_by_card,
    staging_overlap_share,
    two_sampler_share,
)

pytestmark = pytest.mark.closed_loop
"""Every row here drives the real scheduler over the simulated world for many ticks."""

_TICK_SECONDS = 2.0
"""Seconds of simulated time per scheduling tick.

Short enough that a job's phases (a 4.6 s weight upload, a 5.3 s sampling window, a 2 s decode) are each
sampled several times, so a transient peak is observed on the card rather than stepped over, and the governor's
two-sample debounce can commit on a dip that a coarser tick would never see."""

_STREAK_JOBS = 16
"""Jobs in a same-model streak: long enough that a per-job re-upload dominates the run's time budget."""

_STREAK_WEIGHT_UPLOADS = 1
"""Weight uploads a same-model streak is permitted, against one per job for a streak that retains nothing.

Retention reads the queue first: a pending job for the committing dispatch's model is the successor, so a
streak whose queue already holds it is granted retention on its first dispatch and every job after it is
served from that copy. The slot's trailing dispatches decide only when no other job is pending, so a streak
behind a queue of one is refused on its first dispatch and pays twice. The worlds below keep the queue full, and what
they are about is the gap between this and the one upload per job their reinjections produce."""

_QUEUE_DEPTH = 4
"""Jobs the worker is kept holding, so a successor is always available while the retainer is still busy."""

_LEGACY_JOBS = 12
"""Jobs driven through the legacy-hatch scenarios: enough job boundaries that a grant would be recorded on
several of them, and short enough that a run paying a full upload per job settles inside its tick ceiling."""

_SETTLE_TICKS = 10
"""Ticks driven past the last completion so a run's readback describes a settled worker."""

_MAX_TICKS = 400
"""Ceiling on a scenario's ticks, so a workload that stops moving ends the test instead of hanging."""

_SDXL_STREAK_FREE_FLOOR_MB = 4096.0
"""Device free (MB) a 16 GB card must stay above while serving an SDXL streak from a retained copy.

One retained SDXL checkpoint and one sampling window is what the card is asked to carry; a floor a quarter of
the card above zero is breached only by a second copy of something, which is what the scenario forbids."""

_SDXL_STREAK_DUTY_FLOOR = 0.20
"""Fraction of the run's slot-time the streak must spend sampling.

The positive half of the memory verdicts: a worker that never craters because it never dispatches would pass
every floor above. Two sampling slots are configured but an SDXL megapixel job's peak lets only one of them
run at a time on this card, so half is the ceiling and this is a comfortable fraction of it."""


async def _drive_streak(
    world: _DispatchWorld,
    model: _ModelClass,
    *,
    job_count: int = _STREAK_JOBS,
) -> list[ImageGenerateJobPopResponse]:
    """Feed ``world`` a same-model streak, keeping its queue full, and run until the work settles.

    Modelled on continuing demand rather than a fixed queue: the worker holds up to its queue depth and a
    successor is popped as soon as one drains, so a retainer is still finishing its own job when the job that
    would reuse its weights becomes available. That overlap is the condition retention exists for and the one
    the tail-overlap diagnosis is about.
    """
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0
    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < job_count:
            job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        if world.completed_jobs >= job_count:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break
    return jobs


def _streak_world(
    *,
    card: _CardClass = _CARD_16GB,
    legacy_comfy_vram_unload: bool = False,
    child_free_view_lie_mb: float = 0.0,
    footprint_undershoot: float = 1.0,
    max_threads: int = 2,
    lane_count: int = 2,
) -> _DispatchWorld:
    """Build the closed-loop world the scenarios in this module run on, two lanes unless asked otherwise.

    ``max_threads`` is the sampling-slot capacity, which the worker's config expresses as one number for the
    concurrency cap and the slot count alike. At 1 the pool still holds two lanes but only one of them may sample
    at a time, which is the operator posture a great many workers run and a regime of its own for anything gated
    on there being headroom right now.

    ``lane_count`` widens the pool past that default. A placement question only has an answer where the queue
    head's load has somewhere to go other than the lane whose weights the reorder would preserve, so the
    scenarios about placement order need a pool with a spare lane in it.
    """
    return _DispatchWorld(
        card=card,
        lane_count=lane_count,
        max_threads=max_threads,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        legacy_comfy_vram_unload=legacy_comfy_vram_unload,
        child_free_view_lie_mb=child_free_view_lie_mb,
        footprint_undershoot=footprint_undershoot,
    )


def _assert_streak_drained(world: _DispatchWorld, jobs: list[ImageGenerateJobPopResponse], *, context: str) -> None:
    """Assert every job in the streak reached sampling and the run completed all of them."""
    unsampled = [str(job.id_)[:8] for job in jobs if world.dispatch_tick(job) is None]
    assert not unsampled, f"{context}: {len(unsampled)} streak job(s) never reached sampling {unsampled[:4]}"
    assert world.completed_jobs == len(jobs), (
        f"{context}: {world.completed_jobs} of {len(jobs)} streak jobs completed. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# The retained copy: a same-model streak pays one weight upload, not one per job
# --------------------------------------------------------------------------------------------------------


async def test_a_same_model_streak_is_served_from_one_retained_copy() -> None:
    """A streak of jobs for one model uploads its weights once and samples the rest from the retained copy.

    This row encodes the failure in which retention decisions reached the dispatch message but no byte of the grant
    ever survived on the card, so every successor in a streak paid a full host-to-device weight upload for a
    checkpoint the device had been holding moments earlier. On a megapixel SDXL job that upload is comparable
    to the sampling it precedes, so the loss is a large fraction of the card's earning time and it grows with
    the length of the streak.

    Read as one positive statement and its physical consequences: the streak uploads a bounded number of times
    rather than once per job, every job is seated
    on the slot holding those weights, the card does not have a second copy, and it stays above its floor
    while doing so. The duty floor is what stops the memory verdicts from being satisfiable by a worker that
    simply declines to dispatch.
    """
    world = _streak_world()

    jobs = await _drive_streak(world, _SDXL)

    context = "same-model streak"
    _assert_streak_drained(world, jobs, context=context)
    assert world.weight_uploads == _STREAK_WEIGHT_UPLOADS, (
        f"{context}: the streak paid {world.weight_uploads} weight uploads for {len(jobs)} jobs, so the "
        f"retained copy is not being reused across the job boundary. {world.state_dump()}"
    )
    seated_lanes = {lane for _model, lane in world.dispatch_lanes}
    assert len(seated_lanes) == 1, (
        f"{context}: the streak was seated across lanes {sorted(seated_lanes)}; a successor seated away from "
        f"the retainer funds a second copy of weights the card already holds. {world.state_dump()}"
    )
    assert_no_duplicate_vram_copy(world, _SDXL.name, context=context)
    assert_free_floor(world, _SDXL_STREAK_FREE_FLOOR_MB, context=context)
    assert_governor_never_reached(world, GovernorState.PRESSURE, context=context)
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)
    assert_duty_floor(world, _SDXL_STREAK_DUTY_FLOOR, context=context)


async def test_a_defect_reinjection_inert_grant_reuploads_every_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the grant made inert, the same streak re-uploads its weights once per job.

    The reinjection is the pre-actuation regime exactly: the scheduler's retention verdict is forced to a
    denial, so every job ends with the card returned and the next one reloads. It is what makes the scenario
    above a measurement rather than a restatement of whatever the tree happens to do.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_should_keep_model_resident",
        lambda self, dispatched_job, *, process_with_model, device_index: False,
    )
    world = _streak_world()

    jobs = await _drive_streak(world, _SDXL)

    _assert_streak_drained(world, jobs, context="inert-grant streak")
    assert world.weight_uploads == len(jobs), (
        "with retention denied the streak must pay one weight upload per job, which is the cost the grant "
        f"exists to remove; it paid {world.weight_uploads} for {len(jobs)} jobs"
    )
    assert world.retained_residents() == {}, "a denied grant must leave no slot recorded as holding weights"
    assert duty_fraction(world) < _SDXL_STREAK_DUTY_FLOOR, (
        f"the re-uploading streak reached {duty_fraction(world):.0%} duty, at or above the "
        f"{_SDXL_STREAK_DUTY_FLOOR:.0%} floor the retained-copy scenario asserts, so that floor would pass "
        "on a tree where retention does nothing"
    )


# --------------------------------------------------------------------------------------------------------
# No second copy: the structural truth behind the tail-overlap loss
# --------------------------------------------------------------------------------------------------------


async def test_b_a_streak_never_stages_a_second_copy_beside_the_running_one() -> None:
    """While a job holds a model on the card, no sibling lane is ever staged with a second copy of it.

    This pins a diagnosis, not a policy. The overlap between one job's tail and the next job's start looks
    like a scheduling gap that a staged waiter would close, and that reading sends the fix to the handoff
    layer. It is wrong: a same-model successor is routed to the slot that already holds the model rather than
    staged beside it, and on a card that cannot carry two copies of a megapixel-class checkpoint no staging
    scheme could place one anyway. The per-job re-upload therefore has exactly one remedy, same-slot reuse of
    retained weights, and a change that adds waiters without changing residency cannot move it.

    Asserted over the whole run rather than at the end, because a second copy staged and dropped between two
    end-of-run readbacks would satisfy a final-state check while having done the damage.
    """
    world = _streak_world()
    staged_beside_resident: list[str] = []
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _STREAK_JOBS:
            job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        resident = world.vram_resident_lanes(_SDXL.name)
        staged = world.ram_staged_lanes(_SDXL.name)
        if resident and staged:
            staged_beside_resident.append(f"tick {world.tick}: resident on {resident}, staged on {staged}")
        if world.completed_jobs >= len(jobs) == _STREAK_JOBS:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break

    _assert_streak_drained(world, jobs, context="streak staging")
    assert not staged_beside_resident, (
        "a second copy of the streak's model was staged while another lane held it on the device:\n    "
        + "\n    ".join(staged_beside_resident[:4])
    )


async def test_b_defect_reinjection_inert_grant_still_stages_no_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Denying retention re-introduces the per-job upload but still produces no staged second copy.

    The companion for a structural claim runs the other way from a policy scenario's: rather than showing the
    assertion can fail, it shows the state the diagnosis says is unreachable stays unreachable when the policy
    the loss is often blamed on is removed. A staged waiter appearing here would mean the tail-overlap loss
    really is a staging problem and this diagnosis is wrong.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_should_keep_model_resident",
        lambda self, dispatched_job, *, process_with_model, device_index: False,
    )
    world = _streak_world()
    staged_beside_resident: list[str] = []
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _STREAK_JOBS:
            job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        if world.vram_resident_lanes(_SDXL.name) and world.ram_staged_lanes(_SDXL.name):
            staged_beside_resident.append(f"tick {world.tick}")
        if world.completed_jobs >= len(jobs) == _STREAK_JOBS:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break

    assert world.weight_uploads == len(jobs), (
        "precondition: the reinjection must actually restore the per-job upload this diagnosis is about, "
        f"but the streak paid {world.weight_uploads} uploads for {len(jobs)} jobs"
    )
    assert not staged_beside_resident, (
        "with retention denied, a second copy was staged beside the running one at "
        f"{staged_beside_resident[:4]}; the per-job re-upload would then be closeable by staging, and the "
        "diagnosis that only same-slot reuse can remove it is wrong"
    )


# --------------------------------------------------------------------------------------------------------
# The legacy hatch: no grant may be recorded where the child unloads regardless
# --------------------------------------------------------------------------------------------------------


async def test_c_the_legacy_hatch_records_no_retained_resident() -> None:
    """Under the legacy unload regime no grant is made, so no slot is ever recorded as holding weights.

    The escape hatch runs the child's executor in the mode that returns the card at the end of every prompt,
    below anything a grant can suppress. A grant recorded there is a phantom: the parent's retained-resident
    map names weights the device does not hold, and three separate paths then act on it. The static fit
    charges the phantom against the card and denies a grant that would have fitted; the dispatch admission
    gate holds a load waiting for weights that are already gone; and same-model routing seats a successor on
    a slot that holds nothing, paying a full upload while calling it reuse.

    The scenario runs full job cycles rather than a single dispatch, because the record is written at the job
    boundary: a check made before any job completes cannot distinguish a refused grant from an unfinished one.
    """
    world = _streak_world(legacy_comfy_vram_unload=True)
    retention_observed: list[str] = []
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _LEGACY_JOBS:
            job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        if world.retained_residents():
            retention_observed.append(f"tick {world.tick}: {world.retained_residents()}")
        if world.completed_jobs >= len(jobs) == _LEGACY_JOBS:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break

    _assert_streak_drained(world, jobs, context="legacy hatch")
    assert not retention_observed, (
        "a slot was recorded as holding weights across a job under the regime where the child returns the "
        "card at the end of every prompt:\n    " + "\n    ".join(retention_observed[:4])
    )
    assert world.weight_uploads == len(jobs), (
        "precondition: under the legacy regime every job reloads its weights, so a run that uploaded "
        f"{world.weight_uploads} times for {len(jobs)} jobs is not exercising that regime"
    )


async def test_c_defect_reinjection_granting_under_the_hatch_records_a_phantom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the hatch no longer refusing grants, the parent records residency the device does not hold.

    Reinjected at the one decision the fix added: the retention verdict is evaluated with the hatch hidden
    from it and every other input untouched, so what fails is the refusal itself rather than the arithmetic
    around it. The observable is the phantom in full: a retained-resident record standing while the run's own
    upload count proves the weights were reloaded from host RAM every time.
    """
    original = InferenceScheduler._should_keep_model_resident

    def granting_under_the_hatch(
        self: InferenceScheduler,
        dispatched_job: ImageGenerateJobPopResponse,
        *,
        process_with_model: object,
        device_index: int | None,
    ) -> bool:
        bridge_data = self._runtime_config.bridge_data
        configured = bridge_data.legacy_comfy_vram_unload
        bridge_data.legacy_comfy_vram_unload = False
        try:
            return original(self, dispatched_job, process_with_model=process_with_model, device_index=device_index)
        finally:
            bridge_data.legacy_comfy_vram_unload = configured

    monkeypatch.setattr(InferenceScheduler, "_should_keep_model_resident", granting_under_the_hatch)
    world = _streak_world(legacy_comfy_vram_unload=True)
    retention_observed: list[str] = []
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _LEGACY_JOBS:
            job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        if world.retained_residents():
            retention_observed.append(f"tick {world.tick}: {world.retained_residents()}")
        if world.completed_jobs >= len(jobs) == _LEGACY_JOBS:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break

    assert retention_observed, (
        "granting under the hatch must produce the phantom the refusal exists to prevent, but no slot was "
        "ever recorded as holding weights"
    )
    assert world.weight_uploads == len(jobs), (
        "the phantom is only a phantom while the child really unloads: the run must still pay one upload per "
        f"job, and it paid {world.weight_uploads} for {len(jobs)}"
    )


# --------------------------------------------------------------------------------------------------------
# Device truth: the child's shortfall is computed against the card, not against its own view
# --------------------------------------------------------------------------------------------------------

_CHILD_VIEW_LIE_MB = 6144.0
"""How far a child's own free-VRAM view runs ahead of the card in these scenarios.

Six gigabytes is the order the process-local reading overstates a card whose driver has not returned freed
memory: enough that every shortfall a job's charges could raise reads as comfortably covered, which is what a
child computing against its own view concludes."""

_FOOTPRINT_UNDERSHOOT = 1.8
"""How much more of the card a job really wants than the scheduler's forecast priced it at.

Chosen so the parent's own defenses are all satisfied and none of them is the thing under test: the forecast
fits the job on the card with room, admission and residency accounting agree, and the load then asks for
almost the whole device. Below roughly 1.75 the true footprint still fits with the child's margin intact and
no shortfall arises anywhere, so the run would say nothing about who computes one."""

_TRUTHFUL_FREE_FLOOR_MB = _CHILD_FREE_MARGIN_MB - 1.0
"""Device free (MB) the card holds above while the child's shortfall is computed against device truth.

The child frees for its allocation plus its own margin, so the margin is exactly what a truthful shortfall
leaves standing; a megabyte of slack keeps the floor a statement about the mechanism rather than about float
arithmetic. A card below it was relieved by nobody."""

_TRUTHFUL_DUTY_FLOOR = 0.20
"""Fraction of the run's slot-time the streak must still spend sampling while fitting inside the card.

Relieving a shortfall out of the running job's own weights costs sampling speed, and refusing to dispatch
costs everything, so the floor is what stops either from being a way to satisfy the memory verdicts. The same
floor the retained-copy scenario states, since this is the same streak on the same card."""


def _blind_children_to_device_truth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip the parent's device reading off every inference dispatch this run sends.

    Reinjects the regime the fix replaced, at the field itself: the scheduler still measures, decides and
    dispatches exactly as it does now, and the only difference is that the child is told nothing about the
    card and is left computing its shortfall against its own view.
    """
    original_init = HordeInferenceControlMessage.__init__

    def without_device_truth(self: HordeInferenceControlMessage, **data: object) -> None:
        data["device_free_mb"] = None
        original_init(self, **data)

    monkeypatch.setattr(HordeInferenceControlMessage, "__init__", without_device_truth)


async def test_d_a_retention_streak_fits_the_card_on_device_truth() -> None:
    """A streak whose true footprint nearly fills the card stays off the paging cliff and keeps earning.

    This row encodes the failure in which retention leaves a footprint standing across job boundaries, and the last
    thing between that footprint and the device is the child's own shortfall arithmetic. Computed against the
    process-local view, which runs ahead of the card, the shortfall comes out too small; the child gives
    nothing back, allocates anyway, and free VRAM collapses to the paging cliff, where the governor saturates
    and the worker starts relieving the card by taking its own capacity down.

    The card here is asked for more than the forecast priced, so a shortfall genuinely arises and somebody has
    to answer it. Read as one positive statement and its consequences: the dispatch includes the parent's
    device reading, the child's relief comes out of its own footprint, the card keeps its margin, the governor
    never saturates, no lane is taken off the air, and the streak still drains on its first upload alone.
    """
    world = _streak_world(
        child_free_view_lie_mb=_CHILD_VIEW_LIE_MB,
        footprint_undershoot=_FOOTPRINT_UNDERSHOOT,
    )

    jobs = await _drive_streak(world, _SDXL)

    context = "device-truth streak"
    _assert_streak_drained(world, jobs, context=context)
    assert world.child_shortfall_frees, (
        f"{context}: no charge in the run ever raised a shortfall, so nothing here depends on who computes "
        f"one. {world.state_dump()}"
    )
    assert world.child_overcommits == [], (
        f"{context}: the card was committed past what it held at "
        f"{world.child_overcommits[:2]}, so a charge went on regardless of the shortfall it raised. "
        f"{world.state_dump()}"
    )
    assert world.weight_uploads == _STREAK_WEIGHT_UPLOADS, (
        f"{context}: the streak paid {world.weight_uploads} weight uploads for {len(jobs)} jobs, so fitting "
        f"the card cost the retained copy the streak is served from. {world.state_dump()}"
    )
    assert_free_floor(world, _TRUTHFUL_FREE_FLOOR_MB, context=context)
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)
    assert_duty_floor(world, _TRUTHFUL_DUTY_FLOOR, context=context)


async def test_d_defect_reinjection_a_child_blind_to_the_card_craters_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the dispatch carrying no device reading, the same streak drives the card onto the paging cliff.

    The reinjection is the pre-fix regime exactly: every decision the parent makes is unchanged and the child
    is simply not told what the card holds. Its shortfall then reads as covered, it relieves nothing, and the
    card's free figure and the governor's verdict both go where the incident took them.
    """
    _blind_children_to_device_truth(monkeypatch)
    world = _streak_world(
        child_free_view_lie_mb=_CHILD_VIEW_LIE_MB,
        footprint_undershoot=_FOOTPRINT_UNDERSHOOT,
    )

    jobs = await _drive_streak(world, _SDXL)

    assert world.child_overcommits, (
        "a child told nothing about the card must commit charges past what the card holds, which is the whole "
        f"of this defect; none was recorded. {world.state_dump()}"
    )
    assert world.child_shortfall_frees == [], (
        "a child computing its shortfall against an inflated view finds nothing to relieve, but it relieved "
        f"{world.child_shortfall_frees[:2]}"
    )
    assert world.min_device_free_mb < _TRUTHFUL_FREE_FLOOR_MB, (
        f"device free bottomed out at {world.min_device_free_mb:.0f}MB, still above the "
        f"{_TRUTHFUL_FREE_FLOOR_MB:.0f}MB floor the device-truth scenario asserts, so that floor would pass "
        f"on a tree whose dispatches carry no device reading. {world.state_dump()}"
    )
    assert GovernorState.SATURATED in world.governor_states, (
        "the card never reached governor saturated, so the scenario's governor verdict would pass unfixed "
        f"({world.completed_jobs} of {len(jobs)} jobs, low water {world.min_device_free_mb:.0f}MB)"
    )


async def test_d_a_truthful_child_view_needs_no_device_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child whose own view matches the card fits the same streak with no reading on the dispatch at all.

    The structural half of the diagnosis, and the reason the remedy is a reading rather than a policy: the
    same workload, the same footprint, the same absent device figure, and the only thing removed is the gap
    between what the child believes and what the card holds. It fits. The overcommit is therefore caused by
    the view being wrong, not by the load being too large for the card, and the fix belongs where the view is
    corrected rather than in anything that would decline the work.
    """
    _blind_children_to_device_truth(monkeypatch)
    world = _streak_world(child_free_view_lie_mb=0.0, footprint_undershoot=_FOOTPRINT_UNDERSHOOT)

    jobs = await _drive_streak(world, _SDXL)

    context = "truthful child view"
    _assert_streak_drained(world, jobs, context=context)
    assert world.child_overcommits == [], (
        f"{context}: a child whose view matches the card committed past it at {world.child_overcommits[:2]}, "
        f"so the crater does not depend on the view being wrong and this diagnosis is incomplete. "
        f"{world.state_dump()}"
    )
    assert_free_floor(world, _TRUTHFUL_FREE_FLOOR_MB, context=context)
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)


# --------------------------------------------------------------------------------------------------------
# Rotation order: a retained copy is served before a cold head is loaded over it
# --------------------------------------------------------------------------------------------------------

_ROTATION = (_SDXL, _SDXL_OTHER, _SD15, _SD15_OTHER)
"""The checkpoints a rotation cycles through: more models than the pool has lanes.

The live shape this is about is a handful of checkpoints rotating over a pool that cannot hold them all, which
is what makes a cold head's preload target a slot that is retaining a model the queue still wants. A rotation no
wider than the pool converges on a lane per model whatever the placement order is, so it cannot discriminate one
order from another; this is the narrowest rotation that can."""

_ROTATION_LANES = 4
"""Lanes the rotation runs over, wider than the two-lane default the rest of the module uses.

The reorder is admitted only where it costs the head nothing: the head must need a load and that load must have
somewhere to go other than the lane whose weights the reorder would keep. Two lanes with one of them retaining
cannot offer that second target, so the placement order there is the queue's own by construction and a scenario
run on it would measure nothing about the reorder. Sampling capacity stays at two, so the extra lanes are
staging room rather than concurrency."""

_ROTATION_JOBS = 16
"""Jobs in the rotation: four per checkpoint, so a model's residency has successors to be reused by."""

_ROTATION_SHAPE = (512, 512)
"""Generation size the rotation's jobs ask for.

Small enough that two checkpoints and a sampling window co-reside on a 16 GB card, which is the precondition
for the loss being an ordering one at all: where the card can hold only one of them, every cross-model
placement pays an upload no order can avoid."""

_ROTATION_UPLOAD_CEILING = 13
"""Weight uploads the rotation must come in under.

The reachable figure is one upload per residency episode rather than per job, and with four checkpoints over a
pool that holds a couple of them at a time each model takes several episodes to serve its four jobs. The
reordering run comes in at twelve of the sixteen the strict order pays, so the ceiling sits between the two:
below the one-per-job cost and above what the reordering run needs, stating the difference rather than pinning
a schedule."""

_ROTATION_DUTY_FLOOR = 0.06
"""Fraction of the run's slot-time the rotation must spend sampling.

The positive half of the upload verdict: an order that avoided uploads by declining to dispatch would pass a
ceiling on uploads and fail this. A rotation spends much of its time loading whatever the order, so the floor
is far below a same-model streak's; it is set under what the reordering run reaches and above what the strict
order does, so it discriminates as well as guards."""


async def _drive_rotation(
    world: _DispatchWorld,
    models: tuple[_ModelClass, ...] = _ROTATION,
    *,
    job_count: int = _ROTATION_JOBS,
) -> list[ImageGenerateJobPopResponse]:
    """Feed ``world`` a rotation through ``models``, keeping its queue full, and run until the work settles.

    The queue is refilled in strict rotation, so the pending window always holds a job for a model some slot is
    retaining and a job for a model no slot holds. That is the choice the placement order is about, and holding
    the queue at depth is what keeps it present on every cycle rather than only at the start.
    """
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0
    width, height = _ROTATION_SHAPE
    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < job_count:
            model = models[len(jobs) % len(models)]
            job = make_job_pop_response(model.name, width=width, height=height, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        if world.completed_jobs >= job_count:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break
    return jobs


async def test_e_a_rotation_serves_retained_copies_before_loading_a_cold_head_over_them() -> None:
    """A rotation wider than the lane pool serves what slots retain, where doing so costs the head nothing.

    This row encodes the failure in which retention held weights across the job boundary exactly as designed, and the
    placement order threw them away. The cold head is preloaded first and its target is whichever slot is free,
    so it lands on a slot retaining a model still in the queue; that model's next job then re-uploads onto the
    other slot, whose retained copy the following head evicts in turn. Two models trade lanes for the rest of
    the run and every job pays a full host-to-device upload for weights that were on the card moments earlier.

    Read as one positive statement and its consequences: where the head needs a load anyway and that load has a
    lane other than the retainer to go to, the job the retainer can already serve is seated first and the head's
    load runs alongside its sampling, so the run's uploads fall below one per job, the placement order engages
    rather than being incidental, every job still drains (the reordering is bounded, so a cold head is never
    traded away), and the card supports the co-residency that makes the reuse possible without saturating.
    """
    world = _streak_world(lane_count=_ROTATION_LANES)

    jobs = await _drive_rotation(world)

    context = "rotation order"
    _assert_streak_drained(world, jobs, context=context)
    assert world.weight_uploads <= _ROTATION_UPLOAD_CEILING, (
        f"{context}: the rotation paid {world.weight_uploads} weight uploads for {len(jobs)} jobs, at or near "
        "the one-per-job cost of loading each cold head over whichever slot was free. "
        f"{world.state_dump()}"
    )
    assert world.scheduler.retention.affinity_reorders > 0, (
        f"{context}: no job was ever seated ahead of the head by the placement order, so the upload count above "
        f"says nothing about it. {world.state_dump()}"
    )
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)
    assert_duty_floor(world, _ROTATION_DUTY_FLOOR, context=context)


async def test_e_defect_reinjection_strict_queue_order_reuploads_every_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the placement order back to the queue's own, the same rotation uploads once per job.

    Reinjected at the source the placement order reads: the scan is told no pending job is served by a retained
    copy, so nothing is ever promoted ahead of the head, and everything else (retention grants, admission,
    routing, the card) is untouched. What comes back is the strict order's schedule in full, a lane per queue
    position and an upload per job, which is what makes the ceiling above a measurement of the order rather than
    of the rotation.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_retention_affinity_candidates",
        lambda self, head_job: [],
    )
    world = _streak_world(lane_count=_ROTATION_LANES)

    jobs = await _drive_rotation(world)

    _assert_streak_drained(world, jobs, context="strict-order rotation")
    assert world.weight_uploads == len(jobs), (
        "under the strict queue order every job in the rotation must pay its own weight upload, which is the "
        f"cost the placement order exists to remove; it paid {world.weight_uploads} for {len(jobs)} jobs"
    )
    assert world.weight_uploads > _ROTATION_UPLOAD_CEILING, (
        f"the strict order came in at {world.weight_uploads} uploads, under the "
        f"{_ROTATION_UPLOAD_CEILING} ceiling the rotation scenario asserts, so that ceiling would pass on a "
        "tree whose placement order never seats a retained copy's job ahead of a cold head"
    )
    assert duty_fraction(world) < _ROTATION_DUTY_FLOOR, (
        f"the strict order reached {duty_fraction(world):.1%} duty, at or above the "
        f"{_ROTATION_DUTY_FLOOR:.1%} floor the rotation scenario asserts, so that floor would pass unfixed"
    )


async def test_e_with_nothing_retained_the_placement_order_is_the_queues_own() -> None:
    """Where no slot ever retains weights, the rotation is placed in queue order and nothing is reordered.

    The degradation guarantee the reordering has to carry: it is keyed to a retained copy a job can be served
    from at no upload, so a worker holding none of those (a cold start, the legacy unload regime, traffic with
    no repeat within the queue window) must schedule exactly as it did before. The legacy hatch is the
    strongest form of that, since the child returns the card at the end of every prompt whatever was asked, and
    it is checked by the reorder count rather than by the schedule alone: a run that reordered and happened to
    land on the same lanes would otherwise read as unchanged.
    """
    world = _streak_world(legacy_comfy_vram_unload=True)

    jobs = await _drive_rotation(world)

    context = "nothing retained"
    _assert_streak_drained(world, jobs, context=context)
    assert world.retained_residents() == {}, (
        f"{context}: a slot was recorded as retaining weights under the regime where the child returns the "
        f"card at the end of every prompt, so this run is not the no-retention case. {world.state_dump()}"
    )
    assert world.scheduler.retention.affinity_reorders == 0, (
        f"{context}: the placement order seated {world.scheduler.retention.affinity_reorders} job(s) ahead of a "
        f"head with nothing on the card to seat them onto. {world.state_dump()}"
    )
    assert world.weight_uploads == len(jobs), (
        f"{context}: with no retained copy to reuse every job must upload its own weights, and the run paid "
        f"{world.weight_uploads} for {len(jobs)} jobs"
    )


_COLD_HEAD_TICK_CEILING = 30
"""Ticks a cold head may spend waiting behind an unbroken stream of retained work before it samples.

The wait is bounded by the affinity window (tens of seconds) and by the skip ceiling, and this world's tick is
two seconds, so a head still waiting after this many ticks is bounded by neither: it is being traded away for
the retained work indefinitely, which is the one failure mode a placement preference must be incapable of."""


@pytest.mark.parametrize("max_threads", [1, 2], ids=["serial", "concurrent"])
async def test_e_a_cold_head_still_samples_behind_an_unbroken_stream_of_retained_work(max_threads: int) -> None:
    """A head whose model no slot holds is served even while every other pending job could reuse a retained copy.

    The hostile case for any placement preference: a slot is already retaining the stream's model when the cold
    head arrives, and the queue never stops offering more of that stream, so a preference with no bound would
    keep choosing it and the head would age out its ttl having never run. What stops that is that the placement
    order asks the same budget the resident-model bypass asks, so the head's window and its skip ceiling are
    spent by a reorder exactly as they are by a line-skip, and once spent no candidate is named at all: the
    retainer becomes an ordinary target again and the head's own model loads.

    Run at both sampling capacities because the head reaches its dispatch by different routes: at capacity 2 it
    can be passed by a dispatch onto a free lane, at capacity 1 nothing may be seated ahead of it at all.
    """
    world = _streak_world(max_threads=max_threads)
    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH:
            await world.pop(make_job_pop_response(_SDXL.name, width=512, height=512, ddim_steps=30))
        await world.step()
        if world.retained_residents():
            break
    assert world.retained_residents(), (
        f"precondition: the stream's model must be retained on a slot before the cold head arrives, or there is "
        f"nothing for the placement order to prefer over it. {world.state_dump()}"
    )

    cold_head = make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=30)
    await world.pop(cold_head)
    popped_at = world.tick

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH:
            await world.pop(make_job_pop_response(_SDXL.name, width=512, height=512, ddim_steps=30))
        await world.step()
        if world.dispatch_tick(cold_head) is not None:
            break

    head_tick = world.dispatch_tick(cold_head)
    assert head_tick is not None, (
        "the cold head never sampled while retained work kept arriving, so the placement preference has no "
        f"bound. {world.state_dump()}"
    )
    waited = head_tick - popped_at
    assert waited <= _COLD_HEAD_TICK_CEILING, (
        f"the cold head waited {waited} ticks behind the retained stream, past the "
        f"{_COLD_HEAD_TICK_CEILING}-tick ceiling its bounded wait allows. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Cycle-scoped selection: a rotation drains without help from the placement preference
# --------------------------------------------------------------------------------------------------------

_ROTATION_3 = (_SDXL, _SDXL_OTHER, _SD15)
"""A rotation one model wider than the lane pool, so a lane turns over every cycle of it.

Two models over two lanes converge on a lane each and nothing is ever displaced; four models (the rotation
above) displace so often that no queue position outlives a lane's residency. Three is the shape where a job's
model is resident when it is looked at and gone a tick later, which is what a selection cached across the
boundary that applies the child's report is wrong about."""

_ROTATION_3_JOBS = 18
"""Jobs in the rotation: six per checkpoint, so the rotation cycles several times over turned-over lanes."""

_ROTATION_3_TICK_CEILING = 120
"""Ticks the rotation may take to drain.

A rotation that keeps dispatching finishes in well under half this; a run that stops dispatching altogether
consumes the module's whole tick ceiling. The gap between the two is wide enough that this discriminates a
drain from a wedge without pinning a schedule."""

_ROTATION_3_DUTY_FLOOR = 0.05
"""Fraction of the run's slot-time the rotation must spend sampling.

The positive half of the drain verdict: a run that completed its jobs slowly enough would satisfy a count and
starve the card. This sits under what a rotation reaches while placing every job by the queue's own order and
far above what a stalled selection leaves."""


async def test_f_a_rotation_drains_when_no_placement_preference_reorders_it() -> None:
    """A rotation over turned-over lanes keeps dispatching with the placement preference taken out.

    This row encodes the failure in which selection may cache the job-and-lane pair it chose, so a cycle's look-ahead
    and its dispatch cannot disagree, and the cached pair's validity rests on the lane still holding that job's
    model. Applying the children's reports between cycles is what invalidates it: the lane gives its weights
    back, the pair becomes undispatchable, and while it is held every gate below it refuses the dispatch, so
    nothing clears the cache. Selection is then pinned to a job no lane can serve and never offers the head
    that a free lane is holding preloaded weights for. Both lanes idle with a full queue for the rest of the
    run.

    Read as one positive statement: dispatch selection is re-derived from the process state each cycle, so a
    rotation whose lanes turn over under it keeps finding the pending job some lane can serve, and the run
    drains while keeping the card fed. The companion below asserts the same drain with the placement preference
    neutered, because that preference is an upload optimisation and the queue must drain whether or not it
    engages: a liveness guarantee resting on a preference is one a configuration change can delete.
    """
    world = _streak_world()

    jobs = await _drive_rotation(world, _ROTATION_3, job_count=_ROTATION_3_JOBS)

    context = "three-model rotation"
    _assert_streak_drained(world, jobs, context=context)
    assert world.tick <= _ROTATION_3_TICK_CEILING, (
        f"{context}: the rotation took {world.tick} ticks to drain, past the {_ROTATION_3_TICK_CEILING}-tick "
        f"ceiling a run that keeps dispatching comes in under. {world.state_dump()}"
    )
    assert_duty_floor(world, _ROTATION_3_DUTY_FLOOR, context=context)
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)


async def test_f_a_rotation_drains_without_the_placement_preference(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same rotation drains with the placement preference told there is nothing to yield to.

    The preference reorders a cold head behind a job a lane retains the weights for, and that reordering is
    enough on its own to keep this rotation off the pair the stalled selection is reachable through. Neutering
    it is what makes the drain above a statement about selection rather than about which order happened to be
    chosen.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_retention_affinity_candidates",
        lambda self, head_job: [],
    )
    world = _streak_world()

    jobs = await _drive_rotation(world, _ROTATION_3, job_count=_ROTATION_3_JOBS)

    context = "unreordered three-model rotation"
    _assert_streak_drained(world, jobs, context=context)
    assert world.scheduler.retention.affinity_reorders == 0, (
        f"{context}: the placement order reordered {world.scheduler.retention.affinity_reorders} time(s) though "
        f"the preference was neutered, so this run is not the unreordered case. {world.state_dump()}"
    )
    assert world.tick <= _ROTATION_3_TICK_CEILING, (
        f"{context}: the rotation took {world.tick} ticks to drain, past the {_ROTATION_3_TICK_CEILING}-tick "
        f"ceiling a run that keeps dispatching comes in under. {world.state_dump()}"
    )
    assert_duty_floor(world, _ROTATION_3_DUTY_FLOOR, context=context)


async def test_f_defect_reinjection_selection_outliving_its_cycle_wedges_the_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Let the cached selection outlive its premises and the same rotation stops keeping the card fed.

    Two guards keep a cached line-skip pair honest: the cycle boundary discards it before the tick that
    applies the children's reports, and the premise-level revalidation refuses a pair whose target no longer
    holds the job's model. Reinjected at both, with the placement preference neutered alongside so nothing
    reorders the rotation off the pair, the rotation spends its run pinned to a job no lane can serve: it
    misses the tick ceiling several times over and its duty falls under the floor. Each guard alone prevents
    that, so the ceiling and floor above are a measurement of the pair of them.

    The jobs do eventually drain, because the stalled pair is broken by the starvation backstops rather than
    by selection re-deriving itself. That is why what this asserts is the scenario's own drain verdict (a
    bounded schedule at a duty the card earns from) rather than a queue that never moves: a wedge a backstop
    escapes from after minutes is still the failure this scenario exists to keep out.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_retention_affinity_candidates",
        lambda self, head_job: [],
    )
    monkeypatch.setattr(InferenceScheduler, "begin_scheduling_cycle", lambda self: None)

    def _residency_blind_validation(self: InferenceScheduler, cached: NextJobAndProcess) -> bool:
        cached_job = cached.next_job
        return (
            cached_job in self._job_tracker.jobs_pending_inference
            and cached_job not in self._job_tracker.jobs_in_progress
            and cached.process_with_model.can_accept_job()
        )

    monkeypatch.setattr(InferenceScheduler, "_line_skip_cache_valid", _residency_blind_validation)
    world = _streak_world()

    await _drive_rotation(world, _ROTATION_3, job_count=_ROTATION_3_JOBS)

    assert world.tick > _ROTATION_3_TICK_CEILING, (
        f"a selection allowed to outlive its cycle drained the rotation in {world.tick} ticks, inside the "
        f"{_ROTATION_3_TICK_CEILING}-tick ceiling the scenario asserts, so that ceiling would pass on a tree "
        f"that never re-derives it. {world.state_dump()}"
    )
    assert duty_fraction(world) < _ROTATION_3_DUTY_FLOOR, (
        f"the stalled rotation reached {duty_fraction(world):.1%} duty, at or above the "
        f"{_ROTATION_3_DUTY_FLOOR:.1%} floor the rotation scenario asserts, so that floor would pass unfixed"
    )


# --------------------------------------------------------------------------------------------------------
# The slow release: a rung that is working is not graded a failure for landing after the next sample
# --------------------------------------------------------------------------------------------------------

_SAFETY_READINESS_SECONDS = 30.0
"""How long one safety placement flip takes to reach readiness in these rows.

A safety child has to import the inference stack and materialise the classifier weights before it can clear a
single image, so a pause and its restore cost the pipeline this window twice. Modelling it is what makes an
in-flight placement rebuild observable, rather than collapsing a flip to an instant nothing can happen during."""

_SAFETY_LOAD_TRANSIENT_MB = 2000.0
"""How much more than its at-rest footprint safety charges the card while a restore is materialising.

The classifier weights are read and copied before the process settles, so the peak a restore imposes is above
the figure a fit priced it at, and a restore onto a card with barely enough room re-trips whatever evicted
safety in the first place."""

_UNLOAD_RELEASE_SECONDS = 5.0
"""Seconds between the parent sending an unload and the card getting the memory back in these scenarios.

An unload is an IPC the child services between its own allocations, after which the driver returns the block,
so a checkpoint-sized give-back lands seconds after the command rather than as the actuator returns. Five
seconds is the low end of what such a release costs and is already several governor samples at this module's
tick, which is the whole of what a sample-counted verification window gets wrong."""

_PRESSURE_JOBS = 24
"""Jobs driven through the slow-release scenarios: enough saturation episodes that a per-episode claim has a
population to be true of, rather than describing one dip."""

_PRESSURE_TICKS = 300
"""Ticks the slow-release scenarios run for, which at this module's tick is ten simulated minutes."""

_THRASH_JOBS = 48
"""Jobs driven through the thrash scenario: twice the slow-release load, so recurring pressure spans the whole
run rather than a burst at the start."""

_THRASH_TICKS = 900
"""Ticks the thrash scenario runs for: thirty simulated minutes, several times the safety rung's own dwell.

The signature being forbidden is a safety process ended and rebuilt every couple of minutes, so the run has to
be long enough that a worker doing that shows several cycles and a worker holding its dwell does not."""

_THRASH_DDIM_STEPS = 50
"""Steps per job in the thrash scenario, long enough that a saturation episode outlasts the teardown dwell.

The ladder holds its lane pauses and the safety move until saturation has persisted for
``_TEARDOWN_VERIFICATION_BASE_SECONDS``, so a scenario about how often safety is cycled needs episodes that
reach that rung at all. A thirty-step sampling window ends each episode inside the dwell."""

_SHORT_BUDGET_BASE_SECONDS = 2.0 * _TICK_SECONDS
"""The in-process verification allowance a sample-counted window amounts to, for the defect reinjections."""

_SHORT_BUDGET_TEARDOWN_SECONDS = 3.0 * _TICK_SECONDS
"""The teardown verification allowance a sample-counted window amounts to, for the defect reinjections."""


def _reinject_sample_counted_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the verification window back to what a fixed couple of governor samples buys.

    The pre-fix grading exactly: a rung is given a flat couple of samples' worth of time whatever it promised
    and whatever the hardware needs, so a working release is judged to have freed nothing.
    """
    monkeypatch.setattr(reclaim_ladder_module, "_VERIFICATION_BASE_SECONDS", _SHORT_BUDGET_BASE_SECONDS)
    monkeypatch.setattr(reclaim_ladder_module, "_VERIFICATION_SECONDS_PER_GB", 0.0)
    monkeypatch.setattr(
        reclaim_ladder_module,
        "_TEARDOWN_VERIFICATION_BASE_SECONDS",
        _SHORT_BUDGET_TEARDOWN_SECONDS,
    )
    monkeypatch.setattr(reclaim_ladder_module, "_TEARDOWN_VERIFICATION_SECONDS_PER_GB", 0.0)


def _pressure_world(
    *,
    card: _CardClass = _CARD_16GB,
    unload_release_seconds: float = _UNLOAD_RELEASE_SECONDS,
) -> _DispatchWorld:
    """Build the closed-loop world the reclaim scenarios run on: a card that recurringly crosses the cliff.

    Safety sits on the card and the operator permits it to be moved off, so the ladder has its full depth and a
    run can say what reaching the deepest rung costs. Sampling is serial, which keeps an idle resident on the
    other lane for the ladder's cheap rungs to name.

    Getting the card over the cliff is the point: reclaim is what a worker does once every gate ahead of it has
    already been beaten, so a scenario about reclaim has to put the card there. The lever is the one the
    device-truth scenarios above characterise, a job that really wants more of the device than the forecast
    priced run by a child computing its shortfall against its own view, and callers arm it with
    :func:`_blind_children_to_device_truth`. What the ladder does about a card in that state is independent of
    how it got there.
    """
    return _DispatchWorld(
        card=card,
        lane_count=2,
        max_threads=1,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        service_contexts=True,
        safety_off_gpu_allowed=True,
        child_free_view_lie_mb=_CHILD_VIEW_LIE_MB,
        footprint_undershoot=_FOOTPRINT_UNDERSHOOT,
        unload_release_delay_seconds=unload_release_seconds,
        safety_readiness_seconds=_SAFETY_READINESS_SECONDS,
        safety_load_transient_mb=_SAFETY_LOAD_TRANSIENT_MB,
    )


_PRESSURE_WORKLOAD: dict[str, tuple[tuple[_ModelClass, ...], tuple[int, int]]] = {
    _CARD_16GB.label: ((_SDXL, _SD15), (1024, 1024)),
    _CARD_24GB.label: ((_SDXL, _SDXL_OTHER), (1024, 1024)),
}
"""The rotation and generation size each card class is driven with.

Sized per card so every class runs the regime the scenario is about: two checkpoints the card can hold at once
(so a lane retains an idle resident for the ladder to name) and a sampling window large enough to take the card
over its hard floor. One workload cannot do both on cards this far apart, and the sizes are what make the run a
statement about the verification budget rather than about one card's arithmetic."""

_SLOW_RELEASE_WORKLOAD: dict[str, tuple[tuple[_ModelClass, ...], tuple[int, int], int]] = {
    _CARD_16GB.label: ((_SD15, _SD15_OTHER), (1280, 1280), 120),
    _CARD_24GB.label: (*_PRESSURE_WORKLOAD[_CARD_24GB.label], 30),
}
"""The rotation, generation size and step count the slow-release scenario drives each card class with.

The graded release is the unload of a copy retained on one lane while the other lane samples, so each card needs
two checkpoints that fit side by side at their priced footprint and cross the hard floor at their real one. The
24 GB card's pressure workload does that. On the 16 GB card an SDXL job fills the card by itself, so the dispatch
evicts any copy retained beside it and the ladder has nothing on the card to release. Two SD 1.5 checkpoints at
1280x1280 fit that card's forecast together and cross its floor. At 120 steps the sampling window outlasts the
unload's release delay, so the free memory the rung is credited with is its own release and not the end of the
job beside it."""


async def _drive_pressure(
    world: _DispatchWorld,
    *,
    job_count: int,
    ticks: int,
    models: tuple[_ModelClass, ...] | None = None,
    shape: tuple[int, int] | None = None,
    ddim_steps: int = 30,
    queue_depth: int = _QUEUE_DEPTH,
) -> None:
    """Keep ``world``'s queue full with a rotation for ``ticks``, so pressure recurs rather than happens once.

    The rotation is what keeps an idle resident on the lane that is not sampling, so the ladder has a resident
    rung to issue; refilling the queue for the whole run is what makes the card cross the cliff repeatedly.
    ``queue_depth`` is how many jobs are held pending; a feed of one leaves nothing pending at each dispatch.
    """
    if models is None or shape is None:
        # Only a caller that leaves the workload to the card class needs the per-card table; one that names both
        # (a row about a card class the table does not cover) must not be held to having an entry there.
        configured_models, configured_shape = _PRESSURE_WORKLOAD[world.card.label]
        models = models or configured_models
        shape = shape or configured_shape
    width, height = shape
    popped = 0
    for _ in range(ticks):
        while len(world.job_tracker.jobs_pending_inference) < queue_depth and popped < job_count:
            model = models[popped % len(models)]
            await world.pop(make_job_pop_response(model.name, width=width, height=height, ddim_steps=ddim_steps))
            popped += 1
        await world.step()


def _saturation_episodes(world: _DispatchWorld) -> list[tuple[int, int]]:
    """Return each maximal run of consecutive SATURATED ticks as an inclusive ``(first, last)`` tick span.

    An episode is the unit the reclaim ladder works in: one crossing of the hard floor, one frozen ladder, one
    escalation sequence. Reading them off the governor series is what lets a scenario state a claim per episode
    rather than over a run's undifferentiated actuation list.
    """
    spans: list[tuple[int, int]] = []
    first: int | None = None
    for tick, state in enumerate(world.governor_states, start=1):
        if state is GovernorState.SATURATED and first is None:
            first = tick
        elif state is not GovernorState.SATURATED and first is not None:
            spans.append((first, tick - 1))
            first = None
    if first is not None:
        spans.append((first, len(world.governor_states)))
    return spans


def _escalations_while_a_release_is_in_flight(world: _DispatchWorld) -> list[str]:
    """Every teardown rung issued while an unload the engine had already ordered was still landing.

    The signature of grading a rung on a clock the hardware cannot meet: the engine gave back a checkpoint, the
    driver had not finished returning it, and the engine had already moved on to stopping a lane or taking
    safety off the card. Each unload is paired with the tick the world booked its release, so this says the
    engine escalated before the release could have completed rather than merely that it escalated: a rung whose
    promise was met by the time it was graded is not a misjudgement whatever came next.
    """
    releases = list(world.unload_releases)
    in_flight: list[tuple[int, int, int]] = []
    for actuation in world.ladder_actuations:
        if actuation.kind is not ReclaimRungKind.UNLOAD_IDLE_MODEL:
            continue
        landed_at = next(
            (tick for tick, lane in releases if lane == actuation.target_process_id and tick > actuation.tick),
            None,
        )
        if landed_at is not None:
            in_flight.append((actuation.tick, landed_at, actuation.target_process_id or -1))
    # The rungs the ladder reaches only by escalating past its idle-resident releases: the lane pauses, the
    # safety move, and the in-place safety weight demotion that sits just before it. Any of them issued while
    # an ordered unload is still landing is the engine grading that unload on a clock the hardware cannot meet.
    escalation_kinds = LANE_TEARDOWN_RUNGS | {SAFETY_TEARDOWN_RUNG, ReclaimRungKind.DEMOTE_SAFETY_WEIGHTS}
    breaches: list[str] = []
    for actuation in world.ladder_actuations:
        if actuation.kind not in escalation_kinds:
            continue
        for issued_at, landed_at, lane in in_flight:
            if issued_at < actuation.tick < landed_at:
                breaches.append(
                    f"tick {actuation.tick}: {actuation.kind.value} while the unload issued to lane {lane} at "
                    f"tick {issued_at} was still landing (its charge came off the card at tick {landed_at})",
                )
                break
    return breaches


def _assert_slow_release_was_not_misjudged(world: _DispatchWorld, *, context: str) -> None:
    """Assert the run's reclaim gave every rung the time its release needed and still relieved the card."""
    unloads = [a for a in world.ladder_actuations if a.kind is ReclaimRungKind.UNLOAD_IDLE_MODEL]
    assert unloads, (
        f"{context}: the ladder never gave back an idle resident, so this run says nothing about how a slow "
        f"release is graded. {world.state_dump()}"
    )
    assert world.reclaim_ladder.verification_shortfalls == 0, (
        f"{context}: {world.reclaim_ladder.verification_shortfalls} rung(s) were recorded as having freed less "
        f"than they promised on a card where every rung the engine issued did what it was asked. "
        f"{world.state_dump()}"
    )
    breaches = _escalations_while_a_release_is_in_flight(world)
    assert not breaches, (
        f"{context}: the engine escalated past a release it had already ordered and that had not yet had time "
        "to land:\n    " + "\n    ".join(breaches[:4])
    )
    ordered_relief = [
        first for first, last in _saturation_episodes(world) if any(first <= a.tick <= last for a in unloads)
    ]
    assert ordered_relief, (
        f"{context}: no saturation episode contained the unload rung(s) recorded, so the reclaim measured here "
        f"was not the reclaim those episodes ordered. {world.state_dump()}"
    )
    assert world.governor_states[-1] is not GovernorState.SATURATED, (
        f"{context}: the card ended the run still over the cliff, so the reclaim it ordered never relieved it. "
        f"{world.state_dump()}"
    )


@pytest.mark.parametrize("card", [_CARD_16GB, _CARD_24GB], ids=["16gb", "24gb"])
async def test_g_a_slow_release_is_not_graded_a_failed_rung(
    card: _CardClass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reclaim rung whose memory lands seconds later is verified rather than escalated past, on any card.

    This row encodes the failure in which no rung frees synchronously. An unload is a message the child services
    between its own allocations, and the driver returns a checkpoint-sized block over the seconds that follow; a lane
    pause returns nothing until the OS has torn the process down. An engine that grades a rung on a fixed
    number of governor samples therefore reads every working release as having freed nothing, records a
    shortfall against the tenant it named, and escalates. On a control loop that samples faster than the driver
    frees, that walks the whole ladder down to taking safety off the card inside the window the first rung's
    memory was going to arrive in, and the card then recovers from the rung that was declared failed.

    Read as one positive statement and its consequences: a rung keeps its verification budget for as long as it
    keeps realizing free, so no rung in the run is graded short, no teardown is issued while a release the
    engine ordered is still in flight, and the episodes that ordered one still end.

    Run across the card classes operators actually have, because the budget a release needs scales with the
    bytes being released: a verdict that only holds on the card it was measured on is a constant in disguise.

    The release being graded is the ladder's unload of a copy retained on the idle lane. The end-of-job
    evictor moves an unretained copy to host RAM, so a retained copy is the only idle copy on the card. Each
    lane's first round is refused retention on an empty dispatch history; from its second round the lane keeps
    its model, the other lane's job samples beside that copy, and the card crosses its floor with the retained
    copy as the idle resident the ladder names. The feed holds one job at a time.
    """
    _blind_children_to_device_truth(monkeypatch)
    world = _pressure_world(card=card)
    models, shape, ddim_steps = _SLOW_RELEASE_WORKLOAD[card.label]

    await _drive_pressure(
        world,
        job_count=_PRESSURE_JOBS,
        ticks=_PRESSURE_TICKS,
        models=models,
        shape=shape,
        ddim_steps=ddim_steps,
        queue_depth=1,
    )

    _assert_slow_release_was_not_misjudged(world, context=f"slow release on {card.label}")


@pytest.mark.parametrize("card", [_CARD_16GB, _CARD_24GB], ids=["16gb", "24gb"])
async def test_g_defect_reinjection_a_sample_counted_window_escalates_past_a_working_rung(
    card: _CardClass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the verification budget cut to what a couple of samples buy, the same run escalates past its own relief.

    Reinjected at the budget alone: the engine, the ladder order, the workload and the card are untouched, and
    the only difference is that a rung is given less time than the hardware needs to return the memory. What
    comes back is the pre-fix regime in full: working rungs recorded as shortfalls and teardown rungs issued
    while the release that was going to relieve the card is still arriving. It fails on every card class, which
    is what makes the scaled budget the thing the scenario above measures rather than one card's arithmetic.
    """
    _blind_children_to_device_truth(monkeypatch)
    _reinject_sample_counted_verification(monkeypatch)
    world = _pressure_world(card=card)
    models, shape, ddim_steps = _SLOW_RELEASE_WORKLOAD[card.label]

    await _drive_pressure(
        world,
        job_count=_PRESSURE_JOBS,
        ticks=_PRESSURE_TICKS,
        models=models,
        shape=shape,
        ddim_steps=ddim_steps,
        queue_depth=1,
    )

    assert _escalations_while_a_release_is_in_flight(world), (
        "the engine never escalated while one of its own releases was still landing, so the in-flight verdict "
        f"the scenario asserts would pass on a tree that grades rungs by sample count. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Safety thrash: the deepest rung is a process cycle, so it is spent at most once per dwell
# --------------------------------------------------------------------------------------------------------


def _reinject_undwelt_safety_placement(monkeypatch: pytest.MonkeyPatch, world: _DispatchWorld) -> None:
    """Price a safety placement flip at nothing, which is what counting control cycles amounted to.

    The pre-fix band was a couple of control cycles to leave the card and a handful to come back. At a
    sub-second control loop that is a fraction of a second of evidence against a rebuild measured in tens of
    seconds, so the respawn window itself decided the next flip. Reinjected as a zero flip cost, which is the
    same statement without depending on how fast the row's ticks are.
    """
    monkeypatch.setattr(world.lifecycle, "safety_readiness_latency_seconds", lambda: 0.0)


def _safety_cycle_gaps(world: _DispatchWorld) -> list[float]:
    """Seconds between each pair of consecutive safety-off-GPU actuations in the run."""
    times = [when for _tick, when, _owner in world.safety_pause_events]
    return [later - earlier for earlier, later in zip(times, times[1:], strict=False)]


async def test_h_recurring_pressure_cycles_safety_at_most_once_per_dwell(monkeypatch: pytest.MonkeyPatch) -> None:
    """A card under recurring pressure moves safety off the GPU at most once per cooldown, and readmits it slowly.

    This row encodes the failure in which moving safety off the card ends the safety process, and the placement policy
    rebuilds it once the card fits it again, so the rung and its restore together are a full process cycle that
    stalls result submission while the rebuild runs. Nothing bounded how often that could be spent: every
    pressure episode reached the rung again within seconds, and every restore was taken on the first cycle the
    instantaneous gates passed, which is the moment the pause's own relief made them pass. A worker under
    recurring pressure then spends its session rebuilding safety, buying each time exactly the relief the
    previous cycle had already failed to hold.

    The rung has a minimum hold time, so consecutive safety
    actuations are a cooldown apart however often the card saturates; a ladder-owned pause earns its restore
    with the same sustained-fit evidence the placement policy requires rather than on the first passing sample;
    and the run still completes work, so the dwell is not bought by a worker that stopped serving.
    """
    _blind_children_to_device_truth(monkeypatch)
    world = _pressure_world()

    await _drive_pressure(world, job_count=_THRASH_JOBS, ticks=_THRASH_TICKS, ddim_steps=_THRASH_DDIM_STEPS)

    context = "safety thrash"
    assert len(_saturation_episodes(world)) > 1, (
        f"{context}: the card saturated at most once, so nothing here would have asked for a second safety "
        f"cycle whatever the dwell was. {world.state_dump()}"
    )
    assert world.safety_pause_events, (
        f"{context}: safety was never taken off the card, so the run says nothing about how often that may "
        f"happen. {world.state_dump()}"
    )
    assert world.safety_restore_events, (
        f"{context}: safety never came back, so the run buys its dwell by leaving the worker without an "
        f"on-GPU safety process rather than by pacing the cycle. {world.state_dump()}"
    )
    ladder_owned = [owner for _tick, _when, owner in world.safety_pause_events if owner is PauseOwner.RECLAIM_LADDER]
    assert ladder_owned, (
        f"{context}: no safety pause was the ladder's, so the run does not exercise the ladder rung's dwell "
        f"or a ladder-owned restore. Owners: {[owner.name for _t, _w, owner in world.safety_pause_events]}. "
        f"{world.state_dump()}"
    )
    cooldown_seconds = reclaim_ladder_module._SAFETY_RUNG_COOLDOWN_SECONDS
    # A gap list is empty when only one pause happened, so it cannot by itself say the dwell paced anything;
    # bound the count directly by what the run's length allows under the cooldown.
    max_pauses_allowed = int((_THRASH_TICKS * _TICK_SECONDS) // cooldown_seconds) + 1
    assert len(world.safety_pause_events) <= max_pauses_allowed, (
        f"{context}: safety was taken off the card {len(world.safety_pause_events)} times in a run whose length "
        f"allows at most {max_pauses_allowed} under a {cooldown_seconds:.0f}s cooldown. {world.state_dump()}"
    )
    short_gaps = [gap for gap in _safety_cycle_gaps(world) if gap < cooldown_seconds]
    assert not short_gaps, (
        f"{context}: safety was cycled again {[f'{gap:.0f}s' for gap in short_gaps]} after the previous cycle, "
        f"inside its {cooldown_seconds:.0f}s dwell. Pauses at "
        f"{[f'{when:.0f}' for _t, when, _o in world.safety_pause_events]}. {world.state_dump()}"
    )
    restore_dwell_seconds = SAFETY_READINESS_LATENCY_FLOOR_SECONDS * SAFETY_PLACEMENT_RESTORE_DWELL_FACTOR
    for (_pause_tick, paused_at, _owner), (_restore_tick, restored_at) in zip(
        world.safety_pause_events,
        world.safety_restore_events,
        strict=False,
    ):
        assert restored_at - paused_at >= _SAFETY_READINESS_SECONDS, (
            f"{context}: safety was put back on the card {restored_at - paused_at:.0f}s after it was taken off, "
            f"inside the {_SAFETY_READINESS_SECONDS:.0f}s the replacement process needs to reach readiness, so "
            f"the flip was undone by the rebuild it was still waiting on. {world.state_dump()}"
        )
        assert restored_at - paused_at >= restore_dwell_seconds, (
            f"{context}: safety was put back on the card {restored_at - paused_at:.0f}s after the ladder took "
            f"it off, inside the {restore_dwell_seconds:.0f}s of forecast headroom a restore has to earn. "
            f"{world.state_dump()}"
        )
    assert world.completed_jobs > 0, (
        f"{context}: the run completed no jobs, so the dwell above was bought by a worker that stopped serving. "
        f"{world.state_dump()}"
    )


async def test_h_defect_reinjection_an_undwelt_safety_rung_thrashes_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the dwell removed, the same workload ends and rebuilds the safety process every couple of minutes.

    Reinjected at the dwells and the grading window together, because that is the set that produced the
    signature: the shorter window sends every episode to the deepest rung, the absent rung cooldown lets every
    episode spend it, and a restore that earns nothing hands the card straight back into the pressure that
    evicted safety. What fails is how often the cycle happens rather than the fact that one ever does.
    """
    dwell_seconds = reclaim_ladder_module._SAFETY_RUNG_COOLDOWN_SECONDS
    _blind_children_to_device_truth(monkeypatch)
    monkeypatch.setattr(reclaim_ladder_module, "_SAFETY_RUNG_COOLDOWN_SECONDS", 0.0)
    _reinject_sample_counted_verification(monkeypatch)
    world = _pressure_world()
    _reinject_undwelt_safety_placement(monkeypatch, world)

    await _drive_pressure(world, job_count=_THRASH_JOBS, ticks=_THRASH_TICKS)

    gaps = _safety_cycle_gaps(world)
    assert gaps, (
        "an undwelt safety rung must be spent more than once over a run of recurring pressure, which is the "
        f"whole of this defect; it was spent {len(world.safety_pause_events)} time(s). {world.state_dump()}"
    )
    assert min(gaps) < dwell_seconds, (
        f"the closest pair of safety cycles was {min(gaps):.0f}s apart, still outside the {dwell_seconds:.0f}s "
        "dwell the scenario asserts, so that dwell would pass on a tree that has none"
    )


# --------------------------------------------------------------------------------------------------------
# Displaced residency: no record of weights a lane has given up may hide its model from the preload pass
# --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("max_threads", [1, 2], ids=["serial", "concurrent"])
async def test_i_a_rotation_restages_the_model_whose_lane_was_loaded_over(max_threads: int) -> None:
    """A rotation whose lanes are loaded over each other keeps staging the displaced models and drains.

    This row encodes the failure in which residency is recorded twice, once on the lane and once in a model-keyed map,
    and loading a lane over rewrites only the first. The displaced model's map entry survives naming a lane that
    holds something else, the preload pass counts that map in its already-loaded set, and the displaced
    model's pending job is therefore treated as served and never staged onto a free lane. What is left
    dispatchable is a job some lane does hold, which is not the head; the head-protection hold correctly
    withholds it so the head keeps the room it needs, and the head is one no pass will ever load. Both lanes
    idle, the queue stays full, and the card sits almost entirely free with nothing being reclaimed, because
    nothing is short of memory.

    The invariant, and the reason a hold is not the thing to relax: a hold may wait on a head, but no state
    the hold itself sustains may be what stops that head. The two residency records are reconciled every
    pass, so a lane loaded over leaves no record of weights it has given up, the displaced model is staged
    again, and the head that the hold defers to arrives. Read as one positive statement and its
    consequences: the parent does not record weights that are not held by any lane, every job reaches sampling, and
    the rotation drains inside a bounded schedule at a duty the card earns from.

    Run at both sampling capacities: the wedge is reached whether or not a second job may sample, so a fix
    verified at one of them says nothing about the operator posture that runs the other.
    """
    world = _streak_world(max_threads=max_threads)
    outlived_a_pass: list[str] = []
    standing: set[str] = set()
    jobs: list[ImageGenerateJobPopResponse] = []
    settling = 0
    width, height = _ROTATION_SHAPE

    for _ in range(_MAX_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _ROTATION_3_JOBS:
            model = _ROTATION_3[len(jobs) % len(_ROTATION_3)]
            job = make_job_pop_response(model.name, width=width, height=height, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
        # A record is written as the load is commanded and reconciled by the next pass over the queue, so what
        # the invariant forbids is one that is still standing after a pass has run, not one seen mid-tick.
        current = set(world.phantom_model_records())
        outlived_a_pass.extend(f"tick {world.tick}: {record}" for record in sorted(current & standing))
        standing = current
        if world.completed_jobs >= _ROTATION_3_JOBS:
            settling += 1
            if settling >= _SETTLE_TICKS:
                break

    context = f"displaced residency ({max_threads} sampling slot(s))"
    _assert_streak_drained(world, jobs, context=context)
    assert not outlived_a_pass, (
        f"{context}: the parent kept recording a model as held on a lane that holds another one, across a "
        "pass that should have reconciled it:\n    " + "\n    ".join(outlived_a_pass[:4])
    )
    assert world.tick <= _ROTATION_3_TICK_CEILING, (
        f"{context}: the rotation took {world.tick} ticks to drain, past the {_ROTATION_3_TICK_CEILING}-tick "
        f"ceiling a run that keeps dispatching comes in under. {world.state_dump()}"
    )
    assert_duty_floor(world, _ROTATION_3_DUTY_FLOOR, context=context)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the reinjected displaced record no longer wedges the rotation: every job samples and reclaims are "
        "ordered, so a path other than the record's reconciliation now routes the head's jobs onto a lane; "
        "the row needs that path found and the reinjection re-scoped before it can prove the defect again"
    ),
)
@pytest.mark.parametrize("max_threads", [1, 2], ids=["serial", "concurrent"])
async def test_i_defect_reinjection_a_displaced_record_hides_the_head_from_the_preload_pass(
    max_threads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the displaced record left standing, the same rotation stops dispatching on a nearly empty card.

    Reinjected at the reconciliation alone: the lane is still rewritten, the map is still written, and the
    only difference is that a record naming a lane which holds another model is no longer read as describing
    weights nothing holds. What comes back is the wedge in full, and its signature is what distinguishes it
    from ordinary memory pressure: jobs pending against idle lanes, a card with most of its memory free, and
    no reclaim ordered at all, because nothing in the worker believes it is short of anything.

    The displaced record only forms when the lane loaded over holds an unretained copy: a retained one is
    reclaimed before the load, and that unload reconciles the record. The rotation keeps the displaced model
    in the queue, which earns it retention, so the row holds retention off through the legacy unload hatch
    and measures the reconciliation it names.
    """
    monkeypatch.setattr(HordeProcessInfo, "holds_different_model", lambda self, model_name: False)
    world = _streak_world(max_threads=max_threads, legacy_comfy_vram_unload=True)

    jobs = await _drive_rotation(world, _ROTATION_3, job_count=_ROTATION_3_JOBS)

    unsampled = [str(job.id_)[:8] for job in jobs if world.dispatch_tick(job) is None]
    assert unsampled, (
        "a record of weights no lane holds must keep its model's jobs out of the preload pass entirely, which "
        f"is the whole of this defect; every job sampled. {world.state_dump()}"
    )
    assert world.job_tracker.jobs_pending_inference and not world.job_tracker.jobs_in_progress, (
        "the wedge idles every lane against a queue that still holds work; a run with a job sampling or an "
        f"empty queue is a slow rotation rather than this defect. {world.state_dump()}"
    )
    assert world.device_free_mb() > world.card.total_mb / 2, (
        f"the card ended with only {world.device_free_mb():.0f}MB of {world.card.total_mb:.0f}MB free, so this "
        f"run stopped for want of memory rather than for want of a record being reconciled. {world.state_dump()}"
    )
    assert world.reclaim_commands == 0, (
        f"the worker ordered {world.reclaim_commands} reclaim(s) while wedged, so something did believe the "
        f"card was short; this defect wedges a worker that believes it has everything it needs. "
        f"{world.state_dump()}"
    )
    assert duty_fraction(world) < _ROTATION_3_DUTY_FLOOR, (
        f"the wedged rotation reached {duty_fraction(world):.1%} duty, at or above the "
        f"{_ROTATION_3_DUTY_FLOOR:.1%} floor the scenario asserts, so that floor would pass unfixed"
    )


# --------------------------------------------------------------------------------------------------------
# Held components: an idle lane's device-warm tenancy is still the card's, and something must ask for it back
# --------------------------------------------------------------------------------------------------------

_HELD_COMPONENT_MB = 6600.0
"""Device-warm component weights one idle lane carries in these scenarios.

Sized so two such lanes and three live contexts leave a 16 GB card with about a gigabyte free: enough that
nothing is broken until a head has to materialise, and far short of what one does."""

_HELD_COMPONENT_LANES = 2
"""Idle lanes carrying that tenancy: two, so the card's shortfall cannot be met by reclaiming one of them."""

_HELD_COMPONENT_DISPATCH_TICKS = 12
"""Ticks the head may take to reach sampling once the card is packed with idle held components.

A reclaim is an IPC the child services and a driver-side release that lands on a following tick, and the
hold re-asks each scheduling pass, so a couple of ticks is the floor and this is several times it. What it
excludes is a hold that waits for a fit nothing is producing."""

_HELD_COMPONENT_FREE_FLOOR_MB = 1024.0
"""Device free (MB) the card must hold above once the head has been let onto it.

The child's own margin: a card taken below it was committed against something other than device truth, which
is what a head admitted over an unreclaimed tenancy does."""


def _held_component_world() -> _DispatchWorld:
    """Build a 16 GB card whose two idle lanes hold device-warm components and whose third stages the head.

    The head is seeded staged rather than popped cold on purpose: staging is what puts the dispatch, not the
    preload, in charge of the fit, so the gate under test is the dispatch residency-reconciliation hold
    rather than the preload admission path that runs before it.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=_HELD_COMPONENT_LANES + 1,
        max_threads=1,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
    )
    for lane_id in range(_HELD_COMPONENT_LANES):
        world.seed_held_components(lane_id, _HELD_COMPONENT_MB)
    world.seed_resident(_HELD_COMPONENT_LANES, _SDXL, in_vram=False)
    return world


async def _drive_held_component_head(world: _DispatchWorld) -> ImageGenerateJobPopResponse:
    """Queue one head for the staged model and run until it samples or the tick ceiling is reached."""
    head = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
    await world.pop(head)
    for _ in range(_MAX_TICKS):
        await world.step()
        if world.dispatch_tick(head) is not None:
            break
    return head


async def test_j_a_head_is_let_onto_a_card_packed_with_idle_held_components() -> None:
    """A head that cannot materialise over idle device-warm components gets them reclaimed, not waited on.

    This row encodes the failure in which two idle lanes held their component cache on the device, the queue head's
    materialisation did not fit, and the dispatch residency-reconciliation hold found nothing it would evict.
    The hold's only release is the arbiter verdicting a fit, and nothing was producing one: both lanes sat
    idle holding most of the card while the head re-asked every pass, until the run ended on the deadlock
    path. An idle tenancy the parent can see and can unload is not a reason to stop serving.

    Read as one statement and its consequences: the head samples inside a bounded number of ticks, something
    was actually reclaimed to let it, and the card it lands on still has the child's own margin standing. The
    escalation assertions are the other half: reaching a lane pause or moving safety off the card to recover
    an idle lane's cache would be a working worker paying a teardown for a reclaim it could have asked for.
    """
    world = _held_component_world()

    head = await _drive_held_component_head(world)

    context = "idle held components"
    dispatch_tick = world.dispatch_tick(head)
    assert dispatch_tick is not None and dispatch_tick <= _HELD_COMPONENT_DISPATCH_TICKS, (
        f"{context}: the head reached sampling at tick {dispatch_tick} against a "
        f"{_HELD_COMPONENT_DISPATCH_TICKS}-tick bound, so the hold is waiting on a fit nothing is producing "
        f"rather than asking an idle lane for its tenancy back. {world.state_dump()}"
    )
    assert world.reclaim_commands >= 1, (
        f"{context}: the head was let through without anything being reclaimed, so the card it materialised "
        f"onto still carries every idle tenancy. {world.state_dump()}"
    )
    assert_free_floor(world, _HELD_COMPONENT_FREE_FLOOR_MB, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)


async def test_j_defect_reinjection_an_unreclaimable_tenancy_starves_the_head() -> None:
    """With every idle reclaim refused, the same card starves the head, which is what the bound above forbids.

    The reinjection is the actuator rather than a policy: whatever issues the reclaim, it issues it through
    the idle unload or the allocator-cache release, the two surfaces that return a held component tenancy, so
    refusing both reproduces the regime the scenario is about without naming the decision that reaches it.
    """
    world = _held_component_world()
    world.scheduler.unload_idle_model = lambda process_id, device_index=None: False  # type: ignore[method-assign]
    world.scheduler.release_allocator_cache = lambda process_id: False  # type: ignore[method-assign]

    head = await _drive_held_component_head(world)

    dispatch_tick = world.dispatch_tick(head)
    assert dispatch_tick is None or dispatch_tick > _HELD_COMPONENT_DISPATCH_TICKS, (
        f"the head reached sampling at tick {dispatch_tick} with every idle unload refused, so the bound the "
        f"scenario above asserts would pass on a worker that reclaims nothing. {world.state_dump()}"
    )
    assert world.reclaim_commands == 0, (
        f"an unload was booked with the actuator refusing every one: {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# The silent eviction: a retention record the device stopped honouring
# --------------------------------------------------------------------------------------------------------

_SILENT_EVICTION_UNDERSHOOT = 1.8
"""How much more of the card the streak's jobs really want than the scheduler's static fit priced them at.

The regime the eviction is reachable in. A lane funds a shortfall out of its own footprint first, so on a job
priced correctly its activation is always the smaller half and the copy it is running on is never the last
thing left. A job that costs the card most of a card more than it was admitted for is: the parent's own
defenses have already passed it, and only the child's freeing stands between the load and the device."""

_SILENT_EVICTION_JOBS = 8
"""Jobs in the streak these scenarios drive.

Every job in it re-uploads its weights, because that is what the eviction costs, and a worker's own model-churn
governance rightly holds a head off the card once a streak has thrashed the device that many times. This is
comfortably inside that, so what the scenarios measure is the record's honesty rather than the governor's."""


def _silent_eviction_world(*, child_evicts_granted_resident: bool) -> _DispatchWorld:
    """Build a 16 GB card serving a retained streak whose jobs cost it more than they were admitted for."""
    return _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        child_evicts_granted_resident=child_evicts_granted_resident,
        footprint_undershoot=_SILENT_EVICTION_UNDERSHOOT,
    )


async def test_k_a_child_side_eviction_is_reconciled_rather_than_left_as_a_resident() -> None:
    """When the child frees weights a grant covered, the parent's record follows the device, not the grant.

    This row encodes the failure in which retention was granted, the dispatch was priced for it, and ComfyUI freed the
    checkpoint during the run anyway to fund an allocation, because the grant suppresses the worker's own
    end-of-job evictor and nothing else. The parent settled the grant into its retained-resident record all
    the same, and from then on three paths acted on weights that were not there: the retention fit charged
    them, the dispatch admission gate held loads behind them, and same-model routing kept seating successors
    on the slot that held nothing.

    Read as one statement: no idle slot ever claims weights the card is not holding. Its consequences are
    that every dispatch after an eviction is priced as the cold load it really is, and that the streak still
    drains and still samples, so the record's honesty is not bought by declining to work.
    """
    world = _silent_eviction_world(child_evicts_granted_resident=True)

    jobs = await _drive_streak(world, _SDXL, job_count=_SILENT_EVICTION_JOBS)

    context = "silent child eviction"
    _assert_streak_drained(world, jobs, context=context)
    assert world.child_granted_resident_evictions, (
        f"{context}: the child never freed a granted copy, so the scenario measured nothing. {world.state_dump()}"
    )
    assert world.retained_resident_divergences == [], (
        f"{context}: an idle slot claimed weights the card was not holding on "
        f"{len(world.retained_resident_divergences)} tick(s), first at "
        f"{world.retained_resident_divergences[:1]}. {world.state_dump()}"
    )
    assert world.weight_uploads == len(jobs), (
        f"{context}: the streak paid {world.weight_uploads} weight uploads for {len(jobs)} jobs while the "
        f"child was freeing its copy on every one of them, so a dispatch is still being priced against a "
        f"copy the card does not hold. {world.state_dump()}"
    )
    assert_free_floor(world, _CHILD_FREE_MARGIN_MB, context=context)
    assert_ladder_stayed_below(world, FIRST_LANE_TEARDOWN_RUNG, context=context)


async def test_k_defect_reinjection_an_unreconciled_eviction_leaves_a_phantom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the unload reconciliation removed, the same run leaves a slot claiming an empty device.

    The reinjection is the parent half of the fix: the child still reports the model out of VRAM, and the
    handler that turns that report into a cleared record is made inert. What is left is the pre-fix worker
    exactly, and the record it keeps is the phantom every later pricing, hold and routing decision is made
    against.
    """
    monkeypatch.setattr(ProcessMap, "on_model_vram_clear", lambda self, process_id: None)
    world = _silent_eviction_world(child_evicts_granted_resident=True)

    jobs = await _drive_streak(world, _SDXL, job_count=_SILENT_EVICTION_JOBS)

    _assert_streak_drained(world, jobs, context="unreconciled eviction")
    assert world.child_granted_resident_evictions, "the reinjection must run the same evictions the scenario does"
    assert world.retained_resident_divergences != [], (
        "with the reconciliation inert an idle slot must go on claiming weights the card does not hold, or "
        f"the scenario's record assertion would pass on a worker that never reconciles. {world.state_dump()}"
    )


async def test_k_a_streak_the_child_never_disturbs_keeps_its_retained_copy() -> None:
    """The control: on the same packed card, a child that honours the grant reuses one copy all streak.

    Without this the scenario above would be satisfied by a worker whose retention never holds anything, and
    a record that claims nothing is trivially honest.
    """
    world = _silent_eviction_world(child_evicts_granted_resident=False)

    jobs = await _drive_streak(world, _SDXL, job_count=_SILENT_EVICTION_JOBS)

    context = "undisturbed streak"
    _assert_streak_drained(world, jobs, context=context)
    assert world.child_granted_resident_evictions == [], "the control must run with the child eviction off"
    assert world.weight_uploads == _STREAK_WEIGHT_UPLOADS, (
        f"{context}: the streak paid {world.weight_uploads} weight uploads for {len(jobs)} jobs, so the "
        f"retained copy is not surviving the job boundary on this card at all. {world.state_dump()}"
    )
    assert world.retained_resident_divergences == [], (
        f"{context}: the record diverged from the card without the child ever disturbing it. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# The refused unload: room the parent counted and the card never gave back
# --------------------------------------------------------------------------------------------------------

_UNLOAD_LEAK_MB = 3000.0
"""Weights (MB) the child's backend cannot free out of a lane it was told to unload.

A full free drops what it can and skips a model a live reference still pins. Sized as a fraction of the
resident copy rather than all of it, so the unload genuinely helps and the question is only whether the
parent's ledger knows what it did not get back."""

_UNLOAD_LEAK_DISPATCH_TICKS = 8
"""Ticks the head may take to sample once the partial unload has landed.

A release is an IPC the child services and a driver-side give-back on a following tick, so a couple of ticks
is the floor. What this excludes is a head parked behind a refusal nothing escalates past."""


def _refused_unload_world() -> _DispatchWorld:
    """A 16 GB card holding a large idle resident that will only partly unload, and a staged head.

    The head is staged rather than popped cold so the fit is decided at dispatch, and the idle resident is
    the extra-large class so the head cannot materialise until something gives the card back.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        child_unload_leaks_mb=_UNLOAD_LEAK_MB,
    )
    world.seed_resident(0, _FLUX, in_vram=True)
    world.seed_resident(1, _SDXL, in_vram=False)
    return world


async def _drive_refused_unload_head(world: _DispatchWorld) -> ImageGenerateJobPopResponse:
    """Queue one head for the staged model and run until it samples or the tick ceiling is reached."""
    head = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
    await world.pop(head)
    for _ in range(_MAX_TICKS):
        await world.step()
        if world.dispatch_tick(head) is not None:
            break
    return head


async def test_l_an_unload_the_device_refused_is_not_recorded_as_room() -> None:
    """A slot that could not give its weights back keeps reading as VRAM-resident, and the head still moves.

    This row encodes the failure in which an unload was issued, the backend freed one component out of nearly nine
    gigabytes and left the rest loaded behind a live reference, and the child reported the model moved to
    host RAM because that is what the command had asked for. The parent booked the whole footprint as room
    it had recovered, and for the rest of the session admitted against gigabytes the card was still holding;
    the queue head was held "not fitting" for minutes while the ledger showed space after every evict.

    Read as one statement: the parent never records host-RAM residency for weights the card is holding. Its
    consequences are that the refusal is remembered once rather than re-asked every tick, and that the head
    still reaches sampling, so honesty about the refusal is not bought by parking the queue behind it.
    """
    world = _refused_unload_world()

    head = await _drive_refused_unload_head(world)

    context = "refused unload"
    assert world.unload_leaks, (
        f"{context}: no unload was refused, so the scenario measured nothing. {world.state_dump()}"
    )
    assert world.ram_recorded_over_resident_weights() == [], (
        f"{context}: the parent recorded host-RAM residency for weights still on the card: "
        f"{world.ram_recorded_over_resident_weights()}. {world.state_dump()}"
    )
    assert world.unload_refused_lanes() == [0], (
        f"{context}: the refusing lane is not marked as one, so reclaim will keep choosing it. {world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(head)
    assert dispatch_tick is not None and dispatch_tick <= _UNLOAD_LEAK_DISPATCH_TICKS, (
        f"{context}: the head reached sampling at tick {dispatch_tick} against a "
        f"{_UNLOAD_LEAK_DISPATCH_TICKS}-tick bound, so it is parked behind a refusal nothing escalates past. "
        f"{world.state_dump()}"
    )
    assert world.reclaim_commands == 1, (
        f"{context}: {world.reclaim_commands} unloads were served on a card with one thing to reclaim, so "
        f"the same refusal is being asked again every tick instead of escalating. {world.state_dump()}"
    )


async def test_l_defect_reinjection_an_unverified_unload_books_room_the_card_still_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the refusal bookkeeping inert, the same unload is booked as room the card never gave back.

    The reinjection is the parent half: the child still judges the unload by what the device holds and still
    reports the refusal, and the handler that turns that report into a slot kept VRAM-resident is made a
    no-op. What is left is the pre-fix worker, whose map follows the command it issued rather than the device
    it issued it to.
    """
    monkeypatch.setattr(ProcessMap, "on_vram_unload_refused", lambda self, process_id: None)
    world = _refused_unload_world()

    await _drive_refused_unload_head(world)

    assert world.unload_leaks, "the reinjection must run the same refused unload the scenario does"
    assert world.ram_recorded_over_resident_weights() != [], (
        "with the refusal bookkeeping inert the parent must book host-RAM residency for weights the card is "
        f"still holding, or the scenario's ledger assertion would pass unfixed. {world.state_dump()}"
    )


async def test_l_an_unload_the_device_honoured_marks_nothing() -> None:
    """The control: the ordinary complete unload leaves no refusal behind and gives the card everything back.

    Without this the scenario above would be satisfied by a worker that marks every unload refused, which
    would keep every slot out of reclaim for the rest of the session.
    """
    world = _refused_unload_world()
    world.child_unload_leaks_mb = 0.0

    head = await _drive_refused_unload_head(world)

    context = "honoured unload"
    assert world.unload_leaks == [], "the control must run with the leak off"
    assert world.unload_refused_lanes() == [], (
        f"{context}: a completed unload must leave no slot marked as refusing. {world.state_dump()}"
    )
    assert world.dispatch_tick(head) is not None, f"{context}: the head never sampled. {world.state_dump()}"


# --------------------------------------------------------------------------------------------------------
# Committed slots a shrink must not take
# --------------------------------------------------------------------------------------------------------

_COMMITTED_SLOT_TICK_SECONDS = 2.0
"""Seconds per tick for the two shrink scenarios, matching the rest of this module's closed-loop pace."""

_ENCODE_TICKS = 6
"""Ticks a pinned disaggregated sampler waits on the encode lane before its own sample stage runs.

Long enough that the whole-card head arriving behind it finds the sampler still pinned and still reporting
itself idle, which is the only window the defect exists in."""

_PRESTAGE_LOAD_TICKS = 3
"""Ticks a whole-card pre-stage's preload spends in flight, so the load is observable rather than atomic."""

_COMMITTED_SLOT_SETTLE_TICKS = 40
"""Ticks driven after the disturbance, so each scenario also says the queue kept moving afterwards."""


async def _seed_live_job(world: _DispatchWorld, model: _ModelClass, *, steps: int) -> ImageGenerateJobPopResponse:
    """Pop one job for ``model`` and run until it is dispatched, so a live job holds the card."""
    job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=steps)
    await world.pop(job)
    for _ in range(_MAX_TICKS):
        await world.step()
        if world.dispatch_tick(job) is not None:
            return job
    raise AssertionError(f"the seeded job never reached a lane. {world.state_dump()}")


def _pinned_sampler_world() -> _DispatchWorld:
    """A card serving disaggregation-class work, with room for a whole-card head to demand the device.

    Three lanes on a card a Flux head fills on its own, so the head's residency has a real teardown to order
    and the pinned sampler is one of the lanes it can order away. Only the SDXL class runs disaggregated: the
    head is priced and admitted as the whole-job load it is, which is what makes it ask for the card at all.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=3,
        max_threads=2,
        queue_depth=4,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=_COMMITTED_SLOT_TICK_SECONDS,
        cooldown_seconds=120,
        disaggregated=True,
        disaggregated_encode_seconds=_COMMITTED_SLOT_TICK_SECONDS * _ENCODE_TICKS,
    )
    world.scheduler._is_disaggregation_class_eligible = lambda job: job.model == _SDXL.name  # type: ignore[method-assign]
    return world


async def _drive_pinned_sampler_scenario(world: _DispatchWorld) -> tuple[ImageGenerateJobPopResponse, int]:
    """Pin a sampler, put a whole-card head behind it, and run past the residency's teardown.

    Returns:
        The pinned job and the lane it was dispatched onto.
    """
    pinned = await _seed_live_job(world, _SDXL, steps=30)
    lane_id = world.lane_serving(pinned)
    assert lane_id is not None, f"the pinned job is on no lane. {world.state_dump()}"
    assert world.scheduler._process_map[lane_id].current_inference_job() is not None, (
        f"precondition: the dispatched sampler must own its job. {world.state_dump()}"
    )
    assert world.scheduler._process_map[lane_id].last_process_state is HordeProcessState.WAITING_FOR_JOB, (
        "precondition: the pinned sampler's child must still report itself idle, or the scenario measures nothing. "
        f"{world.state_dump()}"
    )
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=30)
    await world.pop(head)
    for _ in range(_COMMITTED_SLOT_SETTLE_TICKS):
        await world.step()
    return pinned, lane_id


async def test_m_a_whole_card_teardown_spares_the_lane_a_pinned_sampler_owns() -> None:
    """A residency's teardown leaves a slot that owns a dispatched job alone, and still collapses the pool.

    This row encodes the failure in which a disaggregated sampler is pinned to its slot and granted execution ownership
    before the sample stage is sent, so it sits reporting ``WAITING_FOR_JOB`` for the whole encode window. A
    teardown that reads idleness off child state alone sees a free lane, ends it, and takes the job with it.

    Read as one statement: ownership of a dispatched job makes a slot busy, whatever its child is reporting.
    The pool still collapses toward the residency's target around it, so the guarantee is not bought by a
    teardown that refuses to run.
    """
    world = _pinned_sampler_world()

    pinned, lane_id = await _drive_pinned_sampler_scenario(world)

    context = "pinned sampler"
    assert_no_committed_slot_retired(world, context=context)
    assert world.stage(pinned) is not JobStage.PENDING_INFERENCE, (
        f"{context}: the pinned job never left the queue. {world.state_dump()}"
    )
    assert world.completed_jobs >= 1, (
        f"{context}: the pinned sampler's job never completed, so the lane it was on was serving nothing. "
        f"{world.state_dump()}"
    )
    assert len(world.inference_lane_ids()) < 3, (
        f"{context}: the pool never shrank at all, so sparing the pinned lane cost the residency its "
        f"teardown rather than redirecting it. {world.state_dump()}"
    )


def _kill_selection_blind_to_ownership(
    self: ProcessMap,
    disallowed_processes: list[int] | None = None,
    *,
    preloaded_siblings_stoppable: bool = False,
) -> HordeProcessInfo | None:
    """Victim selection that reads idleness from the child's reported state alone.

    Every skip it applies is a statement about what the child last said, so a slot the
    parent has dispatched a job onto and is waiting on another lane for reads exactly like a spare. Where the
    shrink lets a preloaded lane go, it reads that from the reported state too.
    """
    for process_info in self.values():
        if process_info.process_type != HordeProcessType.INFERENCE:
            continue
        if process_info.process_id in (disallowed_processes or []):
            continue
        reported_preloaded = process_info.last_process_state == HordeProcessState.PRELOADED_MODEL
        if process_info.is_process_busy() and not (preloaded_siblings_stoppable and reported_preloaded):
            continue
        if process_info.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED):
            continue
        return process_info
    return None


async def test_m_defect_reinjection_an_ownership_blind_teardown_takes_the_pinned_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ownership invisible to victim selection, the same teardown ends the lane that owns the job.

    Everything else is the scenario above: the same card, the same pinned sampler, the same head asking for
    the device. Only the selector's view of the slot changes.
    """
    monkeypatch.setattr(ProcessMap, "_get_first_inference_process_to_kill", _kill_selection_blind_to_ownership)
    world = _pinned_sampler_world()

    _pinned, lane_id = await _drive_pinned_sampler_scenario(world)

    assert any(
        f"lane {lane_id} was retired while owning dispatched job" in entry
        for entry in world.committed_slot_retirements
    ), (
        "with ownership invisible the teardown must take the pinned sampler's lane, or the scenario's "
        f"assertion would pass unfixed. retirements={world.committed_slot_retirements} {world.state_dump()}"
    )


def _prestage_target_world() -> _DispatchWorld:
    """A card whose whole-card head is pre-staged into a spare while a live job still holds the device."""
    return _DispatchWorld(
        card=_CARD_16GB,
        lane_count=3,
        max_threads=2,
        queue_depth=4,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=_COMMITTED_SLOT_TICK_SECONDS,
        cooldown_seconds=120,
        preload_latency_seconds=_COMMITTED_SLOT_TICK_SECONDS * _PRESTAGE_LOAD_TICKS,
    )


async def _drive_prestage_target_scenario(world: _DispatchWorld) -> int:
    """Pre-stage a whole-card head, lose its load mid-flight, and run the reprice ticks that follow.

    Returns:
        The lane the residency recorded as its pre-stage target.
    """
    await _seed_live_job(world, _SDXL, steps=60)
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=30)
    await world.pop(head)
    prestage_lane: int | None = None
    for _ in range(_MAX_TICKS):
        await world.step()
        prestage_lane = world.scheduler._whole_card_ledger.state_for(None).prestage_process_id
        if prestage_lane is not None:
            break
    assert prestage_lane is not None, (
        f"the head was never pre-staged, so the scenario has no target. {world.state_dump()}"
    )
    assert world.scheduler._process_map[prestage_lane].last_process_state is HordeProcessState.PRELOADING_MODEL, (
        f"precondition: the pre-stage load must still be in flight when it is lost. {world.state_dump()}"
    )
    # The child carrying the pre-stage dies mid-load and its slot is rebuilt empty. The residency still names
    # that slot and no lane includes the head's model, so the convergence shrink (which waits for a holder)
    # stands down and the reprice is the only shrink left running over a pool it can still cut.
    assert world.kill_lane_holding(_FLUX), f"the pre-stage load had no lane to lose. {world.state_dump()}"
    for _ in range(_COMMITTED_SLOT_SETTLE_TICKS):
        await world.step()
    return prestage_lane


async def test_n_a_reprice_spares_the_slot_a_whole_card_head_is_pre_staging_into() -> None:
    """A tightened residency target does not take the slot its own head is being loaded into.

    A pre-staged head's model is not recorded on any lane until its load finishes, so the
    model-name protection every residency shrink relies on cannot reach the slot the pre-stage chose. A
    reprice that tightens the target in that window is a shrink with nothing protecting its own target, and
    the slot the residency is loading into is the first idle lane it finds.

    Read as one statement: the slot a residency has committed to is off-limits to that residency's own
    shrink. The pool is still cut around it, so sparing the target does not cost the reprice its reduction.
    """
    world = _prestage_target_world()

    prestage_lane = await _drive_prestage_target_scenario(world)

    context = "pre-stage target"
    assert_no_committed_slot_retired(world, context=context)
    assert prestage_lane in world.inference_lane_ids(), (
        f"{context}: lane {prestage_lane} left the pool while the residency was still loading its head into "
        f"it. {world.state_dump()}"
    )
    assert len(world.inference_lane_ids()) < 3, (
        f"{context}: the reprice never cut the pool at all, so sparing its target cost it the reduction "
        f"rather than redirecting it. {world.state_dump()}"
    )


def _scale_without_sparing(
    self: InferenceScheduler,
    target: int,
    *,
    device_index: int | None,
    protected_model: str | None,
    spared_process_id: int | None,
) -> int:
    """Scale the pool with the caller's committed slot dropped from what the shrink must not take."""
    del spared_process_id
    return self._process_lifecycle.scale_inference_processes(
        target,
        device_index=device_index,
        protected_model=protected_model,
    )


async def test_n_defect_reinjection_an_unspared_reprice_takes_its_own_pre_stage_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the spare dropped, the residency's own reprice ends the slot it is loading its head into.

    The reinjection drops the named spare from every residency shrink; the tick under test is the reprice,
    which is the only shrink running in this scenario's window (the convergence shrink stands down while the
    head has no holder, which is the same condition that leaves the slot unprotected by name).
    """
    monkeypatch.setattr(InferenceScheduler, "_scale_sparing", _scale_without_sparing)
    world = _prestage_target_world()

    prestage_lane = await _drive_prestage_target_scenario(world)

    assert any(
        f"lane {prestage_lane} was retired while it was the pre-stage target" in entry
        for entry in world.committed_slot_retirements
    ), (
        "with the spare dropped the reprice must end its own pre-stage target, or the scenario's assertion "
        f"would pass unfixed. retirements={world.committed_slot_retirements} {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Governed head: a head that has stood down from the card may not go on reserving it from the queue behind it
# --------------------------------------------------------------------------------------------------------

_GOVERNED_HEAD_TICK_SECONDS = 2.0
"""Seconds per tick for the governed-head scenarios.

The windows that decide this scenario are the establish-rate limiter's window (240s) and head protection's own
starvation release (120s), and what it is about is the span between them. A tick worth a scheduling interval
would step over that span in a handful of samples; at two seconds the idle run the defect produces is measured
in the same units the incident was."""

_GOVERNED_HEAD_TICKS = 90
"""Ticks the governed-head scenarios run for: inside the limiter's window, so the deferral is still in force
at the end and the run says something about the deferral rather than about its expiry."""

_GOVERNED_LIGHT_JOBS = 3
"""Light jobs queued behind the governed head. Three is enough that serving them is a streak rather than a
single dispatch that could be luck, and few enough that the run stays inside the limiter's window."""


def _governed_head_world(*, legacy_comfy_vram_unload: bool = False) -> _DispatchWorld:
    """A 16 GB card whose establish-rate allowance is spent, with the light class already resident.

    The allowance is spent through the ledger's own establishment record, which is what a card that has recently
    cycled a residency twice carries. The light checkpoint is seeded resident because the failure is about
    dispatch, not about staging: a line-skip only exists where a smaller ready job is already on a lane the
    card can dispatch it from.

    ``legacy_comfy_vram_unload`` configures the escape hatch that denies every retention grant, for a row whose
    reinjected defect needs the light copy unretained.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=3,
        max_threads=2,
        queue_depth=4,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=_GOVERNED_HEAD_TICK_SECONDS,
        cooldown_seconds=120,
        legacy_comfy_vram_unload=legacy_comfy_vram_unload,
    )
    state = world.scheduler._whole_card_ledger.state_for(None)
    state.establishments.extend([world.now] * _ESTABLISH_WINDOW_LIMIT)
    assert world.scheduler._whole_card_ledger.establish_rate_exceeded(None, now=world.now), (
        "precondition: the card's establish-rate allowance must be spent, or the governor does not defer the head"
    )
    assert _GOVERNED_HEAD_TICKS * _GOVERNED_HEAD_TICK_SECONDS < _ESTABLISH_WINDOW_SECONDS, (
        "precondition: the run must end inside the limiter's window, or the deferral expires before it is read"
    )
    world.seed_resident(0, _SD15, in_vram=True)
    return world


async def _drive_governed_head(
    world: _DispatchWorld,
) -> tuple[ImageGenerateJobPopResponse, list[ImageGenerateJobPopResponse]]:
    """Queue a whole-card head with light work behind it and run inside the establish-rate limiter's window.

    Returns:
        The head, and the light jobs queued behind it in order.
    """
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=20)
    await world.pop(head)
    light: list[ImageGenerateJobPopResponse] = []
    for _ in range(_GOVERNED_LIGHT_JOBS):
        job = make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20)
        await world.pop(job)
        light.append(job)
    for _ in range(_GOVERNED_HEAD_TICKS):
        await world.step()
    return head, light


def _assert_the_deferral_was_in_force(world: _DispatchWorld) -> None:
    """Assert the run really spent its ticks behind a governor deferral of the head's whole-card ask."""
    ledger = world.scheduler._whole_card_ledger
    assert ledger.governor_deferred_head(None, now=world.now) == _FLUX.name, (
        "precondition: the head's whole-card establishment must still be governor-deferred at the end of the "
        f"run, or these ticks say nothing about a deferral. {world.state_dump()}"
    )
    assert not world.scheduler.is_whole_card_residency_active(), (
        "precondition: the deferral must have stopped the residency being established, or the card was given "
        f"to the head after all. {world.state_dump()}"
    )


async def test_o_a_governor_deferred_head_lets_the_work_behind_it_run() -> None:
    """A head whose whole-card establishment is governor-deferred stops reserving the card from the queue.

    This row encodes the failure in which the churn governor deferred a whole-card head's establishment, which is a
    brake on how fast the card may be rotated and explicitly not a finding that the head cannot be served. Normal
    scheduling is meant to continue around such a head. Head protection went on pricing that head's whole
    fifteen-gigabyte demand anyway, so every smaller ready job behind it was withheld to keep room for a
    demand nobody was making, and the card sat empty for the length of the deferral with fitting work on a
    lane it could have been dispatched from. Save-our-ship remedies then fired against what was a governance
    decision.

    Read as one statement: a head that has stood down from asking for the card reserves nothing from the jobs
    behind it. Its consequences are that the light work runs, that no tick passes idle with work the card's
    free VRAM covers, and that no dispatch is held for an entity going nowhere.
    """
    world = _governed_head_world()

    head, light = await _drive_governed_head(world)

    context = "governor-deferred head"
    _assert_the_deferral_was_in_force(world)
    assert world.dispatch_tick(head) is None, (
        f"{context}: the deferred head itself must not have taken the card, or the run measures an ordinary "
        f"dispatch rather than what happens behind a deferral. {world.state_dump()}"
    )
    unserved = [str(job.id_)[:8] for job in light if world.dispatch_tick(job) is None]
    assert not unserved, (
        f"{context}: light job(s) {unserved} that fit the card were never dispatched while the head they sit "
        f"behind was standing down from asking for it. {world.state_dump()}"
    )
    assert_never_idle_with_fitting_work(world, context=context)
    assert_no_unservable_dispatch_hold(world, context=context)


def _price_the_deferred_head(
    self: InferenceScheduler,
    displaced_head: ImageGenerateJobPopResponse,
    *,
    device_index: int | None,
) -> float | None:
    """Head-protection pricing with the governance stand-down dropped, and nothing else changed.

    The starvation release is kept, so the reinjected worker is one that eventually notices the head is not
    converging; what it does not have is the knowledge that the head is not asking for the card at all.
    """
    del device_index
    if displaced_head.model is None:
        return None
    if self._head_starved_seconds(displaced_head) >= HEAD_PROTECTION_MAX_STARVE_SECONDS:
        return None
    return self._measured_admission_candidate_delta_mb(
        displaced_head,
        self._model_metadata.get_baseline(displaced_head.model),
        process_id=None,
        disaggregated=self._is_disaggregation_class_eligible(displaced_head),
    )


async def test_o_defect_reinjection_a_governor_deferred_head_goes_on_reserving_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the stand-down dropped from head-protection pricing, the card idles behind a head nobody is loading.

    Reinjected at the pricing alone: the governor still defers, the disclosure still says normal scheduling
    continues, and the only difference is that the deferred head's demand is charged against the room a
    fitting sibling would take. Both liveness verdicts must then fail, and their messages are what say which
    failure this is: a run of idle ticks with fitting work on the card, and a dispatch held for a head that is
    cold, unloading, and standing down.

    The withheld sibling is one whose re-dispatch is priced as a fresh load of the light checkpoint, which
    only an unretained copy is; a retained one dispatches at no charge and leaves the pricing nothing to
    withhold. The light jobs queue behind each other, which earns the copy retention, so the row holds
    retention off through the legacy unload hatch and measures the pricing it names.
    """
    monkeypatch.setattr(InferenceScheduler, "_displaced_head_outstanding_mb", _price_the_deferred_head)
    world = _governed_head_world(legacy_comfy_vram_unload=True)

    _head, light = await _drive_governed_head(world)

    _assert_the_deferral_was_in_force(world)
    assert [job for job in light if world.dispatch_tick(job) is None], (
        "with the deferred head's demand charged again, work behind it must be withheld, or the reinjection "
        f"did not reach the pricing it aims at. {world.state_dump()}"
    )
    with pytest.raises(AssertionError, match="the card was idle for"):
        assert_never_idle_with_fitting_work(world, context="governor-deferred head")
    with pytest.raises(AssertionError, match="head_protection hold"):
        assert_no_unservable_dispatch_hold(world, context="governor-deferred head")


# --------------------------------------------------------------------------------------------------------
# Ineligible-card residency: a copy on a card that cannot serve the job is not a copy the job has
# --------------------------------------------------------------------------------------------------------

_INELIGIBLE_CARD_PIXELS = {0: 4_194_304, 1: 262_144}
"""Per-card resolution ceilings for the two-card pool: a large card and one whose ``max_power`` override caps
it at 512x512. Only the resolution axis differs, so which cards may serve a job is decided by its pixels
alone."""

_INELIGIBLE_CARD_HEAD_SHAPE = (1024, 1024)
"""The head's resolution: inside the large card's ceiling and four times the small card's, so the head can
only ever run on the large card while the model it needs sits on the small one."""

_INELIGIBLE_CARD_TICK_CEILING = 10
"""Ticks the head may take to reach sampling once its own copy has to be loaded onto the eligible card.

A preload is commanded on one pass, reported on the next and dispatched after that, so a handful of ticks is
the floor. What this excludes is a head that never loads at all."""

_INELIGIBLE_CARD_TICKS = 30
"""Ticks each of these rows runs, comfortably past the ceiling above so a run that wedges shows a long idle
stretch rather than merely an unfinished one."""


def _ineligible_card_world() -> _DispatchWorld:
    """Two cards of differing resolution ceilings, the head's model resident only on the card that cannot serve it.

    One lane per card, one sampling slot, and a queue depth of one: the operator posture the failure was found
    on. The model sits on the small card as a genuine, dispatchable residency, so nothing here is stale; the
    head simply needs a copy of it on the only card allowed to run it.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        card_max_pixels=_INELIGIBLE_CARD_PIXELS,
    )
    world.seed_resident(1, _SD15, in_vram=True)
    assert world.card_of_lane(1) == 1, "precondition: the seeded copy must sit on the small card"
    assert world.card_of_lane(0) == 0, "precondition: the free lane must sit on the large card"
    return world


async def _drive_ineligible_card_head(
    world: _DispatchWorld,
) -> tuple[ImageGenerateJobPopResponse, list[int]]:
    """Queue the oversized head against the small card's resident copy and run the row out.

    Returns:
        The head, and the ticks on which the missing-model recovery latch was standing.
    """
    width, height = _INELIGIBLE_CARD_HEAD_SHAPE
    head = make_job_pop_response(_SD15.name, width=width, height=height, ddim_steps=20)
    await world.pop(head)
    latched_ticks: list[int] = []
    for _ in range(_INELIGIBLE_CARD_TICKS):
        await world.step()
        if world.scheduler.head_admission.model_recently_missing:
            latched_ticks.append(world.tick)
    return head, latched_ticks


async def test_p_a_head_gets_its_own_copy_when_the_resident_card_cannot_serve_it() -> None:
    """A model resident only on a card that cannot serve the head is loaded again onto one that can.

    This row encodes the failure in which residency was judged card-blind while dispatch was judged per card. The
    head's model was resident, on a card whose resolution ceiling excluded this job, so dispatch found nothing to
    dispatch to and the preload pass called the model already loaded. Neither lane could move the head:
    dispatch had no eligible copy and no pass would fund one, and both cards idled against a full queue until
    save-our-ship rebuilt the pools. Dispatch also read the empty per-card lookup as a stale residency record
    and expired a model-map entry that was telling the truth, latching the missing-model flag against a card
    that was serving.

    Read as one statement: a copy on a card that cannot serve a job is not a copy that job has. Its
    consequences are that the head is staged onto an eligible card and sampled inside a bounded schedule, that
    no card sits idle with work its memory covers, and that nothing treats the truthful residency as missing.
    """
    world = _ineligible_card_world()

    head, latched_ticks = await _drive_ineligible_card_head(world)

    context = "ineligible-card residency"
    dispatch_tick = world.dispatch_tick(head)
    assert dispatch_tick is not None, (
        f"{context}: the head never reached sampling, though the large card was free the whole run and the "
        f"only thing it needed was its own copy of {_SD15.name}. {world.state_dump()}"
    )
    assert dispatch_tick <= _INELIGIBLE_CARD_TICK_CEILING, (
        f"{context}: the head took {dispatch_tick} ticks to reach sampling, past the "
        f"{_INELIGIBLE_CARD_TICK_CEILING}-tick ceiling a load onto a free eligible lane comes in under. "
        f"{world.state_dump()}"
    )
    lanes = [lane for model, lane in world.dispatch_lanes if model == _SD15.name]
    assert lanes and all(world.card_of_lane(lane) == 0 for lane in lanes), (
        f"{context}: the head was dispatched to lane(s) {lanes}, which is not on the only card whose "
        f"resolution ceiling covers it. {world.state_dump()}"
    )
    assert not latched_ticks, (
        f"{context}: the missing-model recovery was latched on tick(s) {latched_ticks[:6]} over a model that "
        f"was resident throughout, so a truthful residency record was expired as stale. {world.state_dump()}"
    )
    assert_never_idle_with_fitting_work(world, context=context)


async def test_p_defect_reinjection_a_card_blind_residency_gate_wedges_both_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the already-loaded gate card-blind again, the head is never staged and both cards idle.

    Reinjected at that gate alone: dispatch still routes per card and still finds nothing, and the only
    difference is that the preload pass counts a copy on a card that cannot serve this job. What comes back is
    the wedge in full, and its signature is what distinguishes it from memory pressure: a queue that holds
    work, lanes that hold nothing to do, and a card with almost all of its memory free.
    """
    monkeypatch.setattr(
        preload_mod,
        "model_loaded_for_job",
        lambda snapshot, job_id, loaded_models: snapshot.queue.jobs[job_id].model in loaded_models,
    )
    world = _ineligible_card_world()

    head, _latched_ticks = await _drive_ineligible_card_head(world)

    assert world.dispatch_tick(head) is None, (
        "a card-blind already-loaded gate must keep the head out of the preload pass entirely, which is the "
        f"whole of this defect; it sampled anyway. {world.state_dump()}"
    )
    assert world.job_tracker.jobs_pending_inference and not world.job_tracker.jobs_in_progress, (
        "the wedge idles every lane against a queue that still holds work; a run with a job sampling or an "
        f"empty queue is a slow schedule rather than this defect. {world.state_dump()}"
    )
    with pytest.raises(AssertionError, match="the card was idle for"):
        assert_never_idle_with_fitting_work(world, context="ineligible-card residency")


# --------------------------------------------------------------------------------------------------------
# Per-card safety placement: a peak that can only land on a sibling card is not this card's pressure
# --------------------------------------------------------------------------------------------------------

_TWO_CARD_PIXELS = {0: 4_194_304, 1: 1_048_576}
"""Per-card resolution ceilings for the two-card pool: the heavy card takes anything these rows generate, and
the card hosting safety is capped at a megapixel. Only the resolution axis differs, so which card may serve a
job is decided by its pixels alone, and the heavy class can only ever land on card 0."""

_TWO_CARD_SAFETY_CARD = 1
"""The card the safety process is pinned to: the one whose own work is light, so its measured evidence says it
is serving comfortably while its sibling requires the peak the worker cannot give it."""

_TWO_CARD_HEAVY_SHAPE = (1280, 1280)
_TWO_CARD_HEAVY_BATCH = 2
"""The heavy class: a hires batch four times the safety card's ceiling, so it is only ever eligible on card 0.
Its predicted sampling peak is around 6.1 GB, well past anything the safety card could absorb."""

_TWO_CARD_LIGHT_SHAPE = (1024, 1024)
_TWO_CARD_LIGHT_STEPS = 60
"""The light class: a megapixel job at the safety card's exact ceiling, with enough steps that its sampling
window spans several ticks and the card it runs on earns a real duty figure. Its peak is around 4.1 GB, which
the card already holds the weights and the context for."""

_TWO_CARD_PENDING_PER_CLASS = 2
"""Jobs of each class the queue is kept holding.

One is not enough: a class with a single job in flight leaves the moment between that job's completion and the
next pop with nothing of its own anywhere, and the peak a card is committed to then reads as absent for a tick.
Real traffic keeps a queue, and what this scenario is about is what a card is committed to while it has one."""

_TWO_CARD_TICKS = 300
"""Ticks these rows run for: ten simulated minutes at this module's tick, twenty times the dwell a placement
demotion has to sustain, so a policy that arms itself once has the whole run to act on it."""

_TWO_CARD_DUTY_FLOOR = 0.30
"""Fraction of its own slot-time each card must spend sampling.

The positive half of the placement verdict: a pool that keeps safety on the card by never dispatching would
satisfy every memory claim here. Each card serves one class with its weights already resident, so the ceiling
is the share of a job that is neither load nor decode, and this is a comfortable fraction of it."""


def _two_card_safety_world() -> _DispatchWorld:
    """Two independent 10 GB cards, one inference lane each, safety pinned to the lighter card's ledger.

    Both cards have a resident checkpoint of their own and serve their own class of traffic. Safety sits on
    card 1 with that card's context, its resident weights and its sampling activation beside it. Whole-card
    residency is off, so nothing but the placement policy and the reclaim ladder can move safety, and the
    ladder only runs on a saturated card.

    Ten gigabytes rather than eight because eight cannot express the regime. The card hosting safety carries
    the one-time runtime context (1354 MB), safety's whole-process charge (3044 MB) and a 3.2 GB checkpoint
    before any job runs: 7598 MB, leaving 594 MB of an 8192 MB card against a 1024 MB PRESSURE soft floor. Such
    a card is off HEALTHY with nothing sampling on it, and demoting its safety process is then measured
    evidence acted on correctly rather than the misattribution this scenario is about. Ten gigabytes is the
    smallest class that fits the light class's activation (944 MB) and a healthy margin on top of those
    tenants.
    """
    world = _DispatchWorld(
        card=_CARD_10GB,
        lane_count=2,
        max_threads=2,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        safety_readiness_seconds=_SAFETY_READINESS_SECONDS,
        safety_load_transient_mb=_SAFETY_LOAD_TRANSIENT_MB,
        card_max_pixels=_TWO_CARD_PIXELS,
        safety_card_index=_TWO_CARD_SAFETY_CARD,
    )
    world.seed_resident(0, _SD15_OTHER, in_vram=True)
    world.seed_resident(1, _SD15, in_vram=True)
    assert world.card_of_lane(0) == 0 and world.card_of_lane(1) == _TWO_CARD_SAFETY_CARD, (
        "precondition: each lane must sit on its own card, so each card's ledger carries one resident"
    )
    return world


async def _drive_two_card_traffic(world: _DispatchWorld) -> list[int]:
    """Keep both classes queued for the whole run and record when safety's card read as pressured.

    The pressure predicate is sampled once per tick rather than inferred from whether a flip happened, so the
    verdict does not depend on the demotion dwell: a card that never reads pressured cannot arm a demotion
    however long the run is, and a card that does is a card the policy is entitled to act on.

    Returns:
        The ticks on which safety's own card read as pressured.
    """
    heavy_width, heavy_height = _TWO_CARD_HEAVY_SHAPE
    light_width, light_height = _TWO_CARD_LIGHT_SHAPE
    pressured_ticks: list[int] = []
    for _ in range(_TWO_CARD_TICKS):
        pending = list(world.job_tracker.jobs_pending_inference)
        heavy_pending = sum(1 for job in pending if job.payload.width > light_width)
        if heavy_pending < _TWO_CARD_PENDING_PER_CLASS:
            await world.pop(
                make_job_pop_response(
                    _SD15_OTHER.name,
                    width=heavy_width,
                    height=heavy_height,
                    n_iter=_TWO_CARD_HEAVY_BATCH,
                    ddim_steps=20,
                ),
            )
        if len(pending) - heavy_pending < _TWO_CARD_PENDING_PER_CLASS:
            await world.pop(
                make_job_pop_response(
                    _SD15.name,
                    width=light_width,
                    height=light_height,
                    ddim_steps=_TWO_CARD_LIGHT_STEPS,
                ),
            )
        await world.step()
        if world.scheduler._safety_placement_inputs(_TWO_CARD_SAFETY_CARD).is_pressured():
            pressured_ticks.append(world.tick)
    return pressured_ticks


def _safety_placement_pauses(world: _DispatchWorld) -> list[tuple[int, float]]:
    """Every time the runtime placement policy itself took safety off the card, as (tick, world clock)."""
    return [
        (tick, when) for tick, when, owner in world.safety_pause_events if owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT
    ]


def _price_the_peak_worker_wide(
    self: InferenceScheduler,
    device_index: int | None,
) -> list[ImageGenerateJobPopResponse]:
    """The pre-fix sampling-peak set: every job the worker holds, whatever card could run it.

    Card-blind exactly as it was, so the heaviest peak any queued or running job carries is charged against
    every card and a card is held responsible for demand its own config forbids it from being given.
    """
    del device_index
    return [*self._job_tracker.jobs_in_progress, *self._job_tracker.jobs_pending_inference]


async def test_q_safety_stays_on_a_card_committed_only_to_the_work_it_serves() -> None:
    """A card serving its own light work keeps its safety process while a sibling card handles the heavy peak.

    This row encodes the failure in which safety's placement was judged against a worker-wide sampling peak. On a
    multi-card pool the heaviest queued job is routinely one this card can never be given (its effective
    config excludes the resolution outright), and the card holds no weights for that job's model either, so the
    whole of that peak read as memory this card still had to find. Measured free never covered it, the demotion
    dwell was met within seconds of the first heavy job, and the safety process was ended on a card that was
    serving its own traffic comfortably. The restore forecast then asked for the same phantom peak plus
    safety's footprint, which no card in the pool could ever show, so the eviction was permanent and every
    result the worker produced afterwards was cleared on the CPU.

    Read as one statement: cards are independent memory domains, so a peak that can only land on a sibling card
    is not this card's pressure. Its consequences are that the placement policy never demotes safety, that
    neither card's governor leaves HEALTHY and no reclaim rung is spent, that each card keeps the resident it
    was serving from, and that both cards go on earning while all of that holds.

    The row pins safety's residency as not fixed, since a fixed residency on a two-card worker bypasses the
    placement policy's per-card pricing that the row exercises.
    """
    world = _two_card_safety_world()
    world._lifecycle.safety_residency_fixed = False

    pressured_ticks = await _drive_two_card_traffic(world)

    context = "per-card safety placement"
    safety_card = world.safety_card_index()
    assert not pressured_ticks, (
        f"{context}: card {safety_card} read as short of memory on tick(s) {pressured_ticks[:6]} while it was "
        f"serving its own work with its weights already resident, so a demotion was armed against a card that "
        f"has nothing left to find. {world.state_dump()}"
    )
    assert not _safety_placement_pauses(world), (
        f"{context}: the placement policy took safety off card {safety_card} at "
        f"{_safety_placement_pauses(world)}, which costs the pipeline the rebuild twice and leaves every later "
        f"result to be cleared on the CPU. {world.state_dump()}"
    )
    assert not world.ladder_actuations and world.reclaim_commands == 0, (
        f"{context}: the worker spent {len(world.ladder_actuations)} reclaim rung(s) and "
        f"{world.reclaim_commands} unload command(s) on a pool where neither card ever left its floors, so it "
        f"took its own capacity down against nothing. {world.state_dump()}"
    )
    assert_governor_never_reached(world, GovernorState.PRESSURE, context=context)
    for device_index in world.card_indices():
        expected = _SD15_OTHER.name if device_index == 0 else _SD15.name
        assert list(world.card_resident_models(device_index).values()) == [expected], (
            f"{context}: card {device_index} ended holding {world.card_resident_models(device_index)} "
            f"({world.card_resident_mb(device_index)}) rather than the {expected} copy it was serving from, so "
            f"the run stopped being two cards each serving one class off its own resident weights. "
            f"{world.state_dump()}"
        )
        assert_duty_floor_on_card(world, device_index, _TWO_CARD_DUTY_FLOOR, context=context)
    heaviest_pool_wide = world.scheduler._largest_active_sampling_peak(None)
    heaviest_on_safety_card = world.scheduler._largest_active_sampling_peak(safety_card)
    assert heaviest_pool_wide is not None and heaviest_on_safety_card is not None, (
        f"{context}: the pool was committed to no sampling peak at all at the end of the run, so nothing here "
        f"was priced against a peak. {world.state_dump()}"
    )
    assert heaviest_pool_wide[0] > heaviest_on_safety_card[0], (
        f"{context}: the pool's heaviest peak ({heaviest_pool_wide}) was no heavier than what card "
        f"{safety_card} is committed to ({heaviest_on_safety_card}), so this run would pass with the peak "
        f"priced worker-wide and says nothing about per-card attribution. {world.state_dump()}"
    )


async def test_q_fixed_safety_residency_yields_its_card_to_a_deep_backlog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-GPU safety stays resident, then its card stops new work until a deep backlog drains.

    The sibling runs the heavier peak while safety remains pinned to card 1. Once more than two completed
    images wait for safety, the durable exclusion leaves a job that only card 1 can serve pending without
    interrupting the job already running there. Draining the backlog clears the latch and that same pending
    job dispatches on card 1.
    """
    world = _two_card_safety_world()
    assert world._card_runtimes is not None
    world._card_runtimes[0].config.image_models_to_load = [_SD15_OTHER.name]
    world._card_runtimes[1].config.image_models_to_load = [_SD15.name]

    heavy_width, heavy_height = _TWO_CARD_HEAVY_SHAPE
    light_width, light_height = _TWO_CARD_LIGHT_SHAPE
    heavy = make_job_pop_response(
        _SD15_OTHER.name,
        width=heavy_width,
        height=heavy_height,
        n_iter=_TWO_CARD_HEAVY_BATCH,
        ddim_steps=20,
    )
    running_on_safety_card = make_job_pop_response(
        _SD15.name,
        width=light_width,
        height=light_height,
        ddim_steps=_TWO_CARD_LIGHT_STEPS,
    )
    await world.pop(heavy)
    await world.pop(running_on_safety_card)
    for _ in range(20):
        await world.step()
        if (
            heavy in world.job_tracker.jobs_in_progress
            and running_on_safety_card in world.job_tracker.jobs_in_progress
        ):
            break

    assert heavy in world.job_tracker.jobs_in_progress
    assert running_on_safety_card in world.job_tracker.jobs_in_progress
    sibling_peak = world.scheduler._largest_active_sampling_peak(0)
    safety_card_peak = world.scheduler._largest_active_sampling_peak(_TWO_CARD_SAFETY_CARD)
    assert sibling_peak is not None and safety_card_peak is not None and sibling_peak[0] > safety_card_peak[0]
    assert world.safety_pause_events == []

    original_drain_safety = world._drain_safety

    async def hold_safety_backlog() -> None:
        """Leave pending safety checks queued until the scenario explicitly drains them."""

    monkeypatch.setattr(world, "_drain_safety", hold_safety_backlog)
    for _ in range(SAFETY_BACKLOG_PRIORITY_DEPTH + 1):
        completed = make_job_pop_response(_SD15.name)
        await world.job_tracker.queue_for_safety(
            HordeJobInfo(
                sdk_api_job_info=completed,
                job_image_results=[HordeImageResult(image_bytes=b"image")],
                state=GENERATION_STATE.ok,
                censored=False,
                time_popped=world.now,
            ),
        )

    in_progress_before_arm = set(world.job_tracker.jobs_in_progress)
    world.scheduler._reconcile_runtime_safety_placement()
    assert world.scheduler.safety_placement.backlog_excluded_card == _TWO_CARD_SAFETY_CARD
    assert set(world.job_tracker.jobs_in_progress) == in_progress_before_arm
    assert world.safety_pause_events == []

    waiter = make_job_pop_response(
        _SD15.name,
        width=light_width,
        height=light_height,
        ddim_steps=20,
    )
    await world.pop(waiter)
    for _ in range(12):
        await world.step()
    assert world.dispatch_tick(waiter) is None
    assert any(
        "safety_backlog_exclusion" in reason
        for declines in world.dispatch_declines.values()
        for reason in declines.values()
    )
    assert world.safety_pause_events == []

    await original_drain_safety()
    monkeypatch.setattr(world, "_drain_safety", original_drain_safety)
    world.scheduler._reconcile_runtime_safety_placement()
    assert world.scheduler.safety_placement.backlog_excluded_card is None
    for _ in range(20):
        await world.step()
        if world.dispatch_tick(waiter) is not None:
            break
    assert world.dispatch_tick(waiter) is not None
    waiter_lane = world.lane_serving(waiter)
    assert waiter_lane is not None and world.card_of_lane(waiter_lane) == _TWO_CARD_SAFETY_CARD


async def test_q_defect_reinjection_a_worker_wide_peak_evicts_safety_from_a_healthy_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the peak priced worker-wide again, a sibling's demand permanently evicts safety from a serving card.

    Reinjected at the attribution alone: the routing, the ledgers, the dwell and the restore forecast are
    untouched, and the only difference is that the heaviest peak any job carries is charged to every card. The
    card hosting safety is then judged unable to find memory it was never going to be asked for, and because
    the restore forecast reads the same phantom, what comes back is the pre-fix signature in full: one demotion
    the worker never undoes. The row pins safety's residency as not fixed, since a fixed residency on a two-card
    worker bypasses the placement policy's per-card pricing that the row exercises.
    """
    monkeypatch.setattr(InferenceScheduler, "_sampling_peak_jobs_for_card", _price_the_peak_worker_wide)
    world = _two_card_safety_world()
    world._lifecycle.safety_residency_fixed = False

    pressured_ticks = await _drive_two_card_traffic(world)

    assert pressured_ticks, (
        "a worker-wide peak must make safety's card read as pressured, which is the whole of this defect; the "
        f"card read comfortable throughout. {world.state_dump()}"
    )
    pauses = _safety_placement_pauses(world)
    assert pauses, (
        f"the placement policy never acted on {len(pressured_ticks)} pressured tick(s), so the eviction the "
        f"scenario forbids would not have happened on a tree that prices the peak worker-wide. "
        f"{world.state_dump()}"
    )
    assert not world.safety_restore_events, (
        f"safety came back at {world.safety_restore_events}, so this defect is a cycle rather than the "
        f"permanent eviction the restore forecast's own phantom peak produces. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Own staging charge: a staged job's own encode reservation is not an obstacle to its own clearance
# --------------------------------------------------------------------------------------------------------

_CLEARANCE_JOB_SHAPE = (1024, 1024)
"""The staged job's resolution: a megapixel SDXL job, so its activation peak is worth several gigabytes and
the fit at clearance turns on real terms rather than on rounding."""

_CLEARANCE_CARD = _CardClass("clearance_fit", 6400.0)
"""A card on which the staged job's whole need sits just over what the emptied card offers.

Its total less the admission noise buffer (512 MB) is a 5888 MB ceiling. The job's whole need is its staged price
(:func:`clearance_mod.staged_sampling_peak_mb`, 6319 MB): the 2048 MB encode working set it holds once staged, and
4271 MB still to load. Beside the lane's CUDA context (1354 MB) the measured reading leaves 2486 MB available. The
outstanding charge alone does not fit and does not read as impossible either. Only the whole need against the
ceiling settles the job, by its one real load, and it is over the ceiling by less than the ceiling attempt's
allowance."""


def _first_clearance_price_mb(world: _DispatchWorld, job_id: str) -> tuple[float, float, float]:
    """The job's first clearance pass, as (outstanding charge, what it holds, measured available room) in MB."""
    first = next(
        (
            record
            for record in world.decision_records
            if record.decision_kind is DecisionKind.CLEARANCE and record.subject == job_id
        ),
        None,
    )
    assert first is not None, f"precondition: the job was never priced at clearance. {world.state_dump()}"
    candidate_mb = first.inputs.get("candidate_delta_mb")
    held_mb = first.inputs.get("candidate_held_mb")
    available_mb = first.inputs.get("available_mb")
    assert isinstance(candidate_mb, float) and isinstance(held_mb, float) and isinstance(available_mb, float), (
        f"precondition: the first clearance pass carries no price ({first.inputs}). {world.state_dump()}"
    )
    return candidate_mb, held_mb, available_mb


def _assert_the_staged_need_misses_the_reading(world: _DispatchWorld, job_id: str) -> float:
    """Precondition: the job's first clearance pass found its outstanding charge over the measured available room.

    Returns the shortfall (MB).
    """
    candidate_mb, _held_mb, available_mb = _first_clearance_price_mb(world, job_id)
    assert candidate_mb > available_mb, (
        f"precondition: the outstanding charge ({candidate_mb:.0f}MB) must miss the measured available room "
        f"({available_mb:.0f}MB), or the job is granted by price and the row tests nothing. {world.state_dump()}"
    )
    return candidate_mb - available_mb


_CLEARANCE_TICK_CEILING = 5
"""Ticks the staged job may take to reach sampling. A preload is commanded on one pass, reported on the next
and dispatched after that, and the clearance follows on the tick after the dispatch, so a handful of ticks is
the floor. What this excludes is a waiter held for anything approaching its lease-acquire timeout."""

_CLEARANCE_TIMEOUT_TICKS = int(CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS / _TICK_SECONDS)
"""Ticks of world time a child blocked on its clearance waits before sampling unpriced."""

_CLEARANCE_TICKS = _CLEARANCE_TIMEOUT_TICKS + 10
"""Ticks each of these rows runs: past the timeout, so a held waiter's degraded sampling is observable rather
than merely absent."""


def _clearance_world() -> _DispatchWorld:
    """One lane under the clearance lease, on a card with room for one SDXL job's full materialisation.

    A single sampling slot and a queue of one: the lone-waiter shape, where nothing else on the card can
    account for a hold and nothing can free anything while the waiter waits.
    """
    return _DispatchWorld(
        card=_CLEARANCE_CARD,
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_TICK_SECONDS,
    )


async def _drive_lone_staged_waiter(world: _DispatchWorld) -> ImageGenerateJobPopResponse:
    """Queue one SDXL job and run the row until it samples or the row runs out of ticks."""
    width, height = _CLEARANCE_JOB_SHAPE
    job = make_job_pop_response(_SDXL.name, width=width, height=height, ddim_steps=20)
    await world.pop(job)
    for _ in range(_CLEARANCE_TICKS):
        await world.step()
        if world.dispatch_tick(job) is not None:
            break
    return job


async def test_r_a_staged_waiter_is_cleared_into_the_room_the_card_already_has() -> None:
    """A lone staged job is settled by clearance within a few ticks, not once its lease has run out.

    This row encodes the failure in which dispatch under the lease books the job an encode-only staging reservation,
    and the clearance re-price charged the job's full peak against measured free net of every outstanding reservation,
    its own staging entry included, so the waiter read as short by its own encode charge. Nothing on the card
    changes while a lone waiter waits, so no eviction and no completion could release it: the hold stood until
    the child sampled through its bounded lease-acquire timeout, and every job of that shape paid a full minute
    of dead card time.

    Clearance now prices the job net of what it holds, and on this card that outstanding charge neither fits the
    reading nor exceeds the ceiling, so alone it would defer against a figure that never moves. Clearance also
    presents what the job holds, so the ceiling test reads the whole need, finds it just over what the emptied
    card offers, and the accepted job takes its one real load at once.

    Read as one statement: a lone waiter is settled by clearance, never by its lease timeout. Its consequences
    are that the waiter is cleared within a few ticks of being staged, and that no lane in the run reaches its
    lease-acquire timeout, which is the only other way a staged job ever samples.
    """
    world = _clearance_world()

    job = await _drive_lone_staged_waiter(world)

    context = "own staging charge"
    _assert_the_staged_need_misses_the_reading(world, str(job.id_))
    candidate_mb, held_mb, _available_mb = _first_clearance_price_mb(world, str(job.id_))
    staged_need_mb = candidate_mb + held_mb
    ceiling_mb = world.scheduler.achievable_ceiling_mb(None)
    assert ceiling_mb is not None and staged_need_mb > ceiling_mb, (
        f"precondition: the whole need ({staged_need_mb:.0f}MB) must sit over the card's achievable ceiling "
        f"({ceiling_mb}MB), or the ceiling attempt never decides the job. {world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(job)
    assert dispatch_tick is not None, (
        f"{context}: the job never sampled, though the only lane on the card was staged with it and the card "
        f"had room for its whole materialisation. {world.state_dump()}"
    )
    assert dispatch_tick <= _CLEARANCE_TICK_CEILING, (
        f"{context}: the job took {dispatch_tick} ticks to reach sampling, past the "
        f"{_CLEARANCE_TICK_CEILING}-tick ceiling a lone waiter's clearance comes in under. "
        f"{world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so the card "
        f"was dark for {CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS:.0f}s per job and the window that ran was "
        f"unpriced. {world.state_dump()}"
    )
    assert [job_id for _tick, _lane, job_id in world.clearance_grants] == [str(job.id_)], (
        f"{context}: the job entered its load-and-sample window without a grant "
        f"({world.clearance_grants}), so nothing here was decided by the clearance gate at all. "
        f"{world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Partial-load seat: an extra-large checkpoint over the card's ceiling clears at the seat ComfyUI loads it into
# --------------------------------------------------------------------------------------------------------

_PARTIAL_SEAT_JOB_SHAPE = (768, 1344)
"""The Krea2 job's resolution: a portrait megapixel, whose static sampling peak sits above a 16 GB card's
achievable ceiling while its weights alone sit under it."""

_PARTIAL_SEAT_JOB_COUNT = 3
"""Jobs queued back to back, each a retry whose one real load on this card already ran."""

_PARTIAL_SEAT_TICKS = _CLEARANCE_TIMEOUT_TICKS * (_PARTIAL_SEAT_JOB_COUNT + 1)
"""Ticks the row runs: long enough for every job to sample even if each one waited its whole lease timeout."""


def _partial_seat_world() -> _DispatchWorld:
    """One lane under the clearance lease on a 16 GB card, serving the Krea2 class alone."""
    return _DispatchWorld(
        card=_CARD_16GB,
        lane_count=1,
        max_threads=1,
        queue_depth=_PARTIAL_SEAT_JOB_COUNT,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_TICK_SECONDS,
        unload_models_from_vram_often=True,
        extra_model_classes=(_KREA2,),
    )


async def test_r_an_extra_large_checkpoint_over_the_ceiling_clears_at_its_partial_load_seat() -> None:
    """Every Krea2 job on a 16 GB card is cleared by clearance, none by its lease-acquire timeout.

    This row encodes the failure in which the job's whole sampling peak sits above what the emptied card offers, so
    clearance refused it as impossible unless it took the ceiling trigger's one real load. That load is spent per job
    and card. A job retried after a sampling fault that was not a resource failure had already spent it, so it was
    denied and held until its child sampled unpriced at the lease-acquire timeout, where ComfyUI loaded the
    checkpoint partially and served it anyway. Each such job left the card dark for the whole timeout.

    Clearance now prices an extra-large job without LoRAs at its partial-load seat on a converged card: a share
    of its weights plus the larger of its measured activation and ComfyUI's inference reserve. The seat fits
    the card, so each job is granted as soon as the card has nothing left to reclaim.
    """
    world = _partial_seat_world()
    width, height = _PARTIAL_SEAT_JOB_SHAPE
    jobs = [
        make_job_pop_response(_KREA2.name, width=width, height=height, ddim_steps=8)
        for _ in range(_PARTIAL_SEAT_JOB_COUNT)
    ]
    for job in jobs:
        await world.pop(job)
        assert job.id_ is not None
        tracked = world._job_tracker.get_tracked_job(job.id_)
        assert tracked is not None
        # A single-card worker scopes the card as None. The retry's earlier attempt ran there and failed without
        # a resource fault, which leaves the attempt spent and no continuation in progress.
        tracked.measured_attempted_device_indices.add(None)
    for _ in range(_PARTIAL_SEAT_TICKS):
        await world.step()
        if all(world.dispatch_tick(job) is not None for job in jobs):
            break

    context = "partial-load seat"
    unsampled = [str(job.id_) for job in jobs if world.dispatch_tick(job) is None]
    assert not unsampled, f"{context}: job(s) {unsampled} never sampled. {world.state_dump()}"
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so a job the "
        f"card serves by a partial load left it dark for {CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS:.0f}s. "
        f"{world.state_dump()}"
    )
    granted = [job_id for _tick, _lane, job_id in world.clearance_grants]
    assert granted == [str(job.id_) for job in jobs], (
        f"{context}: clearance granted {granted}, so not every job was priced by the clearance gate. "
        f"{world.state_dump()}"
    )


_LANE_STARVED_CARD = _CardClass("lane_starved", 8261.0)
"""A card on which the staged SDXL head is short by more than any two service lanes return.

Beside the head's own context and staged encode sit the post-processing lane's context, safety's whole
footprint and the image-utilities lane's context. The head's remaining charge (its staged price,
:func:`clearance_mod.staged_sampling_peak_mb`, less the encode it holds) exceeds the measured free by more than
the post-processing lane and safety return together, and by less than all three lanes return, so it clears only
once every lane is off the card. The staging charge its preload is admitted against still fits beside all three
lanes, so the rungs are taken at clearance and not at the preload."""

_LANE_EXIT_SECONDS = 0.1
"""How long a paused lane's process takes to exit, about what a lane's replacement state machine takes."""

_LANE_RUNG_TICK_SECONDS = 0.5
"""A control-loop cadence fine enough that a lane's exit and the reading after it are separate evaluations."""


async def test_r_a_head_starved_by_three_lanes_waits_one_grace_not_three() -> None:
    """A staged head short by three service lanes waits out the grace once and then takes each lane as it exits.

    This row encodes the failure in which applying a lane rung stopped the waiter's clearance clock and the next hold
    restarted it, so each rung waited a fresh teardown grace though each lane's process exited within a fraction
    of a second. A head that needed the post-processing lane, safety and the utilities lane off the card sat
    on an idle card for three graces.

    Each rung is now graded on its lane's exit and a reading taken after it, as the verified ladder grades its own
    teardowns, and the next rung is offered once the grade lands. The first rung still waits the grace from the
    head's first hold. Every rung after it lands within a lane exit and two evaluations of the one before, and
    the head is cleared once the last lane is gone, with no lane reaching its lease-acquire timeout.
    """
    world = _DispatchWorld(
        card=_LANE_STARVED_CARD,
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_LANE_RUNG_TICK_SECONDS,
        service_contexts=True,
        safety_off_gpu_allowed=True,
        service_lane_exit_seconds=_LANE_EXIT_SECONDS,
    )
    width, height = _CLEARANCE_JOB_SHAPE
    job = make_job_pop_response(_SDXL.name, width=width, height=height, ddim_steps=20)
    started_at = world.now
    await world.pop(job)
    for _ in range(int(CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS / _LANE_RUNG_TICK_SECONDS) + 10):
        await world.step()
        if world.dispatch_tick(job) is not None:
            break

    context = "graded lane rungs"
    _assert_the_staged_need_misses_the_reading(world, str(job.id_))
    rungs = sorted(
        [(now, process_id) for _tick, now, process_id, _owner in world.service_lane_pauses]
        + [(now, _SAFETY_PROCESS_ID) for _tick, now, _owner in world.safety_pause_events],
    )
    assert [process_id for _now, process_id in rungs] == [
        _POST_PROCESS_LANE_ID,
        _SAFETY_PROCESS_ID,
        _UTILITIES_LANE_ID,
    ], f"{context}: the lanes were not taken cheapest first, one each ({rungs}). {world.state_dump()}"
    assert rungs[0][0] - started_at >= _FIRST_PARTY_TEARDOWN_GRACE_SECONDS, (
        f"{context}: the first lane was paused {rungs[0][0] - started_at:.1f}s after the job arrived, inside the "
        f"{_FIRST_PARTY_TEARDOWN_GRACE_SECONDS:.0f}s grace a head waits out before its first lane rung. "
        f"{world.state_dump()}"
    )
    rung_spacing_ceiling = _LANE_EXIT_SECONDS + 2 * _LANE_RUNG_TICK_SECONDS
    for (earlier, earlier_lane), (later, later_lane) in itertools.pairwise(rungs):
        assert later - earlier <= rung_spacing_ceiling, (
            f"{context}: lane {later_lane} was paused {later - earlier:.1f}s after lane {earlier_lane}, past the "
            f"{rung_spacing_ceiling:.1f}s a lane exit and the reading after it take. The rung waited on a clock, "
            f"not on the previous rung's grade. {world.state_dump()}"
        )
    grant = next((tick for tick, _lane, job_id in world.clearance_grants if job_id == str(job.id_)), None)
    assert grant is not None, f"{context}: the head was never cleared. {world.state_dump()}"
    granted_at = started_at + grant * _LANE_RUNG_TICK_SECONDS
    assert granted_at - rungs[-1][0] <= rung_spacing_ceiling, (
        f"{context}: the head was cleared {granted_at - rungs[-1][0]:.1f}s after the last lane was paused, past "
        f"the {rung_spacing_ceiling:.1f}s its exit takes. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout. "
        f"{world.state_dump()}"
    )


_RESIDENCY_SAFETY_CARD = _CardClass("residency_safety", 20000.0)
"""A card on which the extra-large model's weights fit beside safety and its LoRA job's whole need does not.

The whole need is the clearance price of the staged job (:func:`clearance_mod.staged_sampling_peak_mb`)."""

_RESIDENCY_SAFETY_GRANT_CEILING_SECONDS = 3.0
"""Seconds from the job's arrival to its grant, enough for the residency's establishment and one clearance pass."""


async def _drive_residency_safety_job(*, lora: bool) -> tuple[_DispatchWorld, ImageGenerateJobPopResponse, float]:
    """One extra-large job on a card whose operator keeps safety on the GPU. Returns the world, job and start."""
    from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

    world = _DispatchWorld(
        card=_RESIDENCY_SAFETY_CARD,
        lane_count=2,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=True,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        safety_off_gpu_allowed=False,
        service_lane_exit_seconds=_LANE_EXIT_SECONDS,
        tick_seconds=_LANE_RUNG_TICK_SECONDS,
        extra_model_classes=(_KREA2,),
    )
    # The model's weights leave one context of room on this card, so the dominance verdict holds it on rung 1
    # and grants no residency. The operator pin is the input that makes it a residency, which is the mechanism
    # whose safety move this row reads.
    world.scheduler._runtime_config.bridge_data.whole_card_models = [_KREA2.name]  # type: ignore[attr-defined]
    loras = [LorasPayloadEntry(name="some_lora", model=1.0, clip=1.0)] if lora else None
    job = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=8, loras=loras)
    started_at = world.now
    await world.pop(job)
    for _ in range(int(CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS / _LANE_RUNG_TICK_SECONDS) + 20):
        await world.step()
        if world.dispatch_tick(job) is not None:
            break
    return world, job, started_at


@pytest.mark.parametrize("lora", [True, False], ids=["lora_job", "plain_job"])
async def test_r_a_residency_moves_safety_only_for_a_job_clearance_cannot_seat_beside_it(lora: bool) -> None:
    """A residency moves safety off at once for a job that cannot be seated beside it, and keeps it otherwise.

    This row encodes the failure in which, with safety held on the GPU by configuration, a residency moved safety off
    only when its model's weights could not fit beside it. Clearance prices the job's whole need. A LoRA job of a large
    model cannot be seated partially, so one whose weights fit beside safety and whose need did not was held at
    clearance on an idle card until the runtime placement's sustained-pressure dwell moved safety anyway.

    Read as one statement: the residency moves safety when clearance could not seat its job beside it. Its
    consequences are that the LoRA job is granted at once by price, with safety moved at the residency's
    establishment, and that the plain job, which clearance seats partially, is granted with safety left on the GPU.
    """
    world, job, _started_at = await _drive_residency_safety_job(lora=lora)

    context = f"residency safety ({'LoRA' if lora else 'plain'} job)"
    grant = next((tick for tick, _lane, job_id in world.clearance_grants if job_id == str(job.id_)), None)
    assert grant is not None, f"{context}: the job was never cleared. {world.state_dump()}"
    granted_after = grant * _LANE_RUNG_TICK_SECONDS
    assert granted_after <= _RESIDENCY_SAFETY_GRANT_CEILING_SECONDS, (
        f"{context}: the job was cleared {granted_after:.1f}s after it arrived, past the "
        f"{_RESIDENCY_SAFETY_GRANT_CEILING_SECONDS:.0f}s an establishment and one clearance pass take. "
        f"{world.state_dump()}"
    )
    assert world.scheduler._ensure_preload_arbiter().measured_attempts == 0, (
        f"{context}: the job was cleared by a speculative load, not by price. {world.state_dump()}"
    )
    safety_moved = bool(world.safety_pause_events)
    assert safety_moved is lora, (
        f"{context}: safety {'was' if safety_moved else 'was not'} moved off the card "
        f"({world.safety_pause_events}). {world.state_dump()}"
    )


async def test_r_defect_reinjection_a_weight_test_holds_a_lora_job_beside_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defect reinjection: deciding on the weights alone, the LoRA job is held beside safety and not priced in."""
    monkeypatch.setattr(InferenceScheduler, "_residency_head_need_mb", lambda _self, _model, **_kwargs: None)
    world, job, _started_at = await _drive_residency_safety_job(lora=True)

    grant = next((tick for tick, _lane, job_id in world.clearance_grants if job_id == str(job.id_)), None)
    assert not world.safety_pause_events, f"weights alone moved safety: {world.safety_pause_events}"
    _assert_the_staged_need_misses_the_reading(world, str(job.id_))
    assert grant is None or grant * _LANE_RUNG_TICK_SECONDS > _RESIDENCY_SAFETY_GRANT_CEILING_SECONDS, (
        f"the LoRA job was cleared at once beside safety with the weights deciding, so this row no longer "
        f"distinguishes the job's need from the weights. {world.state_dump()}"
    )


_UNSEEN_TENANT_MB = 2500.0
"""Device memory no lane holds that the row puts on the card. It stands for what an idle lane kept after its model
left for host RAM, in the shortfall that held a large model for its whole lease-acquire timeout.

It is sized so the head's shortfall once it arrives sits past the measured attempt band, the shortfall the
diagnostic horizon applied to."""

_UNSEEN_TENANT_SHAPES = {
    "from_the_start": 1,
    "after_the_first_lane_rung": int(12.5 / _LANE_RUNG_TICK_SECONDS),
}
"""When the unseen tenant arrives, as the tick it is scripted on. From the start, no lane rung can close the
shortfall and none is taken. Just after the first rung (the post-processing lane, paused at 11 s) and the safety
rung at 12 s, the rungs return their room and the head is still short. A tenant arriving any later finds the
waiter already cleared into the room the safety rung returned."""

_UNSEEN_TENANT_SLACK_SECONDS = 3.0
"""Seconds past the probe delay the grant may land, enough for a lane exit and the readings after it."""

_UNSEEN_TENANT_MODEL = _FLUX
"""The large model the waiter's job runs, as in the shortfall this row encodes.

The job has a LoRA, so :func:`pricing_mod.partial_seat_mb` does not seat it and clearance prices its whole
need. An SDXL head cannot carry this row. Its diffusion weights less the encode it holds once staged are smaller
than what the three service lanes return, so whenever its reading also leaves room for its non-weight reserve
(which a measured attempt needs), a lane rung can close its shortfall."""

_UNSEEN_TENANT_CARD = _CardClass("unseen_tenant", 17000.0)
"""A card on which the staged Flux LoRA head is short by more than every service lane returns once the tenant is
on it, while its preload's staging charge and its non-weight reserve still fit the reading.

With the tenant on from the start, no rung closes the shortfall and the ladder does not take one. With the tenant
arriving after the first rung, the head is short before it by less than the three lanes return, so the ladder
starts on the lanes, and after it by more."""


def _unseen_tenant_world(arrival_tick: int) -> _DispatchWorld:
    """The service-lane card with an unseen tenant scripted onto it at ``arrival_tick``."""
    return _DispatchWorld(
        card=_UNSEEN_TENANT_CARD,
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_LANE_RUNG_TICK_SECONDS,
        service_contexts=True,
        safety_off_gpu_allowed=True,
        service_lane_exit_seconds=_LANE_EXIT_SECONDS,
        foreign_vram_mb_by_tick={arrival_tick: _UNSEEN_TENANT_MB},
    )


async def _drive_unseen_tenant_waiter(world: _DispatchWorld) -> tuple[ImageGenerateJobPopResponse, float]:
    """Queue one Flux LoRA job and run the row past the lease-acquire timeout. Returns the job and its start."""
    from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

    width, height = _CLEARANCE_JOB_SHAPE
    job = make_job_pop_response(
        _UNSEEN_TENANT_MODEL.name,
        width=width,
        height=height,
        ddim_steps=20,
        loras=[LorasPayloadEntry(name="some_lora", model=1.0, clip=1.0)],
    )
    started_at = world.now
    await world.pop(job)
    for _ in range(int(CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS / _LANE_RUNG_TICK_SECONDS) + 20):
        await world.step()
        if world.dispatch_tick(job) is not None:
            break
    return job, started_at


@pytest.mark.parametrize("arrival", sorted(_UNSEEN_TENANT_SHAPES))
async def test_r_a_waiter_nothing_can_help_is_probed_one_delay_after_its_last_rung(arrival: str) -> None:
    """A staged waiter short by a tenant no reclaim can free is probed a probe delay after its ladder is spent.

    This row encodes the failure in which a staged waiter the ladder could not seat waited the diagnostic horizon
    before its one measured load, clamped to a deadline read on its starved clock. The horizon gives reclaim a window
    before a load goes into a tenant the ledger cannot see. The child makes that same load unpriced at its
    lease-acquire timeout, so for a staged waiter the horizon only idled the card. A lane rung also restarts the
    starved clock, so a waiter still short after its rungs reached its timeout first. On a 24 GB card a large
    model short by 871 MB of an idle lane's residue held the card idle for its whole 60 s timeout.

    Read as one statement: once nothing the worker does can seat a staged waiter, its one real load comes a
    probe delay later. Its consequences are that the job is cleared by the measured load within a probe delay of
    its last rung (or of its arrival when none is taken), and that no lane reaches its lease-acquire timeout.
    """
    world = _unseen_tenant_world(_UNSEEN_TENANT_SHAPES[arrival])

    job, started_at = await _drive_unseen_tenant_waiter(world)

    context = f"waiter nothing can help (tenant {arrival.replace('_', ' ')})"
    lane_rungs = [now for _tick, now, _process_id, _owner in world.service_lane_pauses]
    if arrival == "after_the_first_lane_rung":
        assert lane_rungs, f"precondition: no lane rung was taken before the tenant arrived. {world.state_dump()}"
    else:
        assert not lane_rungs, (
            f"precondition: with the tenant on from the start no lane rung can close the shortfall, yet lane rungs "
            f"were taken at {lane_rungs}. {world.state_dump()}"
        )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout. "
        f"{world.state_dump()}"
    )
    grant = next((tick for tick, _lane, job_id in world.clearance_grants if job_id == str(job.id_)), None)
    assert grant is not None, f"{context}: the job was never cleared. {world.state_dump()}"
    assert world.scheduler._ensure_preload_arbiter().measured_attempts == 1, (
        f"{context}: the grant was not the measured load, so the tenant did not hold the job off the card. "
        f"{world.state_dump()}"
    )
    spent_at = max(lane_rungs, default=started_at)
    probe_delay = float(world.scheduler._runtime_config.bridge_data.measured_load_probe_seconds)
    granted_after = started_at + grant * _LANE_RUNG_TICK_SECONDS - spent_at
    assert granted_after <= probe_delay + _UNSEEN_TENANT_SLACK_SECONDS, (
        f"{context}: the job was cleared {granted_after:.1f}s after the ladder was spent, past the "
        f"{probe_delay:.0f}s probe delay. {world.state_dump()}"
    )


async def test_r_defect_reinjection_the_horizon_and_the_starved_deadline_time_out_a_waiter_after_its_rung(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defect reinjection: with the long horizon and a deadline read on the starved clock, the waiter times out.

    The rung near 12 s restarts the starved clock, and the deadline it is clamped to falls past the child's
    lease-acquire timeout, so the job samples unpriced.
    """
    from horde_worker_regen.process_management.resources import vram_arbiter as arbiter_mod

    def horizon_due(_cls: object, request: arbiter_mod.VramRequest, measured: object) -> bool:
        headroom = measured.headroom_mb  # type: ignore[attr-defined]
        shortfall_mb = -headroom if headroom is not None else float("inf")
        if shortfall_mb <= arbiter_mod._MEASURED_ATTEMPT_BAND_MB or request.candidate_measured:
            delay = request.probe_after_seconds
        else:
            delay = max(request.probe_after_seconds, arbiter_mod._STARVATION_DIAGNOSTIC_SECONDS)
        if request.attempt_deadline_seconds is not None:
            delay = min(delay, request.attempt_deadline_seconds)
        return request.starved_seconds >= delay

    monkeypatch.setattr(arbiter_mod.VramArbiter, "_probe_due", classmethod(horizon_due))
    world = _unseen_tenant_world(_UNSEEN_TENANT_SHAPES["after_the_first_lane_rung"])

    job, _started_at = await _drive_unseen_tenant_waiter(world)

    last_hold = next(
        (
            record
            for record in reversed(world.decision_records)
            if record.decision_kind is DecisionKind.CLEARANCE
            and record.subject == str(job.id_)
            and record.verdict is DecisionVerdict.DEFER
        ),
        None,
    )
    assert last_hold is not None, f"precondition: the waiter was never held at clearance. {world.state_dump()}"
    last_deficit_mb = last_hold.inputs.get("room_deficit_mb")
    assert isinstance(last_deficit_mb, float) and last_deficit_mb > arbiter_mod._MEASURED_ATTEMPT_BAND_MB, (
        f"precondition: the shortfall the waiter is left with ({last_deficit_mb}MB) must sit past the "
        f"{arbiter_mod._MEASURED_ATTEMPT_BAND_MB:.0f}MB measured attempt band, the shortfall the horizon applies to. "
        f"{world.state_dump()}"
    )
    assert [job_id for _tick, _lane, job_id in world.clearance_timeouts] == [str(job.id_)], (
        "with the horizon and the starved-clock deadline the waiter must reach its lease-acquire timeout; the run "
        f"recorded {world.clearance_timeouts}. {world.state_dump()}"
    )


_SIBLING_ENCODE_MB = 554.0
"""What the light sibling's encode holds on the card: about a quarter of the staging charge booked for it."""

_SIBLING_CHARGE_CARD = _CardClass("sibling_charge", 11000.0)
"""A card on which the clearance head fits beside its primed sibling only when the sibling is charged what it holds.

When the outgoing sampler finishes the head has 6276 MB of measured free against a 550 MB noise buffer and a
4927 MB remaining charge. The 1494 MB of the sibling's staging charge its encode never used would leave 4232 MB
available, short of the head, and nothing on the card changes while two staged lanes wait."""


async def test_r_a_primed_sibling_behind_the_clearance_head_is_charged_what_it_holds() -> None:
    """A light sibling staged behind the clearance head does not hold the head off with its unused staging charge.

    This row encodes the failure in which a staged waiter's dispatch books the flat encode staging charge, and the head
    was priced against that charge for every other staged waiter. A sibling whose encode is done holds only
    what the device-free reading already shows, so the rest of its charge described nothing on the card, and
    the head read short by it. Slot order keeps the sibling from clearing first and nothing frees room while
    both wait, so the head waited on lane reclaim or its lease-acquire timeout.

    Three light lanes and one sampling slot: an outgoing sampler, then a large head and a small sibling staged
    together as it finishes, the sibling's encode holding about a quarter of its charge. The head is cleared on
    the tick after its staging, ahead of the sibling, with no reclaim rung and no lane reaching its
    lease-acquire timeout.
    """
    world = _DispatchWorld(
        card=_SIBLING_CHARGE_CARD,
        lane_count=3,
        max_threads=3,
        queue_depth=3,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        gpu_sampling_lease_slots=1,
        tick_seconds=_TICK_SECONDS,
        staged_encode_mb_by_model={_SD15.name: _SIBLING_ENCODE_MB},
    )
    world.seed_resident(0, _SD15_C, in_vram=False)
    world.seed_resident(1, _SD15_OTHER, in_vram=False)
    world.seed_resident(2, _SD15, in_vram=False)
    outgoing = make_job_pop_response(_SD15_C.name, width=512, height=512, ddim_steps=150)
    head = make_job_pop_response(_SD15_OTHER.name, width=2048, height=2048, ddim_steps=20)
    sibling = make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20)
    await world.pop(outgoing)
    await world.step()
    await world.pop(head)
    await world.step()
    await world.pop(sibling)
    for _ in range(_CLEARANCE_TICKS):
        await world.step()
        if world.dispatch_tick(head) is not None and world.dispatch_tick(sibling) is not None:
            break

    context = "sibling staging charge"
    grants = {job_id: tick for tick, _lane, job_id in world.clearance_grants}
    head_window = world.job_windows.get(str(head.id_))
    sibling_window = world.job_windows.get(str(sibling.id_))
    assert head_window is not None and sibling_window is not None, (
        f"{context}: both jobs must have been staged. {world.state_dump()}"
    )
    assert sibling_window.dispatched_at <= head_window.dispatched_at, (
        f"{context}: precondition: the sibling must be staged by the head's first clearance pass, or the head is "
        f"priced without it. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so the head was "
        f"held for room the card already had. {world.state_dump()}"
    )
    assert str(head.id_) in grants and str(sibling.id_) in grants, (
        f"{context}: both staged jobs must be cleared, the head first ({world.clearance_grants}). {world.state_dump()}"
    )
    assert grants[str(head.id_)] < grants[str(sibling.id_)], (
        f"{context}: slot order clears the head before its sibling ({world.clearance_grants}). {world.state_dump()}"
    )
    assert (
        head_window.cleared_at is not None and head_window.cleared_at <= head_window.dispatched_at + _TICK_SECONDS
    ), (
        f"{context}: the head was staged at {head_window.dispatched_at} and cleared at {head_window.cleared_at}, "
        f"past the first clearance pass after its staging. {world.state_dump()}"
    )
    assert not world.ladder_actuations, (
        f"{context}: the reclaim ladder ran {world.ladder_actuations} for a head that fit the card as it stood. "
        f"{world.state_dump()}"
    )


async def test_r_defect_reinjection_a_waiter_whose_holdings_are_not_presented_waits_its_probe_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With clearance presenting none of what the staged job holds, the lone waiter is priced only after its delay.

    Reinjected at the ceiling test alone: the same card, the same dispatch and the same staging reservation, and
    the only difference is that the job's whole need is read as its outstanding charge, under the card's
    achievable ceiling, so the card is never judged impossible and the ceiling attempt that clears the job
    inside a few ticks never fires. What is left is the clearance clock, and the measured attempt comes only
    once the waiter has starved for the card's probe delay.
    """
    monkeypatch.setattr(clearance_mod, "staged_held_mb", lambda *_args: 0.0)
    world = _clearance_world()
    delay_ticks = int(
        float(world._scheduler._runtime_config.bridge_data.measured_load_probe_seconds) / _TICK_SECONDS,
    )

    job = await _drive_lone_staged_waiter(world)

    assert not world.clearance_timeouts, (
        "the clearance clock must price the waiter before the lease-acquire timeout even with the ceiling "
        f"blind to its holdings; the run recorded {world.clearance_timeouts}. {world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(job)
    assert dispatch_tick is not None and dispatch_tick > _CLEARANCE_TICK_CEILING and dispatch_tick >= delay_ticks, (
        "a ceiling blind to the job's holdings cannot fire the ceiling attempt, so the job waits for the probe "
        f"delay ({delay_ticks} ticks) past the {_CLEARANCE_TICK_CEILING} ticks the ceiling attempt takes; this run "
        f"reached sampling on tick {dispatch_tick}. {world.state_dump()}"
    )
    assert dispatch_tick < _CLEARANCE_TIMEOUT_TICKS, (
        f"the deadline attempt must land inside the {CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS:.0f}s timeout; "
        f"this run reached sampling on tick {dispatch_tick}. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Lone staged waiter: a card that fits the job in principle but not at the reading is settled by a priced load
# --------------------------------------------------------------------------------------------------------

_LONE_WAITER_CARDS = {
    "inside_band": _CardClass("lone_waiter_inside_band", 7473.0),
    "outside_band": _CardClass("lone_waiter_outside_band", 7031.0),
}
"""Cards on which the staged job's whole need sits under the achievable ceiling while its outstanding charge
misses the measured available room.

The whole need is the staged price (:func:`clearance_mod.staged_sampling_peak_mb`). The lane's context (1354 MB)
is on the card and outside the ceiling's account, so the miss is the job's whole need less what the emptied card
offers after that context: about 700 MB on the first card, inside the measured attempt band, and about 1150 MB on
the second, past it. Nothing else is on either card, so no reclaim and no completion can close the miss."""


def _lone_waiter_world(card: _CardClass, *, model_already_staged: bool) -> _DispatchWorld:
    """One lane under the clearance lease on ``card``, its job's model either preloaded or already in host RAM."""
    world = _DispatchWorld(
        card=card,
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_TICK_SECONDS,
    )
    if model_already_staged:
        world.seed_resident(0, _SDXL, in_vram=False)
    return world


@pytest.mark.parametrize("model_already_staged", [False, True], ids=["preloaded", "already_in_ram"])
@pytest.mark.parametrize("shortfall", sorted(_LONE_WAITER_CARDS))
async def test_z_a_lone_staged_waiter_is_priced_before_its_lease_runs_out(
    shortfall: str,
    model_already_staged: bool,
) -> None:
    """A staged job nothing else on the card can help earns its one measured load before its lease times out.

    This row encodes the failure in which a staged waiter's measured-load probe was timed by the head-starvation clock,
    which a preload send cleared and which only the preload pass restarted. A job whose model was preloaded had
    no clock once staged and never earned the probe, so it waited out its lease-acquire timeout and loaded
    unpriced; a job whose model needed no preload kept the clock it started at pop and earned it. Past the
    measured-attempt band the probe also waited the full diagnostic horizon, which equals that timeout.

    Read as one statement: a lone staged waiter's wait is clearance's to time, and its probe comes before the
    timeout. Its consequences are that the job reaches sampling through a grant that the measured-load probe
    issued, inside the timeout, whether or not its model was preloaded and whether the miss is inside the band
    or past it, and that no lane reaches the timeout.
    """
    world = _lone_waiter_world(_LONE_WAITER_CARDS[shortfall], model_already_staged=model_already_staged)

    job = await _drive_lone_staged_waiter(world)

    context = f"lone staged waiter ({shortfall}, {'already in RAM' if model_already_staged else 'preloaded'})"
    from horde_worker_regen.process_management.resources import vram_arbiter as arbiter_mod

    shortfall_mb = _assert_the_staged_need_misses_the_reading(world, str(job.id_))
    assert (shortfall_mb <= arbiter_mod._MEASURED_ATTEMPT_BAND_MB) is (shortfall == "inside_band"), (
        f"precondition: the {shortfall_mb:.0f}MB miss must sit {shortfall.replace('_', ' ')} the "
        f"{arbiter_mod._MEASURED_ATTEMPT_BAND_MB:.0f}MB measured attempt band. {world.state_dump()}"
    )
    candidate_mb, held_mb, _available_mb = _first_clearance_price_mb(world, str(job.id_))
    ceiling_mb = world.scheduler.achievable_ceiling_mb(None)
    assert ceiling_mb is not None and candidate_mb + held_mb <= ceiling_mb, (
        f"precondition: the whole need ({candidate_mb + held_mb:.0f}MB) must sit under the card's achievable "
        f"ceiling ({ceiling_mb}MB), or the ceiling attempt decides the job in place of the probe. "
        f"{world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(job)
    assert dispatch_tick is not None and dispatch_tick < _CLEARANCE_TIMEOUT_TICKS, (
        f"{context}: the job reached sampling on tick {dispatch_tick}, not inside the "
        f"{_CLEARANCE_TIMEOUT_TICKS}-tick lease-acquire timeout. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so the load "
        f"ran unpriced. {world.state_dump()}"
    )
    assert [job_id for _tick, _lane, job_id in world.clearance_grants] == [str(job.id_)], (
        f"{context}: the job entered its load-and-sample window without a grant ({world.clearance_grants}). "
        f"{world.state_dump()}"
    )
    assert world.scheduler._ensure_preload_arbiter().measured_attempts == 1, (
        f"{context}: the grant was not the measured-load probe "
        f"({world.scheduler._ensure_preload_arbiter().measured_attempts} attempts), so the card's reading was "
        f"not what this row says it is. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# What the parent learns from its children's memory reports
# --------------------------------------------------------------------------------------------------------

_FOOTPRINT_ROTATION = (_SDXL, _SD15)
"""Two checkpoints a 24 GB card holds at once, so every job of the run is priced from the same two keys."""

_FOOTPRINT_JOBS = 16
_FOOTPRINT_TICKS = 200


def _footprint_world(*, child_reports_card_sized_peaks: bool) -> _DispatchWorld:
    """A 24 GB card with two lanes and serial sampling, the shape the learned store prices every job on."""
    return _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=1,
        queue_depth=_QUEUE_DEPTH,
        whole_card_enabled=False,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        learned_footprints=True,
        child_reports_card_sized_peaks=child_reports_card_sized_peaks,
    )


async def _drive_footprint_rotation(world: _DispatchWorld) -> list[ImageGenerateJobPopResponse]:
    """Keep ``world`` fed with the rotation for the run and return every job it was given."""
    jobs: list[ImageGenerateJobPopResponse] = []
    for _ in range(_FOOTPRINT_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _QUEUE_DEPTH and len(jobs) < _FOOTPRINT_JOBS:
            model = _FOOTPRINT_ROTATION[len(jobs) % len(_FOOTPRINT_ROTATION)]
            job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=30)
            await world.pop(job)
            jobs.append(job)
        await world.step()
    return jobs


def _sampled_count(world: _DispatchWorld, jobs: list[ImageGenerateJobPopResponse]) -> int:
    return sum(1 for job in jobs if world.dispatch_tick(job) is not None)


async def test_s_card_sized_child_peaks_do_not_price_the_next_job_at_the_card() -> None:
    """A child whose allocator high-water is the whole card must not teach the parent that its job costs that.

    This row encodes the failure in which the parent learns each job's sampling peak from the child's allocator
    high-water since its last report, keyed by baseline and resolution band. That counter is the process's, not the
    job's: a process that overflowed on WDDM, or that kept another checkpoint cached beside the job, reports
    the size of the card. The learned watermark only rises and is persisted, so one such report priced every
    later job of that key at the whole card. On a card that was nine-tenths free, every preload was deferred
    against room it could not find, the dispatch reservation of the running job was booked at the same figure,
    and the worker ran serial model swaps at less than half its throughput until the operator disabled the
    budget.

    Read as one statement: what a child reports above what the card can give a process is not evidence about
    the job. Its consequences are that a run whose children report card-sized peaks samples the same work as a
    run whose children report the truth, and that no learned sampling peak sits above the card's ceiling.
    """
    truthful = _footprint_world(child_reports_card_sized_peaks=False)
    polluted = _footprint_world(child_reports_card_sized_peaks=True)

    truthful_jobs = await _drive_footprint_rotation(truthful)
    polluted_jobs = await _drive_footprint_rotation(polluted)

    context = "card-sized child peaks"
    ceiling_mb = plausible_activation_ceiling_mb(_CARD_24GB.total_mb)
    assert ceiling_mb is not None
    truthful_peaks = {
        key: observation.watermark_mb
        for key, observation in truthful.footprint_store._observations.items()
        if key.stage is FootprintStage.SAMPLE
    }
    assert truthful_peaks, f"{context}: the truthful run learned no sampling peak at all, so the feed is not wired"
    polluted_peaks = {
        key: observation.watermark_mb
        for key, observation in polluted.footprint_store._observations.items()
        if key.stage is FootprintStage.SAMPLE
    }
    assert all(peak <= ceiling_mb for peak in polluted_peaks.values()), (
        f"{context}: a learned sampling peak sits above the card's {ceiling_mb:.0f} MB ceiling: {polluted_peaks}"
    )
    assert _sampled_count(truthful, truthful_jobs) == _FOOTPRINT_JOBS, (
        f"{context}: the truthful run itself did not sample its work. {truthful.state_dump()}"
    )
    assert _sampled_count(polluted, polluted_jobs) == _sampled_count(truthful, truthful_jobs), (
        f"{context}: the polluted run sampled {_sampled_count(polluted, polluted_jobs)} jobs against the "
        f"truthful run's {_sampled_count(truthful, truthful_jobs)}. {polluted.state_dump()}"
    )


_JOB_CLASS_BATCHES = (4, 1, 1) * 8
"""Batch sizes of the row's SDXL jobs in arrival order: one batched job to every two single images."""

_JOB_CLASS_TICKS = 420
"""Ticks the row runs: enough for every job to sample and for each class's window to pass its minimum."""

_JOB_CLASS_TWO_SAMPLER_FLOOR = 0.05
"""Share of sampling ticks on which two lanes must sample at once. Class pricing reaches about 0.12 on this
workload and pooled pricing none, so the floor separates the two with room for scheduling noise."""


async def _drive_job_class_mix() -> _DispatchWorld:
    """Run two SDXL checkpoints on a 24 GB card over the batched and single-image mix, learning as they report."""
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        tick_seconds=1.0,
        closed_loop=True,
        clearance_lease=True,
        tail_overlap=True,
        learned_footprints=True,
    )
    # Both models have run here before, so the measured price has authority from the first job.
    world.job_tracker._models_with_results.update({_SDXL.name, _SDXL_OTHER.name})
    jobs: list[ImageGenerateJobPopResponse] = []
    for _ in range(_JOB_CLASS_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < 2 and len(jobs) < len(_JOB_CLASS_BATCHES):
            model = (_SDXL, _SDXL_OTHER)[len(jobs) % 2]
            job = make_job_pop_response(
                model.name, width=1024, height=1024, ddim_steps=30, n_iter=_JOB_CLASS_BATCHES[len(jobs)]
            )
            await world.pop(job)
            jobs.append(job)
        await world.step()
    assert _sampled_count(world, jobs) == len(_JOB_CLASS_BATCHES), (
        f"job class: {_sampled_count(world, jobs)} of {len(_JOB_CLASS_BATCHES)} jobs sampled. {world.state_dump()}"
    )
    return world


async def test_s_single_images_are_priced_apart_from_their_bands_batched_jobs() -> None:
    """Two single-image SDXL jobs the card holds at once sample together beside batched traffic in their band.

    This row encodes the failure in which the learned sampling price was one window per baseline and resolution band,
    priced at its second-highest job. Batched jobs peak gigabytes above a single image when they decode, so once two
    were in the window every single-image job in the band was priced at a batched peak. On a 24 GB card that
    priced a batch-1 SDXL job near 13 GB against the 7 GB it used. The overlap gate never had confirmed room and
    clearance never seated a second job beside a running one, so two lanes took turns on a card that held both.

    Read as one statement: a job is priced from what jobs of its own class have used. Its consequence here is
    that the lanes sample two jobs at once on a meaningful share of the run, with no lane reaching its
    lease-acquire timeout.
    """
    world = await _drive_job_class_mix()

    context = "job class"
    share = two_sampler_share(world)
    assert share >= _JOB_CLASS_TWO_SAMPLER_FLOOR, (
        f"{context}: two lanes sampled together on {share:.3f} of sampling ticks, under the "
        f"{_JOB_CLASS_TWO_SAMPLER_FLOOR} floor. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout. "
        f"{world.state_dump()}"
    )


async def test_s_defect_reinjection_pooled_pricing_keeps_the_lanes_taking_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defect reinjection: priced from the pooled window alone, the same workload never samples two jobs at once."""
    monkeypatch.setattr(
        LearnedFootprintStore,
        "measured_job_estimate_net_of_context_mb",
        lambda self, key, _class_key: self.measured_estimate_net_of_context_mb(key),
    )
    world = await _drive_job_class_mix()

    share = two_sampler_share(world)
    assert share < _JOB_CLASS_TWO_SAMPLER_FLOOR, (
        f"pooled pricing: two lanes sampled together on {share:.3f} of sampling ticks, so this row no longer "
        f"distinguishes class pricing from the defect. {world.state_dump()}"
    )


_RESIDENT_SETTLE_TICKS = 20
"""Enough ticks for an idle lane's reports to clear the observer's settle window and its observation floor."""


def _staged_heavy_world() -> _DispatchWorld:
    """A 16 GB card whose first lane holds the extra-large checkpoint in host RAM beside a resident SDXL."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=True,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        clearance_lease=True,
        learned_footprints=True,
    )
    world.seed_resident(0, _FLUX, in_vram=False)
    world.seed_resident(1, _SDXL, in_vram=True)
    return world


async def test_t_a_checkpoint_staged_in_host_ram_is_not_measured_as_resident() -> None:
    """An idle lane holding its checkpoint in host RAM teaches the parent nothing about the checkpoint's cost.

    This row encodes the failure in which under the clearance lease a lane keeps its checkpoint in host RAM between
    jobs and names it as loaded, while its allocator holds a context and a text encoder. The resident-footprint
    observer read the slot as idle and model-loaded and recorded that allocation, report after report, as what
    the checkpoint costs the card at rest. Hundreds of those readings made a whole-card model measure at a
    tenth of its weights, which retired its whole-card claim and admitted it beside siblings it could not fit
    with; every attempt then ran out of memory.

    Read as one statement: a model is resident when its weights are on the card, not when a slot names it. Its
    consequences are that the store holds no resident figure for the staged checkpoint after the lane has sat
    idle past every settle and observation floor, and that the forecast for a job of that model still claims
    the card, exactly as it would with nothing measured.
    """
    world = _staged_heavy_world()
    # The model has run here before, so only the observer's residency gate stands between the reading and the
    # forecast.
    world.job_tracker.record_model_inference_success(_FLUX.name)

    await world.run(_RESIDENT_SETTLE_TICKS)

    context = "checkpoint staged in host RAM"
    resident_keys = [
        key
        for key in world.footprint_store._observations
        if key.stage is FootprintStage.RESIDENT and key.checkpoint == _FLUX.name
    ]
    assert resident_keys == [], (
        f"{context}: the store learned a resident cost for a checkpoint whose weights never reached the card: "
        f"{[(key, world.footprint_store.get_observation(key)) for key in resident_keys]}"
    )
    job = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=20)
    forecast = world.scheduler._forecast_streaming(job, str(_FLUX.baseline))
    assert forecast.measured_footprint_mb is None, (
        f"{context}: the forecast was handed a measured figure of {forecast.measured_footprint_mb} MB"
    )
    assert forecast.needs_exclusive_residency is True, f"{context}: the whole-card claim was retired. {forecast}"


def _staged_heavy_world_beside_its_sibling() -> _DispatchWorld:
    """The staged-heavy card with whole-card residency off, so the sibling lane and its SDXL weights stay.

    Whole-card residency stops the sibling process outright to seat the extra-large head, which no unload leak
    can survive; with it off, the sibling's weights are on the card for as long as its unload returns nothing.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        tick_seconds=_TICK_SECONDS,
        closed_loop=True,
        clearance_lease=True,
        learned_footprints=True,
    )
    world.seed_resident(0, _FLUX, in_vram=False)
    world.seed_resident(1, _SDXL, in_vram=True)
    return world


_CREDIT_TICKS = 10
"""Ticks the staged head is watched for: well inside the lease-acquire timeout, so a grant within them is a
clearance the price admitted, never the timeout's unpriced sampling."""


async def test_u_a_staged_job_is_not_credited_with_weights_it_has_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job staged under the lease is priced at its full peak at clearance, not at its activation alone.

    This row encodes the failure in which dispatch under the lease stages a job with its weights in host RAM, and the
    child marks the model in use as soon as it takes the job. The clearance re-price read that state as the weights
    being resident, credited them out of the candidate, and priced a whole-card model at its activation only.
    Against a card holding a sibling checkpoint that was room to spare, so the grant went out and the load ran
    the card out of memory.

    Read as one statement: weights count as resident when they are on the card, and a primed lane's are not.
    Its consequence is that the staged head's full peak never fits while the sibling's weights still occupy the
    room it needs, whatever the map says about the model being in use. The card has nothing left to reclaim, so
    an extra-large head may still be granted at its partial-load seat, which prices a share of its weights
    against the reading; a full-price admit is only reachable through the credit.
    """
    world = _staged_heavy_world_beside_its_sibling()
    # The sibling's unload returns nothing, so no eviction can make the room; a grant would have to come from
    # the price.
    world.child_unload_leaks_mb = _SDXL.weights_mb
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=20)
    head_verdicts: list[VramVerdict] = []
    evaluate = VramArbiter.evaluate

    def recording_evaluate(self: VramArbiter, request: VramRequest) -> VramVerdict:
        verdict = evaluate(self, request)
        # Clearance alone prices a seat, so a seat-carrying request is the head's clearance re-price, never the
        # staging admit its dispatch made earlier.
        if request.head_job_id == str(head.id_) and request.partial_seat_mb is not None:
            head_verdicts.append(verdict)
        return verdict

    monkeypatch.setattr(VramArbiter, "evaluate", recording_evaluate)
    await world.pop(head)

    for _ in range(_CREDIT_TICKS):
        await world.step()

    context = "staged head credited with unloaded weights"
    assert head in world.job_tracker.jobs_in_progress, f"{context}: the head was never staged. {world.state_dump()}"
    assert head_verdicts, f"{context}: clearance never priced the head at a seat. {world.state_dump()}"
    full_price_admits = [verdict for verdict in head_verdicts if verdict.admits and not verdict.partial_seat]
    assert full_price_admits == [], (
        f"{context}: the head was admitted at its full price with the sibling's {_SDXL.weights_mb:.0f} MB "
        f"still on a {_CARD_16GB.total_mb:.0f} MB card, which only a credit for weights in host RAM prices as "
        f"fitting: {full_price_admits[0].detail}. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Cross-card dispatch: a head parked on one card's cap must not withhold seating on every other card
# --------------------------------------------------------------------------------------------------------

_FOUR_CARD_PIXELS = dict.fromkeys(range(4), 4_194_304)
"""Four identical cards: no eligibility axis differs, so which card serves a job is decided by residency
alone and any serialization the row shows is the dispatch selector's own."""

_FOUR_CARD_MODELS = (_SD15, _SD15_OTHER, _SDXL, _SDXL_OTHER)
"""One model class per card, each seeded on that card's first lane, so every card can serve queued work the
instant it is asked to."""

_FOUR_CARD_PENDING_PER_CLASS = 2
"""Pending jobs kept queued per class, so the queue always holds work for every card and a card that idles
is idling against work it could have taken."""

_FOUR_CARD_SHAPE = (1024, 1024)
_FOUR_CARD_STEPS = 100
"""The traffic's shape: a megapixel job of enough steps that a sampling window spans many ticks.

The world attempts one dispatch per tick at ``max_threads`` of one, so a job that finishes inside a tick can
never be joined by a second and the pool's concurrency would be one however the selector behaved. Work long
beside the tick is what makes how many cards are in use observable at all."""

_FOUR_CARD_FILL_TICKS = 10
"""Ticks the pool has to reach full concurrency.

One dispatch per tick means four cards need four ticks at best; this is comfortably past that and far short
of the first job completing, which keeps the reorder that seats retained copies out of the result. What it
excludes is a worker that never runs more than one card's worth of work."""

_FOUR_CARD_TICK_SECONDS = 0.5
"""How much clock one tick of this row advances, short beside a sampling window for the reason above."""

_FOUR_CARD_TICKS = 60
"""Ticks the row runs for, long enough that a card carrying none of the work shows as duty it never earned."""

_FOUR_CARD_DUTY_FLOOR = 0.20
"""Fraction of its own slot-time each card must spend sampling.

The positive half of the verdict: a pool that reaches full concurrency once and then serializes again would
satisfy a peak-concurrency claim alone. Each card serves one class off weights it already holds, so this is a
modest share of the sampling its lane could do."""


def _four_card_world() -> _DispatchWorld:
    """Four independent cards, two lanes each, one sampling slot per card, one resident model per card.

    The operator posture the failure was found on: ``max_threads`` and ``queue_size`` of one per card, so a
    single running job takes its card's only sampling slot while the card's second lane and every other card
    stay free. Whole-card residency is off and no card's config differs, so nothing but the dispatch selector
    decides how much of the pool is used.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=8,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=_FOUR_CARD_TICK_SECONDS,
        card_max_pixels=_FOUR_CARD_PIXELS,
    )
    for lane_id, model in enumerate(_FOUR_CARD_MODELS):
        world.seed_resident(lane_id, model, in_vram=True)
        assert world.card_of_lane(lane_id) == lane_id, (
            "precondition: each seeded copy must sit on a card of its own, so every card can serve queued work"
        )
    return world


async def _drive_four_card_traffic(world: _DispatchWorld) -> list[int]:
    """Keep every class queued for the whole run and record how many jobs were sampling at each tick.

    The head is always a job for the class seeded on card 0, so as soon as one of those is running the head's
    own card is at its cap for the rest of the run and every further dispatch has to be onto another card.

    Returns:
        The number of jobs in progress after each tick, in order.
    """
    width, height = _FOUR_CARD_SHAPE
    concurrency: list[int] = []
    for _ in range(_FOUR_CARD_TICKS):
        for model in _FOUR_CARD_MODELS:
            # Filled class by class in this order, so the head's own class is always the oldest pending work
            # and the head is a job for card 0 for the whole run.
            while (
                sum(1 for job in world.job_tracker.jobs_pending_inference if job.model == model.name)
                < _FOUR_CARD_PENDING_PER_CLASS
            ):
                await world.pop(
                    make_job_pop_response(model.name, width=width, height=height, ddim_steps=_FOUR_CARD_STEPS),
                )
        await world.step()
        concurrency.append(len(world.job_tracker.jobs_in_progress))
    return concurrency


def _assert_the_whole_pool_was_used(world: _DispatchWorld, concurrency: list[int], *, context: str) -> None:
    """Assert every card carried its own work rather than one card carrying the run."""
    reached = max(concurrency[:_FOUR_CARD_FILL_TICKS], default=0)
    assert reached >= len(_FOUR_CARD_PIXELS), (
        f"{context}: the pool ran at most {reached} job(s) at once over its first {_FOUR_CARD_FILL_TICKS} "
        f"ticks, with {len(_FOUR_CARD_PIXELS)} cards each holding a queued model on an idle lane. "
        f"{world.state_dump()}"
    )
    for device_index in sorted(_FOUR_CARD_PIXELS):
        assert_duty_floor_on_card(world, device_index, _FOUR_CARD_DUTY_FLOOR, context=context)


async def test_s_a_head_parked_on_its_own_cards_cap_does_not_hold_the_other_cards() -> None:
    """Four cards each holding a queued model all sample, though the head's card is at its cap throughout.

    This row encodes the failure in which dispatch selection took only the placement-order head, scoped the concurrency
    cap to that head's card, and returned nothing when the card was full. Nothing else was ever tried, so one
    busy card stopped the whole worker: on an eight-card host fourteen lanes idled with jobs pending whose
    models were already resident on them, and the pop queue drained through a single card's throughput.

    Read as one statement: a card is its own sampling domain, so a head that cannot be seated is a fact about
    one card. Its consequences are that concurrency reaches the card count rather than one, that every card
    earns its own duty, and that the head keeps its place in the queue while it waits for its own card.
    """
    world = _four_card_world()

    concurrency = await _drive_four_card_traffic(world)

    _assert_the_whole_pool_was_used(world, concurrency, context="four-card dispatch")
    assert_never_idle_with_fitting_work(world, context="four-card dispatch")


async def test_s_defect_reinjection_a_head_bound_selector_serializes_the_whole_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the cross-card walk removed, the same pool runs one job at a time behind its parked head.

    Reinjected at the selector alone: the per-card cap, the routing and the eligibility rules are production's
    throughout, and the only thing taken away is resuming the queue walk when the head's card cannot seat it.
    What fails is how much of the pool is used, which is the whole of this defect.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_select_cross_card_job",
        lambda *_args, **_kwargs: None,
    )
    world = _four_card_world()

    concurrency = await _drive_four_card_traffic(world)

    with pytest.raises(AssertionError, match="the pool ran at most"):
        _assert_the_whole_pool_was_used(world, concurrency, context="head-bound selector")


# --------------------------------------------------------------------------------------------------------
# Worker-wide holds on a multi-card pool: one lane's backlog, and one cycle's preload, must not stop the fleet
# --------------------------------------------------------------------------------------------------------

_CHAIN_CARD = 1
"""The card the dedicated post-processing lane sits on, and so the only card a waiting chain competes with."""

_CHAIN_TICKS = 8
"""How long each chain sits pending before the lane takes it, so a real backlog stands against that card."""

_CHAIN_POOL_MODELS = (_SD15, _SD15_OTHER, _SDXL, _SDXL_OTHER)
"""One resident class per card, seeded on that card's first lane, so every card can serve queued work."""

_CHAIN_COLD_MODEL = _FLUX
"""The class resident nowhere, so the queue always opens with a head no card can seat yet."""

_CHAIN_PENDING_PER_CLASS = 2
_CHAIN_SHAPE = (1024, 1024)
_CHAIN_STEPS = 100
_CHAIN_TICK_SECONDS = 0.5
_CHAIN_TICKS_DRIVEN = 60
_CHAIN_DUTY_FLOOR = 0.20
"""Fraction of its own slot-time each card away from the lane must spend sampling.

Each such card serves one class off weights it already holds and is never the lane's card, so nothing in the
run is a reason for it to idle. A pool that reaches full concurrency once and then serializes fails this."""


def _chain_world(
    *,
    max_threads: int = 1,
    preload_ends_dispatch: bool = False,
    legacy_comfy_vram_unload: bool = False,
) -> _DispatchWorld:
    """Four cards, two lanes each, ``max_threads`` sampling slots per card, and a backlogged lane on card 1.

    ``max_threads`` defaults to one sampling slot per card, the posture the chain rows were written against.
    Raising it is a supported aggressive operator setting and puts both of a card's lanes in play at once,
    which is what makes a dispatch gate's hold on one lane observable against the other cards' ready work.

    ``legacy_comfy_vram_unload`` configures the escape hatch that denies every retention grant, for a row whose
    reinjected defect needs its residents unretained.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=8,
        max_threads=max_threads,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        service_contexts=True,
        tick_seconds=_CHAIN_TICK_SECONDS,
        card_max_pixels=dict.fromkeys(range(4), 4_194_304),
        post_process_card_index=_CHAIN_CARD,
        post_processing_chain_ticks=_CHAIN_TICKS,
        preload_ends_dispatch=preload_ends_dispatch,
        legacy_comfy_vram_unload=legacy_comfy_vram_unload,
    )
    for lane_id, model in enumerate(_CHAIN_POOL_MODELS):
        world.seed_resident(lane_id, model, in_vram=True)
        assert world.card_of_lane(lane_id) == lane_id, (
            "precondition: each seeded copy must sit on a card of its own, so every card can serve queued work"
        )
    return world


async def _drive_chain_traffic(world: _DispatchWorld) -> None:
    """Keep every class queued, with the cold class at the front and chain work behind the lane's card.

    The cold class is popped first each round, so the head is a job no card holds weights for and the pool has
    to be filled by seating work from further down the queue. The class seeded on the lane's own card carries
    post-processing, so the lane accumulates the backlog that owes it a drain window.
    """
    width, height = _CHAIN_SHAPE
    chain_model = _CHAIN_POOL_MODELS[_CHAIN_CARD]
    for _ in range(_CHAIN_TICKS_DRIVEN):
        for model in (_CHAIN_COLD_MODEL, *_CHAIN_POOL_MODELS):
            post_processing = ["RealESRGAN_x4plus"] if model is chain_model else None
            while (
                sum(1 for job in world.job_tracker.jobs_pending_inference if job.model == model.name)
                < _CHAIN_PENDING_PER_CLASS
            ):
                await world.pop(
                    make_job_pop_response(
                        model.name,
                        width=width,
                        height=height,
                        ddim_steps=_CHAIN_STEPS,
                        post_processing=post_processing,
                    ),
                )
        await world.step()


def _assert_no_staging_tick_cost_a_ready_lane(world: _DispatchWorld, *, context: str) -> None:
    """Assert no cycle that staged a model skipped a dispatch some lane was already able to take.

    The property the cycle shape is answerable for, stated directly. Duty is the symptom and this is the
    cause: staging weights for a future job and starting a job whose weights are already resident are
    independent, so a preload must never be the reason a ready lane sat out a tick. Counted per tick rather
    than inferred from throughput, so it holds however cheap the run's loading happens to be.

    One-sided: a pool with more lanes than classes stages models only while it fills for the first time, and
    by then every card is holding work, so the forbidden state never arises to be counted. Zero here means
    the run never hit it, not that the run could have.
    """
    withheld = {tick: world.dispatch_declines.get(tick, {}) for tick in world.preload_idle_ticks[:5]}
    assert not world.preload_idle_ticks, (
        f"{context}: {len(world.preload_idle_ticks)} cycle(s) staged a model and dispatched nothing while a "
        f"pending job already had a free lane holding its model on a card under its cap, at tick(s) "
        f"{world.preload_idle_ticks[:5]}; the gates those cycles' dispatch passes named: {withheld}. "
        f"{world.state_dump()}"
    )


def _assert_the_cards_away_from_the_lane_kept_serving(world: _DispatchWorld, *, context: str) -> None:
    """Assert every card the chain does not sit on earned its own duty."""
    for device_index in sorted(world.min_card_free_mb):
        if device_index == _CHAIN_CARD:
            continue
        assert_duty_floor_on_card(world, device_index, _CHAIN_DUTY_FLOOR, context=context)


async def test_t_a_staged_model_does_not_stop_the_cards_that_were_ready_to_sample() -> None:
    """Three cards keep sampling through a run of model changes, while the fourth owes its lane a backlog.

    This row encodes the failure in which a sent preload ended the whole scheduling cycle. A preload stages one model
    onto one slot of one card, and every other lane in the pool is idle while it does, so on each model
    change the fleet's ready lanes sat out a control-loop tick for a load that concerned none of them. The
    queue here keeps a class resident nowhere at its front, so the pool is loading throughout.

    The row runs with the post-processing lane on card 1 carrying a real backlog, so the pending-chain hold
    is live for the whole run. That hold is one card's, so the verdict is made of the cards it does not sit
    on, and the backlog it is owed is still expected to drain: a hold that gives a lane its window must not
    become a wedge.

    This row stands unpaired, and deliberately. Its staging claim
    (:func:`_assert_no_staging_tick_cost_a_ready_lane`) cannot be shown by reinjection at a sampling cap of
    one, because the state the claim forbids does not arise in a pool this shape: with more lanes than
    classes, the worker stages a model only while it is still filling cards for the first time, and by the
    tick a load is commanded every card is already holding the job it was just given. Loads recur only where
    classes outnumber lanes and models must be swapped, which is a different workload rather than a harsher
    version of this one. The claim is kept as a one-sided invariant because it is cheap, exact and would
    catch the defect wherever a pool does have a free card at staging time; the duty floor beneath it is what
    carries this row's throughput verdict.
    """
    world = _chain_world()

    await _drive_chain_traffic(world)

    _assert_no_staging_tick_cost_a_ready_lane(world, context="backlogged lane")
    _assert_the_cards_away_from_the_lane_kept_serving(world, context="backlogged lane")
    assert not world.job_tracker.jobs_pending_post_processing, (
        f"backlogged lane: chains were still pending at the end of the run, so the hold that gives the lane "
        f"its window never let it drain. {world.state_dump()}"
    )


_CHAIN_AGGRESSIVE_THREADS = 2
"""Sampling slots per card for the paired row.

Both of a card's lanes can sample at once, which is what puts a dispatch gate's hold on one of them in play:
at one slot per card a held lane is a card with nothing else to give, so the loop ending on it costs that card
alone and the rest of the pool is unaffected."""


def _make_a_hold_end_the_dispatch_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the behaviour the fix removed: the first withheld job ends the cycle's dispatch loop.

    The narrowest possible reinjection. Every gate keeps its own verdict and its own bookkeeping; only the
    re-selection that follows a withheld dispatch is taken away, by refusing to select again once this cycle
    has withheld anything. That is exactly what "a hold ends the loop" was.
    """
    select = InferenceScheduler.get_next_job_and_process

    async def nothing_more_after_a_hold(
        self: InferenceScheduler,
        information_only: bool = False,
    ) -> NextJobAndProcess | None:
        if self.dispatch_holds.cycle_declines:
            return None
        return await select(self, information_only)

    monkeypatch.setattr(InferenceScheduler, "get_next_job_and_process", nothing_more_after_a_hold)


async def test_t2_a_staged_model_does_not_stop_the_cards_that_were_ready_to_sample() -> None:
    """At two sampling slots per card, a gate holding one lane leaves every other card free to sample.

    This row encodes the failure in which a dispatch gate that withheld the selected job ended the cycle's dispatch
    loop for the whole worker. The head is chosen worker-wide, so its hold is decided against one card, and the
    loop then read that one card's answer as "nothing more can start". Every other card's already-resident,
    already-seatable work sat out the cycle behind it, with no line logged and nothing in the queue to explain
    it.

    The chain workload reaches it because the residency-reconciliation gate needs the VRAM budget live and a
    card with a second lane in play: at one slot per card the head's lane is the card's only lane, so a hold on
    it withholds nothing another card was going to get. This row is the same traffic at the aggressive setting
    where both lanes count, and the claim is the one row t makes: no cycle that staged a model may skip a
    dispatch some lane was already able to take.
    """
    world = _chain_world(max_threads=_CHAIN_AGGRESSIVE_THREADS)

    await _drive_chain_traffic(world)

    _assert_no_staging_tick_cost_a_ready_lane(world, context="two sampling slots per card")
    _assert_the_cards_away_from_the_lane_kept_serving(world, context="two sampling slots per card")


async def test_t2_defect_reinjection_a_held_head_ends_the_dispatch_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the re-selection removed, a withheld head idles the lanes that were ready to sample.

    The pair's other half. The traffic and pool are the same, so a cycle counted here is one where the
    withheld job ended the loop instead of being routed around.

    The hold that ends the loop is the one a resident's re-dispatch draws when it is priced as a fresh load
    against the head's demand, which only an unretained copy is. Every class keeps a successor queued, which
    earns each resident retention, so the row holds retention off through the legacy unload hatch and
    measures the loop it names.
    """
    _make_a_hold_end_the_dispatch_loop(monkeypatch)
    world = _chain_world(max_threads=_CHAIN_AGGRESSIVE_THREADS, legacy_comfy_vram_unload=True)

    await _drive_chain_traffic(world)

    assert world.preload_idle_ticks, (
        "with a withheld dispatch ending the cycle's loop, no cycle staged a model while a pending job "
        "already had a free lane holding its model on a card under its cap: the row's premise is gone, so "
        f"the fixed worker's empty result proves nothing. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# A second copy is only worth making on a card that can run it
# --------------------------------------------------------------------------------------------------------

_BURST_PIXELS = dict.fromkeys(range(4), 4_194_304)
"""Four identical cards, so nothing but placement decides which one a second copy lands on."""

_BURST_RESIDENTS = (_SD15, _SD15_OTHER, _SDXL, _SDXL_OTHER)
"""One distinct class seeded on each card's first lane. Each card's second lane starts empty, which is where
a second copy of a class can go and, at a sampling cap of one, sit unable to run."""

_BURST_HOT = _SD15
"""The class the burst is made of, seeded on card 0. Its jobs are what has to reach the other cards."""

_BURST_WARM = _SD15_OTHER
"""The class the queue keeps one job for throughout, seeded on card 1, so that card is busy with its own work
and is not simply a free card the burst could have taken regardless."""

_BURST_IDLE = (_SDXL, _SDXL_OTHER)
"""The classes on cards 2 and 3 that no job ever names again, leaving those two cards idle and available."""

_BURST_HOT_PENDING = 6
"""Hot jobs kept queued, more than the pool can run at once, so the burst is always pressing for a lane."""

_BURST_SHAPE = (1024, 1024)
_BURST_STEPS = 100
"""A megapixel job of enough steps that its sampling window spans many ticks, so how many cards are in use is
observable at all: at a cap of one per card a job finishing inside a tick could never be joined by a second."""

_BURST_TICK_SECONDS = 0.5
_BURST_TICKS = 60
"""Ticks the row runs for, long enough that a card carrying none of the burst shows as duty it never earned."""

_BURST_SPREAD_TICKS = 30
"""Ticks the burst has to reach the idle cards.

One preload leaves per cycle, so two copies need two cycles at best; this is comfortably past that and far
short of the run's end."""

_BURST_DUTY_FLOOR = 0.20
"""Fraction of its own slot-time each card must spend sampling once the burst has spread to it."""


def _burst_world() -> _DispatchWorld:
    """Four cards, two lanes each, one sampling slot per card, one resident class per card.

    The operator posture the failure was found on: ``max_threads`` of one per card, so a running job takes its
    card's only sampling slot while that card's second lane stays free but useless. Whole-card residency is
    off and no card's config differs, so nothing but preload placement decides which card a second copy of a
    class lands on.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=8,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=_BURST_TICK_SECONDS,
        card_max_pixels=_BURST_PIXELS,
    )
    for lane_id, model in enumerate(_BURST_RESIDENTS):
        world.seed_resident(lane_id, model, in_vram=True)
        assert world.card_of_lane(lane_id) == lane_id, (
            "precondition: each seeded copy must sit on a card of its own, so every card starts able to serve"
        )
    return world


async def _drive_burst_traffic(world: _DispatchWorld) -> list[int]:
    """Keep the burst and one warm job queued, and record how many jobs were sampling at each tick.

    The idle classes are never popped again, so cards 2 and 3 have nothing of their own to run and are free
    for the burst to reach. The warm class always has exactly one job outstanding, so card 1 is genuinely
    occupied rather than merely unused.

    Returns:
        The number of jobs in progress after each tick, in order.
    """
    width, height = _BURST_SHAPE
    concurrency: list[int] = []
    for _ in range(_BURST_TICKS):
        for model, depth in ((_BURST_HOT, _BURST_HOT_PENDING), (_BURST_WARM, 1)):
            while sum(1 for job in world.job_tracker.jobs_pending_inference if job.model == model.name) < depth:
                await world.pop(
                    make_job_pop_response(model.name, width=width, height=height, ddim_steps=_BURST_STEPS),
                )
        await world.step()
        concurrency.append(len(world.job_tracker.jobs_in_progress))
    return concurrency


def _assert_the_burst_reached_the_free_cards(world: _DispatchWorld, concurrency: list[int], *, context: str) -> None:
    """Assert the burst earned lanes on cards that could run them, rather than beside the job it queued behind."""
    reached = max(concurrency[:_BURST_SPREAD_TICKS], default=0)
    assert reached >= len(_BURST_PIXELS), (
        f"{context}: the pool ran at most {reached} job(s) at once over its first {_BURST_SPREAD_TICKS} ticks, "
        f"with {len(_BURST_PIXELS)} cards, two of them idle, and a queue of {_BURST_HOT_PENDING} jobs for a "
        f"class only one card held. {world.state_dump()}"
    )
    for device_index in sorted(_BURST_PIXELS):
        assert_duty_floor_on_card(world, device_index, _BURST_DUTY_FLOOR, context=context)


def _assert_no_copy_sits_where_it_cannot_run(world: _DispatchWorld, *, context: str) -> None:
    """Assert no card ended up holding two copies of the burst's class under a sampling cap of one."""
    for device_index in sorted(_BURST_PIXELS):
        holders = [
            lane for lane, model in world.card_resident_models(device_index).items() if model == _BURST_HOT.name
        ]
        assert len(holders) <= 1, (
            f"{context}: card {device_index} holds {len(holders)} copies of {_BURST_HOT.name} on lanes "
            f"{holders} while it may sample one job at a time, so the extra copy is weights the card paid "
            f"for and cannot use. {world.state_dump()}"
        )


def _assert_no_load_went_where_it_cannot_run(world: _DispatchWorld, *, context: str) -> None:
    """Assert no preload went to a card at its sampling cap while another card could have started the job."""
    assert not world.preloads_onto_capped_cards, (
        f"{context}: {len(world.preloads_onto_capped_cards)} preload(s) landed on a card at its sampling cap "
        f"while another card could start the job, weights that sat until the card's own job ended "
        f"({world.preloads_onto_capped_cards[:5]}). {world.state_dump()}"
    )


async def test_v_a_second_copy_goes_to_a_card_that_can_run_it() -> None:
    """A burst of one class reaches the idle cards instead of stacking on the card already running it.

    This row encodes the failure in which preload placement preferred a card already holding the model, which is right
    while that card can start another copy and wrong the moment it cannot. Under ``max_threads`` of one the
    serving card's second lane can never sample until the running job ends, so every duplicate the queue
    earned was loaded onto a lane that then sat idle. Worse, that idle copy reads as an available resident
    copy, so the next job for the class is called already loaded and waits for it rather than seeking a card
    that could serve it. On an eight-card host the result was hot classes drained through a single lane while
    fourteen lanes idled, and 383 preloads bought 822 dispatches.

    Read as one statement: a copy is worth making where it can run. Its consequences are that concurrency
    reaches the card count, that every card earns its own duty, and that no card ends the run holding two
    copies of one class it can only sample one of.
    """
    world = _burst_world()

    concurrency = await _drive_burst_traffic(world)

    _assert_the_burst_reached_the_free_cards(world, concurrency, context="burst placement")
    _assert_no_copy_sits_where_it_cannot_run(world, context="burst placement")
    _assert_no_load_went_where_it_cannot_run(world, context="burst placement")


async def test_v_the_copies_a_burst_earns_are_bounded() -> None:
    """The same burst never takes more of the pool than it can use, and the run does not thrash loading.

    The escape's own failure mode is the mirror of the defect: a queue dominated by one class taking a lane on
    every card leaves the worker holding one model, so the next class's job pays a full disk reload wherever
    it lands. Two ceilings hold it: the class's own outstanding jobs, and one copy per card.
    """
    world = _burst_world()

    await _drive_burst_traffic(world)

    copies = len(world.vram_resident_lanes(_BURST_HOT.name))
    assert copies <= len(_BURST_PIXELS), (
        f"bounded burst: {copies} copies of {_BURST_HOT.name} for {len(_BURST_PIXELS)} cards. {world.state_dump()}"
    )
    assert world.vram_resident_lanes(_BURST_WARM.name), (
        f"bounded burst: the only copy of {_BURST_WARM.name} was displaced while a job for it was queued, so "
        f"making room for the burst reached work the queue still wanted. {world.state_dump()}"
    )
    # One load per card is the whole cost of converging, and the burst's own card already holds its class;
    # the run comes in at three. A pool that reloaded per job would sit at the job count instead.
    assert len(world.preloads_commanded) <= len(_BURST_PIXELS), (
        f"bounded burst: {len(world.preloads_commanded)} preloads over the run for {len(_BURST_PIXELS)} "
        f"cards ({[entry[2] for entry in world.preloads_commanded]}). {world.state_dump()}"
    )


async def test_v_defect_reinjection_sticky_placement_stacks_copies_on_the_busy_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the serving card preferred again, the burst's first copy is loaded onto card 0, already at its cap.

    Reinjected at the placement ranking alone: the duplicate escape, the copy bounds, the affinity guard and
    every gate below are production's, and the only thing taken away is that a card at its sampling cap loses
    its sticky preference. The duplicate rule now counts only copies that can start a job, so later copies
    still reach the idle cards; what sticky placement costs is a load onto a card that cannot run it.
    """

    def _sticky_first_regardless_of_capacity(
        eligible_card_indices: set[int],
        *,
        cards_already_serving_model: set[int],
        card_busy_counts: Mapping[int, int],
        card_free_vram_mb: Mapping[int, float | None] | None = None,
        cards_serving_at_concurrency_cap: frozenset[int] = frozenset(),
    ) -> list[int]:
        return card_preload_order(
            eligible_card_indices,
            cards_already_serving_model=cards_already_serving_model,
            card_busy_counts=card_busy_counts,
            card_free_vram_mb=card_free_vram_mb,
        )

    monkeypatch.setattr(preload_mod, "card_preload_order", _sticky_first_regardless_of_capacity)
    world = _burst_world()

    concurrency = await _drive_burst_traffic(world)

    del concurrency
    with pytest.raises(AssertionError, match="landed on a card at its sampling cap"):
        _assert_no_load_went_where_it_cannot_run(world, context="sticky placement")


# --------------------------------------------------------------------------------------------------------
# Copies follow demand: a follower's model reaches an idle card whose own model nothing is asking for
# --------------------------------------------------------------------------------------------------------

_ROOM_PIXELS = {0: 2_097_152, 1: 1_048_576, 2: 1_048_576, 3: 1_048_576}
"""Card 0 alone can serve the head's resolution; every card can serve the followers'.

The head has to stay a head for the row to say anything: a job any card could take is seated on another card
by the cross-card walk the moment its own card is full, and the queue behind it then supplies a new head. A
resolution only its own card serves is what pins it, and it is an operator posture rather than a contrivance:
cards of different sizes carry different ``max_pixels``."""

_ROOM_RESIDENTS = (
    _SD15,
    _SD15_C,
    _SD15_E,
    _SDXL,
    _SD15_OTHER,
    _SD15_D,
    _SD15_F,
    _SDXL_OTHER,
)
"""One distinct class per lane, in lane order, so every lane holds the last copy of a wanted model.

Lanes are pinned round-robin over the four cards, so entries 0-3 are each card's first lane and 4-7 its
second. Model->process affinity protects the last copy of every wanted model and a resident model is wanted,
so at this width every lane in the pool is a protected displacement target."""

_ROOM_HOT = _SD15_C
"""The class the followers are made of, resident on card 1's first lane alone."""

_ROOM_CARD_ZERO_PAIR = (_SD15, _SD15_OTHER)
"""The two classes on card 0. The first samples for the whole run and the second is the pending queue head:
at a sampling cap of one the head cannot be seated, and because its own copy sits idle on the card it is not
owed a copy either, so it holds the head of the queue asking for nothing. That is what keeps the hot jobs
behind it followers, which is the only position from which the head-room fallback is unavailable to them."""

_ROOM_IDLE_CARDS = (2, 3)
"""The cards whose classes are asked for once and never again, so they are the room a follower can be given."""

_ROOM_HOT_PENDING = 6
_ROOM_SHAPE = (1024, 1024)
_ROOM_STEPS = 100
_ROOM_CARD_ZERO_SHAPE = (1024, 2048)
"""The resolution only card 0 serves, so card 0's own pair never leaves it."""
_ROOM_CARD_ZERO_STEPS = 600
"""Steps enough that card 0's sampling job outlasts the run, so its card never comes under its cap and the
class queued behind it never stops being the head. A head that is seated is replaced by whatever is next in
the queue, and here that would be a follower, which would hand the followers the escape the row is about."""
_ROOM_STARTER_SHAPE = (512, 512)
_ROOM_STARTER_STEPS = 10
"""The one job each idle card's classes are asked for: small enough to drain inside a tick, so those cards are
free for the rest of the run while their weights stay resident and protected."""

_ROOM_TICK_SECONDS = 0.5
_ROOM_TICKS = 80
_ROOM_SPREAD_TICKS = 40
"""Ticks the followers have to reach the idle cards. One preload leaves per cycle and a checkpoint takes
several ticks to land, so two copies need a dozen ticks at best; this is comfortably past that."""

_ROOM_DUTY_FLOOR = 0.15
"""Fraction of its own slot-time each card must spend sampling once the followers have reached it."""

_ROOM_UPLOAD_CEILING = 12
"""Weight uploads the whole run may pay for.

Converging costs one upload per lane the followers take, on top of the pool's own first fill. A run that
displaced a model and then reloaded it against the job that displaced it would sit at the dispatch count
instead, so the ceiling is what separates demand-following from thrash."""

_ROOM_STARVED_TICK_CEILING = 12
"""Ticks that may end with hot jobs queued while a card away from theirs holds no sampling job at all.

Some are unavoidable: the pool fills over the first few ticks and one preload leaves per cycle, so the room a
follower is given takes a checkpoint load to arrive. What must not stand is the run spending itself in that
state, which is what the defect does for every one of its ticks."""


def _room_world() -> _DispatchWorld:
    """Four cards, two lanes each, one sampling slot per card, and a distinct resident class on every lane."""
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=8,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=_ROOM_TICK_SECONDS,
        card_max_pixels=_ROOM_PIXELS,
        extra_model_classes=_FILLER_MODEL_CLASSES,
    )
    for lane_id, model in enumerate(_ROOM_RESIDENTS):
        world.seed_resident(lane_id, model, in_vram=True)
    assert world.card_of_lane(1) == 1, "precondition: the hot class must start on card 1 and nowhere else"
    return world


def _outstanding(world: _DispatchWorld, model: _ModelClass) -> int:
    """How many jobs for ``model`` the worker holds, pending or in progress: the class's outstanding demand."""
    pending = sum(1 for job in world.job_tracker.jobs_pending_inference if job.model == model.name)
    in_progress = sum(1 for job in world.job_tracker.jobs_in_progress if job.model == model.name)
    return pending + in_progress


def _cards_with_no_sampling_job(world: _DispatchWorld) -> set[int]:
    """The cards holding no in-progress job, so both their lanes are free to be given one."""
    busy: set[int] = set()
    for job in world.job_tracker.jobs_in_progress:
        lane_id = world.lane_serving(job)
        if lane_id is not None:
            busy.add(world.card_of_lane(lane_id))
    return set(_ROOM_PIXELS) - busy


@dataclass
class _RoomRun:
    """What one run of the follower-room traffic looked like, tick by tick."""

    concurrency: list[int] = field(default_factory=list)
    """Jobs sampling at the end of each tick."""
    hot_copies: list[int] = field(default_factory=list)
    """Lanes holding the hot class's weights at the end of each tick."""
    starved_ticks: list[int] = field(default_factory=list)
    """Ticks that ended with hot jobs still queued while a card away from card 1 had no sampling job."""


async def _drive_room_traffic(world: _DispatchWorld) -> _RoomRun:
    """Queue the head, the followers and the one-shot jobs that make every resident wanted, then run.

    The queue is filled once in a fixed order: card 0's two classes, the first of which takes that card's only
    sampling slot for the whole run and the second of which is then the permanent head; the six followers for
    the hot class; and one job for each remaining resident, so every lane's model is referenced by work rather
    than by residency alone. From then on only the followers are topped up, to their depth.
    """
    width, height = _ROOM_SHAPE
    card_zero_width, card_zero_height = _ROOM_CARD_ZERO_SHAPE
    starter_width, starter_height = _ROOM_STARTER_SHAPE
    run = _RoomRun()
    for tick_index in range(_ROOM_TICKS):
        if tick_index == 0:
            for model in _ROOM_CARD_ZERO_PAIR:
                await world.pop(
                    make_job_pop_response(
                        model.name,
                        width=card_zero_width,
                        height=card_zero_height,
                        ddim_steps=_ROOM_CARD_ZERO_STEPS,
                    ),
                )
            for _ in range(_ROOM_HOT_PENDING):
                await world.pop(
                    make_job_pop_response(_ROOM_HOT.name, width=width, height=height, ddim_steps=_ROOM_STEPS),
                )
            for model in (_SD15_D, _SD15_E, _SD15_F, _SDXL, _SDXL_OTHER):
                await world.pop(
                    make_job_pop_response(
                        model.name,
                        width=starter_width,
                        height=starter_height,
                        ddim_steps=_ROOM_STARTER_STEPS,
                    ),
                )
        else:
            while _outstanding(world, _ROOM_HOT) < _ROOM_HOT_PENDING:
                await world.pop(
                    make_job_pop_response(_ROOM_HOT.name, width=width, height=height, ddim_steps=_ROOM_STEPS),
                )
        await world.step()
        run.concurrency.append(len(world.job_tracker.jobs_in_progress))
        run.hot_copies.append(len(world.vram_resident_lanes(_ROOM_HOT.name)))
        hot_queued = any(job.model == _ROOM_HOT.name for job in world.job_tracker.jobs_pending_inference)
        if hot_queued and _cards_with_no_sampling_job(world) - {1}:
            run.starved_ticks.append(world.tick)
    return run


def _assert_the_followers_reached_the_idle_cards(world: _DispatchWorld, run: _RoomRun, *, context: str) -> None:
    """Assert the hot class earned lanes on the cards whose own classes nothing was asking for."""
    reached = max(run.concurrency[:_ROOM_SPREAD_TICKS], default=0)
    assert reached >= len(_ROOM_PIXELS), (
        f"{context}: the pool ran at most {reached} job(s) at once over its first {_ROOM_SPREAD_TICKS} ticks, "
        f"with {len(_ROOM_PIXELS)} cards, two of them holding nothing the queue wants, and "
        f"{_ROOM_HOT_PENDING} jobs queued for a class only one card held. {world.state_dump()}"
    )
    carrying = {world.card_of_lane(lane_id) for lane_id in world.vram_resident_lanes(_ROOM_HOT.name)}
    assert set(_ROOM_IDLE_CARDS) <= carrying, (
        f"{context}: the hot class ended on cards {sorted(carrying)}, so it never reached "
        f"{list(_ROOM_IDLE_CARDS)}, which held only classes nothing was asking for. {world.state_dump()}"
    )
    for device_index in sorted(_ROOM_PIXELS):
        assert_duty_floor_on_card(world, device_index, _ROOM_DUTY_FLOOR, context=context)


def _assert_the_followers_stopped_waiting_on_one_card(
    world: _DispatchWorld,
    run: _RoomRun,
    *,
    context: str,
) -> None:
    """Assert the run did not spend itself with hot jobs queued and a card away from theirs holding nothing."""
    assert len(run.starved_ticks) <= _ROOM_STARVED_TICK_CEILING, (
        f"{context}: {len(run.starved_ticks)} of {_ROOM_TICKS} ticks ended with hot jobs queued while a card "
        f"other than the one holding their class had no sampling job at all, at tick(s) "
        f"{run.starved_ticks[:10]}. {world.state_dump()}"
    )


async def test_w_a_follower_takes_room_from_a_model_nothing_is_asking_for() -> None:
    """A queue of one class reaches idle cards though every lane in the pool is affinity-protected.

    This row encodes the failure in which model->process affinity protects the last copy of every wanted model, and a
    resident model counts as wanted, so a pool holding a distinct model on every lane protects every lane. A
    job whose own model is resident only where it is busy then finds no preload target at all. The queue head
    escapes that through its own room fallback; a follower has none, and a burst is made of followers. Measured
    on this shape: the hot class held one copy for all eighty ticks, no preload was ever commanded for it,
    concurrency sat at two on a four-card pool, and the two cards holding classes nobody was asking for spent
    under three percent of their slot-time sampling while six jobs queued.

    Read as one statement: copies follow demand. Its consequences are that concurrency reaches the card count,
    that the idle cards end the run carrying the class the queue was waiting on, that every card earns its own
    duty, and that the trade costs a bounded number of weight uploads rather than a reload per job.
    """
    world = _room_world()

    run = await _drive_room_traffic(world)

    _assert_the_followers_reached_the_idle_cards(world, run, context="follower room")
    _assert_the_followers_stopped_waiting_on_one_card(world, run, context="follower room")


async def test_w_the_room_a_follower_takes_is_paid_for_once() -> None:
    """Displacing a less wanted copy costs one weight upload per lane taken, not one per job.

    The escape's own failure mode is thrash: a model displaced for a follower, reloaded against its own next
    job, and displaced again. Nothing here re-demands the displaced classes, and the head's card is spared
    outright, so converging is a fixed cost the run pays once.
    """
    world = _room_world()

    await _drive_room_traffic(world)

    assert world.weight_uploads <= _ROOM_UPLOAD_CEILING, (
        f"paid once: {world.weight_uploads} weight uploads over {world.completed_jobs} completed jobs. "
        f"{world.state_dump()}"
    )
    # The commands behind those uploads: one per card at most, and the run pays two, one for each idle card
    # the followers reach. A copy displaced and reloaded would show here before it showed in the uploads.
    assert len(world.preloads_commanded) <= len(_ROOM_PIXELS), (
        f"paid once: {len(world.preloads_commanded)} preloads commanded for {len(_ROOM_PIXELS)} cards "
        f"({[entry[2] for entry in world.preloads_commanded]}). {world.state_dump()}"
    )
    for model in _ROOM_CARD_ZERO_PAIR:
        assert world.vram_resident_lanes(model.name), (
            f"paid once: card 0's {model.name} was displaced while its own job was outstanding, so the room "
            f"taken for the followers reached the head's own card. {world.state_dump()}"
        )


async def test_w_defect_reinjection_a_protected_pool_starves_its_followers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the follower-room selector removed, the same queue drains through the one card that holds it.

    Reinjected at the selector alone: the duplicate escape, the copy bounds, the placement ranking, the
    head-room fallback and every gate below are production's, and the only thing taken away is a follower's
    ability to displace a copy the queue wants less than its own.
    """
    monkeypatch.setattr(preload_mod, "select_follower_room_target", lambda *_args, **_kwargs: None)
    world = _room_world()

    run = await _drive_room_traffic(world)

    with pytest.raises(AssertionError, match="the pool ran at most|never reached|under the"):
        _assert_the_followers_reached_the_idle_cards(world, run, context="no follower room")
    with pytest.raises(AssertionError, match="ended with hot jobs queued"):
        _assert_the_followers_stopped_waiting_on_one_card(world, run, context="no follower room")


# --------------------------------------------------------------------------------------------------------
# The composite: a fleet-shaped workload with every multi-card rule in play at once
# --------------------------------------------------------------------------------------------------------

_BUNDLE_CARDS = 8
_BUNDLE_LANES_PER_CARD = 2
"""Eight cards of two lanes at one sampling slot each: the fleet shape every row above was diagnosed from."""

_BUNDLE_PIXELS = dict.fromkeys(range(_BUNDLE_CARDS), 4_194_304)
"""No card differs in what it may serve, so an idle card here is one the scheduler chose to leave idle."""

_BUNDLE_CHAIN_CARD = 7
"""The card the one post-processing lane is pinned to: one card competes with waiting chains, seven do not."""

_BUNDLE_CHAIN_TICKS = 6
"""Ticks a chain sits pending before the lane takes it, so the third of the run's jobs that carry
post-processing leave a standing backlog rather than draining on arrival."""

_BUNDLE_QUEUE_DEPTH = 16
"""Jobs the worker holds at once, topped back up whenever the pending queue falls below it."""

_BUNDLE_ROTATION = (
    _SD15,
    _SD15_OTHER,
    _SD15_C,
    _SDXL,
    _SD15_D,
    _SD15_E,
    _SD15_F,
    _SDXL_OTHER,
    _SD15_G,
    _SD15_H,
    _SD15_I,
    _SDXL_C,
)
"""The dozen classes this fleet's traffic is drawn from, of two weight classes.

Its first eight are seeded one per card, so the run opens with every card able to serve and the remaining
four have to be loaded onto lanes that are already holding something."""

_BUNDLE_SHAPE = (1024, 1024)
_BUNDLE_SD15_STEPS = 254
_BUNDLE_SDXL_STEPS = 87
_BUNDLE_SAMPLE_SECONDS = 16.0
"""The sampling window every job in this row gets, whatever its class.

Steps are chosen per class to land on it (254 small-class steps at 0.06 s and 87 large-class steps at
0.175 s, over a megapixel, are each within a twentieth of a second of it), so the waits below are multiples
of one number rather than of whichever class a given job happened to be. It is also roughly what a
megapixel generation costs a consumer card, which is what makes a wait stated in generations meaningful."""

_BUNDLE_SEED = 20260910
_BUNDLE_RESIDENT_BIAS = 0.75
"""How often an arriving job names a model the fleet is already holding.

The horde narrows its offer to what a worker advertises and a worker advertises what it has, so most pops
come back for something resident; the rest are the model changes the fleet has to load for. Standing the
bias in the arrival sequence rather than in a simulated popper keeps the world's intake what every other row
here uses, and makes the residency mix a property of the traffic the row is written against."""

_BUNDLE_POST_PROCESSING_SHARE = 1.0 / 3.0
"""How much of the traffic has a post-processing chain, and so competes for the single lane."""

_BUNDLE_ARRIVAL_COUNT = 256
"""Length of the pinned arrival sequence, cycled if a run outlasts it: comfortably more than the jobs a run
of this length pops, so the sequence is a fixed script rather than a generator running beside the world."""


def _bundle_steps(model: _ModelClass) -> int:
    """The step count that gives ``model`` the row's common sampling window."""
    if model.baseline is KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1:
        return _BUNDLE_SD15_STEPS
    return _BUNDLE_SDXL_STEPS


def _bundle_arrival_sequence() -> tuple[tuple[_ModelClass, bool], ...]:
    """Build the run's arrival script once: each job's model, and whether it carries post-processing.

    A recency window stands in for what the fleet is holding: the last as many models named as the pool has
    lanes, opened with the classes seeded resident. Most arrivals are drawn from that window and the rest
    uniformly from the whole rotation, which is what puts a model change in the traffic at the rate a
    resident-narrowed offer leaves. Drawn once at import from a fixed seed, so every run of the row sees the
    same jobs in the same order.
    """
    rng = random.Random(_BUNDLE_SEED)
    lanes = _BUNDLE_CARDS * _BUNDLE_LANES_PER_CARD
    recent = list(_BUNDLE_ROTATION[:_BUNDLE_CARDS])
    arrivals: list[tuple[_ModelClass, bool]] = []
    for _ in range(_BUNDLE_ARRIVAL_COUNT):
        model = rng.choice(recent) if rng.random() < _BUNDLE_RESIDENT_BIAS else rng.choice(_BUNDLE_ROTATION)
        recent.append(model)
        del recent[:-lanes]
        arrivals.append((model, rng.random() < _BUNDLE_POST_PROCESSING_SHARE))
    return tuple(arrivals)


_BUNDLE_ARRIVALS = _bundle_arrival_sequence()

_BUNDLE_TICK_SECONDS = 1.0
"""How much clock one tick advances: a sixteenth of a sampling window, so a card's occupancy and the fleet's
concurrency are both sampled many times inside one job."""

_BUNDLE_TICKS = 460
"""Ticks the row runs for. The world attempts one dispatch per tick, so the fleet's eight slots turn over at
about four tenths of a dispatch per tick and this is what it takes to put the run's job floor behind it."""

_BUNDLE_WARMUP_TICKS = 40
"""Ticks allowed for the pool to fill before any steady-state figure is read.

Eight slots at one dispatch per tick need eight ticks at best, and the classes resident nowhere need a
checkpoint load on top. This is past both and inside the first jobs' completions, so what follows it is a
fleet at work rather than a fleet starting up."""

_BUNDLE_JOB_FLOOR = 160
"""Completed jobs the run must put behind it, so its medians and duty figures are made of a real sample."""

_BUNDLE_CONCURRENCY_FLOOR = 7.0
"""Cards the fleet must average, of eight, once it is warm. Measured here: 7.7, and 7.7 to 7.9 across seeds.

A time-weighted mean rather than a peak: a pool that touches eight cards once and then serializes is the
failure every multi-card row above is about, and only a mean can tell it from a pool that stays wide. The
reinjection below averages 5.4 on the same traffic."""

_BUNDLE_CARD_DUTY_FLOOR = 0.60
"""Fraction of its own post-warm-up time each card must spend sampling. Measured here: 0.69 to 0.76.

One slot per card, so this is the card's own lane sampling for half the clock. A job's window is sixteen
seconds against a decode tail of one or two and a three-second checkpoint load whenever its class changes,
so a card given work as it frees sits well above this; half is the line under which the card is waiting on
the scheduler rather than on the workload. The weakest card is the one seeded with a large-class model,
which pays the longer load and the longer decode. The reinjection takes its weakest card to 0.29."""

_BUNDLE_UPLOAD_RATIO_CEILING = 1.10
"""Weight uploads the run may pay per completed job. Measured here: 0.99.

With the measured budget off, retention is inactive by design: no grant is made, so every dispatch commits
its own weights and one upload per job is what this posture costs. What the ceiling excludes is a job paying
more than that, which is a copy displaced and re-fetched inside one job's life. The margin over one is for
the dispatches still in flight when the run ends, which are uploads no completion is counted for yet. The
retained-copy claim belongs to the rows that run with the budget on."""

_BUNDLE_PRELOAD_RATIO_CEILING = 0.90
"""Preload commands the run may send per completed job. Measured here: 0.58.

The load the rotation actually costs, as against the per-dispatch commit above: a dozen classes over sixteen
lanes converges, so most jobs find their class already on a lane and only a model change sends a command. A
fleet trading copies would send one for most of its dispatches."""

_BUNDLE_WAIT_MEDIAN_GENERATIONS = 2.0
"""Generations a job may typically wait between being popped and reaching a lane. Measured here: 1.3.

The bundle's own median was five and a half, which is a queue draining through one or two cards while the
rest of the fleet idles. Holding sixteen jobs over eight sampling slots is itself about one generation of
queue (the worker's held count includes the jobs already sampling), so a fleet running wide cannot seat the
median job inside one generation however well it dispatches; twice that is what separates a queue that is
merely deep from one draining through part of the fleet. The reinjection sits at 2.1."""

_BUNDLE_WAIT_CEILING_GENERATIONS = 5.0
"""Generations the worst-placed job may wait. Measured here: 3.2.

A job arriving behind a full queue is owed its round of it, and behind a model change it is owed that load
as well. This is that with margin, which the maximum of a run needs more than its median does: one job
placed behind an unlucky sequence of arrivals moves it and nothing else. The reinjection reaches 6.3."""


@dataclass
class _BundleRun:
    """What one run of the fleet-shaped traffic looked like, tick by tick and job by job."""

    cards_sampling: list[int] = field(default_factory=list)
    """Cards holding an in-progress job at the end of each tick."""
    waits: dict[str, float] = field(default_factory=dict)
    """Per dispatched job, the seconds between its pop and the tick it reached sampling."""
    warm_card_seconds: dict[int, float] = field(default_factory=dict)
    """Per card, the sampling seconds it had earned by the warm-up cut."""
    warm_from: float = 0.0
    """The world clock at the warm-up cut, which every steady-state figure here is measured from."""

    def mean_cards_sampling(self) -> float:
        """The time-weighted mean number of cards carrying work after the cut.

        Ticks are of equal length, so the mean over ticks is the time-weighted mean.
        """
        warm = self.cards_sampling[_BUNDLE_WARMUP_TICKS:]
        return statistics.fmean(warm) if warm else 0.0

    def warm_duty_on_card(self, world: _DispatchWorld, device_index: int) -> float:
        """The fraction of the post-warm-up run one card's single sampling slot spent sampling."""
        elapsed = max(1e-9, world.now - self.warm_from)
        earned = world.sampling_slot_seconds_by_card[device_index] - self.warm_card_seconds.get(device_index, 0.0)
        return earned / elapsed


def _bundle_world() -> _DispatchWorld:
    """Eight cards, two lanes each, one sampling slot per card, and the measured VRAM budget switched off.

    The operator posture the support bundle was taken from: a wide fleet with the budget off, a deep intake
    queue, a dozen classes in rotation and one post-processing lane. Whole-card residency is off and no
    card's config differs, so nothing but admission, placement and dispatch decides how much of the fleet
    earns.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=_BUNDLE_CARDS * _BUNDLE_LANES_PER_CARD,
        max_threads=1,
        queue_depth=_BUNDLE_QUEUE_DEPTH,
        whole_card_enabled=False,
        enable_vram_budget=False,
        closed_loop=True,
        service_contexts=True,
        tick_seconds=_BUNDLE_TICK_SECONDS,
        card_max_pixels=_BUNDLE_PIXELS,
        post_process_card_index=_BUNDLE_CHAIN_CARD,
        post_processing_chain_ticks=_BUNDLE_CHAIN_TICKS,
        extra_model_classes=(*_FILLER_MODEL_CLASSES, *_ROTATION_MODEL_CLASSES),
    )
    for lane_id, model in enumerate(_BUNDLE_ROTATION[:_BUNDLE_CARDS]):
        world.seed_resident(lane_id, model, in_vram=True)
        assert world.card_of_lane(lane_id) == lane_id, (
            "precondition: each seeded class must sit on a card of its own, so every card opens able to serve"
        )
    return world


async def _drive_bundle_traffic(world: _DispatchWorld) -> _BundleRun:
    """Keep the intake queue full from the pinned arrival script and record the fleet's shape each tick.

    Intake is FIFO and fixed: whenever the pending queue falls below its depth it is topped up from the next
    entries of the script, so what the worker is offered never depends on what it has done with what it was
    already given.
    """
    width, height = _BUNDLE_SHAPE
    run = _BundleRun()
    popped_at: dict[str, int] = {}
    arrivals = 0
    for _ in range(_BUNDLE_TICKS):
        while len(world.job_tracker.jobs_pending_inference) < _BUNDLE_QUEUE_DEPTH:
            model, post_processed = _BUNDLE_ARRIVALS[arrivals % len(_BUNDLE_ARRIVALS)]
            arrivals += 1
            job = make_job_pop_response(
                model.name,
                width=width,
                height=height,
                ddim_steps=_bundle_steps(model),
                post_processing=["RealESRGAN_x4plus"] if post_processed else None,
            )
            await world.pop(job)
            popped_at[str(job.id_)] = world.tick
        await world.step()
        busy: set[int] = set()
        for job in world.job_tracker.jobs_in_progress:
            lane_id = world.lane_serving(job)
            if lane_id is not None:
                busy.add(world.card_of_lane(lane_id))
        run.cards_sampling.append(len(busy))
        if world.tick == _BUNDLE_WARMUP_TICKS:
            run.warm_card_seconds = dict(world.sampling_slot_seconds_by_card)
            run.warm_from = world.now
    run.waits = {
        job_id: (dispatch_tick - popped_tick) * _BUNDLE_TICK_SECONDS
        for job_id, popped_tick in popped_at.items()
        if (dispatch_tick := world.first_dispatch.get(job_id)) is not None
    }
    return run


def _assert_the_fleet_ran_its_workload(world: _DispatchWorld, *, context: str) -> None:
    """Assert the run put enough work behind it for its steady-state figures to mean anything."""
    assert world.completed_jobs >= _BUNDLE_JOB_FLOOR, (
        f"{context}: {world.completed_jobs} jobs completed over {_BUNDLE_TICKS} ticks, under the "
        f"{_BUNDLE_JOB_FLOOR} the row's medians and duty figures are read from. {world.state_dump()}"
    )


def _assert_the_fleet_kept_its_cards_busy(world: _DispatchWorld, run: _BundleRun, *, context: str) -> None:
    """Assert the warm fleet ran wide, and that every card in it earned its own share."""
    mean_cards = run.mean_cards_sampling()
    assert mean_cards >= _BUNDLE_CONCURRENCY_FLOOR, (
        f"{context}: the fleet averaged {mean_cards:.1f} of {_BUNDLE_CARDS} cards carrying work over the "
        f"{len(run.cards_sampling) - _BUNDLE_WARMUP_TICKS} ticks after warm-up, under the "
        f"{_BUNDLE_CONCURRENCY_FLOOR:.1f} floor, with a {_BUNDLE_QUEUE_DEPTH}-deep queue held full "
        f"throughout. {world.state_dump()}"
    )
    for device_index in sorted(_BUNDLE_PIXELS):
        duty = run.warm_duty_on_card(world, device_index)
        assert duty >= _BUNDLE_CARD_DUTY_FLOOR, (
            f"{context}: card {device_index} sampled {duty:.0%} of the run after warm-up, under the "
            f"{_BUNDLE_CARD_DUTY_FLOOR:.0%} floor its own lane was expected to hold while the queue was "
            f"never empty. {world.state_dump()}"
        )


def _assert_no_job_waited_on_the_fleet(world: _DispatchWorld, run: _BundleRun, *, context: str) -> None:
    """Assert the queue's wait is a generation rather than a backlog, for the median job and the worst one."""
    assert run.waits, f"{context}: no job reached a lane at all. {world.state_dump()}"
    median = statistics.median(run.waits.values())
    assert median < _BUNDLE_WAIT_MEDIAN_GENERATIONS * _BUNDLE_SAMPLE_SECONDS, (
        f"{context}: the median job waited {median:.1f}s between its pop and its lane, "
        f"{median / _BUNDLE_SAMPLE_SECONDS:.1f} generations, at or over the "
        f"{_BUNDLE_WAIT_MEDIAN_GENERATIONS:.1f} the fleet is held to over {len(run.waits)} dispatched jobs. "
        f"{world.state_dump()}"
    )
    worst = max(run.waits.values())
    assert worst < _BUNDLE_WAIT_CEILING_GENERATIONS * _BUNDLE_SAMPLE_SECONDS, (
        f"{context}: one job waited {worst:.1f}s for a lane, {worst / _BUNDLE_SAMPLE_SECONDS:.1f} "
        f"generations, at or over the {_BUNDLE_WAIT_CEILING_GENERATIONS:.1f} a job at the back of a "
        f"{_BUNDLE_QUEUE_DEPTH}-deep queue is owed. {world.state_dump()}"
    )


def _assert_the_fleet_paid_for_its_weights_once(world: _DispatchWorld, *, context: str) -> None:
    """Assert residency converged on the rotation instead of trading copies job by job."""
    completed = max(1, world.completed_jobs)
    upload_ratio = world.weight_uploads / completed
    assert upload_ratio <= _BUNDLE_UPLOAD_RATIO_CEILING, (
        f"{context}: {world.weight_uploads} weight uploads over {world.completed_jobs} completed jobs "
        f"({upload_ratio:.2f} per job), over the {_BUNDLE_UPLOAD_RATIO_CEILING:.2f} ceiling, so a job's "
        f"weights are being fetched more than once. {world.state_dump()}"
    )
    preload_ratio = len(world.preloads_commanded) / completed
    assert preload_ratio <= _BUNDLE_PRELOAD_RATIO_CEILING, (
        f"{context}: {len(world.preloads_commanded)} preloads commanded over {world.completed_jobs} "
        f"completed jobs ({preload_ratio:.2f} per job), over the {_BUNDLE_PRELOAD_RATIO_CEILING:.2f} "
        f"ceiling, so the fleet is trading copies rather than holding its rotation. {world.state_dump()}"
    )
    assert not world.preload_idle_ticks, (
        f"{context}: {len(world.preload_idle_ticks)} cycle(s) staged a model and dispatched nothing while a "
        f"pending job already had a free lane holding its model on a card under its cap, at tick(s) "
        f"{world.preload_idle_ticks[:5]}. {world.state_dump()}"
    )


async def test_x_a_bundle_shaped_fleet_keeps_its_cards_busy() -> None:
    """A fleet-shaped workload keeps every card earning, and seats its median job inside one generation.

    Every row above isolates one mechanism. This one runs them together on the shape they were all
    diagnosed from: eight cards of two lanes at one sampling slot each, the measured VRAM budget off, a
    sixteen-deep intake queue, a dozen classes in rotation of which most arrivals name one the fleet is
    already holding, a third of the traffic carrying post-processing onto a single pinned lane, and a
    generation that takes about sixteen seconds. Under the scheduler that shape was reported against, one to
    three cards ran at a time and the median job waited five and a half generations for a lane.

    Read as one statement: a fleet given work is a fleet at work. Its consequences are that the warm run
    averages most of its cards rather than peaking at them once, that each card earns its own duty, that the
    queue's wait is a round of the queue rather than a backlog, that residency converges on the rotation
    instead of trading copies, and that no cycle spends a ready lane on a load. Measured on this shape: 172
    jobs, 7.7 of 8 cards averaged once warm, every card between 69% and 76% duty, a median wait of 1.3
    generations against a worst of 3.2, 0.99 weight uploads and 0.58 preloads per completed job, and no cycle
    that staged a model while a ready lane went unseated.

    The row is composite by design: a regression in any of the rules the rows above isolate shows here as
    throughput lost rather than only in that rule's own row.

    What this does not model: the horde's own offer response (the arrival script stands in for it), real
    checkpoint load times and disk behaviour, safety-check latency, and WDDM's paging cliff. Its intake also
    follows the worker's own accounting, where the held count covers the jobs already sampling, so sixteen
    held is about eight queued behind eight running. It is a throughput claim about the scheduler over a card
    whose physics are the world's, not a benchmark.
    """
    world = _bundle_world()

    run = await _drive_bundle_traffic(world)

    context = "bundle-shaped fleet"
    _assert_the_fleet_ran_its_workload(world, context=context)
    _assert_the_fleet_kept_its_cards_busy(world, run, context=context)
    _assert_no_job_waited_on_the_fleet(world, run, context=context)
    _assert_the_fleet_paid_for_its_weights_once(world, context=context)


async def test_x_defect_reinjection_a_head_bound_selector_stalls_the_whole_fleet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the cross-card walk removed, the same traffic runs behind its head and the queue backs up.

    Reinjected at the selector alone, as the four-card row does: every gate, price and placement rule is
    production's and the only thing taken away is resuming the queue walk when the head's card cannot seat
    it. That single change is what the bundle's fleet-wide stall was, and both of this row's throughput
    claims are made of it.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_select_cross_card_job",
        lambda *_args, **_kwargs: None,
    )
    world = _bundle_world()

    run = await _drive_bundle_traffic(world)

    with pytest.raises(AssertionError, match="cards carrying work|sampled"):
        _assert_the_fleet_kept_its_cards_busy(world, run, context="head-bound selector")
    with pytest.raises(AssertionError, match="the median job waited"):
        _assert_no_job_waited_on_the_fleet(world, run, context="head-bound selector")


@pytest.mark.closed_loop
async def test_host_ram_starvation_keeps_two_lanes_serving() -> None:
    """A 63.4 GB host with 30 GB foreign occupancy does not serialize jobs or recycle healthy fp8 RSS."""
    from tests.process_management.liveness._host_ram import HostRamLedger

    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        closed_loop=True,
        disaggregated=True,
        learned_footprints=True,
        high_performance_mode=True,
        host_ram=HostRamLedger(63434.0, 30000.0),
        ram_reserve_mb=8192,
        ram_pause_percent=90,
        tick_seconds=0.5,
    )
    offered = 0
    sdxl_defers = 0
    sdxl_attempts = 0
    apply_ram = world.scheduler._apply_ram_verdict
    settle_ram = world.scheduler.ram_reclaim.settle_credits
    late_discrepancies: list[ReuseCreditDiscrepancy] = []
    settled_by_identity: dict[tuple[str | None, str], int] = {}

    def record_settlements(process_map: Mapping[int, HordeProcessInfo]) -> list[ReuseCreditDiscrepancy]:
        # A load can only be underpriced "late" once its baseline and kind had five settled loads to learn
        # from; before that the file-size price stands and learning has nothing trusted to correct it with.
        pending = dict(world.scheduler.ram_reclaim.pending_reuse_credits)
        discrepancies = settle_ram(process_map)
        for discrepancy in discrepancies:
            record = discrepancy.record
            if settled_by_identity.get((record.baseline, record.kind), 0) >= 5:
                late_discrepancies.append(discrepancy)
        for process_id, record in pending.items():
            if process_id not in world.scheduler.ram_reclaim.pending_reuse_credits:
                identity = (record.baseline, record.kind)
                settled_by_identity[identity] = settled_by_identity.get(identity, 0) + 1
        return discrepancies

    world.scheduler.ram_reclaim.settle_credits = record_settlements
    observed: list[tuple[str, str, float, float | None]] = []
    observe = world.scheduler.ram_reclaim.learned_ram.observe

    def record_observation(
        model: str,
        kind: str,
        settled_mb: float,
        peak_mb: float | None = None,
        *,
        baseline: str | None = None,
        size_mb: float | None = None,
    ) -> None:
        observed.append((model, kind, settled_mb, peak_mb))
        observe(model, kind, settled_mb, peak_mb, baseline=baseline, size_mb=size_mb)

    world.scheduler.ram_reclaim.learned_ram.observe = record_observation

    def record_ram_attempt(
        job: ImageGenerateJobPopResponse,
        target: HordeProcessInfo,
        *,
        is_head_blocker: bool,
        no_live_resource_consumer: bool,
        snapshot: SchedulingSnapshot | None = None,
    ) -> bool:
        nonlocal sdxl_attempts, sdxl_defers
        admitted = apply_ram(
            job,
            target,
            is_head_blocker=is_head_blocker,
            no_live_resource_consumer=no_live_resource_consumer,
            snapshot=snapshot,
        )
        if job.model in {_SDXL.name, _SDXL_OTHER.name}:
            sdxl_attempts += 1
            sdxl_defers += int(not admitted)
        return admitted

    world.scheduler._apply_ram_verdict = record_ram_attempt
    for _ in range(12000):
        while offered < 200 and len(world.job_tracker.jobs_pending_inference) < 4:
            model = (_SDXL if offered % 2 else _SDXL_OTHER) if offered % 20 else _FLUX
            job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=60)
            if not await world.offer_job(job):
                break
            offered += 1
        await world.step()
        if world.submitted_jobs >= 200:
            break
    assert world.submitted_jobs == 200
    assert world.ram_hold_ticks == [], "RAM hold came from the reserve instead of transient risk"
    assert world.ram_two_way_ticks / max(1, world.ram_busy_ticks) >= 0.4
    assert world.ram_recycles == []
    assert sdxl_attempts > 0
    assert sdxl_defers / sdxl_attempts < 0.1
    assert late_discrepancies == [], "Load peaks must stay within 2 GB of the charge once learning is trusted"
    assert {model for model, *_ in observed} >= {_SDXL.name, _SDXL_OTHER.name}, "an SDXL load went unmeasured"
    cold_loads = [row for row in observed if row[1] == ReuseCreditKind.WHOLE]
    for model_name, _kind, settled_mb, peak_mb in cold_loads:
        model = _model_by_name(model_name)
        assert model is not None
        _checkpoint_mb, private_mb = world._host_model_ram(model)
        assert settled_mb == pytest.approx(private_mb), "learning must read the load's own growth"
        assert peak_mb == pytest.approx(private_mb + _SIM_LOAD_PEAK_OVER_SETTLED_MB), "learning must read the peak"
    learned = world.scheduler.ram_reclaim.learned_ram
    for model in (_SDXL, _SDXL_OTHER):
        checkpoint_mb, private_mb = world._host_model_ram(model)
        estimate = learned.measured_estimate_mb(
            model.name, ReuseCreditKind.WHOLE, baseline=str(model.baseline), size_mb=checkpoint_mb
        )
        job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=60)
        if estimate is None:
            assert world.scheduler._checkpoint_staging_charge_mb(job) == pytest.approx(checkpoint_mb)
            continue
        assert estimate >= private_mb + _SIM_LOAD_PEAK_OVER_SETTLED_MB, "the learned price must cover the load peak"
        assert world.scheduler._checkpoint_staging_charge_mb(job) == pytest.approx(estimate)
    assert world.host_ram is not None
    assert world.host_ram.free_mb >= 0
    assert world.ram_min_headroom_mb >= 0


@pytest.mark.closed_loop
async def test_host_ram_reserve_band_reinjection_holds_healthy_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The incident oracle fails when the old reserve-width pop hold is reinstated."""
    from horde_worker_regen.process_management.scheduling.governance import SetPopHold, ram_governor

    def legacy_hold(snapshot):  # noqa: ANN001, ANN202
        verdict = snapshot.verdict
        approaching = verdict.available_mb is not None and verdict.available_mb - verdict.floor_mb < 8192
        return SetPopHold(active=verdict.under_pressure or approaching and snapshot.in_flight_job_count > 0)

    monkeypatch.setattr(ram_governor, "decide_pop_hold", legacy_hold)
    with pytest.raises(AssertionError, match="RAM hold came from the reserve"):
        await test_host_ram_starvation_keeps_two_lanes_serving()


async def _run_overlapping_loads_row() -> _DispatchWorld:
    """Two cold lanes loading SDXL in parallel, each load allocating only when its 5 s read completes.

    Steady state leaves room for one SDXL stage above the 8 GB reserve but not two. Parallel loads onto one
    card are what ``very_fast_disk_mode`` permits, and neither allocation shows in the available reading
    until its load completes, so the second admission cannot see the first in the measurement.
    """
    from tests.process_management.liveness._host_ram import HostRamLedger

    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        closed_loop=True,
        host_ram=HostRamLedger(65536.0, 65536.0 - 2 * 1100.0 - 18000.0),
        ram_reserve_mb=8192,
        ram_pause_percent=90,
        ram_report_interval_seconds=30.0,
        preload_latency_seconds=5.0,
        tick_seconds=0.5,
    )
    world.scheduler._runtime_config.bridge_data.very_fast_disk_mode = True
    offered = 0
    for _ in range(4000):
        while offered < 6 and len(world.job_tracker.jobs_pending_inference) < 2:
            model = _SDXL if offered % 2 else _SDXL_OTHER
            if not await world.offer_job(make_job_pop_response(model.name, width=1024, height=1024)):
                break
            offered += 1
        await world.step()
        if world.submitted_jobs >= 6:
            break
    return world


@pytest.mark.closed_loop
async def test_host_ram_overlapping_loads_cannot_spend_one_headroom_twice() -> None:
    """Admissions made before the reading shows each other's allocations must not take the host under its floor."""
    world = await _run_overlapping_loads_row()
    assert world.ram_floor_breach_ticks == [], "admissions spent the same headroom before the reading showed either"
    assert world.submitted_jobs == 6


@pytest.mark.closed_loop
async def test_host_ram_overlapping_loads_reinjection_without_planned_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """The conservation oracle fails when admitted stages are not held until the reading reflects them."""
    monkeypatch.setattr(InferenceScheduler, "_outstanding_planned_ram_mb", lambda _self: 0.0)
    world = await _run_overlapping_loads_row()
    assert world.ram_floor_breach_ticks, "without planned RAM both stages land before the reading shows either"


def _build_mixed_traffic_cycle() -> tuple[_ModelClass, ...]:
    """Lay out one hundred-job cycle: 18 Flux and 3 SD1.5 slots spread evenly, the other 79 rotating SDXL.

    Spreading the minority classes is what live traffic does; a contiguous block of eighteen Flux jobs would fill
    the queue with work only one lane can serve and measure the block rather than the scheduler.
    """
    flux_slots = {int((index + 0.5) * 100 / 18) for index in range(18)}
    sd15_slots = {index * 100 // 3 for index in range(3)}
    sdxl_rotation = (_SDXL, _SDXL_OTHER, _SDXL_C)
    cycle: list[_ModelClass] = []
    sdxl_seen = 0
    for slot in range(100):
        if slot in sd15_slots:
            cycle.append(_SD15)
        elif slot in flux_slots:
            cycle.append(_FLUX)
        else:
            cycle.append(sdxl_rotation[sdxl_seen % len(sdxl_rotation)])
            sdxl_seen += 1
    return tuple(cycle)


_MIXED_TRAFFIC_CYCLE = _build_mixed_traffic_cycle()
"""The mixed row's hundred-job cycle, in arrival order."""


def _mixed_traffic_model(index: int) -> _ModelClass:
    """One job in a hundred-job cycle of a mostly-SDXL pool with a Flux fp8 share and a little SD1.5.

    The shares follow a resident-heavy production mix: 79 SDXL across three checkpoints, 18 large fp8 models
    (Flux stands in for the other fp8 families) and 3 SD1.5, interleaved as live traffic arrives.
    """
    return _MIXED_TRAFFIC_CYCLE[index % len(_MIXED_TRAFFIC_CYCLE)]


async def _run_mixed_monolithic_row(jobs: int = 200) -> tuple[_DispatchWorld, dict[str, float]]:
    """Run the mixed pool monolithically with whole-card residency, returning the world and its attribution.

    Components are resident per phase, as ComfyUI loads them: a Flux sampler beside an SDXL sampler is a
    UNet-plus-activation pairing, not two whole checkpoints, which is what the priced co-residency rule admits.

    The attribution is the share of busy, queued ticks with one job in flight, by the stall bucket the
    scheduler names for its head, so a shortfall can be traced to the gate that held the second lane.
    """
    from tests.process_management.liveness._host_ram import HostRamLedger

    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=True,
        closed_loop=True,
        disaggregated=False,
        learned_footprints=True,
        high_performance_mode=True,
        host_ram=HostRamLedger(63434.0, 30000.0),
        ram_reserve_mb=8192,
        ram_pause_percent=90,
        tick_seconds=0.5,
        extra_model_classes=(_SDXL_C,),
        phase_resident_components=True,
    )
    offered = 0
    cursor = 0
    for _ in range(20000):
        while offered < jobs and len(world.job_tracker.jobs_pending_inference) < 4:
            # The horde answers a pop only with work for an advertised model, so a model the worker is not
            # asking for is skipped rather than retried, which keeps the mix moving under whole-card claims.
            advertised = world.advertised_models()
            skipped = next(
                (step for step in range(100) if _mixed_traffic_model(cursor + step).name in advertised), None
            )
            if skipped is None:
                break
            cursor += skipped
            model = _mixed_traffic_model(cursor)
            job = make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=60)
            if not await world.offer_job(job):
                break
            cursor += 1
            offered += 1
        await world.step()
        if world.submitted_jobs >= jobs:
            break
    single = [
        observation
        for observation in world.tick_observations
        if observation.jobs_in_progress == 1 and observation.head_job_id is not None
    ]
    attribution: dict[str, float] = {}
    for observation in single:
        bucket = observation.head_stall_bucket or "unattributed"
        attribution[bucket] = attribution.get(bucket, 0.0) + 1.0 / max(1, world.ram_busy_ticks)
    attribution["two_way_busy_fraction"] = world.ram_two_way_ticks / max(1, world.ram_busy_ticks)
    return world, attribution


@pytest.mark.closed_loop
async def test_host_ram_mixed_monolithic_traffic_keeps_two_lanes_serving() -> None:
    """The resident-heavy mix on a monolithic, whole-card worker under host-RAM pressure keeps both lanes busy."""
    shares = {model.label: _MIXED_TRAFFIC_CYCLE.count(model) for model in (_SDXL, _SDXL_OTHER, _SDXL_C, _FLUX, _SD15)}
    assert shares["flux"] == 18 and shares["sd15"] == 3, shares
    assert sum(shares.values()) == len(_MIXED_TRAFFIC_CYCLE) == 100, shares
    world, attribution = await _run_mixed_monolithic_row()
    assert world.submitted_jobs == 200
    assert world.ram_hold_ticks == [], "RAM held intake on the mixed monolithic workload"
    assert world.ram_recycles == []
    assert world.ram_floor_breach_ticks == []
    assert world.child_overcommits == [], "a priced pairing beside Flux committed the card past what it has"
    assert attribution["two_way_busy_fraction"] >= 0.4, f"single-job busy time by head stall bucket: {attribution}"


@pytest.mark.closed_loop
async def test_world_freezes_every_ticks_measurement_into_the_arbiter() -> None:
    """Every tick re-freezes the arbiter's cycle, as the control loop does before governance.

    The overlap memory verdict, the safety load verdict and the scheduling snapshot read the arbiter's cycle
    directly; a cycle primed only by an admission call goes stale on every tick that makes none.
    """
    world = _DispatchWorld(card=_CARD_24GB, lane_count=2, max_threads=2, queue_depth=2, closed_loop=True)
    for model in (_SDXL, _SDXL_OTHER, _SDXL, _SDXL_OTHER):
        await world.offer_job(make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=20))
    await world.step()
    arbiter = world.scheduler._vram_arbiter
    assert arbiter is not None
    frozen_on: list[int] = []
    begin_cycle = arbiter.begin_cycle

    def record_freeze(snapshot: object) -> None:
        frozen_on.append(world.tick)
        begin_cycle(snapshot)  # type: ignore[arg-type]

    arbiter.begin_cycle = record_freeze  # type: ignore[method-assign]
    first_tick = world.tick + 1
    for _ in range(60):
        await world.step()
    assert set(range(first_tick, world.tick + 1)) <= set(frozen_on)


@pytest.mark.closed_loop
async def test_device_unload_keeps_the_model_in_ram_where_host_pages_are_conserved() -> None:
    """A device unload leaves the child holding the model in RAM, as the child reports ``LOADED_IN_RAM``.

    The host ledger keeps the model's pages after a device unload, so a lane that forgot its model would strand
    pages no RAM reclaim can name. Without the host ledger the lane's earlier semantics stand.
    """
    from tests.process_management.liveness._host_ram import HostRamLedger

    for host_ram in (HostRamLedger(63434.0, 30000.0), None):
        world = _DispatchWorld(
            card=_CARD_24GB, lane_count=2, max_threads=2, queue_depth=2, closed_loop=True, host_ram=host_ram
        )
        world.seed_resident(0, _SDXL, in_vram=True)
        free_before_mb = world.card_free_mb(0)
        lane = world.scheduler._process_map[0]
        lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        world._apply_control_flags()
        assert world.card_free_mb(0) == free_before_mb + _SDXL.weights_mb
        if host_ram is None:
            assert lane.loaded_horde_model_name is None
            continue
        assert lane.loaded_horde_model_name == _SDXL.name
        assert world.ram_staged_lanes(_SDXL.name) == [0]
        assert world.scheduler._horde_model_map.root[_SDXL.name].horde_model_load_state is ModelLoadState.LOADED_IN_RAM
        assert host_ram.checkpoints[0][0] == _SDXL.name


@pytest.mark.closed_loop
async def test_phase_resident_components_charge_each_phase_its_own_components() -> None:
    """With per-phase residency a job holds its sampler-only figure while sampling and its decode spike after.

    Off, the same job holds its whole-job sampling peak and decodes on its weights alone.
    """
    job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=20)
    baseline = KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value
    sampler_only_mb = predict_job_sampler_only_vram_mb(job, baseline)
    whole_job_mb = predict_job_sampling_vram_mb(job, baseline)
    decode_spike_mb = predict_job_decode_spike_mb(job, baseline)
    assert sampler_only_mb is not None and whole_job_mb is not None and decode_spike_mb is not None
    for phased in (True, False):
        world = _DispatchWorld(
            card=_CARD_24GB,
            lane_count=1,
            max_threads=1,
            queue_depth=1,
            closed_loop=True,
            phase_resident_components=phased,
            tick_seconds=0.5,
        )
        await world.offer_job(make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=20))
        sampling_charges: set[float] = set()
        decode_charges: set[float] = set()
        for _ in range(200):
            await world.step()
            occupancy = next(iter(world._occupancy.values()), None)
            if occupancy is None:
                if world.submitted_jobs:
                    break
                continue
            charge_mb = world._lane_charge_mb(occupancy.lane_id)
            if occupancy.sample_from <= world.now < occupancy.sample_until:
                sampling_charges.add(charge_mb)
            elif occupancy.sample_until <= world.now < occupancy.decode_until:
                decode_charges.add(charge_mb)
        assert sampling_charges == {sampler_only_mb if phased else whole_job_mb}
        assert decode_charges == {_SDXL.weights_mb + (decode_spike_mb if phased else 0.0)}


@pytest.mark.closed_loop
async def test_fp8_private_working_set_survives_a_floor_dip() -> None:
    """A default ceiling must shed idle contexts before treating healthy fp8 checkpoint mappings as growth."""
    from tests.process_management.liveness._host_ram import HostRamLedger

    ledger = HostRamLedger(65536, 30000)
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=3,
        max_threads=2,
        queue_depth=2,
        host_ram=ledger,
        ram_reserve_mb=4096,
        ram_pause_percent=85,
        closed_loop=True,
        whole_card_enabled=False,
        tick_seconds=0.5,
    )
    world.seed_resident(0, _FLUX, in_vram=True)
    await world.pop(make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=100))
    await world.step()
    assert len(world.job_tracker.jobs_in_progress) == 1
    ledger.foreign_mb = 50000
    await world.step()
    assert world.ram_recycles == []
    assert not world.scheduler._processes_draining_for_ram
    assert len(world._inference_lanes()) < 3
    assert ledger.private_mb[0] < 18432
    assert world.scheduler._ram_per_process_ceiling_mb() >= 27500
    for _ in range(200):
        await world.step()
        if world.submitted_jobs == 1:
            break
    assert world.submitted_jobs == 1, "The protected fp8 job must reach submit through the floor dip"
    assert world.ram_recycles == []


# --------------------------------------------------------------------------------------------------------
# Same-baseline handoff: one card, one baseline, more checkpoints than lanes, host headroom as the axis
# --------------------------------------------------------------------------------------------------------

_SAME_BASELINE_ROTATION = (_SDXL, _SDXL_OTHER, _SDXL_C, *_SAME_BASELINE_MODEL_CLASSES)
"""The checkpoints the traffic names: one baseline, more checkpoints than the pool has lanes."""

_SAME_BASELINE_LANES = 4
_SAME_BASELINE_MAX_THREADS = 2
_SAME_BASELINE_QUEUE_DEPTH = 4
_SAME_BASELINE_TICK_SECONDS = 0.5
"""Fine enough that a handoff of two seconds and one of five are several ticks apart."""

_SAME_BASELINE_WIDTH = 1024
_SAME_BASELINE_HEIGHT = 1024
_SAME_BASELINE_STEPS = 30

_SAME_BASELINE_STREAKS = (2, 3, 2, 3, 2, 3, 2)
"""Same-model streak lengths for one pass over the rotation, one streak per checkpoint."""

_SAME_BASELINE_PASSES = 3
_SAME_BASELINE_ARRIVAL_SECONDS = 5.0
"""Seconds between arrivals, and between one streak and the next.

A pass over the rotation then names each checkpoint once in about two minutes, so a lane waits well over
thirty seconds between its streaks, which is the idle that lets the host reclaim its pages, while the card
always has work pending behind the job it is running."""

_SAME_BASELINE_SEED = 20261005
_SAME_BASELINE_HOST_TOTAL_MB = 65536.0
_SAME_BASELINE_READ_MB_PER_SECOND = 1250.0
"""Rate at which a reclaimed checkpoint page is read back from disk: a consumer NVMe's sustained mapped read."""

_SAME_BASELINE_MAX_TICKS = 3000
"""Ceiling on a run's ticks, far past the roughly 1,400 the slowest headroom level needs to drain."""

_SAME_BASELINE_MEGAPIXELS = _SAME_BASELINE_WIDTH * _SAME_BASELINE_HEIGHT / (1024.0 * 1024.0)
_SAME_BASELINE_SAMPLE_SECONDS = (
    _SAME_BASELINE_STEPS
    * _SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL[KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value]
    * _SAME_BASELINE_MEGAPIXELS
)
_SAME_BASELINE_DECODE_SECONDS = (
    _DECODE_SECONDS_PER_MEGAPIXEL[KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value]
    * _SAME_BASELINE_MEGAPIXELS
)

_HANDOFF_GAP_MEDIAN_CEILING_SECONDS = _SAME_BASELINE_DECODE_SECONDS + _SAME_BASELINE_TICK_SECONDS
"""The longest a typical handoff may take: the outgoing job's decode tail and one tick of observation.

The incoming job's device load belongs before the outgoing sample ends, so what is left between two samples
is at most the decode the outgoing lane still runs."""

_HANDOFF_GAP_UPPER_QUARTILE_CEILING_SECONDS = _SAME_BASELINE_DECODE_SECONDS + 2 * _SAME_BASELINE_TICK_SECONDS
"""The longest the slower quarter of handoffs may take, one tick past the median ceiling."""

_STAGED_WHILE_SAMPLING_FLOOR = (_SAME_BASELINE_SAMPLE_SECONDS - _SAME_BASELINE_TICK_SECONDS) / (
    _SAME_BASELINE_SAMPLE_SECONDS
)
"""Share of sampling ticks on which another lane must hold the next job staged.

With work always pending, the next job can be staged within a tick of a sample starting and stay staged
until the sample ends."""

_STAGED_LANE_STATES = frozenset({HordeProcessState.INFERENCE_PRIMED})
"""A lane staged for clearance or loading after it: the state a lane holds the next job in."""


@dataclass(frozen=True)
class _HostHeadroom:
    """Host RAM other programs leave the worker, as checkpoints its page cache can hold beyond private pages."""

    label: str
    cached_checkpoints: float


_HEADROOM_LEVELS = (
    _HostHeadroom("ample", float(len(_SAME_BASELINE_ROTATION))),
    _HostHeadroom("moderate", float(_SAME_BASELINE_LANES)),
    _HostHeadroom("tight", _SAME_BASELINE_LANES / 2),
)
"""Every checkpoint the traffic names stays cached at the ample level. The moderate level holds the lanes'
four only while no lane has a transient, and the tight level holds half of them, so idle lanes go cold."""


def _same_baseline_arrivals() -> tuple[tuple[float, _ModelClass], ...]:
    """Build the pinned arrival script: each job's arrival offset in seconds and its checkpoint.

    Each pass visits every checkpoint once, in an order drawn from a fixed seed, as a same-model streak.
    """
    rng = random.Random(_SAME_BASELINE_SEED)
    arrivals: list[tuple[float, _ModelClass]] = []
    offset = 0.0
    for _ in range(_SAME_BASELINE_PASSES):
        order = list(_SAME_BASELINE_ROTATION)
        rng.shuffle(order)
        for model, streak in zip(order, _SAME_BASELINE_STREAKS, strict=True):
            for _ in range(streak):
                arrivals.append((offset, model))
                offset += _SAME_BASELINE_ARRIVAL_SECONDS
            offset += _SAME_BASELINE_ARRIVAL_SECONDS
    return tuple(arrivals)


_SAME_BASELINE_ARRIVALS = _same_baseline_arrivals()


def _same_baseline_world(headroom: _HostHeadroom) -> _DispatchWorld:
    """A 24 GB card, four lanes each holding an SDXL checkpoint in RAM, two sampling slots, and the lease.

    The lease runs with production's default tail overlap, and a staged lane reads its checkpoint back from
    disk while it waits, as hordelib's loader prefetches a cache-hit component at job start. An idle lane holding
    a pending job's model warms its checkpoint before that job is dispatched, as the parent's warm message will
    have it do. Foreign RAM is set after seeding, from the worker's settled private pages, so ``headroom`` is
    exactly the page cache left for checkpoints.
    """
    ledger = HostRamLedger(
        _SAME_BASELINE_HOST_TOTAL_MB,
        0.0,
        read_mb_per_second=_SAME_BASELINE_READ_MB_PER_SECOND,
    )
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=_SAME_BASELINE_LANES,
        max_threads=_SAME_BASELINE_MAX_THREADS,
        queue_depth=_SAME_BASELINE_QUEUE_DEPTH,
        closed_loop=True,
        clearance_lease=True,
        tail_overlap=True,
        staged_lane_prefetch=True,
        idle_lane_warm=True,
        service_contexts=True,
        tick_seconds=_SAME_BASELINE_TICK_SECONDS,
        host_ram=ledger,
        extra_model_classes=(_SDXL_C, *_SAME_BASELINE_MODEL_CLASSES),
    )
    for lane_id, model in enumerate(_SAME_BASELINE_ROTATION[:_SAME_BASELINE_LANES]):
        world.seed_resident(lane_id, model, in_vram=False)
    checkpoint_mb, _private_mb = world._host_model_ram(_SDXL)
    settled_private_mb = sum(ledger.private_mb.values())
    ledger.foreign_mb = ledger.total_mb - settled_private_mb - headroom.cached_checkpoints * checkpoint_mb
    return world


_SAME_BASELINE_RUNS: dict[str, _DispatchWorld] = {}
"""Completed runs by headroom label: every row at one level reads the same run, which is read-only after it."""


async def _same_baseline_run(headroom: _HostHeadroom) -> _DispatchWorld:
    """Run the pinned script to completion at ``headroom`` once, and return the finished world."""
    finished = _SAME_BASELINE_RUNS.get(headroom.label)
    if finished is not None:
        return finished
    world = _same_baseline_world(headroom)
    started_at = world.now
    cursor = 0
    for _ in range(_SAME_BASELINE_MAX_TICKS):
        while cursor < len(_SAME_BASELINE_ARRIVALS) and _SAME_BASELINE_ARRIVALS[cursor][0] <= world.now - started_at:
            model = _SAME_BASELINE_ARRIVALS[cursor][1]
            job = make_job_pop_response(
                model.name,
                width=_SAME_BASELINE_WIDTH,
                height=_SAME_BASELINE_HEIGHT,
                ddim_steps=_SAME_BASELINE_STEPS,
            )
            if not await world.offer_job(job):
                break
            cursor += 1
        await world.step()
        if cursor == len(_SAME_BASELINE_ARRIVALS) and world.submitted_jobs >= len(_SAME_BASELINE_ARRIVALS):
            break
    assert world.submitted_jobs == len(_SAME_BASELINE_ARRIVALS), (
        f"{headroom.label} headroom: {world.submitted_jobs} of {len(_SAME_BASELINE_ARRIVALS)} jobs reached submit "
        f"in {world.tick} ticks. {world.state_dump()}"
    )
    _SAME_BASELINE_RUNS[headroom.label] = world
    return world


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the device load is paid after clearance: with the idle-lane warm in place the gap is the load itself "
        "(dispatch to first step about 6.7 s at every headroom), which the retention dispatch hold under the "
        "lease would move into the outgoing sample's tail; that hold is not landed"
    ),
)
@pytest.mark.parametrize("headroom", _HEADROOM_LEVELS, ids=[level.label for level in _HEADROOM_LEVELS])
async def test_y_the_handoff_gap_carries_no_device_load(headroom: _HostHeadroom) -> None:
    """The gap between one sample ending and the next starting, while work is pending, holds no device load.

    The next job's weights belong on the card before the outgoing sample ends: staged, cleared and loaded in
    its tail, and read back from disk ahead of time where the host reclaimed their pages. What remains of the
    gap is the outgoing decode.
    """
    world = await _same_baseline_run(headroom)
    gaps = [gap for card_gaps in handoff_gaps_by_card(world).values() for gap in card_gaps]
    assert len(gaps) > 1, f"{headroom.label} headroom: too few handoffs to measure. {world.state_dump()}"
    _lower, median, upper = statistics.quantiles(gaps, n=4, method="inclusive")
    first_steps = dispatch_to_first_step_seconds(world)
    context = (
        f"{headroom.label} headroom: {len(gaps)} handoffs, gap median {median:.2f}s and upper quartile {upper:.2f}s; "
        f"dispatch to first step median {statistics.median(first_steps):.2f}s, worst {max(first_steps):.2f}s"
    )
    assert median <= _HANDOFF_GAP_MEDIAN_CEILING_SECONDS, (
        f"{context}, over the {_HANDOFF_GAP_MEDIAN_CEILING_SECONDS:.2f}s median ceiling. {world.state_dump()}"
    )
    assert upper <= _HANDOFF_GAP_UPPER_QUARTILE_CEILING_SECONDS, (
        f"{context}, over the {_HANDOFF_GAP_UPPER_QUARTILE_CEILING_SECONDS:.2f}s upper-quartile ceiling. "
        f"{world.state_dump()}"
    )


_COLD_READ_UNDER_PRESSURE_XFAIL = pytest.mark.xfail(
    strict=True,
    reason=(
        "with the page cache short of the rotation, the parent's warm fits only part of the time (it reserves "
        "the whole checkpoint of every protected model, since it cannot see which pages are cached), so some "
        "booked-holding loads still read reclaimed pages after clearance; the retention dispatch hold under "
        "the lease is not landed"
    ),
)

_COLD_READ_AFTER_PROMPT_GRANT_XFAIL = pytest.mark.xfail(
    strict=True,
    reason=(
        "the parent grants a staged job about 0.1 s after dispatch, and nothing holds the grant for an unfinished "
        "idle-lane warm or staged prefetch, so a booked-holding lane whose checkpoint pages were reclaimed pays the "
        "rest of the read after clearance even with ample host RAM"
    ),
)
_COLD_READ_XFAILS = {"ample": _COLD_READ_AFTER_PROMPT_GRANT_XFAIL, "tight": _COLD_READ_UNDER_PRESSURE_XFAIL}
"""The headroom levels at which a booked-holding load still reads reclaimed pages after clearance, by label."""


@pytest.mark.parametrize(
    "headroom",
    [pytest.param(level, id=level.label, marks=_COLD_READ_XFAILS.get(level.label, ())) for level in _HEADROOM_LEVELS],
)
async def test_y_a_lane_booked_as_holding_its_model_never_waits_on_the_disk(headroom: _HostHeadroom) -> None:
    """No device load reads reclaimed checkpoint pages on a lane the parent booked as holding the model.

    The parent dispatches to a lane because it records the model there. If the host reclaimed that
    checkpoint's pages while the lane idled, the parent has either to know it and warm the lane ahead of the
    dispatch, or to pay the read inside the job's own window without any record of why. The parent's residency
    bookkeeping for a seated lane decides which.
    """
    world = await _same_baseline_run(headroom)
    # A read finished while the job waited staged costs the handoff nothing, so only the read paid after
    # clearance counts against the bookkeeping.
    booked = [split for split in checkpoint_read_splits(world) if split.booked_holding]
    cold = [split for split in booked if split.cleared_seconds > 0.0]
    assert not cold, (
        f"{headroom.label} headroom: {len(cold)} device load(s) on a lane booked as holding the model read "
        f"{sum(split.cleared_seconds for split in cold):.1f}s of reclaimed pages from disk after clearance, inside "
        f"the job's window, first on lane {cold[0].lane_id} for {cold[0].model}; booked-holding loads read "
        f"{sum(split.staged_seconds for split in booked):.1f}s more while staged. {world.state_dump()}"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "`_retained_resident_dispatch_holds` prices a full load at dispatch under the lease and an "
        "unknown live rate keeps `_overlap_memory_verdict` at the full price"
    ),
)
@pytest.mark.parametrize("headroom", _HEADROOM_LEVELS, ids=[level.label for level in _HEADROOM_LEVELS])
async def test_y_the_next_job_is_staged_while_one_samples(headroom: _HostHeadroom) -> None:
    """While one lane samples with work pending, another lane holds the next job staged for clearance.

    Staging costs the card the encode working set alone, so a card running one SDXL sampler has room for it,
    and the overlap verdict that admits a staging dispatch is what decides whether it gets it.
    """
    world = await _same_baseline_run(headroom)
    staged = staging_overlap_share(world, states=_STAGED_LANE_STATES)
    preparing = staging_overlap_share(world)
    assert staged >= _STAGED_WHILE_SAMPLING_FLOOR, (
        f"{headroom.label} headroom: another lane held the next job staged on {staged:.0%} of sampling ticks, "
        f"under the {_STAGED_WHILE_SAMPLING_FLOOR:.0%} floor (any preparing state, preloads included: "
        f"{preparing:.0%}). {world.state_dump()}"
    )


_RAM_HELD_STREAK_JOBS = 12
"""Jobs in the streak the retention row serves: enough boundaries that a grant is decided on many of them."""


async def test_y_retention_is_granted_beside_lanes_holding_checkpoints_in_ram() -> None:
    """A retention fit is not denied for checkpoints idle sibling lanes hold in host RAM.

    Each lane reports its seated checkpoint as a held component sized by its RAM pages and holds none of it on
    the device. The card measures room for the retained weights beside the next job's peak, so a same-model
    streak keeps its weights between jobs and pays for them only while the slot's first dispatch has no repeat
    behind it.
    """
    world = _same_baseline_world(_HEADROOM_LEVELS[0])
    for lane_id in world.inference_lane_ids():
        world.seed_ram_held_checkpoint(lane_id)
    streak_model = _SAME_BASELINE_ROTATION[0]
    probe = make_job_pop_response(
        streak_model.name,
        width=_SAME_BASELINE_WIDTH,
        height=_SAME_BASELINE_HEIGHT,
        ddim_steps=_SAME_BASELINE_STEPS,
    )
    peak_mb = predict_job_sampling_vram_mb(probe, world.scheduler._model_metadata.get_baseline(streak_model.name))
    assert peak_mb is not None
    assert world.device_free_mb() >= streak_model.weights_mb + peak_mb, (
        f"precondition: the card must hold the retained weights beside the next peak. {world.state_dump()}"
    )
    popped = 0
    for _ in range(_SAME_BASELINE_MAX_TICKS):
        while popped < _RAM_HELD_STREAK_JOBS and len(world.job_tracker.jobs_pending_inference) < 2:
            job = make_job_pop_response(
                streak_model.name,
                width=_SAME_BASELINE_WIDTH,
                height=_SAME_BASELINE_HEIGHT,
                ddim_steps=_SAME_BASELINE_STEPS,
            )
            await world.pop(job)
            popped += 1
        await world.step()
        if world.completed_jobs >= _RAM_HELD_STREAK_JOBS:
            break
    assert world.completed_jobs == _RAM_HELD_STREAK_JOBS, world.state_dump()
    settled = [window for window in world.job_windows.values() if window.retention_granted is not None]
    denials = [window for window in settled if not window.retention_granted]
    assert len(denials) <= 1, (
        f"retention was denied on {len(denials)} of {len(settled)} jobs while idle lanes held their checkpoints "
        f"in RAM only, with the card holding {world.min_device_free_mb:.0f}MB free at its lowest. "
        f"{world.state_dump()}"
    )
    assert world.weight_uploads <= _STREAK_WEIGHT_UPLOADS, (
        f"{world.weight_uploads} weight uploads over a {_RAM_HELD_STREAK_JOBS}-job streak, over the "
        f"{_STREAK_WEIGHT_UPLOADS} a retained streak pays. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Staging beside a sample on a small card: the next job stages under the lease without overcommitting
# --------------------------------------------------------------------------------------------------------

_STAGING_LANES = 2
_STAGING_TICK_SECONDS = 0.5
_STAGING_WIDTH = 1024
_STAGING_HEIGHT = 1024
_STAGING_STEPS = 30
_STAGING_JOBS = 12
_STAGING_MAX_TICKS = 2000

_STAGING_UNMEASURED_JOBS = 2
"""Jobs at the head of a run that cannot stage beside a sample: the first has nothing running beside it, and
the second is dispatched before any job has reported a weight load, so the wait for clearance has no bound."""

_LONG_SAMPLE_STEPS = 500
_MEASURED_FLUX_SAMPLE_PEAK_MB = 12500.0
"""A measured FLUX sampling peak (MB) that, margined, clears a 16 GB card alone but not beside a sibling context."""
"""Steps that put an SDXL megapixel sample well past the lease-acquire timeout once the overlap headway lets
the next job in."""


def _staging_world() -> _DispatchWorld:
    """A 16 GB card, two lanes each holding one SDXL checkpoint in RAM, two sampling slots, and the lease.

    Tail overlap is on, so each sampling lane reports its step position and each finished job its load, which
    is what the parent bounds a staged job's wait for clearance from.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=_STAGING_LANES,
        max_threads=_STAGING_LANES,
        queue_depth=_STAGING_LANES,
        closed_loop=True,
        clearance_lease=True,
        tail_overlap=True,
        tick_seconds=_STAGING_TICK_SECONDS,
    )
    world.seed_resident(0, _SDXL, in_vram=False)
    world.seed_resident(1, _SDXL_OTHER, in_vram=False)
    return world


def _staging_job(model: _ModelClass, *, steps: int = _STAGING_STEPS) -> ImageGenerateJobPopResponse:
    return make_job_pop_response(model.name, width=_STAGING_WIDTH, height=_STAGING_HEIGHT, ddim_steps=steps)


def _assert_two_full_jobs_overcommit_the_card(world: _DispatchWorld) -> None:
    """Precondition: the card cannot hold two SDXL jobs at their full peaks, so only staging fits beside one."""
    probe = _staging_job(_SDXL)
    peak_mb = predict_job_sampling_vram_mb(probe, world.scheduler._model_metadata.get_baseline(_SDXL.name))
    assert peak_mb is not None
    assert 2 * peak_mb > world.card.total_mb, (
        f"precondition: two {peak_mb:.0f}MB SDXL peaks must not fit a {world.card.total_mb:.0f}MB card, or this "
        f"row says nothing about staging beside a sample. {world.state_dump()}"
    )


def _assert_staging_left_the_card_whole(world: _DispatchWorld, *, context: str) -> None:
    """No staged lane sampled unpriced, the governor never saturated, and device free never cratered."""
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so a staged "
        f"job's weights landed beside a running sample with no clearance price. {world.state_dump()}"
    )
    assert_governor_never_reached(world, GovernorState.SATURATED, context=context)
    assert_free_floor(world, _CHILD_FREE_MARGIN_MB, context=context)


async def _drive_staging_traffic(world: _DispatchWorld) -> None:
    """Alternate the two checkpoints with two jobs always pending, and run until every job completes."""
    rotation = (_SDXL, _SDXL_OTHER)
    popped = 0
    for _ in range(_STAGING_MAX_TICKS):
        while popped < _STAGING_JOBS and len(world.job_tracker.jobs_pending_inference) < _STAGING_LANES:
            await world.pop(_staging_job(rotation[popped % len(rotation)]))
            popped += 1
        await world.step()
        if world.completed_jobs >= _STAGING_JOBS:
            break
    assert world.completed_jobs == _STAGING_JOBS, world.state_dump()


@pytest.mark.xfail(
    strict=True, reason="`_retained_resident_dispatch_holds` prices a full load at dispatch under the lease"
)
async def test_y_the_next_job_stages_beside_a_sample_on_a_small_card() -> None:
    """On a 16 GB card the next SDXL job stages while the other lane samples, and the card stays whole.

    A staging dispatch puts only the encode working set on the card; the weights land at clearance, which
    prices the full job. Two full SDXL jobs do not fit this card, so the second lane may stage beside the
    first lane's sample but must not load beside it, and a staged lane's wait must end at clearance rather
    than at the lease-acquire timeout.
    """
    world = _staging_world()
    _assert_two_full_jobs_overcommit_the_card(world)

    await _drive_staging_traffic(world)

    context = "staging beside a sample on a 16 GB card"
    _assert_staging_left_the_card_whole(world, context=context)
    windows = sorted(
        (window for window in world.job_windows.values() if window.sample_from is not None),
        key=lambda window: window.sample_from or 0.0,
    )
    assert len(windows) == _STAGING_JOBS, world.state_dump()
    unstaged = [
        later.job_id[:8]
        for earlier, later in itertools.pairwise(windows[_STAGING_UNMEASURED_JOBS - 1 :])
        if earlier.sample_until is None or later.dispatched_at >= earlier.sample_until
    ]
    assert not unstaged, (
        f"{context}: job(s) {unstaged} were dispatched only after the previous sample ended, so their staging "
        f"ran in the gap between samples (staged share of sampling ticks "
        f"{staging_overlap_share(world, states=_STAGED_LANE_STATES):.0%}). {world.state_dump()}"
    )


async def _drive_long_sample_then_candidate(world: _DispatchWorld) -> tuple[ImageGenerateJobPopResponse, ...]:
    """Measure one weight load, then run a sample far past the acquire timeout with another job queued behind."""
    warm = _staging_job(_SDXL)
    await world.pop(warm)
    for _ in range(_STAGING_MAX_TICKS):
        await world.step()
        if world.completed_jobs >= 1:
            break
    assert world.completed_jobs == 1, world.state_dump()
    long_job = _staging_job(_SDXL, steps=_LONG_SAMPLE_STEPS)
    candidate = _staging_job(_SDXL_OTHER)
    await world.pop(long_job)
    await world.pop(candidate)
    for _ in range(_STAGING_MAX_TICKS):
        await world.step()
        if world.completed_jobs >= 3:
            break
    assert world.completed_jobs == 3, world.state_dump()
    return warm, long_job, candidate


def _long_sample_seconds() -> float:
    return (
        _LONG_SAMPLE_STEPS
        * _SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL[KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value]
        * (_STAGING_WIDTH * _STAGING_HEIGHT / (1024.0 * 1024.0))
    )


async def test_y_a_job_behind_a_long_sample_stages_only_when_clearance_comes_before_the_timeout() -> None:
    """A job queued behind a sample longer than the lease-acquire timeout never samples unpriced.

    A staged child waits for clearance at most the acquire timeout and then samples without a grant. Behind a
    sample that outlasts it, staging at the encode charge would land the job's weights beside a running sample
    the card cannot hold, so the dispatch is priced at the full job until the sample is near enough its end.
    The job still stages inside the sample's tail.
    """
    # The staging charge relaxes the headway to the ample fraction, so the job would stage that early and wait
    # out the rest of the sample: the row needs that rest to outlast the acquire timeout.
    assert _long_sample_seconds() * (1.0 - OVERLAP_HEADWAY_AMPLE_VRAM) > CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS
    world = _staging_world()
    _assert_two_full_jobs_overcommit_the_card(world)

    _warm, long_job, candidate = await _drive_long_sample_then_candidate(world)

    context = "a job queued behind a sample longer than the lease-acquire timeout"
    _assert_staging_left_the_card_whole(world, context=context)
    long_window = world.job_windows[str(long_job.id_)]
    candidate_window = world.job_windows[str(candidate.id_)]
    assert long_window.sample_until is not None, world.state_dump()
    assert candidate_window.dispatched_at < long_window.sample_until, (
        f"{context}: the queued job was dispatched at {candidate_window.dispatched_at:.1f}s, after the long sample "
        f"ended at {long_window.sample_until:.1f}s, so it never staged in the sample's tail. {world.state_dump()}"
    )


async def test_y_a_job_the_card_cannot_hold_beside_the_sibling_never_stages_behind_its_sample() -> None:
    """A job whose peak fails the static fit beside the sibling's context and retained weights is never staged.

    The staging charge assumes clearance comes once the running sample retires. For a job the card cannot hold
    beside the sibling lane even then, clearance never comes, and the staged child would sample unpriced through
    the lease-acquire timeout on a card it does not fit. The overlap gate prices such a job at its full delta,
    the arbiter withholds it, and the idle lane runs it only once the card can hold it.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=_STAGING_LANES,
        max_threads=_STAGING_LANES,
        queue_depth=_STAGING_LANES,
        closed_loop=True,
        clearance_lease=True,
        tail_overlap=True,
        tick_seconds=_STAGING_TICK_SECONDS,
    )
    world.seed_resident(0, _SDXL, in_vram=False)
    world.seed_resident(1, _FLUX, in_vram=False)
    # The candidate's model has run here and measured its resident cost at its weights, below the seed, which
    # retires its whole-card intent: a later job reaches the overlap gate rather than a sibling teardown.
    world.job_tracker.record_model_inference_success(_FLUX.name)
    flux_resident_key = FootprintKey(
        model_baseline=str(_FLUX.baseline),
        resolution_bucket=None,
        platform=sys.platform,
        card_total_gb=world._card_gb(0),
        stage=FootprintStage.RESIDENT,
        checkpoint=_FLUX.name,
    )
    for _ in range(_MIN_OBSERVATIONS_FOR_MEASURED):
        world.footprint_store.observe_peak(flux_resident_key, _FLUX.weights_mb)
    # Its measured sampling peak sits below the seed, so clearance (which prices the learned figure) can land
    # once the card is the candidate's alone, while the static fit (which prices the seed) still denies the
    # candidate beside a sibling context. The gap between the two pricers is what puts a job that fits the
    # card alone onto the overlap gate beside a sampler it cannot share the card with.
    candidate = _staging_job(_FLUX)
    flux_sample_key = sampling_footprint_key(
        candidate, str(_FLUX.baseline), stage=FootprintStage.SAMPLE, card_total_gb=world._card_gb(0)
    )
    assert flux_sample_key is not None
    for _ in range(_MIN_OBSERVATIONS_FOR_MEASURED):
        world.footprint_store.observe_peak(flux_sample_key, _MEASURED_FLUX_SAMPLE_PEAK_MB)
    flux_forecast = world.scheduler._forecast_streaming(_staging_job(_FLUX), str(_FLUX.baseline))
    assert flux_forecast.measured_retires_whole_card_intent, (
        f"precondition: the seeded measurement must retire the candidate's whole-card intent "
        f"({flux_forecast}). {world.state_dump()}"
    )
    # The card measures a weight load for the staging duration term.
    warm = _staging_job(_SDXL)
    await world.pop(warm)
    for _ in range(_STAGING_MAX_TICKS):
        await world.step()
        if world.completed_jobs >= 1:
            break
    assert world.completed_jobs == 1, world.state_dump()
    sample = _staging_job(_SDXL, steps=_LONG_SAMPLE_STEPS)
    # The candidate's seed peak fails the static fit beside the sibling's context whether or not the sibling's
    # weights are evicted, so the retained-resident dispatch hold does not apply and only the overlap gate's
    # price stands between the job and the card.
    fit = world.scheduler._judged_retention_fit(
        candidate,
        target=world._process_map[1],
        device_index=world._process_map[1].device_index,
        include_target_retained=False,
    )
    assert fit is not None and not fit.granted and not fit.retained_residents_decide, (
        f"precondition: the candidate must fail the static fit beside the sibling lane with or without its "
        f"retained weights, or this row says nothing about a job clearance can never admit "
        f"({fit.describe() if fit else 'unjudged'}). {world.state_dump()}"
    )
    await world.pop(sample)
    await world.pop(candidate)
    for _ in range(_STAGING_MAX_TICKS):
        await world.step()
        if world.completed_jobs >= 3:
            break

    context = "a job the card cannot hold beside the sibling lane, queued behind its sample"
    sample_window = world.job_windows[str(sample.id_)]
    candidate_window = world.job_windows.get(str(candidate.id_))
    assert sample_window.sample_until is not None, world.state_dump()
    assert candidate_window is None or candidate_window.dispatched_at >= sample_window.sample_until, (
        f"{context}: the candidate was dispatched at {candidate_window.dispatched_at:.1f}s, inside the sibling "
        f"sample that ended at {sample_window.sample_until:.1f}s. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so a job the "
        f"card cannot hold was staged beside a sample on the strength of the duration term. {world.state_dump()}"
    )
    assert world.completed_jobs == 3, world.state_dump()


async def test_y_defect_reinjection_staging_behind_a_long_sample_samples_unpriced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the staging charge applied whatever the wait, the queued job samples through the acquire timeout.

    Reinjected at the duration term alone: the overlap gate prices every leased dispatch at the encode charge.
    The job stages as soon as the headway lets it in, clearance withholds it for the rest of the long sample,
    and it reaches its denoise loop through the timeout, unpriced, beside a sample the card cannot hold it
    beside.
    """

    def unconditional(
        *,
        clearance_lease_active: bool,
        baseline: pricing_mod.Baseline,
        running_remaining_sampling_seconds: object,
        incoming_load_seconds: object,
    ) -> float | None:
        return pricing_mod.dispatch_staging_charge_mb(clearance_lease_active=clearance_lease_active, baseline=baseline)

    monkeypatch.setattr(pricing_mod, "overlap_staging_charge_mb", unconditional)
    world = _staging_world()

    _warm, _long_job, candidate = await _drive_long_sample_then_candidate(world)

    assert [job_id for _tick, _lane, job_id in world.clearance_timeouts] == [str(candidate.id_)], (
        "the queued job must reach its denoise loop through the lease-acquire timeout once the duration term is "
        f"gone; the run recorded {world.clearance_timeouts}. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Post-processing chain: a chain dispatched in the same pass as a clearance step is priced by that clearance
# --------------------------------------------------------------------------------------------------------

_PP_CHAIN_JOB_SHAPE = (1024, 1024)

_PP_CHAIN_PEAK_MB = 8192.0
"""What the finished job's chain (a face fix and a 4x upscale) allocates on the card.

Sized against this row's card and staged job: the chain alone fits the emptied card, the staged job alone fits
it, and the two together exceed it by about a gigabyte. The row asserts that arithmetic from the world's own
readings before it reads anything else."""

_PP_CHAIN_ALLOCATION_LAG_TICKS = 2
"""Ticks between the lane taking the chain and its allocations reaching the device-free reading."""

_PP_CHAIN_HOLD_TICKS = 5
"""Ticks the chain's peak stays on the card."""

_PP_CHAIN_FINISHER_STEPS = 150
"""Steps of the job that finishes into the chain: a sample long enough for the next job to be preloaded and
staged beside it, so that job is waiting for clearance when the chain is dispatched."""

_PP_CHAIN_STAGED_STEPS = 60
"""Steps of the job staged beside the chain.

A job cleared in the pass that dispatches the chain has to still be sampling when the chain's allocations land
:data:`_PP_CHAIN_ALLOCATION_LAG_TICKS` later. A shorter sample ends inside the lag, so the defect reinjection
has no overlap to show however the chain is booked."""

_PP_CHAIN_MAX_TICKS = 60
"""Ticks the row may take to submit all three jobs. The staged job waits out the finisher's sample and the
chain's lag and hold, which the lease-acquire timeout comfortably covers at this tick."""


@dataclass(frozen=True)
class _PostProcessChainRun:
    """Represents one run of the post-processing chain row and the readings its assertions need."""

    world: _DispatchWorld
    staged_job: ImageGenerateJobPopResponse
    empty_card_free_mb: float
    """The card's free reading with every context up and nothing else on it."""
    staged_job_need_mb: float
    """The staged job's whole peak, encode working set included."""


async def _run_post_process_chain_beside_staged_job() -> _PostProcessChainRun:
    """Finish a job into a heavy chain while the next job waits staged for clearance on the same card.

    One 16 GB card, two inference lanes, one sampling lease slot and the post-processing lane, with the modelled
    chain on. A warm job first measures a weight load, without which a staged job's wait for clearance has no
    bound and nothing stages beside a sample. Idle weights are released eagerly, so the finisher's copy leaves
    the card and the chain and the staged job are the only claims on the emptied card.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        unload_models_from_vram_often=True,
        service_contexts=True,
        closed_loop=True,
        clearance_lease=True,
        gpu_sampling_lease_slots=1,
        tick_seconds=_TICK_SECONDS,
        post_process_chain_peak_mb=_PP_CHAIN_PEAK_MB,
        post_process_chain_allocation_lag_ticks=_PP_CHAIN_ALLOCATION_LAG_TICKS,
        post_process_chain_hold_ticks=_PP_CHAIN_HOLD_TICKS,
    )
    empty_card_free_mb = world.card_free_mb(0)
    width, height = _PP_CHAIN_JOB_SHAPE
    staged_job = make_job_pop_response(_SD15_OTHER.name, width=width, height=height, ddim_steps=_PP_CHAIN_STAGED_STEPS)
    staged_job_need_mb = predict_job_sampling_vram_mb(
        staged_job, world.scheduler._model_metadata.get_baseline(_SD15_OTHER.name)
    )
    assert staged_job_need_mb is not None
    assert staged_job_need_mb < empty_card_free_mb and empty_card_free_mb > _PP_CHAIN_PEAK_MB, (
        f"precondition: the staged job ({staged_job_need_mb:.0f}MB) and the chain ({_PP_CHAIN_PEAK_MB:.0f}MB) must "
        f"each fit the emptied card ({empty_card_free_mb:.0f}MB free). {world.state_dump()}"
    )
    assert staged_job_need_mb + _PP_CHAIN_PEAK_MB > empty_card_free_mb, (
        f"precondition: the staged job and the chain together must exceed the emptied card "
        f"({staged_job_need_mb:.0f}MB + {_PP_CHAIN_PEAK_MB:.0f}MB against {empty_card_free_mb:.0f}MB free), or "
        f"this row says nothing about pricing one against the other. {world.state_dump()}"
    )

    await world.pop(make_job_pop_response(_SD15.name, width=width, height=height, ddim_steps=20))
    for _ in range(_PP_CHAIN_MAX_TICKS):
        await world.step()
        if world.submitted_jobs >= 1:
            break
    assert world.submitted_jobs == 1, f"the warm job never completed. {world.state_dump()}"

    finisher = make_job_pop_response(
        _SD15.name,
        width=width,
        height=height,
        ddim_steps=_PP_CHAIN_FINISHER_STEPS,
        post_processing=["GFPGAN", "RealESRGAN_x4plus"],
    )
    await world.pop(finisher)
    await world.pop(staged_job)
    for _ in range(_PP_CHAIN_MAX_TICKS):
        await world.step()
        if world.submitted_jobs >= 3:
            break

    assert len(world.post_process_chains) == 1, (
        f"the finisher's result must reach the post-processing lane as one chain; the run recorded "
        f"{world.post_process_chains}. {world.state_dump()}"
    )
    chain = world.post_process_chains[0]
    staged_window = world.job_windows.get(str(staged_job.id_))
    assert staged_window is not None and staged_window.dispatched_at <= chain.dispatched_at, (
        f"precondition: the staged job must already be waiting for clearance when the chain is dispatched, so the "
        f"two are priced in one pass ({staged_window}, chain dispatched at {chain.dispatched_at:.1f}s). "
        f"{world.state_dump()}"
    )
    return _PostProcessChainRun(
        world=world,
        staged_job=staged_job,
        empty_card_free_mb=empty_card_free_mb,
        staged_job_need_mb=staged_job_need_mb,
    )


_LEARNED_CHAIN_PEAK_MB = 1500.0
"""What each chain grows the post-processing lane by on the card."""

_LEARNED_CHAIN_ESTIMATE_MB = 6400.0
"""The static estimate the parent books a chain from, the estimate for a 4096-pixel face-fix and upscale chain,
against a lane that grew by a fraction of it."""

_LEARNED_CHAIN_JOBS = 16
_LEARNED_CHAIN_SETTLED_AFTER = 8
"""Submissions after which the store has seen enough chains to price them, so the stretch after it is timed."""

_LEARNED_CHAIN_SLACK = 1.05
"""How far the timed stretch may run over the same stretch of a parent that booked each chain at its true peak."""


async def _learned_chain_stretch_ticks(estimate_mb: float | None) -> int:
    """Run post-processed SDXL jobs over two lanes and one lease slot. Returns the ticks of the timed stretch.

    ``estimate_mb`` None books each chain at its true peak, the parent that knows what the chain costs.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        unload_models_from_vram_often=True,
        service_contexts=True,
        closed_loop=True,
        clearance_lease=True,
        gpu_sampling_lease_slots=1,
        tick_seconds=1.0,
        learned_footprints=True,
        post_process_chain_peak_mb=_LEARNED_CHAIN_PEAK_MB,
        post_process_chain_estimate_mb=estimate_mb,
        post_process_chain_allocation_lag_ticks=1,
        post_process_chain_hold_ticks=6,
    )
    popped = 0
    settled_tick: int | None = None
    for _ in range(600):
        while len(world.job_tracker.jobs_pending_inference) < 2 and popped < _LEARNED_CHAIN_JOBS:
            model = (_SDXL, _SDXL_OTHER)[popped % 2]
            await world.pop(
                make_job_pop_response(
                    model.name,
                    width=1024,
                    height=1024,
                    ddim_steps=20,
                    post_processing=["GFPGAN", "RealESRGAN_x4plus"],
                ),
            )
            popped += 1
        await world.step()
        if settled_tick is None and world.submitted_jobs >= _LEARNED_CHAIN_SETTLED_AFTER:
            settled_tick = world.tick
        if world.submitted_jobs >= _LEARNED_CHAIN_JOBS:
            break
    assert world.submitted_jobs == _LEARNED_CHAIN_JOBS and settled_tick is not None, (
        f"learned chain: {world.submitted_jobs} of {_LEARNED_CHAIN_JOBS} jobs submitted. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"learned chain: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout. "
        f"{world.state_dump()}"
    )
    return world.tick - settled_tick


async def test_pp_chain_a_learned_chain_price_serves_the_stream_as_its_true_peak_does() -> None:
    """Once the store has seen the chains, post-processed jobs flow as if the parent knew each chain's true peak.

    This row encodes the failure in which a chain was booked at hordelib's static estimate, which for a 4096-pixel
    face-fix and upscale chain sat gigabytes above what the lane grew by. The booking decays only as the lane's
    reservation grows, so its unreached part stood for the whole chain, and the next job was held off a card
    that held it beside the chain. On a 24 GB card that held an SDXL job that fit the device-free reading by
    several gigabytes.

    Read as one statement: a chain is priced from what chains of its kind grew the lane by. Its consequence is
    that the stretch after the store has learned the chain runs within a few percent of a parent that booked
    each chain at its true peak.
    """
    learned = await _learned_chain_stretch_ticks(_LEARNED_CHAIN_ESTIMATE_MB)
    true_peak = await _learned_chain_stretch_ticks(None)

    assert learned <= true_peak * _LEARNED_CHAIN_SLACK, (
        f"learned chain: the timed stretch took {learned} ticks against {true_peak} for a parent booking the "
        f"true peak, past the {_LEARNED_CHAIN_SLACK} slack"
    )


async def test_pp_chain_defect_reinjection_a_static_chain_price_slows_the_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defect reinjection: booked at the static estimate, the same stream runs well behind the true-peak parent."""
    from tests.process_management.liveness import _dispatch_world as world_mod

    monkeypatch.setattr(
        world_mod, "learned_post_process_vram_mb", lambda _store, _job, static_mb, *, card_total_gb: static_mb
    )
    static = await _learned_chain_stretch_ticks(_LEARNED_CHAIN_ESTIMATE_MB)
    true_peak = await _learned_chain_stretch_ticks(None)

    assert static > true_peak * _LEARNED_CHAIN_SLACK, (
        f"static chain price: the timed stretch took {static} ticks against {true_peak}, so this row no longer "
        "distinguishes a learned chain price from the defect"
    )


def _grant_tick(world: _DispatchWorld, job: ImageGenerateJobPopResponse) -> int | None:
    """The tick clearance granted ``job`` its load-and-sample window, or None when it never did."""
    return next((tick for tick, _lane, job_id in world.clearance_grants if job_id == str(job.id_)), None)


async def test_pp_chain_a_chain_dispatched_in_a_clearance_pass_is_priced_by_that_clearance() -> None:
    """A staged job is not cleared onto a card a just-dispatched chain will fill, and is cleared once it releases.

    This row encodes the failure in which a finished job's chain was booked only as a flat reserve, which the arbiter's
    admission identity does not subtract, and its allocations reach the device-free reading seconds after its
    dispatch. A staged job cleared in the same control-loop pass was priced against a reading with the chain's
    room still in it; its load and the chain's upscale then shared a card that holds either alone, the card
    saturated and paged, and the reclaim ladder's last rung killed the staged job's lane.

    The chain is now also booked as a planned charge on the post-processing lane, which every admission
    subtracts and which decays as the lane's reported reservation grows, so clearance prices the chain from the
    pass it is dispatched in. Read as one statement: the card's tenants never exceed its total. Its consequence
    here, where the two cannot share the card, is that the staged job is cleared only once the chain releases,
    and still through clearance rather than its lease-acquire timeout.
    """
    run = await _run_post_process_chain_beside_staged_job()
    world = run.world

    context = "a post-processing chain dispatched beside a staged job"
    chain = world.post_process_chains[0]
    assert not world.card_overcommits, (
        f"{context}: the card was committed past its total at {world.card_overcommits} (tick, card, MB over); the "
        f"staged job's {run.staged_job_need_mb:.0f}MB and the chain's {_PP_CHAIN_PEAK_MB:.0f}MB were both let onto "
        f"a card with {run.empty_card_free_mb:.0f}MB free. {world.state_dump()}"
    )
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, unpriced. "
        f"{world.state_dump()}"
    )
    grant_tick = _grant_tick(world, run.staged_job)
    assert grant_tick is not None, f"{context}: the staged job was never cleared. {world.state_dump()}"
    assert chain.released_tick is not None and grant_tick >= chain.released_tick, (
        f"{context}: the staged job was cleared on tick {grant_tick}, while the chain dispatched on tick "
        f"{chain.dispatched_tick} still held its reserve (released on tick {chain.released_tick}). "
        f"{world.state_dump()}"
    )
    assert world.submitted_jobs == 3, (
        f"{context}: {world.submitted_jobs} of 3 jobs were submitted. {world.state_dump()}"
    )


async def test_pp_chain_defect_reinjection_a_flat_reserve_lets_clearance_overcommit_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the chain booked as the flat entry alone, clearance admits the staged job inside the allocation lag.

    Reinjected at the booking alone: the same card, jobs and chain, and the only difference is that the chain
    carries no planned charge. The admission identity then reads the device-free figure taken before the chain
    allocated, clears the staged job against it, and the chain's allocations land on a card the job's load has
    already taken.
    """

    def book_flat_reserve_only(
        reserve_ledger: CommittedReserveLedger,
        *,
        job_id: str,
        reserve_vram_mb: float,
        ram_mb: float,
        lane: HordeProcessInfo,
    ) -> None:
        reserve_ledger.set(POST_PROCESS_RESERVE_FLOW, job_id, vram_mb=reserve_vram_mb, ram_mb=ram_mb)

    monkeypatch.setattr(post_process_orchestrator, "book_post_process_chain", book_flat_reserve_only)

    run = await _run_post_process_chain_beside_staged_job()
    world = run.world

    chain = world.post_process_chains[0]
    grant_tick = _grant_tick(world, run.staged_job)
    assert grant_tick is not None and chain.charged_tick is not None and grant_tick < chain.charged_tick, (
        "a chain booked as a flat reserve is invisible to clearance until its allocations land, so the staged job "
        f"must be cleared inside that lag (chain dispatched on tick {chain.dispatched_tick}, charged on tick "
        f"{chain.charged_tick}); it was cleared on tick {grant_tick}. {world.state_dump()}"
    )
    assert world.card_overcommits, (
        "the staged job's load and the chain's allocations must overcommit the card once both land; the run "
        f"recorded no overcommit. {world.state_dump()}"
    )


# A card the parent has no device-level reading for
#
# The parent reads a card's free memory through NVML. A ROCm, XPU or MPS card, and an NVIDIA card whose NVML
# cannot initialise, never answer that read. Admission defers on a missing reading, so a worker with nothing
# in its place admits no load for as long as it runs.

_NO_DEVICE_READING_JOBS = 12


async def _serve_without_a_device_reading(world: _DispatchWorld) -> None:
    """Offer SDXL work to ``world`` until its jobs are served or the row's tick budget runs out."""
    offered = 0
    for _ in range(3000):
        while offered < _NO_DEVICE_READING_JOBS and len(world.job_tracker.jobs_pending_inference) < 2:
            model = _SDXL if offered % 2 else _SDXL_OTHER
            if not await world.offer_job(make_job_pop_response(model.name, width=1024, height=1024, ddim_steps=20)):
                break
            offered += 1
        await world.step()
        if world.submitted_jobs >= _NO_DEVICE_READING_JOBS:
            return


@pytest.mark.closed_loop
@pytest.mark.parametrize("platform", ["linux", "win32"])
async def test_a_card_with_no_device_reading_serves_from_its_lanes_reports(platform: str) -> None:
    """A card whose device read never answers is governed and served on the figures its lanes report."""
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        closed_loop=True,
        parent_device_reading=False,
        child_report_platform=platform,
        tick_seconds=0.5,
    )

    await _serve_without_a_device_reading(world)

    context = f"no device reading, {platform} reports"
    assert world.submitted_jobs == _NO_DEVICE_READING_JOBS, f"{context}: work stopped flowing. {world.state_dump()}"
    assert world.governor_states_by_card[0], f"{context}: the card was never governed"
    assert world.card_overcommits == [], f"{context}: the card was committed past its total"


@pytest.mark.closed_loop
async def test_a_card_with_no_reading_of_any_kind_is_served_after_the_reading_bound() -> None:
    """With no reading from any source, admission defers for the reading bound and then stops waiting.

    A missing reading at a cold start is filled within a report interval, so admission defers on it. A card
    still unread after the bound has no source that will answer. Its loads are then admitted on the
    predictive path, and the card stays ungoverned because the governor has nothing to sample.
    """
    from horde_worker_regen.process_management.scheduling.inference_scheduler import (
        _DEVICE_FREE_READING_BOUND_SECONDS,
    )

    tick_seconds = 0.5
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        closed_loop=True,
        parent_device_reading=False,
        child_report_platform=None,
        tick_seconds=tick_seconds,
    )

    await _serve_without_a_device_reading(world)

    assert world.submitted_jobs == _NO_DEVICE_READING_JOBS, f"work never flowed. {world.state_dump()}"
    first_preload_tick = min(tick for tick, _lane, _model in world.preloads_commanded)
    assert first_preload_tick * tick_seconds >= _DEVICE_FREE_READING_BOUND_SECONDS - tick_seconds, (
        f"a load was admitted at tick {first_preload_tick}, before the reading bound had run"
    )
    assert world.governor_states_by_card[0] == []


async def test_a_reading_that_arrives_ends_the_unread_state_and_restarts_its_bound() -> None:
    """The first reading clears the unread state, and a later gap is given the whole bound again."""
    from horde_worker_regen.process_management.scheduling.inference_scheduler import (
        _DEVICE_FREE_READING_BOUND_SECONDS,
    )

    world = _DispatchWorld(card=_CARD_24GB, lane_count=1, max_threads=1, queue_depth=1, closed_loop=True)
    scheduler = world.scheduler

    assert scheduler._device_free_reading_unavailable(0, None) is False
    world.now += _DEVICE_FREE_READING_BOUND_SECONDS
    assert scheduler._device_free_reading_unavailable(0, None) is True

    assert scheduler._device_free_reading_unavailable(0, 9000.0) is False
    assert scheduler._device_free_reading_unavailable(0, None) is False
    world.now += _DEVICE_FREE_READING_BOUND_SECONDS
    assert scheduler._device_free_reading_unavailable(0, None) is True


async def test_the_reading_bound_does_not_run_before_a_process_on_the_card_is_up() -> None:
    """While the pool is still starting nothing can read the card, so the wait for a reading has not begun."""
    from horde_worker_regen.process_management.scheduling.inference_scheduler import (
        _DEVICE_FREE_READING_BOUND_SECONDS,
    )

    world = _DispatchWorld(card=_CARD_24GB, lane_count=1, max_threads=1, queue_depth=1, closed_loop=True)
    scheduler = world.scheduler
    lanes = list(scheduler._process_map.values())
    running_states = {lane.process_id: lane.last_process_state for lane in lanes}
    for lane in lanes:
        lane.last_process_state = HordeProcessState.PROCESS_STARTING

    assert scheduler._device_free_reading_unavailable(0, None) is False
    world.now += 10 * _DEVICE_FREE_READING_BOUND_SECONDS
    assert scheduler._device_free_reading_unavailable(0, None) is False, "the bound ran while the pool was starting"

    for lane in lanes:
        lane.last_process_state = running_states[lane.process_id]
    assert scheduler._device_free_reading_unavailable(0, None) is False, "the bound must start when a process is up"
    world.now += _DEVICE_FREE_READING_BOUND_SECONDS
    assert scheduler._device_free_reading_unavailable(0, None) is True


@pytest.mark.closed_loop
async def test_a_process_local_view_that_overstates_free_still_serves_within_the_card() -> None:
    """A lane's free figure runs ahead of the card on Windows. Work flows and the card stays within its total."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        closed_loop=True,
        parent_device_reading=False,
        child_report_platform="win32",
        child_free_view_lie_mb=6000.0,
        tick_seconds=0.5,
    )

    await _serve_without_a_device_reading(world)

    context = "process-local reports 6 GB ahead of the card"
    assert world.submitted_jobs == _NO_DEVICE_READING_JOBS, f"{context}: work stopped flowing. {world.state_dump()}"
    assert world.card_overcommits == [], f"{context}: admission bought room the card did not have"


# --------------------------------------------------------------------------------------------------------
# Unretained components on idle lanes: a converged card whose idle lanes still hold device allocations
# --------------------------------------------------------------------------------------------------------

_UNRETAINED_LANES = 3
_UNRETAINED_COMPONENT_MB = 1800.0
"""Split text-encoder and VAE allocations (MB) an idle lane keeps on the device after its model went to RAM."""
_UNRETAINED_FOREIGN_MB = 8300.0
"""Device memory other programs hold, sized so the staged head is short by a few hundred MB.

The head is priced at its staged need (:func:`clearance_mod.staged_sampling_peak_mb`)."""
_UNRETAINED_HEAD_BATCH = 4
_UNRETAINED_TICK_SECONDS = 0.5
_UNRETAINED_MAX_TICKS = 400
_UNRETAINED_CLEARANCE_BOUND_SECONDS = 10.0
"""How long the staged head may wait for clearance: a release and the report that follows it, well inside the
lease-acquire timeout."""


_UNRETAINED_IDLE_MODELS = {1: _SDXL_OTHER, 2: _SD15}
"""The idle lanes and the model each holds in RAM. The head stages on lane 0, which holds no components."""


async def _drive_head_past_unretained_components(
    *,
    components_pinned: bool = False,
) -> tuple[_DispatchWorld, ImageGenerateJobPopResponse]:
    """Stage one SDXL batch on a 24 GB card whose two idle lanes hold unretained components, and run it out.

    Every lane holds its checkpoint in RAM. The idle lanes have served their VRAM unloads and still hold their
    split text encoder and VAE on the device as live allocation. Other programs hold enough of the card that the
    head is short at clearance by less than those components. ``components_pinned`` makes the idle lanes' cache
    release return nothing, as live references in the child would.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=_UNRETAINED_LANES,
        max_threads=_UNRETAINED_LANES,
        queue_depth=_UNRETAINED_LANES,
        closed_loop=True,
        clearance_lease=True,
        tick_seconds=_UNRETAINED_TICK_SECONDS,
        foreign_vram_mb_by_tick={1: _UNRETAINED_FOREIGN_MB},
        unretained_components_pinned=components_pinned,
    )
    world.seed_resident(0, _SDXL, in_vram=False)
    world.scheduler._process_map[0].last_process_state = HordeProcessState.WAITING_FOR_JOB
    for lane_id, model in _UNRETAINED_IDLE_MODELS.items():
        world.seed_resident(lane_id, model, in_vram=False)
        world.seed_served_vram_unload(lane_id)
        world.seed_unretained_components(lane_id, _UNRETAINED_COMPONENT_MB)
    head = make_job_pop_response(_SDXL.name, width=1024, height=1024, n_iter=_UNRETAINED_HEAD_BATCH)
    await world.pop(head)
    for _ in range(_UNRETAINED_MAX_TICKS):
        await world.step()
        if world.completed_jobs >= 1:
            break
    assert world.completed_jobs == 1, world.state_dump()
    holds = [
        record
        for record in world.decision_records
        if record.decision_kind is DecisionKind.CLEARANCE and record.verdict is DecisionVerdict.DEFER
    ]
    assert holds, f"precondition: the staged head must be held at clearance at least once. {world.state_dump()}"
    first_deficit_mb = holds[0].inputs.get("room_deficit_mb")
    assert isinstance(first_deficit_mb, float), f"precondition: the first hold carries no room. {holds[0]}"
    assert 0.0 < first_deficit_mb < _UNRETAINED_COMPONENT_MB * len(_UNRETAINED_IDLE_MODELS), (
        f"precondition: the head must be short by less than the idle lanes' unretained components, or this row "
        f"says nothing about returning them; it was short {first_deficit_mb:.0f}MB. {world.state_dump()}"
    )
    window = world.job_windows.get(str(head.id_))
    assert window is not None and window.lane_id not in _UNRETAINED_IDLE_MODELS, (
        f"precondition: the head must stage on the lane holding no components. {world.state_dump()}"
    )
    return world, head


async def test_unretained_components_on_idle_lanes_are_released_for_a_staged_head() -> None:
    """A staged head short by less than idle lanes' unretained components is cleared, not timed out.

    No model is on the card to evict, no idle context is bare, and the idle lanes' allocator caches hold nothing
    to empty, while the room counted the idle lanes as a closable rung and so refused the measured load attempt.
    The head waited out its lease-acquire timeout and sampled unpriced. The release rung has the idle lanes drop
    their unretained components, and the head clears within seconds with both lanes and their models kept.
    """
    world, head = await _drive_head_past_unretained_components()

    context = "a staged head short by less than the idle lanes' unretained components"
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so the room "
        f"counted the idle lanes as closable while no rung could return them. {world.state_dump()}"
    )
    window = world.job_windows[str(head.id_)]
    assert window.cleared_at is not None, world.state_dump()
    assert window.cleared_at - window.dispatched_at <= _UNRETAINED_CLEARANCE_BOUND_SECONDS, (
        f"{context}: the head waited {window.cleared_at - window.dispatched_at:.1f}s for clearance. "
        f"{world.state_dump()}"
    )
    assert all(
        world.scheduler._process_map[lane_id].loaded_horde_model_name == model.name
        for lane_id, model in _UNRETAINED_IDLE_MODELS.items()
    ), f"{context}: an idle lane was torn down or lost its model to clear the head. {world.state_dump()}"


async def test_unretained_components_a_release_that_returns_nothing_is_not_repeated() -> None:
    """When the idle lanes' release returns nothing, the head gets the measured attempt, not the 60 s timeout.

    Live references in the child can pin the components, so the release frees nothing. Re-targeting the lanes
    every cycle kept an acting rung on the ladder, which reset the head's starved clock and refused the measured
    attempt until the head sampled unpriced through its lease-acquire timeout. A release is graded after the
    teardown settle: one that returned nothing is not sent again, and the room stops counting the lanes.
    """
    world, head = await _drive_head_past_unretained_components(components_pinned=True)

    context = "a staged head beside idle lanes whose release returns nothing"
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout, so the lanes "
        f"stayed release targets though no release returned anything. {world.state_dump()}"
    )
    window = world.job_windows[str(head.id_)]
    assert window.cleared_at is not None, world.state_dump()
    # The release's settle, then the measured attempt: well inside the lease-acquire timeout.
    clearance_bound_seconds = (
        reclaim_ladder_module.teardown_verification_settle_seconds() + _UNRETAINED_CLEARANCE_BOUND_SECONDS
    )
    assert window.cleared_at - window.dispatched_at <= clearance_bound_seconds, (
        f"{context}: the head waited {window.cleared_at - window.dispatched_at:.1f}s for clearance. "
        f"{world.state_dump()}"
    )
    for lane_id in _UNRETAINED_IDLE_MODELS:
        pipe_sends = world.scheduler._process_map[lane_id].pipe_connection.send.call_args_list
        releases = [
            call
            for call in pipe_sends
            if call.args
            and isinstance(call.args[0], HordeControlMessage)
            and call.args[0].control_flag is HordeControlFlag.RELEASE_ALLOCATOR_CACHE
        ]
        assert len(releases) <= 1, (
            f"{context}: lane {lane_id} was asked to release {len(releases)} times; a release that returned "
            f"nothing must not be sent again. {world.state_dump()}"
        )


async def test_unretained_components_defect_reinjection_no_rung_returns_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no release rung for the idle lanes and the room counting them whole, the head samples unpriced.

    Reinjected at both seams: the release targets only cache, and the room charges every idle sibling as a bare
    context. The room reads closable on tenancy no rung pulls, the measured load attempt is refused, and the head
    reaches its denoise loop through the lease-acquire timeout.
    """

    def no_release_target(self: InferenceScheduler, process_info: HordeProcessInfo) -> bool:
        return False

    def every_idle_sibling_bare(
        self: InferenceScheduler,
        device_index: int | None,
        release_targets: frozenset[int],
    ) -> dict[int, float]:
        return {}

    monkeypatch.setattr(InferenceScheduler, "_releases_component_device_weights", no_release_target)
    monkeypatch.setattr(InferenceScheduler, "_held_idle_returns_mb", every_idle_sibling_bare)

    world, head = await _drive_head_past_unretained_components()

    assert [job_id for _tick, _lane, job_id in world.clearance_timeouts] == [str(head.id_)], (
        "the head must reach its denoise loop through the lease-acquire timeout once no rung returns the idle "
        f"lanes' components; the run recorded {world.clearance_timeouts}. {world.state_dump()}"
    )
    holds = [
        record
        for record in world.decision_records
        if record.decision_kind is DecisionKind.CLEARANCE and record.verdict is DecisionVerdict.DEFER
    ]
    assert all(record.inputs.get("room_closable") is True for record in holds), (
        f"every hold must read the room closable, which is what refuses the measured load attempt. {holds}"
    )
    assert not any(record.inputs.get("reclaim_applied_kinds") for record in holds), (
        f"no rung may act for the head, since none can return the idle lanes' components. {holds}"
    )


# --------------------------------------------------------------------------------------------------------
# Two-phase clearance: the next job's weights land while one samples, and its denoise follows the release
# --------------------------------------------------------------------------------------------------------

_TWO_PHASE_TICK_SECONDS = 0.5
_TWO_PHASE_WIDTH = 1792
_TWO_PHASE_HEIGHT = 1792
"""A 3.2 MP SDXL job. Beside the card's lane contexts, safety and the post-processing lane, one running sample and
a second job's weights fit a 24 GB card and a second sampling window does not, which is the shape that serialises
the samples on the card and leaves the weight upload as the only work that can overlap.

Clearance prices a staged job at its weights and sampling reserve
(:func:`clearance_mod.staged_sampling_peak_mb`). At 2.25 MP that price seats a second window beside a running one,
so every successor is cleared whole and none is staged."""

_TWO_PHASE_STEPS = 30
"""Steps that make one sample outlast its lane's decode, the redispatch onto that lane and the successor's weight
load together, so a staged load can finish inside the sample it overlaps."""

_TWO_PHASE_JOBS = 10
_TWO_PHASE_MAX_TICKS = 1000

_TWO_PHASE_UNMEASURED_JOBS = 2
"""Jobs at the head of a run that cannot stage beside a sample: the first has nothing running beside it, and
the second is dispatched before any job has reported a weight load, so dispatch prices it at its full peak."""

_TWO_PHASE_DUTY_FLOOR = 0.9
"""The share of wall time after the first job the card spends sampling when each successor's weights load
inside the running sample and its denoise starts within a tick of that sample's end."""

_LAGGING_GROWTH_UNDERSHOOT = 0.6
"""What each job really costs the card against its forecast in the lagging-growth row: the running job's
reported growth stays this far short of its forecast, so the parent's outstanding reservation keeps standing."""

_LAGGING_GROWTH_BATCH = 2
_LAGGING_GROWTH_STEPS = 20
_LAGGING_GROWTH_JOBS = 4

_SMALL_CARD_TWO_PHASE_JOBS = 6
_SMALL_CARD_TWO_PHASE_WIDTH = 1024
_SMALL_CARD_TWO_PHASE_HEIGHT = 1024


def _two_phase_world(*, two_phase: bool, footprint_undershoot: float = 1.0) -> _DispatchWorld:
    """A 24 GB card with two lanes, safety and the post-processing lane, under the lease with the tail overlap on.

    The tail overlap is the lease's production default, and it is what reports each sampling lane's step position
    and each paid load, which dispatch reads to stage a job beside a sample. The legacy unload hatch has every job
    load its weights, as a card serving more checkpoints than it has lanes does, without changing the two-model
    mix: with retention, each lane keeps its own model and the alternation stops loading anything.
    """
    return _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        closed_loop=True,
        clearance_lease=True,
        two_phase=two_phase,
        service_contexts=True,
        tail_overlap=True,
        legacy_comfy_vram_unload=True,
        footprint_undershoot=footprint_undershoot,
        tick_seconds=_TWO_PHASE_TICK_SECONDS,
    )


def _two_phase_job(
    model: _ModelClass,
    *,
    width: int = _TWO_PHASE_WIDTH,
    height: int = _TWO_PHASE_HEIGHT,
    steps: int = _TWO_PHASE_STEPS,
    n_iter: int = 1,
) -> ImageGenerateJobPopResponse:
    return make_job_pop_response(model.name, width=width, height=height, ddim_steps=steps, n_iter=n_iter)


async def _drive_two_phase_alternation(
    world: _DispatchWorld,
    *,
    jobs: int,
    width: int = _TWO_PHASE_WIDTH,
    height: int = _TWO_PHASE_HEIGHT,
    steps: int = _TWO_PHASE_STEPS,
    n_iter: int = 1,
    free_readings: list[tuple[float, float]] | None = None,
) -> None:
    """Alternate the two SDXL checkpoints with the queue held at two, and run until every job completes.

    ``free_readings`` collects the card's device-free reading at the end of every tick, as (world clock, MB).
    """
    rotation = (_SDXL, _SDXL_OTHER)
    popped = 0
    for _ in range(_TWO_PHASE_MAX_TICKS):
        while popped < jobs and len(world.job_tracker.jobs_pending_inference) < 2:
            job = _two_phase_job(
                rotation[popped % len(rotation)], width=width, height=height, steps=steps, n_iter=n_iter
            )
            await world.pop(job)
            popped += 1
        await world.step()
        if free_readings is not None:
            free_readings.append((world.now, world.card_free_mb(0)))
        if world.completed_jobs >= jobs:
            break
    assert world.completed_jobs == jobs, world.state_dump()


def _sampled_windows(world: _DispatchWorld) -> list[_JobWindow]:
    """Every job window that reached and finished sampling, in the order the samples started."""
    windows = [
        window
        for window in world.job_windows.values()
        if window.sample_from is not None and window.sample_until is not None
    ]
    return sorted(windows, key=lambda window: window.sample_from or 0.0)


def _sample_seconds(window: _JobWindow) -> float:
    assert window.sample_from is not None and window.sample_until is not None
    return window.sample_until - window.sample_from


def _duty_after_first_job(world: _DispatchWorld) -> float:
    """The share of wall time from the first job's sample end to the last one's that the card spent sampling."""
    windows = _sampled_windows(world)
    first, last = windows[0], windows[-1]
    assert first.sample_until is not None and last.sample_until is not None
    wall_seconds = last.sample_until - first.sample_until
    return (world.sampling_slot_seconds - _sample_seconds(first)) / wall_seconds


def _stage_room_mb(world: _DispatchWorld) -> float:
    """What the card offers a job's whole need with only the lane contexts and service tenants on it."""
    return world.card_free_mb(0) - admission_noise_buffer_mb(world.card.total_mb)


def _forecast_peak_mb(world: _DispatchWorld, job: ImageGenerateJobPopResponse) -> float:
    assert job.model is not None
    peak_mb = predict_job_sampling_vram_mb(job, world.scheduler._model_metadata.get_baseline(job.model))
    assert peak_mb is not None
    return peak_mb


def _staging_mb(world: _DispatchWorld) -> float:
    return pricing_mod.staging_charge_mb(world.scheduler._model_metadata.get_baseline(_SDXL.name))


def _assert_one_peak_and_the_next_weights_fit_but_not_two_peaks(world: _DispatchWorld) -> None:
    """Precondition: only the weight stage can overlap a running sample, the premise of two-phase clearance."""
    peak_mb = _forecast_peak_mb(world, _two_phase_job(_SDXL))
    room_mb = _stage_room_mb(world)
    assert 2 * peak_mb > room_mb, (
        f"precondition: two {peak_mb:.0f}MB SDXL peaks must not fit the {room_mb:.0f}MB the card offers, or the "
        f"successor's whole job clears beside the running one and nothing is staged. {world.state_dump()}"
    )
    stage_need_mb = peak_mb + _staging_mb(world) + _SDXL.weights_mb
    assert stage_need_mb <= room_mb, (
        f"precondition: a running {peak_mb:.0f}MB peak, the successor's encode set and its {_SDXL.weights_mb:.0f}MB "
        f"of weights ({stage_need_mb:.0f}MB) must fit the {room_mb:.0f}MB the card offers. {world.state_dump()}"
    )


def _assert_no_lane_sampled_unpriced(world: _DispatchWorld, *, context: str) -> None:
    assert not world.clearance_timeouts, (
        f"{context}: lane(s) {world.clearance_timeouts} sampled through the lease-acquire timeout. "
        f"{world.state_dump()}"
    )
    unpriced = {
        index: controller.unpriced_sampling_windows for index, controller in world._clearance_controllers.items()
    }
    assert not any(unpriced.values()), (
        f"{context}: the controller counted unpriced sampling windows {unpriced}. {world.state_dump()}"
    )
    assert not world.child_overcommits, (
        f"{context}: a child committed past what the card had: {world.child_overcommits}. {world.state_dump()}"
    )


async def test_z_the_next_jobs_weights_load_while_one_samples_and_its_denoise_follows_the_release() -> None:
    """On a 24 GB card, each successor's weights load inside the running sample and its denoise follows it at once.

    This row encodes the failure in which one clearance permit covered both the weight upload and the denoise loop, so
    the clearance priced the successor's whole sampling peak. The second peak does not fit beside the running one, so
    the successor waited for the running sample to end and then loaded its weights while the card idled: one
    weight upload of dead card time on every handoff.

    Two-phase clearance grants the successor its weights alone while the running job samples, priced against the
    card's measured free net of every outstanding reservation, and grants the denoise once the running peak has
    released. Its consequences are that every stage grant lands inside the running job's sampling window, that
    each staged successor's sample starts within one tick of the running sample's end, that the card spends at
    least nine tenths of the wall time after the first job sampling, and that no lane samples unpriced or
    commits past the card.
    """
    world = _two_phase_world(two_phase=True)
    _assert_one_peak_and_the_next_weights_fit_but_not_two_peaks(world)

    await _drive_two_phase_alternation(world, jobs=_TWO_PHASE_JOBS)

    context = "two-phase clearance on a 24 GB card"
    windows = _sampled_windows(world)
    # The successor's whole staged need must miss the room beside the running sample, or it is cleared whole.
    for successor in windows[_TWO_PHASE_UNMEASURED_JOBS:]:
        _assert_the_staged_need_misses_the_reading(world, successor.job_id)
    staged_job_ids = [job_id for _tick, _lane, job_id in world.stage_grants]
    assert staged_job_ids == [window.job_id for window in windows[_TWO_PHASE_UNMEASURED_JOBS:]], (
        f"{context}: stage grants went to {[job_id[:8] for job_id in staged_job_ids]}, where every job after the "
        f"first {_TWO_PHASE_UNMEASURED_JOBS} should have staged its weights beside a running sample. "
        f"{world.state_dump()}"
    )
    for running, staged in itertools.pairwise(windows[_TWO_PHASE_UNMEASURED_JOBS - 1 :]):
        assert running.sample_from is not None and running.sample_until is not None, world.state_dump()
        assert staged.load_from is not None and staged.sample_from is not None, world.state_dump()
        assert running.sample_from <= staged.load_from <= running.sample_until, (
            f"{context}: job {staged.job_id[:8]} took its stage grant at {staged.load_from:.2f}s, outside the "
            f"running sample {running.sample_from:.2f}s..{running.sample_until:.2f}s. {world.state_dump()}"
        )
        assert staged.sample_from - running.sample_until <= world.tick_seconds, (
            f"{context}: job {staged.job_id[:8]} began sampling {staged.sample_from - running.sample_until:.2f}s "
            f"after the running sample ended, more than one {world.tick_seconds}s tick. {world.state_dump()}"
        )
    duty = _duty_after_first_job(world)
    assert duty >= _TWO_PHASE_DUTY_FLOOR, (
        f"{context}: the card sampled {duty:.0%} of the wall time after the first job, under the "
        f"{_TWO_PHASE_DUTY_FLOOR:.0%} floor. {world.state_dump()}"
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


async def test_z_defect_reinjection_a_refused_stage_reads_the_single_clearance_duty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every stage refused, each handoff pays the successor's whole weight load and the duty floor fails.

    Reinjected at the scheduler's stage admission, which refuses every head. The successor is cleared once, after
    the running sample releases its peak, and loads its weights then, so the card samples at most the share the
    sampled seconds take of the sampled and loading seconds together.
    """

    def refuse_every_stage(self: InferenceScheduler, process_id: int) -> bool:
        return False

    monkeypatch.setattr(InferenceScheduler, "clearance_stage_admit_process", refuse_every_stage)
    world = _two_phase_world(two_phase=True)

    await _drive_two_phase_alternation(world, jobs=_TWO_PHASE_JOBS)

    windows = _sampled_windows(world)[1:]
    sampled_seconds = sum(_sample_seconds(window) for window in windows)
    single_clearance_bound = sampled_seconds / (sampled_seconds + sum(window.load_seconds for window in windows))
    duty = _duty_after_first_job(world)
    assert world.stage_grants == [], world.state_dump()
    assert duty <= single_clearance_bound, (
        f"with every stage refused the card sampled {duty:.0%} of the wall time after the first job, above the "
        f"{single_clearance_bound:.0%} a handoff that pays each successor's load allows. {world.state_dump()}"
    )
    assert duty < _TWO_PHASE_DUTY_FLOOR, world.state_dump()


def _small_card_two_phase_world(*, two_phase: bool) -> _DispatchWorld:
    """The lone-waiter world's shape on a 16 GB card with two lanes, under the lease with the tail overlap on."""
    return _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        two_phase=two_phase,
        tail_overlap=True,
        tick_seconds=_TWO_PHASE_TICK_SECONDS,
    )


async def test_z_a_card_with_no_room_beside_a_peak_stages_nothing_and_serves_as_before() -> None:
    """On a 16 GB card no stage is granted, and the run is the one the single clearance gives.

    The weight stage is priced against measured free like any admission, which is the guard the single permit was
    built for: a child loading its weights beside a running peak on a card that cannot hold both pages on WDDM.
    On this card a successor's weights do not fit beside a running SDXL peak, so every stage the controller asks
    for is refused, and the run uploads, clears and samples exactly as the same world does without two-phase
    clearance.
    """
    world = _small_card_two_phase_world(two_phase=True)
    probe = _two_phase_job(_SDXL, width=_SMALL_CARD_TWO_PHASE_WIDTH, height=_SMALL_CARD_TWO_PHASE_HEIGHT)
    stage_need_mb = _forecast_peak_mb(world, probe) + _staging_mb(world) + _SDXL.weights_mb
    assert stage_need_mb > _stage_room_mb(world), (
        f"precondition: a running SDXL peak, the successor's encode set and its weights ({stage_need_mb:.0f}MB) must "
        f"not fit the {_stage_room_mb(world):.0f}MB the card offers. {world.state_dump()}"
    )
    baseline = _small_card_two_phase_world(two_phase=False)

    for each_world in (world, baseline):
        await _drive_two_phase_alternation(
            each_world,
            jobs=_SMALL_CARD_TWO_PHASE_JOBS,
            width=_SMALL_CARD_TWO_PHASE_WIDTH,
            height=_SMALL_CARD_TWO_PHASE_HEIGHT,
        )

    context = "two-phase clearance on a 16 GB card"
    assert world.stage_grants == [], f"{context}: stages were granted: {world.stage_grants}. {world.state_dump()}"
    refusals = sum(controller.stage_refusals for controller in world._clearance_controllers.values())
    assert refusals > 0, f"{context}: no stage was ever asked for, so the row proves nothing. {world.state_dump()}"
    assert world.weight_uploads == baseline.weight_uploads, (world.weight_uploads, baseline.weight_uploads)
    assert [(tick, lane) for tick, lane, _job in world.clearance_grants] == [
        (tick, lane) for tick, lane, _job in baseline.clearance_grants
    ], (world.clearance_grants, baseline.clearance_grants)
    assert world.sampling_slot_seconds == baseline.sampling_slot_seconds, (
        world.sampling_slot_seconds,
        baseline.sampling_slot_seconds,
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


async def test_z_a_stage_waits_while_the_running_jobs_reservation_still_stands() -> None:
    """A stage is refused while the running job's outstanding reservation claims the room, whatever free reads.

    The running job's reported growth stays short of its forecast, so measured free shows room for the next
    job's weights that the running job's forecast still claims. The stage is priced net of that reservation, so
    no stage grant lands inside a running sample even though the measured reading alone would have admitted one,
    and no child commits past the card.
    """
    world = _two_phase_world(two_phase=True, footprint_undershoot=_LAGGING_GROWTH_UNDERSHOOT)
    probe = _two_phase_job(_SDXL, steps=_LAGGING_GROWTH_STEPS, n_iter=_LAGGING_GROWTH_BATCH)
    forecast_need_mb = _forecast_peak_mb(world, probe) + _staging_mb(world) + _SDXL.weights_mb
    assert forecast_need_mb > _stage_room_mb(world), (
        f"precondition: the running job's forecast peak, the successor's encode set and its weights "
        f"({forecast_need_mb:.0f}MB) must not fit the {_stage_room_mb(world):.0f}MB the card offers. "
        f"{world.state_dump()}"
    )
    noise_mb = admission_noise_buffer_mb(world.card.total_mb)
    free_readings: list[tuple[float, float]] = []

    await _drive_two_phase_alternation(
        world,
        jobs=_LAGGING_GROWTH_JOBS,
        steps=_LAGGING_GROWTH_STEPS,
        n_iter=_LAGGING_GROWTH_BATCH,
        free_readings=free_readings,
    )

    context = "a stage beside a running job whose growth lags its forecast"
    windows = _sampled_windows(world)
    waits_beside_a_sample = [
        free_mb
        for running in windows
        for staged in windows
        if staged.lane_id != running.lane_id
        for now, free_mb in free_readings
        if running.sample_from is not None
        and running.sample_until is not None
        and max(running.sample_from, staged.dispatched_at) <= now < running.sample_until
        and (staged.load_from is None or now < staged.load_from)
    ]
    assert waits_beside_a_sample, f"{context}: no job ever waited beside a running sample. {world.state_dump()}"
    assert max(waits_beside_a_sample) - noise_mb >= _SDXL.weights_mb, (
        f"precondition: measured free alone must have had room for the next job's weights while it waited, or the "
        f"refusal says nothing about the reservation (highest reading {max(waits_beside_a_sample):.0f}MB). "
        f"{world.state_dump()}"
    )
    refusals = sum(controller.stage_refusals for controller in world._clearance_controllers.values())
    assert refusals > 0, f"{context}: no stage was ever asked for. {world.state_dump()}"
    for _tick, lane, job_id in world.stage_grants:
        staged_at = world.job_windows[job_id].load_from
        assert staged_at is not None, world.state_dump()
        overlapped = [
            running.job_id[:8]
            for running in windows
            if running.lane_id != lane
            and running.sample_from is not None
            and running.sample_until is not None
            and running.sample_from <= staged_at < running.sample_until
        ]
        assert not overlapped, (
            f"{context}: job {job_id[:8]} took its stage grant at {staged_at:.2f}s inside running sample(s) "
            f"{overlapped}, whose outstanding reservation still claimed the room. {world.state_dump()}"
        )
    _assert_no_lane_sampled_unpriced(world, context=context)


# Post-processing chain beside a staged lane

_STAGED_PP_SIDE = 2048
"""The side of both jobs, large enough to make the finisher's face-fix and upscale chain and the staged job's peak
large."""

_STAGED_PP_BATCH = 2
"""The staged job's batch, sized so its peak and a pending chain together exceed the card while its weights and
the chain fit."""


@dataclass(frozen=True)
class _StagedChainRun:
    """One run of the staged-lane chain row and the readings its assertions need."""

    world: _DispatchWorld
    staged_job: ImageGenerateJobPopResponse


async def _run_chain_beside_a_staged_lane() -> _StagedChainRun:
    """Finish a post-processed job while the next job holds a stage grant, under two-phase clearance.

    A 24 GB two-phase world with one lease slot first runs two warm jobs so a weight load is measured and staging
    can occur. The large-batch job then takes a stage grant as the finisher's sample ends, and the finisher's
    chain is pending while that job waits for its sample grant, with the card charged the chain's priced estimate.
    """
    finisher = make_job_pop_response(
        _SDXL.name,
        width=_STAGED_PP_SIDE,
        height=_STAGED_PP_SIDE,
        ddim_steps=_TWO_PHASE_STEPS,
        post_processing=["GFPGAN", "RealESRGAN_x4plus"],
    )
    staged_job = _two_phase_job(_SDXL_OTHER, width=_STAGED_PP_SIDE, height=_STAGED_PP_SIDE, n_iter=_STAGED_PP_BATCH)
    chain_mb = predict_job_post_processing_vram_mb(finisher, _SDXL.baseline.value)
    assert chain_mb is not None
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=2,
        gpu_sampling_lease_slots=1,
        closed_loop=True,
        clearance_lease=True,
        two_phase=True,
        service_contexts=True,
        tail_overlap=True,
        legacy_comfy_vram_unload=True,
        tick_seconds=_TWO_PHASE_TICK_SECONDS,
        post_process_chain_peak_mb=chain_mb,
        post_process_chain_allocation_lag_ticks=2,
        post_process_chain_hold_ticks=10,
    )
    staged_peak_mb = _forecast_peak_mb(world, staged_job)
    assert staged_peak_mb + chain_mb > world.card.total_mb, (
        f"precondition: the staged job's {staged_peak_mb:.0f}MB peak and the {chain_mb:.0f}MB chain must not "
        f"share the {world.card.total_mb:.0f}MB card, or neither waits for the other. {world.state_dump()}"
    )
    beside_weights_mb = chain_mb + _SDXL_OTHER.weights_mb + _staging_mb(world)
    assert beside_weights_mb <= _stage_room_mb(world), (
        f"precondition: the chain beside the staged job's weights and encode set ({beside_weights_mb:.0f}MB) must "
        f"fit the {_stage_room_mb(world):.0f}MB the card offers. {world.state_dump()}"
    )

    for job in (_two_phase_job(_SDXL), _two_phase_job(_SDXL_OTHER)):
        await world.pop(job)
    for _ in range(_TWO_PHASE_MAX_TICKS):
        await world.step()
        if world.submitted_jobs >= 2:
            break
    assert world.submitted_jobs == 2, f"the warm jobs never completed. {world.state_dump()}"

    await world.pop(finisher)
    await world.pop(staged_job)
    for _ in range(_TWO_PHASE_MAX_TICKS):
        await world.step()
        if world.submitted_jobs >= 4:
            break
    assert world.submitted_jobs == 4, f"{world.submitted_jobs} of 4 jobs were submitted. {world.state_dump()}"
    assert len(world.post_process_chains) == 1, (
        f"the finisher's result must reach the post-processing lane as one chain; the run recorded "
        f"{world.post_process_chains}. {world.state_dump()}"
    )
    return _StagedChainRun(world=world, staged_job=staged_job)


def _stage_tick(world: _DispatchWorld, job: ImageGenerateJobPopResponse) -> int | None:
    """The tick ``job`` took a stage grant alone, or None when it never did."""
    return next((tick for tick, _lane, job_id in world.stage_grants if job_id == str(job.id_)), None)


async def test_z_a_staged_lane_does_not_hold_the_card_against_a_pending_chain() -> None:
    """A pending chain runs while a staged lane waits, and the staged lane's sample grant follows the chain.

    A lane holding only a stage grant is not charged its sampling peak in the chain's co-residency pricing,
    because its sample grant waits for the chain and charging the peak would make each wait on the other. The
    row asserts that no lane samples unpriced and that the staged lane is cleared only after the chain releases.
    """
    run = await _run_chain_beside_a_staged_lane()
    world = run.world

    context = "a pending chain beside a staged lane"
    _assert_no_lane_sampled_unpriced(world, context=context)
    assert not world.card_overcommits, (
        f"{context}: the card was committed past its total at {world.card_overcommits}. {world.state_dump()}"
    )
    chain = world.post_process_chains[0]
    stage_tick = _stage_tick(world, run.staged_job)
    grant_tick = _grant_tick(world, run.staged_job)
    assert stage_tick is not None and stage_tick <= chain.dispatched_tick, (
        f"precondition: the staged job must hold its stage grant when the chain is dispatched (staged on tick "
        f"{stage_tick}, chain dispatched on tick {chain.dispatched_tick}). {world.state_dump()}"
    )
    assert chain.released_tick is not None and grant_tick is not None, (
        f"{context}: the chain released on tick {chain.released_tick} and the staged job was cleared on tick "
        f"{grant_tick}. {world.state_dump()}"
    )
    assert grant_tick >= chain.released_tick, (
        f"{context}: the staged job was cleared on tick {grant_tick}, before the chain released on tick "
        f"{chain.released_tick}. {world.state_dump()}"
    )


async def test_z_defect_reinjection_a_staged_lane_charged_its_peak_wedges_the_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a staged lane counted as holding a sampling slot, the chain and the staged lane wait on each other.

    The defect is reinjected only at the chain admission's clearance predicate, which then reads any grant as
    holding the card. The row asserts that the staged child samples through the lease-acquire timeout before the
    chain is dispatched.
    """

    def any_grant_holds_the_card(world: _DispatchWorld, process_info: HordeProcessInfo) -> bool:
        controller = world._clearance_controllers[process_info.device_index]
        return controller.grant_state(process_info.process_id) is not GrantState.IDLE

    monkeypatch.setattr(_DispatchWorld, "_lane_holds_clearance", any_grant_holds_the_card)
    run = await _run_chain_beside_a_staged_lane()
    world = run.world

    chain = world.post_process_chains[0]
    assert [job_id for _tick, _lane, job_id in world.clearance_timeouts] == [str(run.staged_job.id_)], (
        "the staged job must reach its denoise loop through the lease-acquire timeout while the chain waits on "
        f"it; the run recorded {world.clearance_timeouts}. {world.state_dump()}"
    )
    timeout_tick = world.clearance_timeouts[0][0]
    assert chain.dispatched_tick > timeout_tick, (
        f"the chain must wait out the staged job's timeout (dispatched on tick {chain.dispatched_tick}, timeout "
        f"on tick {timeout_tick}). {world.state_dump()}"
    )


# A pending chain and an idle copy the held head names

_CHAIN_COPY_SIDE = 512
"""The finisher's side, small enough to sample beside lane A's Krea2 copy while its face-fix and upscale chain
does not fit beside that copy even after the finisher's own copy has left the card."""

_CHAIN_COPY_LONG_STEPS = 30
"""Steps of lane A's first job, long enough that the finisher's chain is pending before it finishes."""

_CHAIN_COPY_HEAD_SIDE = 1536
_CHAIN_COPY_HEAD_BATCH = 3
"""The held head's shape, sized so its sampling peak and the pending chain cannot share the card and the dispatch
pass holds it for the chain's drain window."""

_CHAIN_COPY_MAX_TICKS = 120
"""Ticks the row may take. The structural-wedge horizon is twenty one-second ticks, so a wedged run records one
long before this."""


@dataclass(frozen=True)
class _ChainCopyRun:
    """One run of the chain-versus-held-copy row and the readings its assertions need."""

    world: _DispatchWorld
    held_head_ticks: list[int]
    """Ticks on which lane A sat idle on the Krea2 copy the held head names, with the chain pending."""
    chain_evictions: list[tuple[int, str]]
    """Every unload the chain's single-step eviction issued, as (tick, model)."""


async def _run_chain_beside_a_copy_the_held_head_names() -> _ChainCopyRun:
    """Finish a post-processed job while lane A holds a Krea2 copy the next, held, job names.

    On a 24 GB card with two lanes and the measured chain admission, lane A samples a long Krea2 job while lane B
    finishes a small SD1.5 job whose chain does not fit beside A's copy. Evicting B's copy leaves the chain short,
    and when A finishes its copy stays for the queued Krea2 job, which is held for the chain's drain window.
    """
    finisher = make_job_pop_response(
        _SD15.name,
        width=_CHAIN_COPY_SIDE,
        height=_CHAIN_COPY_SIDE,
        ddim_steps=4,
        post_processing=["GFPGAN", "RealESRGAN_x4plus"],
    )
    chain_mb = predict_job_post_processing_vram_mb(finisher, _SD15.baseline.value)
    assert chain_mb is not None
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=3,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        tick_seconds=1.0,
        post_process_chain_peak_mb=chain_mb,
        post_process_chain_allocation_lag_ticks=2,
        post_process_chain_hold_ticks=5,
        post_process_chain_measured_admission=True,
    )
    beside_copy_mb = world.card_free_mb(0) - _KREA2.weights_mb - admission_noise_buffer_mb(world.card.total_mb)
    assert chain_mb > beside_copy_mb, (
        f"precondition: the {chain_mb:.0f}MB chain must not fit the {beside_copy_mb:.0f}MB left beside lane A's "
        f"copy, or the chain never waits on it. {world.state_dump()}"
    )

    scheduler = world.scheduler
    chain_evictions: list[tuple[int, str]] = []
    production_evict = scheduler.evict_coldest_idle_model
    production_unload = scheduler.unload_idle_model
    evicting_for_chain = False

    def recording_unload(process_id: int, device_index: int | None = None) -> bool:
        process_info = world._process_map.get(process_id)
        model = process_info.loaded_horde_model_name if process_info is not None else None
        acted = production_unload(process_id, device_index)
        if acted and evicting_for_chain and model is not None:
            chain_evictions.append((world.tick, model))
        return acted

    def recording_evict(device_index: int | None, *, shortfall_mb: float | None = None) -> bool:
        nonlocal evicting_for_chain
        evicting_for_chain = True
        try:
            return production_evict(device_index, shortfall_mb=shortfall_mb)
        finally:
            evicting_for_chain = False

    scheduler.unload_idle_model = recording_unload  # type: ignore[method-assign]
    scheduler.evict_coldest_idle_model = recording_evict  # type: ignore[method-assign]

    await world.pop(make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=_CHAIN_COPY_LONG_STEPS))
    await world.pop(finisher)
    held_head = make_job_pop_response(
        _KREA2.name,
        width=_CHAIN_COPY_HEAD_SIDE,
        height=_CHAIN_COPY_HEAD_SIDE,
        ddim_steps=4,
        n_iter=_CHAIN_COPY_HEAD_BATCH,
    )
    await world.pop(held_head)
    held_head_ticks: list[int] = []
    for _ in range(_CHAIN_COPY_MAX_TICKS):
        await world.step()
        lane_a = world._process_map[0]
        if (
            world.job_tracker.jobs_pending_post_processing
            and lane_a.loaded_horde_model_name == _KREA2.name
            and not lane_a.is_process_busy()
            and str(held_head.id_) in scheduler.dispatch_holds.pp_defer_holds
        ):
            held_head_ticks.append(world.tick)
        if world.submitted_jobs >= 3:
            break
    return _ChainCopyRun(world=world, held_head_ticks=held_head_ticks, chain_evictions=chain_evictions)


async def test_z_a_chain_evicts_the_idle_copy_its_held_head_names() -> None:
    """A pending chain takes an idle copy a queued job names while that job is held for the chain.

    Protecting that copy wedges both, because the job cannot start before the chain runs and the chain cannot run
    before the copy leaves the card. The eviction is retaken once per settle, so a first eviction spent on another
    copy still leaves one for this copy. The row asserts the chain evicts lane A's copy and runs, and the queue
    deadlock never reaches the structural-wedge horizon.
    """
    run = await _run_chain_beside_a_copy_the_held_head_names()
    world = run.world

    context = "a pending chain beside an idle copy the held head names"
    assert run.held_head_ticks, (
        f"precondition: lane A must sit idle on its Krea2 copy with the queued Krea2 job held for the pending "
        f"chain. {world.state_dump()}"
    )
    assert world.post_process_chains and world.post_process_chains[0].released_tick is not None, (
        f"{context}: the chain never ran within {_CHAIN_COPY_MAX_TICKS} ticks; the run recorded "
        f"{world.post_process_chains}. {world.state_dump()}"
    )
    assert any(model == _KREA2.name for _tick, model in run.chain_evictions), (
        f"{context}: the chain's evictions were {run.chain_evictions}, none of lane A's copy. {world.state_dump()}"
    )
    assert world.submitted_jobs == 3, (
        f"{context}: {world.submitted_jobs} of 3 jobs were submitted. {world.state_dump()}"
    )
    assert not world.structural_queue_wedges, (
        f"{context}: the queue deadlock stood the structural-wedge horizon on tick(s) "
        f"{world.structural_queue_wedges}, the state save-our-ship acts on. {world.state_dump()}"
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


def _every_queued_model(scheduler: InferenceScheduler) -> frozenset[str]:
    """Protect every model named by a pending job from a chain's reclaim, with no exception for a held job."""
    return frozenset(job.model for job in scheduler._job_tracker.jobs_pending_inference if job.model is not None)


def _every_queued_model_unless_the_head_is_held(scheduler: InferenceScheduler) -> frozenset[str]:
    """Protect every queued model from a chain's reclaim unless the worker's first undispatched job is held."""
    if scheduler._head_held_for_post_processing_drain():
        return frozenset()
    return _every_queued_model(scheduler)


async def test_z_defect_reinjection_a_protected_copy_wedges_the_chain_and_its_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the queued job's copy protected from the chain, the chain and the held head wait on each other.

    The defect is reinjected only at the chain's protection rule. The row asserts the chain never runs and the
    queue deadlock reaches the structural-wedge horizon.
    """
    monkeypatch.setattr(InferenceScheduler, "_models_protected_from_chain_reclaim", _every_queued_model)
    run = await _run_chain_beside_a_copy_the_held_head_names()
    world = run.world

    assert run.held_head_ticks, f"precondition: the head must be held for the chain. {world.state_dump()}"
    assert not world.post_process_chains, (
        f"the chain must never run while the copy is protected; the run recorded {world.post_process_chains}. "
        f"{world.state_dump()}"
    )
    assert world.structural_queue_wedges, (
        f"the queue deadlock must stand the structural-wedge horizon. {world.state_dump()}"
    )


@dataclass(frozen=True)
class _HeldBehindHeadRun:
    """One run of the chain-versus-held-copy row with another job ahead of the held job, and its readings."""

    world: _DispatchWorld
    finisher: ImageGenerateJobPopResponse
    held_job: ImageGenerateJobPopResponse
    held_behind_head_ticks: list[int]
    """Ticks on which the Krea2 job was held for the pending chain while another job was the undispatched head."""
    first_deferred_at: float | None
    """The world clock of the chain's first refusal by the measured admission, or None if it was never refused."""


async def _run_chain_beside_a_copy_a_job_behind_the_head_names() -> _HeldBehindHeadRun:
    """Finish a post-processed job while lane A's Krea2 copy is named by a held job that is not the queue head.

    The world matches the one in ``_run_chain_beside_a_copy_the_held_head_names``. A Flux job is popped between the
    finisher and the queued Krea2 job, and its LoRA is not on disk, so selection passes over it for the whole run.
    It stays the worker's first undispatched job while the Krea2 job behind it is held for the chain.
    """
    from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

    finisher = make_job_pop_response(
        _SD15.name,
        width=_CHAIN_COPY_SIDE,
        height=_CHAIN_COPY_SIDE,
        ddim_steps=4,
        post_processing=["GFPGAN", "RealESRGAN_x4plus"],
    )
    chain_mb = predict_job_post_processing_vram_mb(finisher, _SD15.baseline.value)
    assert chain_mb is not None
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=4,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        tick_seconds=1.0,
        post_process_chain_peak_mb=chain_mb,
        post_process_chain_allocation_lag_ticks=2,
        post_process_chain_hold_ticks=5,
        post_process_chain_measured_admission=True,
    )
    beside_copy_mb = world.card_free_mb(0) - _KREA2.weights_mb - admission_noise_buffer_mb(world.card.total_mb)
    assert chain_mb > beside_copy_mb, (
        f"precondition: the {chain_mb:.0f}MB chain must not fit the {beside_copy_mb:.0f}MB left beside lane A's "
        f"copy, or the chain never waits on it. {world.state_dump()}"
    )

    await world.pop(make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=_CHAIN_COPY_LONG_STEPS))
    await world.pop(finisher)
    head = make_job_pop_response(
        _FLUX.name,
        width=1024,
        height=1024,
        ddim_steps=4,
        loras=[LorasPayloadEntry(name="some_lora", model=1.0, clip=1.0)],
    )
    await world.pop(head)
    world.job_tracker.invalidate_job_aux_preparation(head)
    held_job = make_job_pop_response(
        _KREA2.name,
        width=_CHAIN_COPY_HEAD_SIDE,
        height=_CHAIN_COPY_HEAD_SIDE,
        ddim_steps=4,
        n_iter=_CHAIN_COPY_HEAD_BATCH,
    )
    await world.pop(held_job)

    scheduler = world.scheduler
    orchestrator = world._chain_admission
    assert orchestrator is not None
    held_behind_head_ticks: list[int] = []
    first_deferred_at: float | None = None
    for _ in range(_CHAIN_COPY_MAX_TICKS):
        await world.step()
        record = orchestrator._deferrals.get(str(finisher.id_))
        if record is not None and first_deferred_at is None:
            first_deferred_at = record.first_deferred_at
        undispatched_head = world.job_tracker.undispatched_head()
        if (
            world.job_tracker.jobs_pending_post_processing
            and str(held_job.id_) in scheduler.dispatch_holds.pp_defer_holds
            and undispatched_head is not None
            and undispatched_head.id_ != held_job.id_
        ):
            held_behind_head_ticks.append(world.tick)
        if world.dispatch_tick(held_job) is not None:
            break
    return _HeldBehindHeadRun(
        world=world,
        finisher=finisher,
        held_job=held_job,
        held_behind_head_ticks=held_behind_head_ticks,
        first_deferred_at=first_deferred_at,
    )


async def test_z_a_chain_evicts_the_idle_copy_a_job_behind_the_head_names() -> None:
    """A pending chain takes an idle copy named by a job held for the chain, whatever job heads the queue.

    The held job cannot start before the chain runs, so protecting its copy wedges both whether or not another
    job is ahead of it in pop order. A job ahead of it that cannot dispatch must not restore that protection.
    The row asserts the chain runs within the orchestrator's admission patience, so it is never aged out, and the
    held job then samples.
    """
    run = await _run_chain_beside_a_copy_a_job_behind_the_head_names()
    world = run.world

    context = "a pending chain beside an idle copy named by a job behind the head"
    assert run.held_behind_head_ticks, (
        f"precondition: the queued Krea2 job must be held for the pending chain while another job is the worker's "
        f"first undispatched job. {world.state_dump()}"
    )
    assert run.first_deferred_at is not None, (
        f"precondition: the measured admission must refuse the chain at least once. {world.state_dump()}"
    )
    patience_s = post_process_orchestrator._ADMISSION_PATIENCE_SECONDS
    chains = [chain for chain in world.post_process_chains if chain.job_id == str(run.finisher.id_)]
    assert chains, (
        f"{context}: the chain never ran within {_CHAIN_COPY_MAX_TICKS} ticks, so the orchestrator would fault its "
        f"job {patience_s:.0f}s after its first refusal. The run recorded {world.post_process_chains}. "
        f"{world.state_dump()}"
    )
    waited_s = chains[0].dispatched_at - run.first_deferred_at
    assert waited_s < patience_s, (
        f"{context}: the chain waited {waited_s:.0f}s from its first refusal, past the {patience_s:.0f}s after "
        f"which the orchestrator faults its job. {world.state_dump()}"
    )
    held_dispatch = world.dispatch_tick(run.held_job)
    assert held_dispatch is not None and held_dispatch >= chains[0].dispatched_tick, (
        f"{context}: the held job must sample after the chain runs (sampled on tick {held_dispatch}, chain on "
        f"tick {chains[0].dispatched_tick}). {world.state_dump()}"
    )


async def test_z_defect_reinjection_a_head_keyed_exemption_leaves_a_held_job_behind_the_head_wedged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the exemption read from the queue head, a held job behind the head keeps its copy and the chain waits.

    The defect is reinjected only at the chain's protection rule. The row asserts that the job was held behind
    another head and that the chain never ran.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_models_protected_from_chain_reclaim",
        _every_queued_model_unless_the_head_is_held,
    )
    run = await _run_chain_beside_a_copy_a_job_behind_the_head_names()
    world = run.world

    assert run.held_behind_head_ticks, (
        f"precondition: the job must be held for the chain behind another head. {world.state_dump()}"
    )
    assert not world.post_process_chains, (
        f"the chain must never run while the held job's copy is protected. The run recorded "
        f"{world.post_process_chains}. {world.state_dump()}"
    )


# A chain backlog beside a head that cannot share the card

_BACKLOG_CHAIN_TICKS = 24
"""Ticks a chain holds the lane, several times a finisher's sampling window, so finished jobs queue chains faster
than the lane drains them."""

_BACKLOG_FINISHERS = 4
_BACKLOG_MAX_TICKS = 400


def _backlog_finisher() -> ImageGenerateJobPopResponse:
    """A job that samples beside a running chain and leaves a chain of its own."""
    return make_job_pop_response(
        _SDXL.name,
        width=1024,
        height=1024,
        ddim_steps=8,
        post_processing=["CodeFormers", "RealESRGAN_x4plus"],
    )


def _backlog_held_head() -> ImageGenerateJobPopResponse:
    """A job whose sampling peak and one chain cannot share the card."""
    return make_job_pop_response(
        _KREA2.name,
        width=_CHAIN_COPY_HEAD_SIDE,
        height=_CHAIN_COPY_HEAD_SIDE,
        ddim_steps=4,
        n_iter=_CHAIN_COPY_HEAD_BATCH,
    )


def _backlog_world(*, chain_mb: float, chain_ticks: int) -> _DispatchWorld:
    """A 24 GB card with four lanes, two sampling threads, the clearance lease and a modelled lane."""
    return _DispatchWorld(
        card=_CARD_24GB,
        lane_count=4,
        max_threads=2,
        queue_depth=10,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        tick_seconds=1.0,
        post_process_chain_peak_mb=chain_mb,
        post_process_chain_allocation_lag_ticks=2,
        post_process_chain_hold_ticks=chain_ticks,
    )


def _chain_clock(world: _DispatchWorld, chain: _PostProcessChain, tick: int) -> float:
    """The world clock at ``tick``, read against ``chain``'s own dispatch instant."""
    return chain.dispatched_at + (tick - chain.dispatched_tick) * world.tick_seconds


@dataclass(frozen=True)
class _ChainBacklogRun:
    """One run of the chain-backlog row and the readings its assertions need."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    first_hold_at: float | None
    """The world clock when the post-processing gate first held the head, or None when it never did."""
    job_count: int


async def _run_chain_backlog_beside_a_held_head() -> _ChainBacklogRun:
    """Queue four chains behind one lane while a job that cannot share the card with a chain waits.

    Four finishers sample back to back on one lane, each leaving a chain several times longer than its sampling
    window. The job behind them becomes the head while the first chain runs and three more are pending.
    """
    finishers = [_backlog_finisher() for _ in range(_BACKLOG_FINISHERS)]
    chain_mb = predict_job_post_processing_vram_mb(finishers[0], _SDXL.baseline.value)
    assert chain_mb is not None
    world = _backlog_world(chain_mb=chain_mb, chain_ticks=_BACKLOG_CHAIN_TICKS)
    head = _backlog_held_head()
    for job in (*finishers, head):
        await world.pop(job)

    first_hold_at: float | None = None
    job_count = len(finishers) + 1
    for _ in range(_BACKLOG_MAX_TICKS):
        await world.step()
        if first_hold_at is None and str(head.id_) in world.scheduler.dispatch_holds.pp_defer_holds:
            first_hold_at = world.now
        if world.submitted_jobs >= job_count:
            break
    return _ChainBacklogRun(world=world, head=head, first_hold_at=first_hold_at, job_count=job_count)


def _chains_taken_while_the_head_waited(run: _ChainBacklogRun) -> list[_PostProcessChain]:
    """The chains the lane took between the head's first hold and the head's dispatch."""
    window = run.world.job_windows.get(str(run.head.id_))
    assert run.first_hold_at is not None and window is not None
    return [
        chain
        for chain in run.world.post_process_chains
        if run.first_hold_at < chain.dispatched_at <= window.dispatched_at
    ]


async def test_z_a_held_head_takes_the_turn_after_the_running_chain() -> None:
    """A job held for a running chain is dispatched when that chain ends, ahead of the chains still pending.

    This row encodes the failure in which the lane took each pending chain the moment the last one released, so a job
    that could not share the card with a chain waited for the whole backlog while its lane sat idle. The row asserts
    the lane takes no chain between the head's first hold and its dispatch, that every chain still runs, and
    that nothing is faulted or sampled unpriced.
    """
    run = await _run_chain_backlog_beside_a_held_head()
    world = run.world

    context = "a chain backlog beside a head that cannot share the card"
    assert run.first_hold_at is not None, (
        f"precondition: the post-processing gate must hold the head while a chain runs. {world.state_dump()}"
    )
    assert world.submitted_jobs == run.job_count, (
        f"{context}: {world.submitted_jobs} of {run.job_count} jobs were submitted. {world.state_dump()}"
    )
    taken = _chains_taken_while_the_head_waited(run)
    assert not taken, (
        f"{context}: the lane took {len(taken)} chain(s) on tick(s) {[chain.dispatched_tick for chain in taken]} "
        f"while the head waited from {run.first_hold_at}. {world.state_dump()}"
    )
    assert len(world.post_process_chains) == _BACKLOG_FINISHERS and all(
        chain.released_tick is not None for chain in world.post_process_chains
    ), f"{context}: the run recorded {world.post_process_chains}. {world.state_dump()}"
    assert not world.card_overcommits, (
        f"{context}: the card was committed past its total at {world.card_overcommits}. {world.state_dump()}"
    )
    assert not world.structural_queue_wedges, (
        f"{context}: the queue deadlock stood the structural-wedge horizon on tick(s) "
        f"{world.structural_queue_wedges}. {world.state_dump()}"
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


async def test_z_defect_reinjection_a_lane_that_never_yields_drains_its_backlog_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the lane never yielding its turn, the held head waits for every pending chain.

    The defect is reinjected only at the lane's turn rule. The row asserts the lane takes the rest of the
    backlog while the head waits.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "post_processing_lane_yields_turn",
        lambda _self, *, device_index: False,
    )
    run = await _run_chain_backlog_beside_a_held_head()
    world = run.world

    assert run.first_hold_at is not None, f"precondition: the head must be held for a chain. {world.state_dump()}"
    taken = _chains_taken_while_the_head_waited(run)
    assert len(taken) == _BACKLOG_FINISHERS - 1, (
        f"the lane must take the remaining {_BACKLOG_FINISHERS - 1} chains ahead of the head; it took "
        f"{[chain.dispatched_tick for chain in taken]}. {world.state_dump()}"
    )


# Work that fits beside a chain, queued behind a head that does not

_FILL_CHAIN_TICKS = 40
"""Ticks the one chain holds the lane, long enough for the followers to load and sample inside it."""

_FILL_FOLLOWERS = 2
_FILL_MAX_TICKS = 300


@dataclass(frozen=True)
class _ChainFillRun:
    """One run of the fill row and the readings its assertions need."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    followers: list[ImageGenerateJobPopResponse]
    chain_released_at: float | None
    head_held_with_followers_queued: bool


async def _run_followers_behind_a_head_held_for_a_chain() -> _ChainFillRun:
    """Hold a head for one long chain, then queue jobs for another model that fit beside that chain.

    One finisher leaves a long chain. The head, which cannot share the card with it, is queued behind the
    finisher and is held once the chain runs. Two jobs for a model no lane holds arrive once the hold stands.
    """
    finisher = _backlog_finisher()
    chain_mb = predict_job_post_processing_vram_mb(finisher, _SDXL.baseline.value)
    assert chain_mb is not None
    world = _backlog_world(chain_mb=chain_mb, chain_ticks=_FILL_CHAIN_TICKS)
    head = _backlog_held_head()
    followers = [
        make_job_pop_response(_SDXL_OTHER.name, width=1024, height=1024, ddim_steps=8) for _ in range(_FILL_FOLLOWERS)
    ]
    await world.pop(finisher)
    await world.pop(head)

    followers_popped = False
    held_with_followers = False
    job_count = 2 + _FILL_FOLLOWERS
    for _ in range(_FILL_MAX_TICKS):
        await world.step()
        head_held = str(head.id_) in world.scheduler.dispatch_holds.pp_defer_holds
        if head_held and not followers_popped:
            followers_popped = True
            for job in followers:
                await world.pop(job)
        elif head_held and followers_popped:
            held_with_followers = True
        if world.submitted_jobs >= job_count:
            break
    assert world.submitted_jobs == job_count, (
        f"{world.submitted_jobs} of {job_count} jobs were submitted. {world.state_dump()}"
    )
    assert len(world.post_process_chains) == 1, f"the run recorded {world.post_process_chains}. {world.state_dump()}"
    chain = world.post_process_chains[0]
    released_at = None if chain.released_tick is None else _chain_clock(world, chain, chain.released_tick)
    return _ChainFillRun(
        world=world,
        head=head,
        followers=followers,
        chain_released_at=released_at,
        head_held_with_followers_queued=held_with_followers,
    )


def _followers_sampling_before(run: _ChainFillRun, instant: float) -> list[str]:
    """The followers whose sampling began before ``instant``, by job id."""
    started: list[str] = []
    for job in run.followers:
        window = run.world.job_windows.get(str(job.id_))
        if window is not None and window.sample_from is not None and window.sample_from < instant:
            started.append(str(job.id_))
    return started


async def test_z_jobs_that_fit_beside_a_chain_run_behind_a_head_held_for_it() -> None:
    """Jobs that fit beside a running chain load and sample while the head ahead of them is held for it.

    This row encodes the failure in which a head held for a chain kept its model on a free lane, which the preload pass
    read as a head about to dispatch and so loaded nothing else, and the dispatch pass offered nothing behind a
    withheld head on the same card. Every lane idled for the length of the hold. The row asserts both followers
    sample before the chain releases and the head still dispatches.
    """
    run = await _run_followers_behind_a_head_held_for_a_chain()
    world = run.world

    context = "followers behind a head held for a chain"
    assert run.head_held_with_followers_queued and run.chain_released_at is not None, (
        f"precondition: the head must still be held for the chain after the followers are queued. {world.state_dump()}"
    )
    started = _followers_sampling_before(run, run.chain_released_at)
    assert len(started) == _FILL_FOLLOWERS, (
        f"{context}: {len(started)} of {_FILL_FOLLOWERS} followers sampled before the chain released at "
        f"{run.chain_released_at}; the windows were "
        f"{[world.job_windows.get(str(job.id_)) for job in run.followers]}. {world.state_dump()}"
    )
    assert not world.card_overcommits, (
        f"{context}: the card was committed past its total at {world.card_overcommits}. {world.state_dump()}"
    )
    assert not world.structural_queue_wedges, (
        f"{context}: the queue deadlock stood the structural-wedge horizon on tick(s) "
        f"{world.structural_queue_wedges}. {world.state_dump()}"
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


async def test_z_defect_reinjection_a_held_head_read_as_dispatchable_stops_every_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a held head still read as about to dispatch, no follower loads until the chain releases.

    The defect is reinjected only at the preload pass's read of the head.
    """
    monkeypatch.setattr(InferenceScheduler, "_post_processing_hold_frees_preload", lambda _self, _head: False)
    run = await _run_followers_behind_a_head_held_for_a_chain()

    assert run.head_held_with_followers_queued and run.chain_released_at is not None
    started = _followers_sampling_before(run, run.chain_released_at)
    assert not started, f"no follower may sample before the chain releases; {started} did. {run.world.state_dump()}"


async def test_z_defect_reinjection_nothing_is_offered_behind_a_held_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing offered behind a head held for a chain, loaded followers wait for the chain to release.

    The defect is reinjected only at the dispatch pass's selection behind the held head.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_select_job_behind_post_processing_hold",
        lambda _self, _head, _candidates: None,
    )
    run = await _run_followers_behind_a_head_held_for_a_chain()

    assert run.head_held_with_followers_queued and run.chain_released_at is not None
    started = _followers_sampling_before(run, run.chain_released_at)
    assert not started, f"no follower may sample before the chain releases; {started} did. {run.world.state_dump()}"


# A safety check sent in the same pass as a sampler's clearance

_SAFETY_WINDOW_GROWTH_MB = 10500.0
"""How much more than it holds at rest the modelled safety process needs on the card while a check runs.

Sized against this row's card and jobs: more than the card has free once an SDXL job's successor is cleared
(9579 MB), and less than the measured free less the noise buffer when the check is sent (11233 MB). So a check
sent in the same pass as the clearance fits when it is sent and no longer fits when its allocations land."""

_SAFETY_WINDOW_SDXL_SIDE = 1536
"""The SDXL jobs' side, large enough that the activation a cleared successor takes exceeds the noise buffer by
more than the gap between the two frees above, which leaves the growth a band to sit in."""

_SAFETY_WINDOW_JOBS = 8
_SAFETY_WINDOW_MAX_TICKS = 700


@dataclass(frozen=True)
class _SafetyWindowRun:
    """One run of the safety-window row and the readings its assertions need."""

    world: _DispatchWorld
    job_count: int


async def _run_safety_checks_beside_a_cleared_sampler() -> _SafetyWindowRun:
    """Finish jobs on a 24 GB card where each result's safety check is sent as the next sampler is cleared.

    A large-batch Krea2 job and three SDXL jobs repeat on two lanes. When an SDXL job finishes, its check is
    sent and the lane's next job is cleared in the same control-loop pass. The check's allocations reach the
    card a tick later, after the cleared sampler's.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=2,
        queue_depth=_SAFETY_WINDOW_JOBS + 4,
        whole_card_enabled=False,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        tick_seconds=1.0,
        safety_check_growth_mb=_SAFETY_WINDOW_GROWTH_MB,
    )
    for index in range(_SAFETY_WINDOW_JOBS):
        if index % 4 == 0:
            job = make_job_pop_response(
                _KREA2.name,
                width=_CHAIN_COPY_HEAD_SIDE,
                height=_CHAIN_COPY_HEAD_SIDE,
                ddim_steps=40,
                n_iter=_CHAIN_COPY_HEAD_BATCH,
            )
        else:
            job = make_job_pop_response(
                _SDXL.name,
                width=_SAFETY_WINDOW_SDXL_SIDE,
                height=_SAFETY_WINDOW_SDXL_SIDE,
                ddim_steps=8,
            )
        await world.pop(job)
    for _ in range(_SAFETY_WINDOW_MAX_TICKS):
        await world.step()
        if world.submitted_jobs >= _SAFETY_WINDOW_JOBS:
            break
    return _SafetyWindowRun(world=world, job_count=_SAFETY_WINDOW_JOBS)


def _describe_safety_checks(world: _DispatchWorld) -> str:
    """Each modelled check as (sent, landed, on CPU, free as it landed, starved), for an assertion message."""
    return str(
        [
            (check.started_tick, check.charged_tick, check.on_cpu, check.free_before_mb, check.starved)
            for check in world.safety_checks
        ],
    )


async def test_z_a_safety_check_keeps_its_room_from_a_sampler_cleared_beside_it() -> None:
    """A safety check's growth is booked when it is sent, so a sampler cleared in the same pass waits for it.

    This row encodes the failure in which an on-GPU safety process holds its weights at rest and needs more for the
    length of a check. Nothing reserved the difference, and a check's allocations reach the card after it is sent, so
    a sampler cleared in the same pass was priced against room the check was about to take. The check then
    found the card full. The row asserts no check's growth lands on a card with less free memory than that,
    every job is submitted, the card is never committed past its total, and every check runs on the device.
    """
    run = await _run_safety_checks_beside_a_cleared_sampler()
    world = run.world

    context = "safety checks sent as the next sampler is cleared"
    assert world.submitted_jobs == run.job_count, (
        f"{context}: {world.submitted_jobs} of {run.job_count} jobs were submitted. "
        f"checks={_describe_safety_checks(world)} {world.state_dump()}"
    )
    starved = [check for check in world.safety_checks if check.starved]
    assert not starved, (
        f"{context}: {len(starved)} device check(s) landed without room for their "
        f"{_SAFETY_WINDOW_GROWTH_MB:.0f}MB. checks={_describe_safety_checks(world)} {world.state_dump()}"
    )
    on_device = [check for check in world.safety_checks if not check.on_cpu]
    assert len(on_device) == len(world.safety_checks) == run.job_count, (
        f"{context}: {len(on_device)} of {len(world.safety_checks)} checks ran on the device. "
        f"checks={_describe_safety_checks(world)} {world.state_dump()}"
    )
    assert not world.card_overcommits, (
        f"{context}: the card was committed past its total at {world.card_overcommits}. {world.state_dump()}"
    )
    assert not world.structural_queue_wedges, (
        f"{context}: the queue deadlock stood the structural-wedge horizon on tick(s) "
        f"{world.structural_queue_wedges}. {world.state_dump()}"
    )
    _assert_no_lane_sampled_unpriced(world, context=context)


async def test_z_defect_reinjection_an_unbooked_safety_check_finds_the_card_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every check sent at once and nothing booked for it, a check lands on a card with no room.

    The defect is reinjected only at the parent's window, which then opens for every check and books nothing.
    The row asserts a check's growth lands without room and the card is committed past its total.
    """
    monkeypatch.setattr(InferenceScheduler, "safety_check_window", lambda _self, _job_id: SafetyCheckWindow.OPEN)
    run = await _run_safety_checks_beside_a_cleared_sampler()
    world = run.world

    grant_ticks = {tick for tick, _lane, _job_id in world.clearance_grants}
    collisions = [check for check in world.safety_checks if check.started_tick in grant_ticks]
    assert collisions, (
        "precondition: a check must be sent in the pass that clears a sampler; "
        f"checks={_describe_safety_checks(world)} grants={world.clearance_grants} {world.state_dump()}"
    )
    starved = [check for check in collisions if check.starved]
    assert starved and world.card_overcommits, (
        "without the window a check must land without room and over-commit the card; "
        f"overcommits={world.card_overcommits} checks={_describe_safety_checks(world)} {world.state_dump()}"
    )


_MOSS = _ModelClass("moss", "Moss-Image-Base", KNOWN_IMAGE_GENERATION_BASELINE.moss_image, 5200.0)
"""A head whose staging charge, its encoder's support weights, is well above its diffusion weights.

Under the lease its preload is priced at that charge, which misses the room beside an idle Flux copy while a Flux
job's own activation still fits there."""

_RUN_COPY_FOREIGN_MB = 3300.0
"""Device memory a tenant outside the worker holds from the first tick.

Sized so the Moss head's staging charge misses the room beside the idle Flux copy by more than the
post-processing lane and safety return together, while a Flux job's activation still fits beside its copy."""

_RUN_COPY_ENCODE_MB = 300.0
"""The encode working set a staged Flux run job commits, since the run's lane keeps the encoder between jobs."""

_RUN_COPY_TICKS = 60
"""Ticks the row runs after the jobs arrive: both run jobs, the run's end, and the head's load and sample."""


@dataclass
class RunCopyBehindColdHead:
    """The finished world of a cold head queued ahead of a rung-1 run's jobs, with the row's inputs."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    run_jobs: list[ImageGenerateJobPopResponse]
    run_lane_id: int
    started_at: float
    head_declined_by_budget: bool
    """Whether the head's first preload was declined by the budget, the precondition of the row."""

    @property
    def skip_budget_seconds(self) -> float:
        """The affinity skip budget the head was given, the bound on how long the card may idle behind it."""
        return affinity_budget_seconds(self.world.scheduler._state.recent_job_ttl)

    @property
    def run_windows(self) -> list[_JobWindow]:
        """The run jobs' windows, in dispatch order."""
        run_job_ids = {str(job.id_) for job in self.run_jobs}
        return sorted(
            (window for window in self.world.job_windows.values() if window.job_id in run_job_ids),
            key=lambda window: window.dispatched_at,
        )


async def drive_run_copy_behind_cold_head(*, ticks: int = _RUN_COPY_TICKS) -> RunCopyBehindColdHead:
    """Queue a cold Moss head ahead of two Flux jobs of a rung-1 run whose copy idles on the card.

    The shape the incident needs: two lanes, the run's copy idle on one with the run held on the card, a
    different-model head whose deficit only that copy's eviction closes, and the head's affinity skip budget
    already spent by earlier run jobs.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=1,
        queue_depth=4,
        whole_card_enabled=True,
        closed_loop=True,
        clearance_lease=True,
        service_contexts=True,
        safety_off_gpu_allowed=True,
        tick_seconds=_TICK_SECONDS,
        extra_model_classes=(_MOSS,),
        staged_encode_mb_by_model={_FLUX.name: _RUN_COPY_ENCODE_MB},
        foreign_vram_mb_by_tick={1: _RUN_COPY_FOREIGN_MB},
    )
    await world.step()
    scheduler = world.scheduler
    run_lane_id = world.inference_lane_ids()[0]
    world.seed_resident(run_lane_id, _FLUX, in_vram=True)
    scheduler._process_map[run_lane_id].last_process_state = HordeProcessState.WAITING_FOR_JOB
    scheduler._whole_card_ledger.record_grant(
        None,
        model=_FLUX.name,
        forecast=None,
        cooldown_until=0.0,
        now=scheduler._clock(),
        rung=DominanceRung.CANNOT_CO_SAMPLE,
    )
    head = make_job_pop_response(_MOSS.name, width=1024, height=1024, ddim_steps=20)
    run_jobs = [make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4) for _ in range(2)]
    await world.pop(head)
    for run_job in run_jobs:
        await world.pop(run_job)
    scheduler._affinity_skip_state = AffinitySkipState(
        head_job_id=str(head.id_),
        first_skip_time=scheduler._clock(),
        skip_count=_AFFINITY_MAX_SKIPS,
    )
    started_at = world.now
    await world.step()
    admission = scheduler._head_admission.last_preload_admission
    head_declined_by_budget = (
        admission is not None
        and admission.model == _MOSS.name
        and admission.decision is AdmissionDecision.DEFER_BUDGET
    )
    for _ in range(ticks - 1):
        await world.step()
    return RunCopyBehindColdHead(
        world=world,
        head=head,
        run_jobs=run_jobs,
        run_lane_id=run_lane_id,
        started_at=started_at,
        head_declined_by_budget=head_declined_by_budget,
    )


async def test_r_run_jobs_pass_a_cold_head_whose_room_the_runs_copy_holds() -> None:
    """A cold head declined by the preload budget waits while the run's queued jobs sample on the run's copy.

    This row encodes the failure in which a rung-1 run's copy is spared while the run has queued jobs, and a cold head
    of another model whose preload only that copy's eviction could seat was declined. The run's jobs could pass the
    head only within its affinity skip budget, which earlier run jobs had spent, so nothing dispatched and the
    card idled until the anti-starvation bound ended the run.

    Read as one statement: the run's jobs are seated on the copy while the head waits. The run then ends on
    drain, the copy is evicted and the head loads, and no service lane moves for the head during the wait.
    """
    run = await drive_run_copy_behind_cold_head()
    world = run.world
    context = "run copy behind a cold head"
    assert run.head_declined_by_budget, f"precondition: the head's preload must be declined. {world.state_dump()}"

    windows = run.run_windows
    assert len(windows) == len(run.run_jobs), f"{context}: a run job never dispatched. {world.state_dump()}"
    assert all(window.lane_id == run.run_lane_id and not window.loaded_now for window in windows), (
        f"{context}: a run job did not start on the run's copy ({windows}). {world.state_dump()}"
    )
    starts = [window.sample_from for window in windows]
    ends = [window.sample_until for window in windows]
    assert None not in starts and None not in ends, f"{context}: a run job did not finish. {world.state_dump()}"
    sampled_starts = [start for start in starts if start is not None]
    sampled_ends = [end for end in ends if end is not None]
    idle_gaps = [sampled_starts[0] - run.started_at] + [
        later - earlier for earlier, later in zip(sampled_ends, sampled_starts[1:], strict=False)
    ]
    assert max(idle_gaps) <= run.skip_budget_seconds, (
        f"{context}: the card idled {max(idle_gaps):.0f}s with run work pending, past the "
        f"{run.skip_budget_seconds:.0f}s skip budget. {world.state_dump()}"
    )

    found, _device = world.scheduler._whole_card_ledger.holder_for_model(_FLUX.name)
    assert not found, f"{context}: the run did not end once its jobs drained. {world.state_dump()}"
    assert _FLUX.name not in world.card_resident_models(0).values(), (
        f"{context}: the run's copy stayed on the card after the run ended. {world.state_dump()}"
    )
    head_window = world.job_windows.get(str(run.head.id_))
    assert head_window is not None and head_window.sample_from is not None, (
        f"{context}: the head never sampled. {world.state_dump()}"
    )
    assert head_window.dispatched_at >= max(sampled_ends), (
        f"{context}: the head dispatched before the run's jobs drained. {world.state_dump()}"
    )
    assert not world.service_lane_pauses, (
        f"{context}: a service lane was stopped for the head ({world.service_lane_pauses}). {world.state_dump()}"
    )
    assert not world.safety_pause_events, (
        f"{context}: safety was moved off the card for the head ({world.safety_pause_events}). {world.state_dump()}"
    )


async def test_r_defect_reinjection_run_jobs_left_behind_a_cold_head_idle_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the seat for a budget-declined cold head, the run's jobs wait behind it and the card idles."""
    monkeypatch.setattr(InferenceScheduler, "_dominant_run_seat_for_cold_head", lambda _self, _head, _jobs: None)
    run = await drive_run_copy_behind_cold_head()

    assert run.head_declined_by_budget, f"precondition: the head's preload must be declined. {run.world.state_dump()}"
    started_within_budget = [
        window
        for window in run.run_windows
        if window.sample_from is not None and window.sample_from - run.started_at <= run.skip_budget_seconds
    ]
    assert not started_within_budget, (
        f"without the seat no run job may sample within the skip budget. {run.world.state_dump()}"
    )


_BELOW_RECOMMENDED_CARD_TICKS = 40
"""Ticks the row runs after the pop, which is enough for the head's load, whole-card residency and sample."""


def _moss_card_below_recommended_minimum() -> _CardClass:
    """Return a card below the Moss baseline's recommended minimum card whose weight budget holds the core weights."""
    return _CardClass("below_recommended_moss", moss_card_below_recommended_minimum_mb())


@dataclass
class SeatBelowRecommendedCard:
    """The finished world of one Moss job popped on a card below the baseline's recommended minimum card."""

    world: _DispatchWorld
    job: ImageGenerateJobPopResponse

    @property
    def faults(self) -> list[str]:
        """Every fault reason the tracker recorded for the job."""
        assert self.job.id_ is not None
        return [str(fault.ref) for fault in self.world.scheduler._job_tracker.job_faults.get(self.job.id_, [])]


async def drive_seat_below_recommended_card(*, ticks: int = _BELOW_RECOMMENDED_CARD_TICKS) -> SeatBelowRecommendedCard:
    """Pop one Moss job on a card below the recommended minimum card and run it through the per-card preload gate."""
    world = _DispatchWorld(
        card=_moss_card_below_recommended_minimum(),
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        extra_model_classes=(_MOSS,),
        card_max_pixels={0: 4_194_304},
    )
    await world.step()
    job = make_job_pop_response(_MOSS.name, width=1024, height=1024, ddim_steps=20)
    await world.pop(job)
    for _ in range(ticks):
        await world.step()
    return SeatBelowRecommendedCard(world=world, job=job)


async def test_r_a_seat_below_the_recommended_card_dispatches_instead_of_faulting() -> None:
    """A Moss job on a card below the baseline's recommended minimum card loads and samples by its seat.

    The offer advertises the model by its partial-load seat, which the card holds. The preload gate must check the
    popped job by the same seat, because the card is below the recommended minimum card.
    """
    row = await drive_seat_below_recommended_card()
    world = row.world
    context = "seat below the recommended card"
    dominance = world.scheduler.card_dominance(0)
    assert dominance is not None and dominance.seats_mb.get(_MOSS.name) is not None, (
        f"precondition: Moss is on rung 2 with a priced seat. {world.state_dump()}"
    )

    assert row.faults == [], f"{context}: the job was faulted ({row.faults}). {world.state_dump()}"
    window = world.job_windows.get(str(row.job.id_))
    assert window is not None and window.sample_from is not None, (
        f"{context}: the job never sampled. {world.state_dump()}"
    )


async def test_r_defect_reinjection_a_gate_without_the_seat_faults_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the seat the gate checks the recommended minimum card and faults the job before any load."""
    monkeypatch.setattr(InferenceScheduler, "_preload_gate_whole_card_seat", lambda _self, _model, _device: None)
    row = await drive_seat_below_recommended_card()

    assert any("recommended minimum card" in fault for fault in row.faults), (
        f"without the seat the job must fault by the recommended minimum card ({row.faults}). {row.world.state_dump()}"
    )
    assert str(row.job.id_) not in row.world.job_windows, (
        f"without the seat the job must never dispatch. {row.world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Mixed card sizes: a heavy head waits only on a card that can seat it
# --------------------------------------------------------------------------------------------------------

_MIXED_CARD_PIXELS = {0: 4_194_304, 1: 4_194_304}
"""Both cards take any resolution these rows generate, so card size alone separates them."""

_MIXED_CARD_TOTALS = {0: 24576.0, 1: 16275.0}
"""Device totals of a 24 GB card and a 16 GB card as the driver reports them."""

_MIXED_CARD_LONG_SAMPLE_SECONDS = 25.0
"""How long the large card's running job samples before the large card can take the heavy head."""

_MIXED_CARD_TICK_CEILING = 8
"""Ticks the heavy head may take to reach sampling once the large card's running job has finished.

A preload is sent, reported and staged over a few ticks before the head dispatches. A head held for a
residency on the other card does not clear at all, so it fails this bound."""

_MIXED_CARD_TICKS = 120
"""Ticks each row runs: the long job, the head's load and sample on the large card, and the small card's queue."""

_FLUX_STORE_MB = {
    FootprintStage.RESIDENT: 16520.0,
    FootprintStage.SAMPLE: 18120.0,
    FootprintStage.SAMPLE_ACTIVATION: 1842.0,
}
"""Flux figures as a 24 GB card learns them, with the text encoder resident beside the weights.

ComfyUI keeps the encoder on a card with room for it, so these figures include it. Priced on the 16 GB card
they exceed the achievable ceiling, although that card runs Flux with the encoder offloaded. The figures are
keyed to the large card, where they were measured, so the 16 GB card prices Flux from the seed."""


def _large_card_flux_store() -> LearnedFootprintStore:
    """Return a store holding the large card's Flux figures under the keys a 1024px job prices from."""
    store = LearnedFootprintStore()
    baseline = KNOWN_IMAGE_GENERATION_BASELINE.flux_1.value
    large_card_gb = card_total_gb(max(_MIXED_CARD_TOTALS.values()))
    assert large_card_gb is not None
    keys = [
        (
            FootprintKey(
                model_baseline=baseline,
                resolution_bucket=None,
                platform=sys.platform,
                card_total_gb=large_card_gb,
                stage=FootprintStage.RESIDENT,
                checkpoint=_FLUX.name,
            ),
            _FLUX_STORE_MB[FootprintStage.RESIDENT],
        ),
    ]
    for stage in (FootprintStage.SAMPLE, FootprintStage.SAMPLE_ACTIVATION):
        pooled = FootprintKey(
            model_baseline=baseline,
            resolution_bucket=ResolutionBucket.LE_1024,
            platform=sys.platform,
            card_total_gb=large_card_gb,
            stage=stage,
        )
        keys.append((pooled, _FLUX_STORE_MB[stage]))
        keys.append((pooled.for_job_class(batch=1, hires_fix=False), _FLUX_STORE_MB[stage]))
    for key, figure_mb in keys:
        for _ in range(_MIN_OBSERVATIONS_FOR_MEASURED * 4):
            store.observe_peak(key, figure_mb)
    return store


@dataclass
class MixedCardRow:
    """The finished world after a heavy head arrives on a host with a large card and a small card."""

    world: _DispatchWorld
    head_model: _ModelClass
    long_job: ImageGenerateJobPopResponse
    head: ImageGenerateJobPopResponse
    small_jobs: list[ImageGenerateJobPopResponse]


async def drive_heavy_head_on_mixed_cards(
    *,
    head_model: _ModelClass,
    small_card_busy: bool,
    footprint_store: LearnedFootprintStore | None,
    follow_on_heads: bool = False,
    ticks: int = _MIXED_CARD_TICKS,
    learned_footprints: bool = False,
    card_max_pixels: dict[int, int] | None = None,
) -> MixedCardRow:
    """Queue a heavy head while the large card runs a long job, then run the row out.

    The small card holds an SD 1.5 lane and the post-processing lane, and safety sits on the large card. With
    ``small_card_busy`` the small card runs a job of its own when the head arrives and has a spare lane, so the
    head can be pre-staged there. Without it the small card is idle and holds only the resident SD 1.5 model.
    ``footprint_store`` is the parent's learned store at startup, and None prices the head from the static seeds.
    ``ticks`` is how many steps the row runs once the queue is filled. With ``follow_on_heads`` another job for
    the head's model is popped whenever none is queued, so the model always has work waiting. With
    ``learned_footprints`` the children's memory reports feed ``footprint_store`` as the row runs.
    ``card_max_pixels`` replaces each card's resolution limit, which is ``_MIXED_CARD_PIXELS`` when None.
    """
    long_job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
    head = make_job_pop_response(head_model.name, width=1024, height=1024, ddim_steps=4)
    small_jobs = [make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20) for _ in range(3)]
    sample_seconds = {str(long_job.id_): _MIXED_CARD_LONG_SAMPLE_SECONDS}
    if small_card_busy:
        sample_seconds[str(small_jobs[0].id_)] = 8.0
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=4 if small_card_busy else 2,
        max_threads=1,
        queue_depth=5,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS if card_max_pixels is None else card_max_pixels,
        card_total_mb=_MIXED_CARD_TOTALS,
        service_contexts=True,
        safety_card_index=0,
        post_process_card_index=1,
        sample_seconds_by_job=sample_seconds,
        footprint_store=footprint_store,
        learned_footprints=learned_footprints,
        extra_model_classes=() if head_model in _MODEL_CLASSES else (head_model,),
    )
    assert world.card_of_lane(0) == 0 and world.card_of_lane(1) == 1, "precondition: one lane per card first"
    world.seed_resident(0, _SDXL, in_vram=True)
    world.seed_resident(1, _SD15, in_vram=True)
    await world.pop(long_job)
    if small_card_busy:
        await world.pop(small_jobs[0])
    for _ in range(2):
        await world.step()
    await world.pop(head)
    for job in small_jobs[1 if small_card_busy else 0 :]:
        await world.pop(job)
    for _ in range(ticks):
        if follow_on_heads:
            in_progress = world._job_tracker.jobs_in_progress
            queued_heads = [
                job
                for job in world._job_tracker.jobs_pending_inference
                if job.model == head_model.name and job not in in_progress
            ]
            if not queued_heads:
                await world.pop(make_job_pop_response(head_model.name, width=1024, height=1024, ddim_steps=4))
        await world.step()
    return MixedCardRow(world=world, head_model=head_model, long_job=long_job, head=head, small_jobs=small_jobs)


def _assert_heavy_head_served_on_the_large_card(row: MixedCardRow, *, context: str) -> None:
    """The head samples on the large card soon after it frees, and the small card serves its own queue."""
    world = row.world
    assert not world.structural_queue_wedges, (
        f"{context}: the queue-deadlock detector reported a wedge past the horizon on tick(s) "
        f"{world.structural_queue_wedges[:6]}, which makes save-our-ship rebuild the pools and drop the queue. "
        f"{world.state_dump()}"
    )
    long_window = world.job_windows.get(str(row.long_job.id_))
    assert long_window is not None and long_window.sample_until is not None, (
        f"{context}: precondition: the large card's long job must finish. {world.state_dump()}"
    )
    run_started_at = world.now - world.tick * world.tick_seconds
    large_card_free_tick = int((long_window.sample_until - run_started_at) / world.tick_seconds)
    head_label = row.head_model.label
    dispatch_tick = world.dispatch_tick(row.head)
    assert dispatch_tick is not None, (
        f"{context}: the {head_label} head never sampled, though the large card was free from about tick "
        f"{large_card_free_tick} and is the only card whose ceiling covers it. {world.state_dump()}"
    )
    head_lanes = [lane for model, lane in world.dispatch_lanes if model == row.head_model.name]
    assert head_lanes and all(world._card_of(lane) == 0 for lane in head_lanes), (
        f"{context}: the {head_label} head was dispatched to lane(s) {head_lanes}, not on the large card. "
        f"{world.state_dump()}"
    )
    assert dispatch_tick <= large_card_free_tick + _MIXED_CARD_TICK_CEILING, (
        f"{context}: the {head_label} head reached sampling on tick {dispatch_tick}, more than "
        f"{_MIXED_CARD_TICK_CEILING} ticks after the large card freed. {world.state_dump()}"
    )
    unserved = [str(job.id_)[:8] for job in row.small_jobs if world.dispatch_tick(job) is None]
    assert not unserved, (
        f"{context}: SD 1.5 job(s) {unserved} never ran, though the small card holds SD 1.5 and has room for it. "
        f"{world.state_dump()}"
    )
    assert_never_idle_with_fitting_work(world, context=context)


async def test_mixed_cards_a_residency_on_a_card_that_cannot_seat_the_model_does_not_hold_its_head() -> None:
    """A Flux head with a residency on the small card samples on the large card once that card frees.

    A Flux head that arrives while the large card is busy is priced against the idle small card and gets a
    whole-card residency there. Flux then loads on the large card when it frees. The dispatch gate checks the
    residency on the card the head samples on, so the small card's residency does not hold the head, and the
    small card keeps serving SD 1.5.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX, small_card_busy=False, footprint_store=_large_card_flux_store()
    )

    _assert_heavy_head_served_on_the_large_card(row, context="residency on an unseatable card")


async def test_mixed_cards_a_residency_on_the_heads_own_card_holds_it_until_convergence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Flux residency on the large card holds a Flux head resident there until that card converges.

    The dispatch gate checks the residency on the card the head would sample on. A residency for the same model on
    the small card does not hold the head. A residency on the head's card holds it until the teardown reaches sole
    residency.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX, small_card_busy=False, footprint_store=_large_card_flux_store(), ticks=0
    )
    scheduler = row.world.scheduler
    ledger = scheduler._whole_card_ledger
    for _device_index, state in ledger.held():
        state.model = None
    monkeypatch.setattr(
        scheduler,
        "_whole_card_teardown_exhausted",
        lambda _forecast, device_index=None: False,
    )
    large_card_lane = scheduler._process_map[0]
    assert large_card_lane.device_index == 0, "precondition: process 0 is the large card's lane"

    ledger.state_for(1).model = _FLUX.name
    assert not scheduler._prestaged_whole_card_not_ready(row.head, large_card_lane), (
        "a Flux residency on the small card held a head resident on the large card, a card it does not tear down"
    )

    ledger.state_for(0).model = _FLUX.name
    assert scheduler._prestaged_whole_card_not_ready(row.head, large_card_lane), (
        "a Flux residency on the large card did not hold the head resident there before that card converged"
    )


@dataclass
class SeatCheckRow:
    """The finished world after a head whose preload price exceeds the small card's ceiling waits on mixed cards."""

    world: _DispatchWorld
    long_job: ImageGenerateJobPopResponse
    head: ImageGenerateJobPopResponse
    small_jobs: list[ImageGenerateJobPopResponse]
    unseatable_at_queue: frozenset[int]
    """The head's unseatable slots in the snapshot taken as it was queued."""
    small_card_reserved_ticks: list[int]
    """Ticks on which the small card held a whole-card residency for the head's model."""
    small_card_head_load_ticks: list[int]
    """Ticks on which the small card's lane held or was loading the head's model."""


async def drive_krea2_head_beside_a_busy_large_card() -> SeatCheckRow:
    """Queue a Krea2 head and SD 1.5 jobs while the large card's only lane runs a long SDXL job.

    Each card has one lane. The small card is idle and holds SD 1.5. Krea2's static price fits the large card's
    ceiling and exceeds the small card's, and the store holds no Krea2 reading for either card, so both cards
    price it from the seed.
    """
    long_job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
    head = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=4)
    small_jobs = [make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20) for _ in range(3)]
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=1,
        queue_depth=5,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS,
        card_total_mb=_MIXED_CARD_TOTALS,
        service_contexts=True,
        safety_card_index=0,
        post_process_card_index=1,
        sample_seconds_by_job={str(long_job.id_): _MIXED_CARD_LONG_SAMPLE_SECONDS},
        extra_model_classes=(_KREA2,),
    )
    assert world.card_of_lane(0) == 0 and world.card_of_lane(1) == 1, "precondition: one lane per card"
    world.seed_resident(0, _SDXL, in_vram=True)
    world.seed_resident(1, _SD15, in_vram=True)
    await world.pop(long_job)
    for _ in range(2):
        await world.step()
    await world.pop(head)
    for job in small_jobs:
        await world.pop(job)
    unseatable_at_queue = world.scheduler.snapshot().queue.jobs[str(head.id_)].unseatable_process_ids
    small_card_lane = world._process_map[1]
    reserved_ticks: list[int] = []
    load_ticks: list[int] = []
    for _ in range(_MIXED_CARD_TICKS):
        await world.step()
        if any(
            device_index == 1 and state.model == _KREA2.name
            for device_index, state in world.scheduler._whole_card_ledger.held()
        ):
            reserved_ticks.append(world.tick)
        map_entry = world.scheduler._horde_model_map.root.get(_KREA2.name)
        if small_card_lane.loaded_horde_model_name == _KREA2.name or (
            map_entry is not None and map_entry.process_id == small_card_lane.process_id
        ):
            load_ticks.append(world.tick)
    return SeatCheckRow(
        world=world,
        long_job=long_job,
        head=head,
        small_jobs=small_jobs,
        unseatable_at_queue=unseatable_at_queue,
        small_card_reserved_ticks=reserved_ticks,
        small_card_head_load_ticks=load_ticks,
    )


async def test_mixed_cards_a_head_the_small_card_cannot_seat_waits_for_the_large_card() -> None:
    """A Krea2 head the small card cannot seat waits for the large card, and the small card serves its queue.

    The large card's only lane is busy, so the small card's idle lane is the only free slot. Its ceiling is below
    the head's preload price, so the arbiter would deny the head there on every pass, and the whole-card demand
    would reserve the small card for a model it cannot run. The preload target skips the small card because the
    large card can seat the head. The head then samples on the large card once its long job ends, and the SD 1.5
    jobs queued behind the head run on the small card in the meantime.
    """
    row = await drive_krea2_head_beside_a_busy_large_card()
    world = row.world
    context = "Krea2 head the small card cannot seat, large card busy"

    assert row.unseatable_at_queue == frozenset({1}), (
        f"{context}: precondition: the snapshot must mark only the small card's lane unable to seat the head, "
        f"not {sorted(row.unseatable_at_queue)}. {world.state_dump()}"
    )
    assert not row.small_card_reserved_ticks, (
        f"{context}: the small card held a whole-card residency for Krea2 on tick(s) "
        f"{row.small_card_reserved_ticks[:6]}, though its ceiling cannot seat Krea2. {world.state_dump()}"
    )
    assert not row.small_card_head_load_ticks, (
        f"{context}: the small card's lane held or loaded Krea2 on tick(s) {row.small_card_head_load_ticks[:6]}. "
        f"{world.state_dump()}"
    )
    assert not world.structural_queue_wedges, (
        f"{context}: the queue-deadlock detector reported a wedge past the horizon on tick(s) "
        f"{world.structural_queue_wedges[:6]}, which makes save-our-ship soft-reset the pools. {world.state_dump()}"
    )
    long_window = world.job_windows.get(str(row.long_job.id_))
    assert long_window is not None and long_window.sample_until is not None, (
        f"{context}: precondition: the large card's long job must finish. {world.state_dump()}"
    )
    run_started_at = world.now - world.tick * world.tick_seconds
    large_card_free_tick = int((long_window.sample_until - run_started_at) / world.tick_seconds)
    dispatch_tick = world.dispatch_tick(row.head)
    assert dispatch_tick is not None, (
        f"{context}: the Krea2 head never sampled, though the large card was free from about tick "
        f"{large_card_free_tick}. {world.state_dump()}"
    )
    head_lanes = [lane for model, lane in world.dispatch_lanes if model == _KREA2.name]
    assert head_lanes and all(world._card_of(lane) == 0 for lane in head_lanes), (
        f"{context}: the Krea2 head was dispatched to lane(s) {head_lanes}, not on the large card. "
        f"{world.state_dump()}"
    )
    assert dispatch_tick <= large_card_free_tick + _MIXED_CARD_TICK_CEILING, (
        f"{context}: the Krea2 head reached sampling on tick {dispatch_tick}, more than "
        f"{_MIXED_CARD_TICK_CEILING} ticks after the large card freed on tick {large_card_free_tick}. "
        f"{world.state_dump()}"
    )
    late = [
        str(job.id_)[:8]
        for job in row.small_jobs
        if (tick := world.dispatch_tick(job)) is None or tick >= large_card_free_tick
    ]
    assert not late, (
        f"{context}: SD 1.5 job(s) {late} did not run on the small card before the large card freed on tick "
        f"{large_card_free_tick}, though the small card holds SD 1.5 and the head cannot use it. "
        f"{world.state_dump()}"
    )


_NO_SEAT_FOREIGN_FLOOR_MB = 4000.0
"""Device memory another program holds on each card of the no-seat row.

It lowers each 16 GB card's achievable ceiling below Krea2's weights, so the arbiter offers no measured attempt and
its ceiling DENY is terminal."""

_NO_SEAT_ROW_TICKS = 40
"""Ticks the no-seat row runs once the head is queued."""


@dataclass
class NoSeatRow:
    """The finished world after a Krea2 head that neither card can seat is queued on two equal cards."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    small_job: ImageGenerateJobPopResponse
    unseatable_at_queue: frozenset[int]
    skipped_at_queue: frozenset[int]

    @property
    def head_faults(self) -> list[str]:
        """The head's recorded faults."""
        return [str(fault.ref) for fault in self.world.scheduler._job_tracker.job_faults.get(self.head.id_, [])]


async def drive_krea2_head_neither_card_can_seat() -> NoSeatRow:
    """Queue a Krea2 head and an SD 1.5 job on two 16 GB cards whose foreign floors put Krea2 above both ceilings.

    Whole-card residency is off, so the preload budget step reaches the arbiter's verdict directly.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=3,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS,
        card_total_mb={0: _MIXED_CARD_TOTALS[1], 1: _MIXED_CARD_TOTALS[1]},
        foreign_vram_mb_by_card={0: {1: _NO_SEAT_FOREIGN_FLOOR_MB}, 1: {1: _NO_SEAT_FOREIGN_FLOOR_MB}},
        lane_reports_carry_context=True,
        extra_model_classes=(_KREA2,),
    )
    world.scheduler._foreign_floor_clock = lambda: world.now
    for _ in range(_FOREIGN_FLOOR_WARMUP_TICKS):
        await world.step()
    head = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=4)
    small_job = make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20)
    await world.pop(head)
    await world.pop(small_job)
    snapshot = world.scheduler.snapshot()
    job = snapshot.queue.jobs[str(head.id_)]
    skipped = preload_mod.slots_unable_to_seat(snapshot, job)
    for _ in range(_NO_SEAT_ROW_TICKS):
        await world.step()
    return NoSeatRow(
        world=world,
        head=head,
        small_job=small_job,
        unseatable_at_queue=job.unseatable_process_ids,
        skipped_at_queue=skipped,
    )


async def test_mixed_cards_a_head_neither_card_can_seat_is_faulted_as_unroutable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Krea2 head that neither card can seat is faulted as unroutable, as it is without the seat check.

    Both cards' ceilings are below the head's price, so the seat check does not skip either card. The preload
    budget step then faults the head with a ceiling hold, and the SD 1.5 job behind it runs.
    The same row with the seat check removed ends the same way.
    """
    row = await drive_krea2_head_neither_card_can_seat()
    world = row.world
    context = "Krea2 head neither card can seat"

    lanes = frozenset(world.inference_lane_ids())
    assert row.unseatable_at_queue == lanes, (
        f"{context}: precondition: every lane must be unable to seat the head, not only "
        f"{sorted(row.unseatable_at_queue)}. {world.state_dump()}"
    )
    assert row.skipped_at_queue == frozenset(), (
        f"{context}: the seat check skipped lane(s) {sorted(row.skipped_at_queue)} though neither card can seat "
        f"the head. {world.state_dump()}"
    )
    assert any("unroutable head (ceiling hold)" in fault for fault in row.head_faults), (
        f"{context}: the head was not faulted as unroutable ({row.head_faults}). {world.state_dump()}"
    )
    assert world.dispatch_tick(row.head) is None, f"{context}: the head sampled. {world.state_dump()}"
    small_tick = world.dispatch_tick(row.small_job)
    assert small_tick is not None, f"{context}: the SD 1.5 job never ran. {world.state_dump()}"

    monkeypatch.setattr(preload_mod, "slots_unable_to_seat", lambda _snapshot, _job: frozenset())
    unchecked = await drive_krea2_head_neither_card_can_seat()
    assert unchecked.head_faults == row.head_faults, (
        f"{context}: without the seat check the head's faults are {unchecked.head_faults}, not {row.head_faults}. "
        f"{unchecked.world.state_dump()}"
    )
    assert unchecked.world.dispatch_tick(unchecked.small_job) == small_tick, (
        f"{context}: without the seat check the SD 1.5 job ran on tick "
        f"{unchecked.world.dispatch_tick(unchecked.small_job)}, not {small_tick}. {unchecked.world.state_dump()}"
    )


_EQUAL_CARD_TICKS = 60
"""Ticks the equal-card row runs once the queue is filled: the head's measured attempt and the SD 1.5 queue."""


@dataclass
class EqualCardRow:
    """The finished world after a Krea2 head is queued on two equal 16 GB cards while one card runs a long job."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    small_jobs: list[ImageGenerateJobPopResponse]
    unseatable_at_queue: frozenset[int]
    unseatable_when_free_at_queue: frozenset[int]
    skipped_at_queue: frozenset[int]


async def drive_krea2_head_on_equal_cards_beside_a_busy_card() -> EqualCardRow:
    """Queue a Krea2 head and SD 1.5 jobs on two 16 GB cards, one lane each, while card 0 runs a long SDXL job.

    Both cards are eligible for Krea2. Card 0's running job gives Krea2 the sampler-only price there, which fits the
    ceiling, while the idle card 1 prices the whole job above it. Once card 0's job ends its price matches card 1's.
    """
    long_job = make_job_pop_response(_SDXL.name, width=1024, height=1024, ddim_steps=30)
    head = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=4)
    small_jobs = [make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20) for _ in range(3)]
    small_card_total_mb = _MIXED_CARD_TOTALS[1]
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=5,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS,
        card_total_mb={0: small_card_total_mb, 1: small_card_total_mb},
        sample_seconds_by_job={str(long_job.id_): _MIXED_CARD_LONG_SAMPLE_SECONDS},
        extra_model_classes=(_KREA2,),
    )
    assert world.card_of_lane(0) == 0 and world.card_of_lane(1) == 1, "precondition: one lane per card"
    world.seed_resident(0, _SDXL, in_vram=True)
    world.seed_resident(1, _SD15, in_vram=True)
    await world.pop(long_job)
    for _ in range(2):
        await world.step()
    await world.pop(head)
    for job in small_jobs:
        await world.pop(job)
    snapshot = world.scheduler.snapshot()
    job = snapshot.queue.jobs[str(head.id_)]
    skipped = preload_mod.slots_unable_to_seat(snapshot, job)
    for _ in range(_EQUAL_CARD_TICKS):
        await world.step()
    return EqualCardRow(
        world=world,
        head=head,
        small_jobs=small_jobs,
        unseatable_at_queue=job.unseatable_process_ids,
        unseatable_when_free_at_queue=job.unseatable_when_free_process_ids,
        skipped_at_queue=skipped,
    )


async def test_equal_cards_a_card_that_seats_the_head_only_while_busy_does_not_divert_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Krea2 head is not kept off the idle card for a card that can seat it only while that card is busy.

    The busy card prices Krea2 sampler-only beside its running job, which fits its ceiling, but its price rises
    above the ceiling once the job ends. The seat check reads the other card at that once-free price, so it does
    not skip the idle card, and the head takes the same path and timing as with the seat check removed.
    """
    row = await drive_krea2_head_on_equal_cards_beside_a_busy_card()
    world = row.world
    context = "Krea2 head on equal cards, one busy"

    assert row.unseatable_at_queue == frozenset({1}), (
        f"{context}: precondition: at the verdict's price only the idle card's lane must be unable to seat the head, "
        f"not {sorted(row.unseatable_at_queue)}. {world.state_dump()}"
    )
    assert row.unseatable_when_free_at_queue == frozenset({0, 1}), (
        f"{context}: precondition: once free, neither card can seat the head, but the snapshot lists only "
        f"{sorted(row.unseatable_when_free_at_queue)}. {world.state_dump()}"
    )
    assert row.skipped_at_queue == frozenset(), (
        f"{context}: the seat check skipped lane(s) {sorted(row.skipped_at_queue)} for a card that can seat the head "
        f"only while busy. {world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(row.head)
    assert dispatch_tick is not None, f"{context}: the Krea2 head never sampled. {world.state_dump()}"

    monkeypatch.setattr(preload_mod, "slots_unable_to_seat", lambda _snapshot, _job: frozenset())
    unchecked = await drive_krea2_head_on_equal_cards_beside_a_busy_card()
    checked_path = (dispatch_tick, world.dispatch_lanes, [world.dispatch_tick(job) for job in row.small_jobs])
    unchecked_path = (
        unchecked.world.dispatch_tick(unchecked.head),
        unchecked.world.dispatch_lanes,
        [unchecked.world.dispatch_tick(job) for job in unchecked.small_jobs],
    )
    assert checked_path == unchecked_path, (
        f"{context}: with the seat check the head tick, dispatch lanes and SD 1.5 ticks are {checked_path}, and "
        f"without it {unchecked_path}. {world.state_dump()}"
    )


_MIXED_CARD_STREAM_TICKS = 260
"""Ticks the follow-on row runs: past the establish grace and the cooldown after it, with room to regrow."""


async def test_mixed_cards_a_residency_whose_model_runs_on_the_other_card_is_released_while_its_model_has_work() -> (
    None
):
    """The small card's Flux residency ends while Flux keeps arriving and runs on the large card.

    Nothing on the small card holds Flux, and every Flux job dispatches to the copy on the large card. A steady
    supply of Flux jobs keeps the model active. If pending work alone kept the residency, the small card would stay
    torn down with its lanes paused for as long as Flux jobs arrive.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX,
        small_card_busy=False,
        footprint_store=_large_card_flux_store(),
        follow_on_heads=True,
        ticks=_MIXED_CARD_STREAM_TICKS,
    )
    world = row.world

    assert world.dispatch_tick(row.head) is not None, (
        f"precondition: the Flux head must sample on the large card. {world.state_dump()}"
    )
    flux_lanes = {lane for model, lane in world.dispatch_lanes if model == _FLUX.name}
    assert flux_lanes and all(world._card_of(lane) == 0 for lane in flux_lanes), (
        f"precondition: every Flux job must sample on the large card, not lane(s) {sorted(flux_lanes)}. "
        f"{world.state_dump()}"
    )
    assert not world.scheduler._whole_card_ledger.holds_model_on_card(_FLUX.name, 1), (
        f"the small card still holds a Flux residency after {_MIXED_CARD_STREAM_TICKS} ticks, past the establish "
        f"grace, with no Flux holder or loading pre-stage on that card. {world.state_dump()}"
    )
    unserved = [str(job.id_)[:8] for job in row.small_jobs if world.dispatch_tick(job) is None]
    assert not unserved, f"SD 1.5 job(s) {unserved} never ran on the small card. {world.state_dump()}"


async def test_mixed_cards_a_residency_past_the_maximum_hold_is_not_retained_by_its_cooldown() -> None:
    """A residency held past the maximum hold lets go once its work has drained, though its cooldown still stands.

    A multi-card host skips the pop claim, and the maximum hold still caps retention there. Without the cap a
    residency kept through short lulls in a steady stream would keep its card torn down for as long as the
    stream lasts.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX, small_card_busy=False, footprint_store=_large_card_flux_store()
    )
    world = row.world
    scheduler = world.scheduler
    assert not world._job_tracker.jobs_pending_inference and not world._job_tracker.jobs_in_progress, (
        f"precondition: every job must have finished. {world.state_dump()}"
    )
    max_hold_seconds = scheduler._whole_card_max_hold_seconds()
    assert max_hold_seconds > 0.0, "precondition: the configured maximum hold is positive"
    ledger = scheduler._whole_card_ledger
    for device_index, _state in ledger.held():
        ledger.state_for(device_index).model = None
    now = scheduler._clock()
    ledger.record_grant(
        0,
        model=_FLUX.name,
        forecast=None,
        cooldown_until=now + 10 * max_hold_seconds,
        now=now - 2 * max_hold_seconds,
    )
    assert ledger.holds_model_on_card(_FLUX.name, 0), "precondition: card 0 holds the Flux residency"

    scheduler._restore_siblings_after_whole_card()

    assert not ledger.holds_model_on_card(_FLUX.name, 0), (
        f"card 0 kept a Flux residency established {2 * max_hold_seconds:.0f}s ago, past the "
        f"{max_hold_seconds:.0f}s maximum hold, with no Flux work left, because its cooldown still stood. "
        f"{world.state_dump()}"
    )


_SMALL_CARD_RESOLUTION_LIMIT_PIXELS = {0: 4_194_304, 1: 512 * 512}
"""The large card takes any resolution these rows generate, and the small card takes the 512px SD 1.5 jobs only."""


async def test_mixed_cards_the_small_card_runs_its_queue_while_a_head_above_its_resolution_limit_waits() -> None:
    """The small card runs its SD 1.5 jobs while a 1024px Flux head waits for the large card to free.

    The head's resolution is above the small card's limit, so dispatch does not place it there and head protection
    does not keep room on that card for it. The small card's queue runs before the large card's long job ends, and
    the head is not staged on the small card.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX,
        small_card_busy=True,
        footprint_store=None,
        card_max_pixels=_SMALL_CARD_RESOLUTION_LIMIT_PIXELS,
    )
    world = row.world

    eligible_cards = world.scheduler._card_eligibility(row.head).eligible_card_indices
    assert set(eligible_cards) == {0}, (
        f"precondition: only the large card may serve the 1024px Flux head, not card(s) {sorted(eligible_cards)}. "
        f"{world.state_dump()}"
    )
    staged_on_small_card = [
        (tick, lane)
        for tick, lane, model in world.preloads_commanded
        if model == _FLUX.name and world._card_of(lane) == 1
    ]
    assert not staged_on_small_card, (
        f"Flux was preloaded onto small-card lane(s) {staged_on_small_card}, a card whose resolution limit the "
        f"head exceeds. {world.state_dump()}"
    )
    long_window = world.job_windows.get(str(row.long_job.id_))
    assert long_window is not None and long_window.sample_until is not None, (
        f"precondition: the large card's long job must finish. {world.state_dump()}"
    )
    run_started_at = world.now - world.tick * world.tick_seconds
    large_card_free_tick = int((long_window.sample_until - run_started_at) / world.tick_seconds)
    late = {
        str(job.id_)[:8]: world.dispatch_tick(job)
        for job in row.small_jobs
        if world.dispatch_tick(job) is None or world.dispatch_tick(job) >= large_card_free_tick
    }
    assert not late, (
        f"SD 1.5 job(s) {late} did not start on the small card before the large card freed on tick "
        f"{large_card_free_tick}, so the small card held its queue for a head it cannot take. {world.state_dump()}"
    )
    _assert_heavy_head_served_on_the_large_card(row, context="head above the small card's resolution limit")


async def test_mixed_cards_a_head_staged_onto_an_unmeasured_card_still_reaches_the_card_that_frees() -> None:
    """A Flux head reaches sampling promptly on whichever card frees first, and the small card records a figure.

    The store holds only the large card's Flux figures, which include the resident text encoder and exceed the
    small card's ceiling. Learned figures are keyed by card size, so the small card prices Flux from the seed and
    may serve it with the encoder offloaded. A Flux job that samples there feeds a figure keyed to the small card.
    The seed misses the small card's free room by less than the measured-attempt band, so the bound allows the
    card's measured-load probe delay before the one real load.
    """
    row = await drive_heavy_head_on_mixed_cards(
        head_model=_FLUX, small_card_busy=True, footprint_store=_large_card_flux_store(), learned_footprints=True
    )
    world = row.world
    context = "head staged onto an unmeasured card"

    assert not world.structural_queue_wedges, (
        f"{context}: the queue-deadlock detector reported a wedge past the horizon on tick(s) "
        f"{world.structural_queue_wedges[:6]}, which makes save-our-ship rebuild the pools and drop the queue. "
        f"{world.state_dump()}"
    )
    run_started_at = world.now - world.tick * world.tick_seconds
    card_free_ticks: list[int] = []
    for job in (row.long_job, row.small_jobs[0]):
        window = world.job_windows.get(str(job.id_))
        assert window is not None and window.sample_until is not None, (
            f"{context}: precondition: each card's running job must finish. {world.state_dump()}"
        )
        card_free_ticks.append(int((window.sample_until - run_started_at) / world.tick_seconds))
    first_free_tick = min(card_free_ticks)
    dispatch_tick = world.dispatch_tick(row.head)
    assert dispatch_tick is not None, (
        f"{context}: the Flux head never sampled, though a card was free from about tick {first_free_tick}. "
        f"{world.state_dump()}"
    )
    probe_ticks = math.ceil(
        world.scheduler.snapshot().config_for(1).measured_load_probe_seconds / world.tick_seconds,
    )
    bound_ticks = probe_ticks + _MIXED_CARD_TICK_CEILING
    assert dispatch_tick <= first_free_tick + bound_ticks, (
        f"{context}: the Flux head reached sampling on tick {dispatch_tick}, more than {bound_ticks} ticks (the "
        f"{probe_ticks}-tick probe delay and {_MIXED_CARD_TICK_CEILING} more) after the first card freed on tick "
        f"{first_free_tick}. {world.state_dump()}"
    )
    unserved = [str(job.id_)[:8] for job in row.small_jobs if world.dispatch_tick(job) is None]
    assert not unserved, (
        f"{context}: SD 1.5 job(s) {unserved} never ran, though the small card holds SD 1.5 and has room for it. "
        f"{world.state_dump()}"
    )
    assert_never_idle_with_fitting_work(world, context=context)

    head_lanes = [lane for model, lane in world.dispatch_lanes if model == _FLUX.name]
    if any(world._card_of(lane) == 1 for lane in head_lanes):
        small_card_gb = card_total_gb(_MIXED_CARD_TOTALS[1])
        assert small_card_gb is not None
        small_card_key = sampling_footprint_key(
            row.head, str(_FLUX.baseline), stage=FootprintStage.SAMPLE, card_total_gb=small_card_gb
        )
        assert small_card_key is not None
        assert (
            world.footprint_store.has_measurement(small_card_key)
            or world.footprint_store.observation_count(small_card_key) > 0
        ), (
            f"{context}: Flux sampled on the small card, but the store does not hold a {small_card_gb} GB Flux "
            f"sampling figure. {world.state_dump()}"
        )


_SMALL_CARD_FOREIGN_FLOOR_MB = 1400.0
"""Device memory another program holds on the small card, such as a display.

It lowers the small card's achievable ceiling below the Flux seed's whole need, by less than the ceiling-attempt
allowance."""

_FOREIGN_FLOOR_WARMUP_TICKS = math.ceil(FOREIGN_FLOOR_WINDOW_SECONDS) + 2
"""Ticks of one second the row idles before the head arrives, so the parent has a sustained foreign floor."""

_CEILING_DENY_ROW_TICKS = 90
"""Ticks the row runs once the queue is filled: the head and every sibling load and sample on an idle card."""

_CEILING_DENY_SIBLINGS = (_SD15, _SDXL, _SD15, _SDXL)
"""Cold siblings queued behind the head. No lane holds their models, so each needs a preload."""


@dataclass
class CeilingDenyRow:
    """The finished world after a Flux head held in RAM on the small card meets that card's ceiling DENY."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    siblings: list[ImageGenerateJobPopResponse]
    queued_tick: int


def _head_dispatch_denials(world: _DispatchWorld, head: ImageGenerateJobPopResponse) -> list[dict[str, object]]:
    """The dispatch-gate decisions that refused ``head`` on the small card for its achievable ceiling.

    A hold records a DEFER with the ceiling DENY as its reason. A reroute records only its release, which holds the
    same verdict terms, and the gate reroutes on a DENY alone.
    """
    return [
        record.inputs
        for record in world.decision_records
        if record.decision_kind is DecisionKind.INFERENCE_DISPATCH
        and record.subject == str(head.id_)
        and record.inputs.get("device_index") == 1
        and (
            (record.verdict is DecisionVerdict.DEFER and "achievable ceiling" in record.reason)
            or (record.verdict is DecisionVerdict.NO_OP and record.reason == "dispatch_rerouted")
        )
    ]


async def drive_flux_head_ram_staged_on_a_small_card_under_a_foreign_floor() -> CeilingDenyRow:
    """Hold Flux by name in RAM on the small card's only lane, then queue a Flux head and cold siblings.

    The large card is idle with two empty lanes. The small card's foreign floor puts the Flux seed's whole need
    above its achievable ceiling, and the large card can seat Flux, so the arbiter refuses the ceiling attempt
    on the small card. A whole-card residency on the small card holds Flux there, as the whole-card pre-stage
    leaves it.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=3,
        max_threads=1,
        queue_depth=len(_CEILING_DENY_SIBLINGS) + 1,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS,
        card_total_mb=_MIXED_CARD_TOTALS,
        foreign_vram_mb_by_card={1: {1: _SMALL_CARD_FOREIGN_FLOOR_MB}},
        lane_reports_carry_context=True,
    )
    assert [world.card_of_lane(lane) for lane in world.inference_lane_ids()] == [0, 1, 0], (
        "precondition: the small card has one lane and the large card two"
    )
    world.scheduler._foreign_floor_clock = lambda: world.now
    for _ in range(_FOREIGN_FLOOR_WARMUP_TICKS):
        await world.step()
    world.seed_resident(1, _FLUX, in_vram=False)
    now = world.scheduler._clock()
    world.scheduler._whole_card_ledger.record_grant(
        1,
        model=_FLUX.name,
        forecast=None,
        cooldown_until=now + world.scheduler._whole_card_max_hold_seconds(),
        now=now,
    )
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
    siblings = [
        make_job_pop_response(
            model.name, width=512 if model is _SD15 else 1024, height=512 if model is _SD15 else 1024
        )
        for model in _CEILING_DENY_SIBLINGS
    ]
    await world.pop(head)
    for job in siblings:
        await world.pop(job)
    queued_tick = world.tick
    for _ in range(_CEILING_DENY_ROW_TICKS):
        await world.step()
    return CeilingDenyRow(world=world, head=head, siblings=siblings, queued_tick=queued_tick)


async def test_mixed_cards_a_ceiling_deny_on_the_small_card_reroutes_its_ram_staged_head() -> None:
    """A Flux head held in RAM on a card below its whole need samples on the idle large card, and its siblings run.

    The small card's foreign floor puts the Flux candidate above its achievable ceiling by less than the
    ceiling-attempt allowance. The arbiter refuses the attempt because the large card can seat Flux, so the
    reroute is the only way out. The large card is idle, so the head reaches it within the tick ceiling, and the
    cold siblings queued behind the head load and sample there. A head left pinned to the small card by its RAM
    copy re-prices to the same DENY every tick, no job loads, and the queue deadlocks into save-our-ship.
    """
    row = await drive_flux_head_ram_staged_on_a_small_card_under_a_foreign_floor()
    world = row.world
    context = "Flux head RAM-staged on a card below its whole need"

    denials = _head_dispatch_denials(world, row.head)
    assert denials, (
        f"{context}: precondition: the dispatch gate must price the head on the small card and refuse it for "
        f"the achievable ceiling. {world.state_dump()}"
    )
    candidate_mb = denials[0]["candidate_delta_mb"]
    noise_mb = denials[0]["noise_buffer_mb"]
    floor_mb = world.scheduler.current_foreign_floor_mb(1)
    assert isinstance(candidate_mb, float) and isinstance(noise_mb, float) and floor_mb is not None
    ceiling_mb = _MIXED_CARD_TOTALS[1] - noise_mb - floor_mb
    overshoot_mb = candidate_mb - ceiling_mb
    assert 0.0 < overshoot_mb <= VramArbiter._ceiling_attempt_allowance_mb(ceiling_mb), (
        f"{context}: precondition: the Flux candidate {candidate_mb:.0f} MB must exceed the small card's "
        f"{ceiling_mb:.0f} MB ceiling by no more than the ceiling-attempt allowance. {world.state_dump()}"
    )

    assert not world.structural_queue_wedges, (
        f"{context}: the queue-deadlock detector reported a wedge past the horizon on tick(s) "
        f"{world.structural_queue_wedges[:6]}, which makes save-our-ship soft-reset the pools or drop the queue. "
        f"{world.state_dump()}"
    )
    dispatch_tick = world.dispatch_tick(row.head)
    assert dispatch_tick is not None, (
        f"{context}: the Flux head never sampled, though the large card was idle and can seat it. {world.state_dump()}"
    )
    head_lanes = [lane for model, lane in world.dispatch_lanes if model == _FLUX.name]
    assert head_lanes and all(world._card_of(lane) == 0 for lane in head_lanes), (
        f"{context}: the Flux head was dispatched to lane(s) {head_lanes}, not on the large card. {world.state_dump()}"
    )
    assert dispatch_tick <= row.queued_tick + _MIXED_CARD_TICK_CEILING, (
        f"{context}: the Flux head reached sampling on tick {dispatch_tick}, more than {_MIXED_CARD_TICK_CEILING} "
        f"ticks after it was queued on tick {row.queued_tick} beside an idle large card. {world.state_dump()}"
    )
    unserved = [f"{job.model}:{str(job.id_)[:8]}" for job in row.siblings if world.dispatch_tick(job) is None]
    assert not unserved, (
        f"{context}: sibling job(s) {unserved} never ran, though the large card can seat each of them. "
        f"{world.state_dump()}"
    )
    assert_never_idle_with_fitting_work(world, max_idle_ticks=_MIXED_CARD_TICK_CEILING, context=context)


_TERMINAL_DENY_FLOOR_BEFORE_MB = 200.0
"""Foreign memory on the card when Flux is staged, low enough that Flux fits the card's ceiling."""

_TERMINAL_DENY_FLOOR_AFTER_MB = 6000.0
"""Foreign memory on the card from shortly after staging. It lowers the achievable ceiling below the Flux
candidate by more than the ceiling-attempt allowance, so the arbiter issues the terminal DENY."""

_TERMINAL_DENY_FLOOR_RISE_TICK = 5
"""The tick the foreign floor rises on, after Flux is staged at the row's start."""

_TERMINAL_DENY_ROW_TICKS = 60
"""Ticks the row runs once the head is queued. Well past the sustained-wedge minimum and far short of the hold
liveness bound, so recovery reading the queue inside it can only be the hold ending its deferral at once."""


@dataclass(frozen=True)
class _WorldClockedDeadlock:
    """The dispatcher's queue-deadlock latch, aged on the world's clock as the recovery coordinator ages it."""

    snapshot: DeadlockSnapshot
    now: float

    def indicates_structural_wedge(self, now: float | None = None, *, measured_from: float | None = None) -> bool:
        """Read the latch's age at the world's present unless the caller names a time."""
        return self.snapshot.indicates_structural_wedge(
            now=self.now if now is None else now, measured_from=measured_from
        )


class _WorldDeadlockSource:
    """The world's deadlock detector presented to the recovery coordinator on the world's clock.

    The detector stamps wall time, and the world measures each latch from the tick it was first seen, so the
    coordinator reads the latch through the world's own stamp.
    """

    def __init__(self, world: _DispatchWorld) -> None:
        self._world = world

    def get_deadlock_snapshot(self) -> _WorldClockedDeadlock:
        """The detector's latch, stamped with the world tick it was first seen on."""
        latched_since = self._world._queue_deadlock_since
        return _WorldClockedDeadlock(
            snapshot=DeadlockSnapshot(
                in_deadlock=False,
                in_queue_deadlock=latched_since is not None,
                deadlock_started_at=0.0,
                queue_deadlock_started_at=latched_since if latched_since is not None else self._world.now,
                queue_deadlock_model=None,
                queue_deadlock_process_id=None,
            ),
            now=self._world.now,
        )


def _recovery_coordinator_over(world: _DispatchWorld) -> WorkerRecoveryCoordinator:
    """A recovery coordinator reading the world's scheduler, process map, tracker and deadlock latch."""
    coordinator = make_test_recovery_coordinator(job_tracker=world._job_tracker, clock=FakeClock(world.now))
    coordinator._inference_scheduler = world.scheduler
    coordinator._process_map = world._process_map
    coordinator._message_dispatcher = _WorldDeadlockSource(world)  # type: ignore[assignment]
    coordinator._clock = lambda: world.now
    return coordinator


async def test_a_terminal_ceiling_deny_on_the_only_card_reaches_recovery_without_the_hold_bound() -> None:
    """A Flux head held in RAM on a card whose ceiling fell below it reaches recovery within the wedge minimum.

    Flux is staged by name on the single card's only lane. The card's foreign floor then rises, so the Flux
    candidate exceeds the achievable ceiling by more than the ceiling-attempt allowance, and no other card can
    seat it. The arbiter issues the terminal DENY, the hold reclaims nothing, and no probe or teardown grace can
    release it. Recovery therefore reads the idle card with pending work as a structural wedge once the
    dispatcher's sustained-wedge minimum has passed, which is the state the soft reset and the give-up act on.
    A hold that keeps recovery waiting for its 190 s liveness bound loses the head to the horde's deadline first.

    Whole-card residency is off, so the row reads the dispatch hold's excuse alone.
    """
    await _assert_terminal_ceiling_deny_reaches_recovery(whole_card_enabled=False)


async def test_a_terminal_ceiling_deny_on_a_whole_card_head_releases_the_residency_and_its_grace() -> None:
    """The same terminal DENY under whole-card residency reaches recovery within the wedge minimum.

    The Flux head is granted a whole-card residency, which opens the 120 s establish grace. The dispatch gate then
    holds the head with no remedy. A residency granted for a head that cannot be seated on its card can never
    converge, so that hold releases the residency, and the establish grace ends with it. Recovery then reads the
    wedge on the same bound as with whole-card off. A residency that kept its grace would hold recovery off for
    120 s plus the sustained-wedge minimum.
    """
    await _assert_terminal_ceiling_deny_reaches_recovery(whole_card_enabled=True)


async def _assert_terminal_ceiling_deny_reaches_recovery(*, whole_card_enabled: bool) -> None:
    """Run the terminal-DENY row and assert recovery reads the wedge within the sustained-wedge minimum."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=1,
        max_threads=1,
        queue_depth=1,
        whole_card_enabled=whole_card_enabled,
        closed_loop=True,
        tick_seconds=1.0,
        foreign_vram_mb_by_tick={
            1: _TERMINAL_DENY_FLOOR_BEFORE_MB,
            _TERMINAL_DENY_FLOOR_RISE_TICK: _TERMINAL_DENY_FLOOR_AFTER_MB,
        },
        lane_reports_carry_context=True,
    )
    world.scheduler._foreign_floor_clock = lambda: world.now
    lane = world.inference_lane_ids()[0]
    world.seed_resident(lane, _FLUX, in_vram=False)
    for _ in range(_TERMINAL_DENY_FLOOR_RISE_TICK + math.ceil(FOREIGN_FLOOR_WINDOW_SECONDS) + 2):
        await world.step()
    coordinator = _recovery_coordinator_over(world)
    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
    await world.pop(head)
    head_id = str(head.id_)
    context = "Flux head RAM-staged on the only card, below its ceiling once the foreign floor rose"

    hold_tick: int | None = None
    wedge_tick: int | None = None
    residency_ticks: list[int] = []
    for _ in range(_TERMINAL_DENY_ROW_TICKS):
        await world.step()
        if hold_tick is None and world.scheduler.dispatch_holds.held_seconds(head_id) is not None:
            hold_tick = world.tick
        if world.scheduler._whole_card_ledger.holder_for_model(_FLUX.name)[0]:
            residency_ticks.append(world.tick)
        if coordinator.structural_queue_wedge_active() and wedge_tick is None:
            wedge_tick = world.tick
    if whole_card_enabled:
        context += ", whole-card residency on"
        assert residency_ticks, (
            f"{context}: precondition: the Flux head must be granted a whole-card residency. {world.state_dump()}"
        )

    denials = [
        record.inputs
        for record in world.decision_records
        if record.decision_kind is DecisionKind.INFERENCE_DISPATCH
        and record.subject == head_id
        and record.verdict is DecisionVerdict.DEFER
        and "achievable ceiling" in record.reason
    ]
    assert hold_tick is not None and denials, (
        f"{context}: precondition: the dispatch gate must hold the head on the arbiter's ceiling DENY. "
        f"{world.state_dump()}"
    )
    candidate_mb = denials[0]["candidate_delta_mb"]
    noise_mb = denials[0]["noise_buffer_mb"]
    floor_mb = world.scheduler.current_foreign_floor_mb(0)
    assert isinstance(candidate_mb, float) and isinstance(noise_mb, float) and floor_mb is not None
    ceiling_mb = _CARD_16GB.total_mb - noise_mb - floor_mb
    assert candidate_mb - ceiling_mb > VramArbiter._ceiling_attempt_allowance_mb(ceiling_mb), (
        f"{context}: precondition: the Flux candidate {candidate_mb:.0f} MB must exceed the {ceiling_mb:.0f} MB "
        f"ceiling by more than the ceiling-attempt allowance. {world.state_dump()}"
    )
    assert world.dispatch_tick(head) is None, f"{context}: precondition: the head never samples. {world.state_dump()}"

    assert wedge_tick is not None, (
        f"{context}: recovery deferred to the head's hold for all {_TERMINAL_DENY_ROW_TICKS} ticks after it was "
        f"queued, though the hold has no remedy left. {world.state_dump()}"
    )
    wedge_bound_ticks = math.ceil(_MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS / world.tick_seconds) + 1
    assert wedge_tick - hold_tick <= wedge_bound_ticks, (
        f"{context}: recovery read the wedge on tick {wedge_tick}, {wedge_tick - hold_tick} ticks after the hold "
        f"began on tick {hold_tick}, more than the {wedge_bound_ticks}-tick sustained-wedge minimum. "
        f"{world.state_dump()}"
    )
    liveness = world.scheduler.dispatch_hold_liveness_seconds()
    assert liveness is not None and not liveness.remedy.live, (
        f"{context}: the hold ledger records {liveness} for the head, not a hold with no remedy left. "
        f"{world.state_dump()}"
    )
    if whole_card_enabled:
        assert max(residency_ticks) <= hold_tick + 1, (
            f"{context}: the residency was held on tick {max(residency_ticks)}, after the hold with no remedy on "
            f"tick {hold_tick} should have released it for good. {world.state_dump()}"
        )


_GIVE_UP_CARD_FOREIGN_FLOOR_MB = 5000.0
"""Device memory another program holds on the row's only card.

It puts the card's achievable ceiling below the Flux weights alone, so the head earns no measured attempt and the
dispatch gate's DENY on the head's copy stands. No other card exists to reroute to."""

_GIVE_UP_WAIT_TICKS = 400
"""Ticks of one second the row waits for the first give-up: the structural-wedge horizon plus the longest
dispatch-hold liveness bound, with room to spare."""

_GIVE_UP_FOLLOW_TICKS = 400
"""Ticks the row runs after the second head is queued, as long as the wait for the first give-up."""

_GIVE_UP_HANDBACK_TICKS = 5
"""Ticks within which the second head must leave the queue once queued."""


@dataclass
class GiveUpRow:
    """The finished world after save-our-ship gave up on a head held on its own copy."""

    world: _DispatchWorld
    first_head: ImageGenerateJobPopResponse
    second_head: ImageGenerateJobPopResponse
    second_queued_tick: int
    give_up_ticks: list[int]
    second_head_left_queue_tick: int | None


def _faulting_give_up_count(ledger: ActionLedger) -> int:
    """How many give-ups in ``ledger`` faulted at least one job."""
    return sum(
        1
        for event in ledger.recent(limit=1000)
        if event.event_type is LedgerEventType.RECOVERY_ABANDONED
        and isinstance(faulted := event.detail.get("jobs_faulted"), int)
        and faulted > 0
    )


async def drive_give_up_on_a_head_held_on_its_ram_copy_on_one_card() -> GiveUpRow:
    """Hold Flux by name in RAM on a single card whose foreign floor is past the ceiling, and let save-our-ship act.

    A copy staged with no VRAM verdict pins the head to its lane, and the dispatch gate's DENY on the only card has
    no reroute. The recovery coordinator runs over the world (:func:`_recovery_coordinator_over`) and gives up at
    the first tick its wedge verdict allows, as the supervisor's last rung does. Once the first give-up has
    faulted the head, a second Flux head is queued.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=2,
        whole_card_enabled=False,
        closed_loop=True,
        tick_seconds=1.0,
        service_contexts=True,
        foreign_vram_mb_by_tick={1: _GIVE_UP_CARD_FOREIGN_FLOOR_MB},
        lane_reports_carry_context=True,
    )
    world.scheduler._foreign_floor_clock = lambda: world.now
    for _ in range(_FOREIGN_FLOOR_WARMUP_TICKS):
        await world.step()

    coordinator = _recovery_coordinator_over(world)
    ledger = coordinator._action_ledger
    give_up_ticks: list[int] = []

    async def step_with_recovery() -> None:
        await world.step()
        before = _faulting_give_up_count(ledger)
        coordinator.give_up_on_wedged_jobs()
        if _faulting_give_up_count(ledger) > before:
            give_up_ticks.append(world.tick)

    world.seed_resident(0, _FLUX, in_vram=False)
    first_head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
    await world.pop(first_head)
    for _ in range(_GIVE_UP_WAIT_TICKS):
        await step_with_recovery()
        if give_up_ticks:
            break

    second_head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
    await world.pop(second_head)
    second_queued_tick = world.tick
    second_head_left_queue_tick: int | None = None
    for _ in range(_GIVE_UP_FOLLOW_TICKS):
        await step_with_recovery()
        if second_head_left_queue_tick is None and second_head not in world._job_tracker.jobs_pending_inference:
            second_head_left_queue_tick = world.tick
    return GiveUpRow(
        world=world,
        first_head=first_head,
        second_head=second_head,
        second_queued_tick=second_queued_tick,
        give_up_ticks=give_up_ticks,
        second_head_left_queue_tick=second_head_left_queue_tick,
    )


async def test_after_a_give_up_the_next_head_of_the_model_is_placed_by_preload() -> None:
    """After save-our-ship gives up on a head held on its copy, the next head of the model is not held on it.

    The card's foreign floor puts the Flux weights alone above its achievable ceiling, so the head earns no measured
    attempt. The row has one card, so nothing can seat Flux. The first head is held on its by-name copy until
    save-our-ship gives up on it. The give-up retires the copy, so the second head is placed by preload, whose gate
    faults an unroutable head at once and holds the model off the offer while the ceiling stands. A copy left on the
    lane pins the second head to it, the dispatch gate holds it on the same DENY, and the queue wedges into a second
    give-up.
    """
    row = await drive_give_up_on_a_head_held_on_its_ram_copy_on_one_card()
    world = row.world
    context = "Flux head held on its RAM copy on a card below its whole need"

    floor_mb = world.scheduler.current_foreign_floor_mb(0)
    assert floor_mb is not None and floor_mb >= _GIVE_UP_CARD_FOREIGN_FLOOR_MB - 1.0, (
        f"{context}: precondition: the card must hold a sustained foreign floor. {world.state_dump()}"
    )
    assert len(row.give_up_ticks) >= 1 and row.first_head not in world._job_tracker.jobs_pending_inference, (
        f"{context}: precondition: save-our-ship must give up on the first head. {world.state_dump()}"
    )
    assert world.dispatch_tick(row.first_head) is None, (
        f"{context}: precondition: the first head must not sample on a card below its whole need. {world.state_dump()}"
    )

    assert len(row.give_up_ticks) == 1, (
        f"{context}: save-our-ship gave up on ticks {row.give_up_ticks}. The second head was held on the copy the "
        f"first give-up left on its lane. {world.state_dump()}"
    )
    assert world.dispatch_tick(row.second_head) is None, (
        f"{context}: the second head sampled on a card below its whole need. {world.state_dump()}"
    )
    assert row.second_head_left_queue_tick is not None, (
        f"{context}: the second head was never handed back. {world.state_dump()}"
    )
    assert row.second_head_left_queue_tick <= row.second_queued_tick + _GIVE_UP_HANDBACK_TICKS, (
        f"{context}: the second head left the queue on tick {row.second_head_left_queue_tick}, more than "
        f"{_GIVE_UP_HANDBACK_TICKS} ticks after it was queued on tick {row.second_queued_tick}. {world.state_dump()}"
    )
    assert world._job_tracker.is_model_held_by_ceiling(_FLUX.name), (
        f"{context}: the second head left the queue without the preload gate holding Flux off the offer. "
        f"{world.state_dump()}"
    )
    late_wedges = [tick for tick in world.structural_queue_wedges if tick > row.second_queued_tick]
    assert not late_wedges, (
        f"{context}: the queue wedged past the structural horizon on tick(s) {late_wedges} after the second head "
        f"was queued. {world.state_dump()}"
    )


# --------------------------------------------------------------------------------------------------------
# Mixed cards: jobs of a residency's model queued behind a cold head that the residency bars
# --------------------------------------------------------------------------------------------------------

_RESIDENCY_JOB_CARD_PIXELS = {0: 4_194_304, 1: 262_144}
"""Per-card resolution ceilings. The small card takes only the 512 px filler, so only the large card can serve the
1024 px Flux and Krea2 jobs, and both models compete for the one inference lane on that card."""

_RESIDENCY_JOB_FOREIGN_MB = 3350.0
"""Device memory held by another program on the large card from the rise tick on.

It puts the Flux candidate about 245 MB above the measured available room. That is less than the post-processing
lane's context, so pausing that lane closes the shortfall."""

_RESIDENCY_JOB_FOREIGN_RISE_TICK = 8
"""The tick on which the foreign memory appears. The first Flux job is already sampling by then, since it fit."""

_RESIDENCY_JOB_FOLLOWERS = 2
"""The number of Flux jobs queued behind the Krea2 head. Only Flux jobs can drain the Flux residency."""

_RESIDENCY_JOB_DISPATCH_BOUND_TICKS = 20
"""How many ticks the first Flux job behind the Krea2 head may wait between its first hold and sampling.

A Flux head held on the same shortfall samples once its measured-attempt wait of ten ticks has passed and the
post-processing lane is paused. In the teardown row the wait starts again when the placement order stops promoting
the follower, a few ticks into the hold. The bound is far below a job's deadline."""

_RESIDENCY_JOB_HEAD_BOUND_TICKS = 20
"""How many ticks the Krea2 head may take to reach sampling once every Flux job has left the queue. This covers the
residency's release, Krea2's load and its first step, and is far below the head's deadline."""

_RESIDENCY_JOB_ROW_TICKS = 150
"""How many ticks the row runs after the first Flux job is queued. This leaves time for that job, both followers
and the Krea2 head to run, with a margin."""

_RUNG_TWO_FLUX_STORE_MB = {
    FootprintStage.RESIDENT: 19815.0,
    FootprintStage.SAMPLE: 22074.0,
    FootprintStage.SAMPLE_ACTIVATION: 1842.0,
}
"""Flux figures for the teardown row, at the size of a whole-card model on a 24 GB card with its encoder resident.

The sampling figure beside one sibling context exceeds the card, so the dominance verdict puts Flux on rung 2."""

_RUNG_TWO_KREA2_TYPICAL_SAMPLE_MB = 17500.0
"""Krea2's usual sampling figure in the pooled key, which the dominance verdict prices. It leaves Krea2 off rung 2,
so Krea2 does not claim the card for itself."""

_RUNG_TWO_KREA2_PEAK_SAMPLE_MB = 21000.0
"""Krea2's highest sampling figure. It is the pooled key's watermark and the value of every job-class observation.

The preload candidate is the job-class estimate capped at the pooled watermark (``learned_sampling_peak_mb``), so
the Krea2 head's preload is priced at this figure. That is about 175 MB above the room left by the foreign
memory, so the measured budget defers the preload while Krea2 is still co-resident under the dominance verdict."""

_RUNG_TWO_FOREIGN_MB = 400.0
"""Foreign memory on the large card in the teardown row from the rise tick on.

It leaves each Flux job's candidate about 377 MB above the measured room, which pausing the post-processing lane
closes, and the Krea2 candidate about 175 MB above it."""

_RUNG_TWO_FLUX_SAMPLING_ITS = 1.0
"""The Flux sampling rate seeded into the scheduler's performance model, as on a worker that has already run Flux.

The placement order promotes a residency's queued job ahead of the head only when the job has an expected sampling
time, so without a rate the follower never reaches the resident whole-card path, where the exclusive mark is taken."""

_RUNG_TWO_HEAD_TTL_SECONDS = 70
"""The Krea2 head's ttl in the teardown row.

The placement order stops promoting jobs past a head once the head is older than ``ANTI_STARVATION_TTL_FRACTION``
of its ttl, 21 seconds here. The head pops on the first Flux job's dispatch, so the promotion ends a few ticks into
the follower's hold. The follower keeps the exclusive mark that it took while it was promoted. From then on it is
selected only through the teardown bypass, which is a line skip."""


def _rung_two_residency_store() -> LearnedFootprintStore:
    """Return a store with the teardown row's Flux and Krea2 figures under the keys used to price a 1024 px job."""
    store = LearnedFootprintStore()
    large_card_gb = card_total_gb(max(_MIXED_CARD_TOTALS.values()))
    assert large_card_gb is not None
    observations = _MIN_OBSERVATIONS_FOR_MEASURED * 4
    models = (
        (_FLUX, _RUNG_TWO_FLUX_STORE_MB, _RUNG_TWO_FLUX_STORE_MB[FootprintStage.SAMPLE]),
        (
            _KREA2,
            {
                FootprintStage.RESIDENT: 18017.0,
                FootprintStage.SAMPLE: _RUNG_TWO_KREA2_PEAK_SAMPLE_MB,
                FootprintStage.SAMPLE_ACTIVATION: 1842.0,
            },
            _RUNG_TWO_KREA2_TYPICAL_SAMPLE_MB,
        ),
    )
    for model, figures_mb, typical_pooled_sample_mb in models:
        baseline = model.baseline.value
        resident_key = FootprintKey(
            model_baseline=baseline,
            resolution_bucket=None,
            platform=sys.platform,
            card_total_gb=large_card_gb,
            stage=FootprintStage.RESIDENT,
            checkpoint=model.name,
        )
        for _ in range(observations):
            store.observe_peak(resident_key, figures_mb[FootprintStage.RESIDENT])
        for stage in (FootprintStage.SAMPLE, FootprintStage.SAMPLE_ACTIVATION):
            pooled = FootprintKey(
                model_baseline=baseline,
                resolution_bucket=ResolutionBucket.LE_1024,
                platform=sys.platform,
                card_total_gb=large_card_gb,
                stage=stage,
            )
            typical_mb = typical_pooled_sample_mb if stage is FootprintStage.SAMPLE else figures_mb[stage]
            for _ in range(observations):
                store.observe_peak(pooled, typical_mb)
                store.observe_peak(pooled.for_job_class(batch=1, hires_fix=False), figures_mb[stage])
            store.observe_peak(pooled, figures_mb[stage])
    return store


@dataclass
class ResidencyJobRow:
    """Represents the finished world after Flux jobs queue behind a Krea2 head barred from the card by a residency."""

    world: _DispatchWorld
    first_flux: ImageGenerateJobPopResponse
    head: ImageGenerateJobPopResponse
    followers: list[ImageGenerateJobPopResponse]
    first_hold_tick: int | None
    """The tick on which the first follower's dispatch was first held."""
    head_at_first_hold: str | None
    """The queue head's job id on that tick."""
    residency_rung_at_first_hold: DominanceRung | None
    """The rung of the large card's Flux residency on that tick, or None when the card did not hold one for Flux."""
    flux_drained_tick: int | None
    """The first tick on which every Flux job had left the pending-inference list."""
    recovery_wedge_ticks: list[int]
    """Ticks on which the recovery coordinator reported a structural queue wedge. A soft reset acts on that report."""
    follower_marked_ticks: list[int]
    """Ticks on which the first follower held an exclusive mark. Preloads of other models are refused on that card."""


async def _keep_small_card_busy(world: _DispatchWorld) -> None:
    """Queue another SD 1.5 job for the small card when one is not already queued or running."""
    if not any(job.model == _SD15.name for job in world._job_tracker.jobs_pending_inference):
        await world.pop(make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20))


async def drive_residency_jobs_behind_a_cold_head(
    *,
    footprint_store: LearnedFootprintStore,
    foreign_mb: float,
    job_end_vram_unload: bool = False,
    flux_sampling_its: float | None = None,
    head_ttl_seconds: int | None = None,
) -> ResidencyJobRow:
    """Run a Flux job under a whole-card residency, then queue a Krea2 head and more Flux jobs behind it.

    Two cards with one inference lane each. The large card also holds the post-processing and utilities lanes,
    and safety sits on the small card. Flux is held in RAM on the large card's lane. The small card runs SD 1.5
    jobs for the whole row. Once the first Flux job samples, a Krea2 job and the Flux followers are queued. Foreign
    memory then appears on the large card and puts each follower's candidate just above the measured room.

    Args:
        footprint_store: The learned figures used to price both models. They set the Flux residency's rung and
            whether the Krea2 head's preload fits.
        foreign_mb: Device memory held by another program on the large card from the rise tick on.
        job_end_vram_unload: Whether the large card's lane returns Flux to RAM at the end of every job, retention
            grant or not.
        flux_sampling_its: A Flux sampling rate to seed the scheduler's performance model with, or None to run the
            scheduler without a performance model.
        head_ttl_seconds: The Krea2 head's ttl, or None for a head without one.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=2,
        max_threads=1,
        queue_depth=_RESIDENCY_JOB_FOLLOWERS + 3,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_RESIDENCY_JOB_CARD_PIXELS,
        card_total_mb=_MIXED_CARD_TOTALS,
        service_contexts=True,
        service_lane_exit_seconds=2.0,
        safety_card_index=1,
        post_process_card_index=0,
        extra_model_classes=(_KREA2,),
        footprint_store=footprint_store,
        foreign_vram_mb_by_card={0: {1: 0.0, _RESIDENCY_JOB_FOREIGN_RISE_TICK: foreign_mb}},
        lane_reports_carry_context=True,
        job_end_vram_unload_cards=frozenset({0}) if job_end_vram_unload else frozenset(),
        performance_model=flux_sampling_its is not None,
    )
    assert [world.card_of_lane(lane) for lane in world.inference_lane_ids()] == [0, 1], (
        "precondition: one inference lane per card"
    )
    world.scheduler._foreign_floor_clock = lambda: world.now
    if flux_sampling_its is not None:
        assert world.performance_model is not None
        signature = signature_from_job(
            make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4), _FLUX.baseline.value
        )
        assert signature is not None
        while world.performance_model.expected_sampling_seconds(signature) is None:
            assert world.performance_model.sample_count(signature) < 100, "the seeded Flux rate never gives a time"
            world.performance_model.observe(signature, flux_sampling_its)
    world.seed_resident(0, _FLUX, in_vram=False)
    world.seed_resident(1, _SD15, in_vram=True)
    coordinator = _recovery_coordinator_over(world)
    for _ in range(2):
        await _keep_small_card_busy(world)
        await world.step()

    first_flux = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
    head = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=4)
    if head_ttl_seconds is not None:
        head = head.model_copy(update={"ttl": head_ttl_seconds})
    followers = [
        make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4)
        for _ in range(_RESIDENCY_JOB_FOLLOWERS)
    ]
    flux_jobs = [first_flux, *followers]
    await world.pop(first_flux)
    rest_queued = False
    first_follower_id = str(followers[0].id_)
    first_hold_tick: int | None = None
    head_at_first_hold: str | None = None
    residency_rung_at_first_hold: DominanceRung | None = None
    flux_drained_tick: int | None = None
    recovery_wedge_ticks: list[int] = []
    follower_marked_ticks: list[int] = []
    for _ in range(_RESIDENCY_JOB_ROW_TICKS):
        if not rest_queued and world.dispatch_tick(first_flux) is not None:
            rest_queued = True
            await world.pop(head)
            for job in followers:
                await world.pop(job)
        await _keep_small_card_busy(world)
        await world.step()
        pending = world._job_tracker.jobs_pending_inference
        if first_hold_tick is None and world.scheduler.dispatch_holds.held_seconds(first_follower_id) is not None:
            first_hold_tick = world.tick
            head_at_first_hold = str(pending[0].id_) if pending else None
            residency_rung_at_first_hold = next(
                (
                    state.rung
                    for device_index, state in world.scheduler._whole_card_ledger.held()
                    if device_index == 0 and state.model == _FLUX.name
                ),
                None,
            )
        if rest_queued and flux_drained_tick is None and not any(job in pending for job in flux_jobs):
            flux_drained_tick = world.tick
        if coordinator.structural_queue_wedge_active():
            recovery_wedge_ticks.append(world.tick)
        if world._job_tracker.is_admitted_exclusive(followers[0]):
            follower_marked_ticks.append(world.tick)
    return ResidencyJobRow(
        world=world,
        first_flux=first_flux,
        head=head,
        followers=followers,
        first_hold_tick=first_hold_tick,
        head_at_first_hold=head_at_first_hold,
        residency_rung_at_first_hold=residency_rung_at_first_hold,
        flux_drained_tick=flux_drained_tick,
        recovery_wedge_ticks=recovery_wedge_ticks,
        follower_marked_ticks=follower_marked_ticks,
    )


async def test_mixed_cards_a_residency_job_behind_a_cold_head_drains_the_residency() -> None:
    """A Flux job queued behind a Krea2 head samples under the Flux residency, and the Krea2 head runs after it.

    A whole-card residency for Flux holds the large card, and Krea2 can only be seated there. The Krea2 head
    cannot load until the residency ends, and only the Flux jobs behind it can drain the residency. Each of those
    jobs needs a few hundred MB more than the measured room, and pausing the post-processing lane closes the gap.
    The jobs must get that remedy for the residency to end. The small card keeps working the whole time, so the
    worker-wide wedge detector does not fire and does not recover the large card.

    If the first follower is held for the whole row, the large card stays idle while the small card works, and the
    Krea2 head stays queued until its deadline.
    """
    row = await drive_residency_jobs_behind_a_cold_head(
        footprint_store=_large_card_flux_store(), foreign_mb=_RESIDENCY_JOB_FOREIGN_MB
    )
    await _assert_residency_jobs_drain(row, "Flux residency jobs behind a cold Krea2 head")


async def test_mixed_cards_a_teardown_residency_job_behind_a_cold_head_drains_the_residency() -> None:
    """A Flux job behind a Krea2 head samples under a teardown residency for Flux, and the Krea2 head runs after.

    The rung-2 form of the residency-job row. Flux's sampling figure beside one sibling context exceeds the large
    card, so its residency is a teardown. The lane returns Flux to RAM at the end of each job, so every Flux job
    pays its whole candidate at the dispatch gate. Krea2's candidate is also about 175 MB above the measured
    room, so the measured budget defers the Krea2 head's preload when the lane goes idle. The placement order then
    promotes the first follower ahead of the head. The follower takes the card's exclusive mark, and the Krea2
    preload is refused while the mark is held. Once the head is old enough to end the promotion, the follower is
    selected only through the teardown bypass, which is a line skip. The follower must still get the head's
    remedies at the dispatch gate.
    """
    row = await drive_residency_jobs_behind_a_cold_head(
        footprint_store=_rung_two_residency_store(),
        foreign_mb=_RUNG_TWO_FOREIGN_MB,
        job_end_vram_unload=True,
        flux_sampling_its=_RUNG_TWO_FLUX_SAMPLING_ITS,
        head_ttl_seconds=_RUNG_TWO_HEAD_TTL_SECONDS,
    )
    world = row.world
    context = "Flux teardown residency jobs behind a cold Krea2 head"
    assert row.first_hold_tick is not None and row.residency_rung_at_first_hold is DominanceRung.CANNOT_CO_RESIDE, (
        f"{context}: precondition: the large card's Flux residency must be a teardown when the first follower is "
        f"first held (first hold tick {row.first_hold_tick}, rung {row.residency_rung_at_first_hold}). "
        f"{world.state_dump()}"
    )
    head_id = str(row.head.id_)
    refused_exclusive_ticks = [
        record.tick
        for record in world.decision_records
        if record.decision_kind is DecisionKind.VRAM_ADMISSION
        and record.subject == head_id
        and record.inputs.get("decision") == AdmissionDecision.EXCLUSIVE_IN_PROGRESS
        and record.tick in row.follower_marked_ticks
    ]
    assert refused_exclusive_ticks, (
        f"{context}: precondition: the Krea2 head's preload must be refused as exclusive_in_progress while the "
        f"first follower holds the card's exclusive mark (follower marked on ticks {row.follower_marked_ticks[:6]}). "
        f"{world.state_dump()}"
    )
    await _assert_residency_jobs_drain(row, context)


async def _assert_residency_jobs_drain(row: ResidencyJobRow, context: str) -> None:
    """Assert the first follower is held on a closable shortfall, samples within its bound, and the head follows.

    The bounds are ``_RESIDENCY_JOB_DISPATCH_BOUND_TICKS`` from the follower's first hold and
    ``_RESIDENCY_JOB_HEAD_BOUND_TICKS`` from the tick on which the Flux jobs drained.
    """
    world = row.world
    follower = row.followers[0]
    follower_id = str(follower.id_)

    first_flux_tick = world.dispatch_tick(row.first_flux)
    assert first_flux_tick is not None and first_flux_tick < _RESIDENCY_JOB_FOREIGN_RISE_TICK, (
        f"{context}: precondition: the first Flux job must sample before the foreign memory appears. "
        f"{world.state_dump()}"
    )
    assert row.first_hold_tick is not None, (
        f"{context}: precondition: the dispatch gate must hold the first follower. {world.state_dump()}"
    )
    assert row.head_at_first_hold == str(row.head.id_) and row.residency_rung_at_first_hold is not None, (
        f"{context}: precondition: the Krea2 job must head the queue under a Flux residency on the large card when "
        f"the follower is first held (head {row.head_at_first_hold}, residency rung "
        f"{row.residency_rung_at_first_hold}). {world.state_dump()}"
    )
    holds = [
        record
        for record in world.decision_records
        if record.decision_kind is DecisionKind.INFERENCE_DISPATCH
        and record.subject == follower_id
        and record.verdict is DecisionVerdict.DEFER
    ]
    assert holds, f"{context}: precondition: the follower's hold must be recorded. {world.state_dump()}"
    first_hold = holds[0].inputs
    deficit_mb = first_hold.get("room_deficit_mb")
    lane_rung_mb = first_hold.get("rung_post_process_lane_mb")
    assert (
        isinstance(deficit_mb, float)
        and isinstance(lane_rung_mb, float)
        and 0.0 < deficit_mb <= lane_rung_mb
        and first_hold.get("room_closable") is True
    ), (
        f"{context}: precondition: the follower must be held on a shortfall that is closed by pausing the "
        f"post-processing lane. First hold inputs: {first_hold}. {world.state_dump()}"
    )

    last_hold = holds[-1].inputs
    selection = await world.scheduler.get_next_job_and_process(information_only=True)
    line_skip = selection.line_skip if selection is not None else None
    hold_description = (
        f"residency rung {row.residency_rung_at_first_hold}, is_head_of_queue={first_hold.get('is_head_of_queue')}, "
        f"short {deficit_mb:.0f} MB, closable {first_hold.get('room_closable')}, post-processing lane rung "
        f"{lane_rung_mb:.0f} MB permitted {first_hold.get('rung_post_process_lane_permitted')}; last hold on tick "
        f"{holds[-1].tick} with is_head_of_queue={last_hold.get('is_head_of_queue')}, probe "
        f"{last_hold.get('probe_state')} and remedy "
        f"{world.scheduler.dispatch_holds.remedies.get(follower_id)}; selection line skip "
        f"{line_skip.reason if line_skip is not None else None}"
    )
    dispatch_tick = world.dispatch_tick(follower)
    assert dispatch_tick is not None and dispatch_tick <= row.first_hold_tick + _RESIDENCY_JOB_DISPATCH_BOUND_TICKS, (
        f"{context}: the first follower was first held on tick {row.first_hold_tick} and reached sampling on tick "
        f"{dispatch_tick}. The bound is {_RESIDENCY_JOB_DISPATCH_BOUND_TICKS} ticks ({hold_description}). "
        f"{world.state_dump()}"
    )
    flux_lanes = [lane for model, lane in world.dispatch_lanes if model == _FLUX.name]
    assert flux_lanes and all(world.card_of_lane(lane) == 0 for lane in flux_lanes), (
        f"{context}: Flux must run only on the large card. It was dispatched to lane(s) {flux_lanes}. "
        f"{world.state_dump()}"
    )

    assert row.flux_drained_tick is not None, f"{context}: the Flux jobs never drained. {world.state_dump()}"
    head_tick = world.dispatch_tick(row.head)
    assert head_tick is not None and head_tick <= row.flux_drained_tick + _RESIDENCY_JOB_HEAD_BOUND_TICKS, (
        f"{context}: the Flux jobs drained on tick {row.flux_drained_tick} and the Krea2 head reached sampling on "
        f"tick {head_tick}. The bound is {_RESIDENCY_JOB_HEAD_BOUND_TICKS} ticks. {world.state_dump()}"
    )

    assert not world.structural_queue_wedges and not row.recovery_wedge_ticks, (
        f"{context}: the queue-deadlock detector reported a wedge on tick(s) {world.structural_queue_wedges[:6]}, and "
        f"the recovery coordinator reported one on tick(s) {row.recovery_wedge_ticks[:6]}. A soft reset acts on it. "
        f"{world.state_dump()}"
    )


_AUX_HELD_RUN_CARD_TOTALS = {0: _MIXED_CARD_TOTALS[1], 1: _MIXED_CARD_TOTALS[0]}
"""The small card first and the large card second, so three lanes put two on the small card and one on the large."""

_AUX_HELD_RUN_JOB_TTL_SECONDS = 150
"""The ttl given to each job of the row at pop.

It sets the anti-starvation bound that the run's end is checked against."""

_AUX_HELD_RUN_HEAD_LOAD_SECONDS = 30.0
"""Seconds past the anti-starvation bound that the Krea2 head is allowed for reaching sampling.

It covers the run's end, the Flux copy's eviction and the Krea2 load on the large card."""

_AUX_HELD_RUN_TICKS = 150
"""Ticks the row runs after the jobs arrive, past the head's bound and its load, and through the SD 1.5 jobs."""


@dataclass
class AuxHeldRunRow:
    """The finished world of a rung-1 run whose own model's job heads the pop order while it waits for a LoRA."""

    world: _DispatchWorld
    aux_held_job: ImageGenerateJobPopResponse
    head: ImageGenerateJobPopResponse
    small_jobs: list[ImageGenerateJobPopResponse]
    started_tick: int
    """The tick on which the jobs were queued."""
    run_held_at_start: bool
    """Whether the large card held the Flux run when the jobs arrived, the precondition of the row."""


async def drive_aux_held_job_ahead_of_a_run_starved_head() -> AuxHeldRunRow:
    """Queue an aux-held Flux job, a Krea2 job and two SD 1.5 jobs behind a rung-1 Flux run on the large card.

    Two cards. The large card has one inference lane, which holds the Flux copy of the run. The small card has two
    idle lanes, safety and the post-processing lane. In pop order the queue holds a Flux job whose LoRA never
    arrives, a Krea2 job that only the large card can seat, and two SD 1.5 jobs that the small card can seat.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=3,
        max_threads=1,
        queue_depth=5,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_MIXED_CARD_PIXELS,
        card_total_mb=_AUX_HELD_RUN_CARD_TOTALS,
        service_contexts=True,
        safety_card_index=0,
        post_process_card_index=0,
        extra_model_classes=(_KREA2,),
    )
    assert [world.card_of_lane(lane) for lane in world.inference_lane_ids()] == [0, 1, 0], (
        "precondition: two lanes on the small card and one on the large card"
    )
    await world.step()
    scheduler = world.scheduler
    large_card_lane_id = 1
    world.seed_resident(large_card_lane_id, _FLUX, in_vram=True)
    scheduler._process_map[large_card_lane_id].last_process_state = HordeProcessState.WAITING_FOR_JOB
    scheduler._whole_card_ledger.record_grant(
        1,
        model=_FLUX.name,
        forecast=None,
        cooldown_until=0.0,
        now=scheduler._clock(),
        rung=DominanceRung.CANNOT_CO_SAMPLE,
    )
    from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

    aux_held_job = make_job_pop_response(
        _FLUX.name,
        width=1024,
        height=1024,
        ddim_steps=4,
        loras=[LorasPayloadEntry(name="never_arrives", model=1.0, clip=1.0)],
    ).model_copy(update={"ttl": _AUX_HELD_RUN_JOB_TTL_SECONDS})
    head = make_job_pop_response(_KREA2.name, width=1024, height=1024, ddim_steps=4).model_copy(
        update={"ttl": _AUX_HELD_RUN_JOB_TTL_SECONDS}
    )
    small_jobs = [
        make_job_pop_response(_SD15.name, width=512, height=512, ddim_steps=20).model_copy(
            update={"ttl": _AUX_HELD_RUN_JOB_TTL_SECONDS}
        )
        for _ in range(2)
    ]
    # The popper records the ttl of each popped job as the worker's recent ttl.
    scheduler._state.recent_job_ttl = float(_AUX_HELD_RUN_JOB_TTL_SECONDS)
    await world.pop(aux_held_job)
    # The world reports every LoRA present at pop. Withdrawing the reports leaves the job waiting for its file, as a
    # job whose download never starts waits until its prefetch deadline.
    world._job_tracker.invalidate_job_aux_preparation(aux_held_job)
    await world.pop(head)
    for job in small_jobs:
        await world.pop(job)
    started_tick = world.tick
    run_held_at_start, _device = scheduler._whole_card_ledger.holder_for_model(_FLUX.name)
    for _ in range(_AUX_HELD_RUN_TICKS):
        await world.step()
    return AuxHeldRunRow(
        world=world,
        aux_held_job=aux_held_job,
        head=head,
        small_jobs=small_jobs,
        started_tick=started_tick,
        run_held_at_start=run_held_at_start,
    )


async def test_mixed_cards_a_run_ends_for_a_starved_head_behind_an_aux_held_job_of_its_own_model() -> None:
    """A rung-1 run ends for a starved different-model head even while its own model's job waits for a LoRA.

    This row encodes the failure in which a rung-1 run checked its starved-head end against the first pending job in
    pop order, which was a job of the run's own model waiting for its LoRA. The preload pass skips such a job, so
    its head was the Krea2 job behind it, whose only seatable lane held the run's copy. That head's ``NO_TARGET``
    stopped the preload pass on both cards, so the run was never ended, the Krea2 head never loaded, and the small
    card's two idle lanes received none of the SD 1.5 jobs queued for them.

    Read as one statement: the first job that could take the run's lane ends the run once it is past the
    anti-starvation bound, whatever job heads the pop order. Its consequences are that the Krea2 head samples on the
    large card within that bound and its load, and that the SD 1.5 jobs then sample on the small card.
    """
    row = await drive_aux_held_job_ahead_of_a_run_starved_head()
    world = row.world
    context = "rung-1 run behind an aux-held job of its own model"
    assert row.run_held_at_start, f"precondition: the large card must hold the Flux run. {world.state_dump()}"
    assert world._job_tracker.job_requires_aux_preparation(row.aux_held_job), (
        f"{context}: precondition: the Flux job must wait for its LoRA for the whole row. {world.state_dump()}"
    )
    pending_ids = [str(job.id_) for job in world._job_tracker.jobs_pending_inference]
    assert pending_ids and pending_ids[0] == str(row.aux_held_job.id_), (
        f"{context}: precondition: the aux-held Flux job must head the pop order for the whole row. "
        f"{world.state_dump()}"
    )

    bound_seconds = ANTI_STARVATION_TTL_FRACTION * _AUX_HELD_RUN_JOB_TTL_SECONDS
    head_tick = world.dispatch_tick(row.head)
    head_seconds = None if head_tick is None else (head_tick - row.started_tick) * world.tick_seconds
    found, _device = world.scheduler._whole_card_ledger.holder_for_model(_FLUX.name)
    head_outcome = "never reached sampling" if head_seconds is None else f"reached sampling {head_seconds:.0f}s"
    assert head_seconds is not None and head_seconds <= bound_seconds + _AUX_HELD_RUN_HEAD_LOAD_SECONDS, (
        f"{context}: the Krea2 head {head_outcome} after it was queued. The bound is the "
        f"{bound_seconds:.0f}s anti-starvation age, after which the run ends, "
        f"plus {_AUX_HELD_RUN_HEAD_LOAD_SECONDS:.0f}s for its load. "
        f"The Flux run is {'still' if found else 'no longer'} held. {world.state_dump()}"
    )
    head_lanes = [lane for model, lane in world.dispatch_lanes if model == _KREA2.name]
    assert head_lanes and all(world.card_of_lane(lane) == 1 for lane in head_lanes), (
        f"{context}: the Krea2 head was dispatched to lane(s) {head_lanes}, not on the large card. "
        f"{world.state_dump()}"
    )

    unserved = [str(job.id_)[:8] for job in row.small_jobs if world.dispatch_tick(job) is None]
    assert not unserved, (
        f"{context}: SD 1.5 job(s) {unserved} never sampled, though the small card has two lanes and room for them. "
        f"{world.state_dump()}"
    )
    sd15_lanes = [lane for model, lane in world.dispatch_lanes if model == _SD15.name]
    assert all(world.card_of_lane(lane) == 0 for lane in sd15_lanes), (
        f"{context}: SD 1.5 was dispatched to lane(s) {sd15_lanes}, not all on the small card. {world.state_dump()}"
    )


async def test_defect_reinjection_a_run_judged_against_the_pop_order_head_is_never_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the run's end read from the worker's pop-order head, the aux-held job hides the head behind it.

    The defect is reinjected only at the head read by the run's end. The row asserts that the run is still held at
    the end and that the Krea2 head never reaches sampling.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_undispatched_head_for_card",
        lambda self, _device_index: self._job_tracker.undispatched_head(),
    )
    row = await drive_aux_held_job_ahead_of_a_run_starved_head()
    world = row.world

    assert row.run_held_at_start, f"precondition: the large card must hold the Flux run. {world.state_dump()}"
    found, _device = world.scheduler._whole_card_ledger.holder_for_model(_FLUX.name)
    assert found, f"the Flux run must still be held while the aux-held job heads the pop order. {world.state_dump()}"
    assert world.dispatch_tick(row.head) is None, (
        f"the Krea2 head must never reach sampling while the run holds its only lane. {world.state_dump()}"
    )


_CROSS_CARD_TOTALS = {0: 16275.0, 1: 24576.0}
"""The 16 GB card first and the 24 GB card second.

The world places lanes on cards in turn, so three inference lanes give the small card two and the large card one."""

_CROSS_CARD_PIXELS = {0: 262_144, 1: 4_194_304}
"""The small card takes only the 512 px filler, so only the large card can serve the 1024 px Flux and Krea2 jobs."""

_CROSS_CARD_HEAD_TTL_SECONDS = 150
"""The Flux head's ttl, which sets its anti-starvation age to ``ANTI_STARVATION_TTL_FRACTION`` of it."""

_CROSS_CARD_QUEUED_RUN_JOBS = 2
"""Krea2 jobs kept queued until the Flux head dispatches.

The first ones are queued ahead of the head, so the Krea2 run has a next job when the head arrives."""

_CROSS_CARD_FOREIGN_MB = 1500.0
"""Device memory held by another program on the large card from the first tick.

Sized so Flux's learned candidate is a few hundred MB above the large card's measured room and Krea2's candidate fits.
The budget then defers the head's preload, and the gap is inside the band in which the measured-load probe lets the
head load on an empty card."""

_CROSS_CARD_RUN_SAMPLE_SECONDS = 18.0
"""How long each Krea2 job samples, the length of a 1024 px Krea2 Turbo job on a 24 GB card."""

_CROSS_CARD_QUEUED_FILLER_JOBS = 2
"""SD 1.5 jobs kept queued for the small card for the whole row."""

_CROSS_CARD_ROW_TICKS = 300
"""Ticks the row runs once the head is queued, twice the head's ttl.

The row runs long enough for the Krea2 jobs seated past a head that never loads to outnumber the skip budget."""

_CROSS_CARD_HANDOVER_SECONDS = 40.0
"""Seconds the head may take past its anti-starvation age to reach its first step.

They cover the Krea2 job already sampling when the age is reached, the eviction of Krea2 and the load of Flux."""

_CROSS_CARD_FILLER_WAIT_SECONDS = 30.0
"""Seconds an SD 1.5 job may wait for the small card, a few of its own sampling windows behind the queued filler."""


@dataclass
class CrossCardRunSupplyRow:
    """Represents the finished world after a steady Krea2 supply queues behind a cold Flux head on mixed cards."""

    world: _DispatchWorld
    head: ImageGenerateJobPopResponse
    large_card_lane: int
    first_deferral_at: float | None
    """The world clock on the first tick on which the budget deferred the head's preload, or None if it never did."""


async def _top_up_queued(
    world: _DispatchWorld,
    model: _ModelClass,
    *,
    count: int,
    pixels: int,
    sample_seconds: float | None = None,
) -> None:
    """Pop jobs of ``model`` until ``count`` of them are queued and not yet running.

    ``sample_seconds`` replaces the per-baseline rate for each job popped here, or None to keep it.
    """
    in_progress = world._job_tracker.jobs_in_progress
    queued = sum(
        1 for job in world._job_tracker.jobs_pending_inference if job.model == model.name and job not in in_progress
    )
    for _ in range(count - queued):
        job = make_job_pop_response(model.name, width=pixels, height=pixels, ddim_steps=4)
        if sample_seconds is not None:
            world.sample_seconds_by_job = {**world.sample_seconds_by_job, str(job.id_): sample_seconds}
        await world.pop(job)


async def drive_run_supply_behind_a_cold_head_on_mixed_cards(
    *, foreign_mb: float = _CROSS_CARD_FOREIGN_MB, child_unload_leaks_mb: float = 0.0
) -> CrossCardRunSupplyRow:
    """Queue a cold Flux head while a Krea2 run holds the large card, and keep Krea2 jobs arriving behind it.

    The small card hosts the post-processing lane and two inference lanes holding SD 1.5. It serves SD 1.5
    jobs throughout the row. The large card runs safety and has one inference lane holding Krea2 in VRAM.
    Another program uses ``foreign_mb`` MB on the large card, so Flux exceeds the measured VRAM budget.
    The scheduler defers the head's preload and requests the release of Krea2's idle copy.
    Until the head dispatches, keep ``_CROSS_CARD_QUEUED_RUN_JOBS`` Krea2 jobs queued.
    If ``child_unload_leaks_mb`` is positive, the child refuses the reclaim and retains up to that many MB
    of the copy on the card.
    """
    world = _DispatchWorld(
        card=_CARD_24GB,
        lane_count=3,
        max_threads=1,
        queue_depth=8,
        whole_card_enabled=True,
        closed_loop=True,
        tick_seconds=1.0,
        card_max_pixels=_CROSS_CARD_PIXELS,
        card_total_mb=_CROSS_CARD_TOTALS,
        service_contexts=True,
        safety_card_index=1,
        post_process_card_index=0,
        extra_model_classes=(_KREA2,),
        footprint_store=_large_card_flux_store(),
        foreign_vram_mb_by_card={1: {1: foreign_mb}},
        child_unload_leaks_mb=child_unload_leaks_mb,
    )
    lanes = world.inference_lane_ids()
    assert [world.card_of_lane(lane) for lane in lanes] == [0, 1, 0], (
        "precondition: two inference lanes on the small card and one on the large card"
    )
    large_card_lane = lanes[1]
    world.seed_resident(large_card_lane, _KREA2, in_vram=True)
    for lane in (lanes[0], lanes[2]):
        world.seed_resident(lane, _SD15, in_vram=True)
    for _ in range(2):
        await _top_up_queued(world, _SD15, count=_CROSS_CARD_QUEUED_FILLER_JOBS, pixels=512)
        await world.step()

    await _top_up_queued(
        world,
        _KREA2,
        count=_CROSS_CARD_QUEUED_RUN_JOBS,
        pixels=1024,
        sample_seconds=_CROSS_CARD_RUN_SAMPLE_SECONDS,
    )
    while not any(window.model == _KREA2.name for window in world.job_windows.values()):
        assert world.tick < 30, f"precondition: the first Krea2 job never dispatched. {world.state_dump()}"
        await _top_up_queued(world, _SD15, count=_CROSS_CARD_QUEUED_FILLER_JOBS, pixels=512)
        await world.step()

    head = make_job_pop_response(_FLUX.name, width=1024, height=1024, ddim_steps=4).model_copy(
        update={"ttl": _CROSS_CARD_HEAD_TTL_SECONDS}
    )
    await world.pop(head)
    head_id = str(head.id_)
    first_deferral_at: float | None = None
    for _ in range(_CROSS_CARD_ROW_TICKS):
        if world.dispatch_tick(head) is None:
            await _top_up_queued(
                world,
                _KREA2,
                count=_CROSS_CARD_QUEUED_RUN_JOBS,
                pixels=1024,
                sample_seconds=_CROSS_CARD_RUN_SAMPLE_SECONDS,
            )
        await _top_up_queued(world, _SD15, count=_CROSS_CARD_QUEUED_FILLER_JOBS, pixels=512)
        await world.step()
        if first_deferral_at is None and any(
            record.tick == world.tick
            and record.decision_kind is DecisionKind.VRAM_ADMISSION
            and record.subject == head_id
            and record.inputs.get("decision") == AdmissionDecision.DEFER_BUDGET
            for record in world.decision_records
        ):
            first_deferral_at = world.now
    return CrossCardRunSupplyRow(
        world=world,
        head=head,
        large_card_lane=large_card_lane,
        first_deferral_at=first_deferral_at,
    )


@pytest.mark.parametrize(
    "child_unload_leaks_mb",
    [pytest.param(0.0, id="unload-served"), pytest.param(_KREA2.weights_mb, id="unload-refused")],
)
async def test_mixed_cards_a_cold_heads_only_card_is_not_given_to_jobs_passing_it(
    child_unload_leaks_mb: float,
) -> None:
    """A cold head gets the only eligible card even as jobs for the resident model keep arriving.

    The head gets the card whether the child releases Krea2's idle copy or refuses the reclaim. After a
    refusal, Krea2 stays resident on the card, so queued Krea2 jobs need little additional memory.

    The budget defers the Flux head's preload while Krea2 holds the large card, the only card that can seat the
    head. Since the preload has not started, the scheduler cannot identify the head's card from a load in flight.
    After the first deferral, the skip budget limits how many Krea2 jobs can run ahead of Flux on the large
    card. Flux reaches the first step within the anti-starvation age plus one handover. The small card cannot
    seat Flux, so SD 1.5 jobs keep passing the head to run on the small card throughout the row.
    """
    row = await drive_run_supply_behind_a_cold_head_on_mixed_cards(child_unload_leaks_mb=child_unload_leaks_mb)
    world = row.world
    context = "Krea2 supply behind a cold Flux head on mixed cards"
    assert bool(world.unload_leaks) == (child_unload_leaks_mb > 0.0), (
        f"{context}: precondition: the child must refuse the reclaim only in the refused row. {world.state_dump()}"
    )
    head_id = str(row.head.id_)

    eligible_cards = world.scheduler._card_eligibility(row.head).eligible_card_indices
    assert set(eligible_cards) == {world.card_of_lane(row.large_card_lane)}, (
        f"{context}: precondition: only the large card may serve the Flux head, not card(s) "
        f"{sorted(eligible_cards)}. {world.state_dump()}"
    )
    assert row.first_deferral_at is not None, (
        f"{context}: precondition: the budget must defer the Flux head's preload. {world.state_dump()}"
    )

    head_window = world.job_windows.get(head_id)
    head_popped_at = world.popped_at[head_id]
    head_dispatched_at = head_window.dispatched_at if head_window is not None else world.now
    passed_on_its_card = [
        window
        for window in world.job_windows.values()
        if window.lane_id == row.large_card_lane
        and window.model == _KREA2.name
        and row.first_deferral_at <= window.dispatched_at < head_dispatched_at
    ]
    assert len(passed_on_its_card) <= _AFFINITY_MAX_SKIPS, (
        f"{context}: {len(passed_on_its_card)} Krea2 jobs were seated on the large card after the head's preload was "
        f"first deferred and before the head dispatched, past the skip budget of {_AFFINITY_MAX_SKIPS}. Dispatched at "
        f"{[round(window.dispatched_at - head_popped_at) for window in passed_on_its_card]} s after the head's pop. "
        f"{world.state_dump()}"
    )

    anti_starvation_seconds = ANTI_STARVATION_TTL_FRACTION * _CROSS_CARD_HEAD_TTL_SECONDS
    head_bound_seconds = anti_starvation_seconds + _CROSS_CARD_HANDOVER_SECONDS
    assert head_window is not None and head_window.sample_from is not None, (
        f"{context}: the Flux head never reached its first step in {_CROSS_CARD_ROW_TICKS} ticks. {world.state_dump()}"
    )
    head_wait = head_window.sample_from - head_popped_at
    assert head_wait <= head_bound_seconds, (
        f"{context}: the Flux head reached its first step {head_wait:.0f} s after its pop. The bound is the "
        f"{anti_starvation_seconds:.0f} s anti-starvation age plus {_CROSS_CARD_HANDOVER_SECONDS:.0f} s for the "
        f"handover. {world.state_dump()}"
    )

    filler_waits = {
        window.job_id[:8]: window.dispatched_at - world.popped_at[window.job_id]
        for window in world.job_windows.values()
        if window.model == _SD15.name and window.dispatched_at >= head_popped_at
    }
    filler_cards = {
        world.card_of_lane(window.lane_id) for window in world.job_windows.values() if window.model == _SD15.name
    }
    assert filler_waits and filler_cards == {0}, (
        f"{context}: precondition: SD 1.5 must run on the small card, not card(s) {sorted(filler_cards)}. "
        f"{world.state_dump()}"
    )
    unserved = [
        str(job.id_)[:8]
        for job in world._job_tracker.jobs_pending_inference
        if job.model == _SD15.name
        and str(job.id_) not in world.job_windows
        and world.now - world.popped_at[str(job.id_)] > _CROSS_CARD_FILLER_WAIT_SECONDS
    ]
    late = {job_id: wait for job_id, wait in filler_waits.items() if wait > _CROSS_CARD_FILLER_WAIT_SECONDS}
    assert not late and not unserved, (
        f"{context}: SD 1.5 job(s) waited past {_CROSS_CARD_FILLER_WAIT_SECONDS:.0f} s for the small card (late "
        f"{late}, still queued {unserved}), so jobs served by another card stopped passing the head. "
        f"{world.state_dump()}"
    )


async def test_defect_reinjection_a_cross_card_seat_on_the_cold_heads_card_starves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excluding only cards loading the cold head's model lets other jobs repeatedly take the head's only card.

    The test reintroduces the defect only in ``_cards_a_cold_head_waits_for``. The child refuses to release Krea2's
    idle copy, so Krea2 stays resident on the head's card. The scheduler admits queued Krea2 jobs without
    charging for an upload. The test checks that the budget deferred the head's preload and the child refused
    the reclaim. The head never dispatches. If the child releases the copy, the scheduler prices Krea2 jobs as
    fresh uploads. Head protection then blocks those jobs even without the exclusion.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_cards_a_cold_head_waits_for",
        lambda self, head_job: self._cards_loading_model(head_job),
    )
    row = await drive_run_supply_behind_a_cold_head_on_mixed_cards(child_unload_leaks_mb=_KREA2.weights_mb)
    world = row.world

    assert row.first_deferral_at is not None, (
        f"precondition: the budget must defer the Flux head's preload. {world.state_dump()}"
    )
    assert world.unload_leaks, f"precondition: the child must refuse the reclaim. {world.state_dump()}"
    assert world.dispatch_tick(row.head) is None, (
        f"the Flux head must never dispatch while Krea2 jobs are seated on its only card. {world.state_dump()}"
    )


async def test_defect_reinjection_a_departing_copy_credited_as_resident_starves_the_cold_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crediting a copy pending unload lets a job pass admission without a charge for the upload.

    The test reintroduces two defects. The exclusion in ``_cards_a_cold_head_waits_for`` allows Krea2 jobs on
    the head's card. ``HordeProcessInfo.device_copy_departing`` always returns false, so the scheduler credits
    the departing copy as resident. The child releases the copy. Each Krea2 job dispatches in the same pass as
    the unload and requires a full upload. The head never dispatches.
    """
    monkeypatch.setattr(
        InferenceScheduler,
        "_cards_a_cold_head_waits_for",
        lambda self, head_job: self._cards_loading_model(head_job),
    )
    monkeypatch.setattr(HordeProcessInfo, "device_copy_departing", property(lambda self: False))
    row = await drive_run_supply_behind_a_cold_head_on_mixed_cards()
    world = row.world

    assert row.first_deferral_at is not None, (
        f"precondition: the budget must defer the Flux head's preload. {world.state_dump()}"
    )
    assert not world.unload_leaks, f"precondition: the child must serve the reclaim. {world.state_dump()}"
    assert world.dispatch_tick(row.head) is None, (
        f"the Flux head must never dispatch while Krea2 jobs are credited with a departing copy. {world.state_dump()}"
    )
