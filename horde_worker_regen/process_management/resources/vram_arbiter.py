"""The single VRAM arbiter: one authority that prices every device-memory request against measured truth.

The worker's device VRAM is contended by several independent consumers (model preloads, monolithic
dispatch, the disaggregated encode/sample/decode lanes, post-processing, safety, and cross-job retention).
Historically each priced the card with its own arithmetic and its own free-VRAM read, which under WDDM
demand-paging (where the driver silently spills an over-commit to host RAM and keeps reporting healthy
free VRAM) cannot be reconciled into one coherent admission picture. This module concentrates that
decision into a single object that reasons about one frozen measurement per control-loop cycle.

The arbiter separates four concerns deliberately:

- Measurement arrives from outside as a :class:`MeasuredVramSnapshot`, assembled once per control-loop
  iteration from figures the parent already holds. The arbiter performs no NVML reads and imports no
  torch: it is pure decision state in the torch-free parent.
- Estimation prices a candidate request's marginal device cost. The caller supplies the priced delta
  (or a stage's static spike figure); an unpriceable candidate is charged nothing, matching the
  predictive gate's admit-on-unknown-cost contract.
- Arbitration evaluates the measured-truth admission identity (see
  :mod:`~horde_worker_regen.process_management.resources.admission_identity`) plus the concurrent-sampling
  headroom, and resolves an actuator escalation ladder. A disaggregated encode/decode stage dispatch is the
  one demand priced by neither arithmetic: it targets a process already resident on the card and is never
  withheld, because the concurrent-sampling gate downstream is the pipeline's real admission point.
- Actuation is expressed as :class:`ActuatorCommand` values on the verdict. The arbiter itself executes
  nothing: it describes what would relieve the pressure through a :class:`VramActuator` and leaves the
  doing to that caller.

Admission reasons from device truth, not from a book. A request FITS iff its candidate outstanding cost fits
the frozen device-free reading net of the outstanding reservations the reading does not yet reflect and the
one noise buffer. Because the free reading already contains the shared baseline, every foreign allocation, and
every materialised worker load, there is no separate committed floor, no baseline term, and no foreign-pressure
concept: those quantities are physically inside the reading. The verdict for a request follows from why it
does or does not fit:

- A candidate that fits available room is admitted, even while a reclaim episode is running on the card: the
  episode exists to make room for demands that do NOT fit, and a fitting demand never waits on it.
- A candidate whose weights already occupy VRAM on its target process admits directly (dispatching materialises
  nothing new; its footprint is already physically in the free reading), the whole-card analogue of the
  disaggregated stage dispatch a resident lane never withholds.
- A non-head request that fits is still withheld when admitting it would leave the true head of queue unable to
  fit its own known demand: the head took precedence, so a line-skipper may not consume the room the head
  needs. This is queue priority, not a memory shortfall, so it defers with no reclaim.
- A candidate that does not fit DEFERS with an actuator ladder sized to relieve the deficit, and re-asks once
  the reclaim owner has freed the room (verified at device level). A head starved past a short grace whose
  remaining deficit is exactly its own idle sibling contexts (a bare CUDA context weight eviction cannot
  reclaim, freed only when the process exits) escalates to a verified context teardown: it DEFERS with a
  REDUCE_LIVE_CONTEXTS actuation and re-asks once the room frees.
- A candidate that cannot fit an even fully-cleared card DENIES: no escalation on this card could seat it,
  unless it clears the achievable ceiling by so little that the prediction is the likelier explanation (see
  :data:`_CEILING_ATTEMPT_OVERSHOOT_FRACTION`), where one real load settles it instead.
- A staged job that has a partial-load seat (:attr:`VramRequest.partial_seat_mb`) and does not fit at its
  full charge FITS at that seat ahead of every other non-fitting path, once the card has nothing left to
  reclaim and the seat fits the reading, whether or not the full charge is under the ceiling. ComfyUI serves it
  by loading a share of its weights, and room beyond a converged card only arrives if another tenant frees it.
- A partial seat or a measured attempt for a job whose grant has a non-weight reserve
  (:attr:`VramRequest.sampling_reserve_mb`) DEFERS while the measured free net of the outstanding reservations
  is below that reserve. The child's load keeps the reserve free, so with less than that on the card every
  weight stays in host RAM and the activation alone goes over the card.
- A card with no device-free reading yet DEFERS with a throttled diagnostic: the primary admission input is
  absent, so the arbiter neither denies nor fabricates a fictional free figure; it waits for the next reading.

Admission does not overcommit on arithmetic alone, with one bounded, evidence-seeking exception. A head that
has starved past :data:`_STARVATION_DIAGNOSTIC_SECONDS` at a converged-empty card (no worker reservations, no
worker-resident model, nothing left for make-room to reclaim), whose demand is under the achievable ceiling
(possible on this card in principle) yet misses the instantaneous available reading by no more than
:data:`_MEASURED_ATTEMPT_BAND_MB`, is admitted for exactly one real load so measured reality decides rather than
the conservative static prediction: a success teaches the learned peak the true figure, a failure is the
strongest possible evidence and arms the ceiling hold. The attempt rides the ordinary FITS path, so every
downstream safety applies unchanged, and it fires at most once per head-starvation episode. A shortfall beyond
the band, or a card with reclaim still to do, keeps deferring. A grant that has a non-weight reserve is
attempted only once the measured free net of the outstanding reservations holds that reserve: the child's partial
load leaves room for the activation out of what the card has, and cannot leave room the card does not have.

The same one real load is reached from the other side of the arithmetic. A head at a converged-empty card whose
predicted demand sits *above* the achievable ceiling by no more than
:data:`_CEILING_ATTEMPT_OVERSHOOT_FRACTION` of that ceiling, and which no other card could seat, is admitted
once rather than denied. There the DENY would be terminal and self-confirming: it drops the model from the
offer, the ceiling hold that follows only lifts on a candidate below the ceiling, and a static prediction never
moves, so a card that provably serves the model is priced out of it forever on a figure nothing measured. An
overshoot beyond the allowance still denies outright, with no doomed attempt.

Absent that escape hatch, a head that never becomes admittable while the device is idle is caught by the
structural-queue-wedge recovery supervisor (the deadlock detector feeding the worker recovery coordinator),
which soft-resets the pools and, failing that, faults the wedged jobs non-retryably so the horde reissues them
elsewhere. Before that, a genuinely-parked head past :data:`_STARVATION_DIAGNOSTIC_SECONDS` emits a warning
naming the arithmetic and increments :attr:`VramArbiter.starvation_diagnostics`, so the inequality is in the
log for the post-mortem.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Protocol

from loguru import logger
from strenum import StrEnum

from horde_worker_regen.process_management.resources.admission_identity import (
    _ADMISSION_NOISE_BUFFER_MB,
    AdmissionRoom,
    AdmissionVerdict,
    RoomRungKind,
    TenantLane,
    admission_room,
    evaluate_admission,
)
from horde_worker_regen.process_management.resources.device_free_governor import GovernorState
from horde_worker_regen.process_management.resources.device_memory_source import ReadingProvenance

_FIRST_PARTY_TEARDOWN_GRACE_SECONDS = 10.0
"""Age (seconds) a head must be the undispatched head of an idle device before its own idle sibling contexts
are torn down, when those contexts provably hold the entire remaining deficit and nothing else can free it.

This is a short grace, not the diagnostic threshold. When weight reclaim is exhausted, no physically-available
VRAM exists to admit into, and the deficit is exactly the head's own idle sibling contexts (a bare CUDA context
weight eviction cannot reclaim), no alternative remedy can arrive: evicting a model or releasing a cache frees
nothing the contexts hold, and a busy sibling finishing does not surrender its context. Waiting past this point
is pure idle-card loss, so the escalation fires quickly. The grace exists only to ride out transient state
churn and measurement noise (a sibling about to pick up work, a snapshot mid-reconciliation), not to wait for a
remedy that cannot come. Rapid large/small model alternation is damped on the pop side by
``large_model_switch_min_seconds`` and the re-entry cooldown, not by lengthening this timer."""

_STARVATION_DIAGNOSTIC_SECONDS = 60.0
"""Age (seconds) past which a head-of-queue request that keeps deferring with no verified progress emits a
diagnostic warning naming the full admission arithmetic. This is observability, not an admit path: the head
stays queued. The structural-queue-wedge recovery supervisor is the mechanism that actually reroutes a
never-admittable idle-device head (it soft-resets the pools at the wedge horizon and then faults the wedged
jobs non-retryably for horde reissue); this warning is a slower, self-explaining backstop that fires if such a
head is somehow still parked, so the arithmetic is in the log for the post-mortem. It is also the age at which
the measured-attempt escape hatch (see :data:`_MEASURED_ATTEMPT_BAND_MB`) becomes eligible: a head this starved
has exhausted every reclaim, so a close-but-no arithmetic verdict on a card the worker has nothing left to free
is the moment to let one real load decide rather than defer indefinitely."""

_MEASURED_ATTEMPT_BAND_MB = 1024.0
"""How far (MB) a predicted candidate may sit above a measured figure before the gap stops reading as
prediction error.

The measured-truth identity refuses on arithmetic (candidate > available), but a static sampling-VRAM
prediction is deliberately conservative relative to a model's true peak, and the instantaneous device-free
reading oscillates as foreign (desktop/OS) VRAM breathes. This is the width of that combined uncertainty:
wide enough to cover ordinary prediction conservatism, narrow enough that a genuinely oversized demand is not
mistaken for it.

It sizes the *ceiling* attempt allowance (:data:`_CEILING_ATTEMPT_OVERSHOOT_CAP_MB`), where it decides between
one real load and a terminal DENY. It deliberately does not gate the within-available attempt on a
converged-empty card: there, available cannot improve, so a shortfall of any size leaves the same two options
and no third one to wait for. See
:meth:`~horde_worker_regen.process_management.resources.vram_arbiter.VramArbiter._measured_attempt_eligible`.
The demand there is bounded from above by the achievable ceiling instead, which is the test that separates a
load that is possible on this card from one that never is."""

_CEILING_ATTEMPT_OVERSHOOT_FRACTION = 0.10
"""Fraction of a card's achievable ceiling by which a candidate may exceed it and still earn one real load
attempt instead of an outright DENY.

The ceiling test compares a *predicted* candidate against a measured ceiling, and the prediction carries
error the ceiling does not: a static per-baseline figure with no measurement behind it can sit a few hundred
MB above what the model really needs. A small card is where that error decides everything, because the
overshoot only has to be a few percent of the card to cross the ceiling and turn a permanent DENY into a
model dropped from the offer (the ceiling hold then never lifts, since lifting needs a candidate below the
ceiling and the prediction never moves). Scaling the tolerance with the ceiling keeps it proportionate: a
fixed MB allowance is a quarter of a 4 GB card and a rounding error on a 48 GB one.

Ten percent is the width that covers ordinary prediction error without covering a genuine misfit. A candidate
beyond it is not a card that might hold it after all; it DENIES with no attempt, so an absurd demand (twice
the card) never gets a doomed load."""

_CEILING_ATTEMPT_OVERSHOOT_CAP_MB = _MEASURED_ATTEMPT_BAND_MB
"""Absolute ceiling-overshoot allowance (MB), capping :data:`_CEILING_ATTEMPT_OVERSHOOT_FRACTION` on a large
card. Pinned to the same uncertainty band the within-available measured attempt uses so the two attempt paths
express one policy: past this much unexplained demand, the worker stops believing the gap is prediction error.
On a big card the proportional allowance would otherwise open a multi-GB attempt window, which is a size no
prediction error plausibly reaches."""

_CONVERGED_EMPTY_RESERVATION_EPSILON_MB = 1.0
"""Slack (MB) below which the net outstanding worker reservations count as zero when judging a card
converged-empty. The reservations are whole admitted plans (a preload staged, a dispatch admitted); a truly
empty card nets to 0.0 after the head's own plan is subtracted, and this epsilon only absorbs float noise."""


class VramRequestKind(StrEnum):
    """The kind of device-memory demand a request represents.

    The kind selects which arithmetic prices it: the disaggregated sampling gate reasons about concurrent
    activation headroom, every other kind about the measured-truth admission identity.
    """

    PRELOAD = "preload"
    """A model preload (weights brought toward a target process)."""
    MONOLITHIC_DISPATCH = "monolithic_dispatch"
    """A whole-job dispatch onto an inference process that samples, decodes, and post-processes in one."""
    DISAGG_ENCODE = "disagg_encode"
    """A disaggregated text-encode or VAE-encode stage on the component service or image lane."""
    DISAGG_SAMPLE = "disagg_sample"
    """A disaggregated UNet sampling stage; priced against concurrent-sampling headroom."""
    DISAGG_DECODE = "disagg_decode"
    """A disaggregated VAE-decode stage (plus any bundled post-processing) on the image lane."""
    PP_JOB = "pp_job"
    """A post-processing chain on the dedicated post-processing lane."""
    SAFETY_LOAD = "safety_load"
    """A safety-model load onto the GPU safety context."""
    SAFETY_CHECK = "safety_check"
    """One safety evaluation's transient growth on an on-GPU safety process already holding its weights."""


class LaneRungGrade(StrEnum):
    """Where a starved head's starvation episode stands with the service-lane rungs it has been given."""

    NO_RUNG = "no_rung"
    """No lane rung has been applied for the head in this episode, so the first waits out the teardown grace."""
    AWAITING_GRADE = "awaiting_grade"
    """A lane rung was applied and its lane has not yet been seen to exit with the card read afterwards."""
    GRADED = "graded"
    """The last applied lane rung is graded, so the next is offered without waiting the grace again."""


class VramDisposition(StrEnum):
    """The outcome class of a verdict."""

    FITS = "fits"
    """The candidate fits available room, is a no-op onto already-resident weights, or the arbiter has no
    device state yet and relaxed to admit on the predictive path."""
    DEFER = "defer"
    """The candidate does not fit (or is withheld to protect the head, or has no device-free reading yet);
    any actuations are attached to relieve pressure and the request re-asks."""
    DENY = "deny"
    """The demand is structurally impossible even after full escalation (it cannot fit an empty card)."""


class ActuatorCommandKind(StrEnum):
    """A pressure-relief action the arbiter would take, expressed but never executed."""

    RELEASE_CACHE = "release_cache"
    """Ask an idle lane to release its cached allocator reservation back to the device."""
    EVICT_IDLE_MODEL = "evict_idle_model"
    """Evict an idle VRAM-resident model to reclaim its weights."""
    EVICT_COLDEST_IDLE_MODEL = "evict_coldest_idle_model"
    """Evict the single coldest idle inference resident on the card, for a lane tenant that needs no slot."""
    REDUCE_LIVE_CONTEXTS = "reduce_live_contexts"
    """Reduce the live inference context count so a retained per-context reservation returns to the device."""
    PAUSE_VAE_LANE = "pause_vae_lane"
    """Temporarily stop an idle VAE service lane so its CUDA context returns to the device."""
    PAUSE_COMPONENT_LANE = "pause_component_lane"
    """Temporarily stop an idle component service lane so its CUDA context returns to the device."""
    DEMOTE_SAFETY_WEIGHTS = "demote_safety_weights"
    """Move the safety process's resident weights to host RAM in place, keeping its context and the process."""
    CYCLE_SAFETY_OFF_GPU = "cycle_safety_off_gpu"
    """Cycle the safety model off the GPU to reclaim its context."""
    PAUSE_POST_PROCESS_LANE = "pause_post_process_lane"
    """Stop the idle post-processing lane so its CUDA context and resident models return to the card; a
    starved-head rung, taken after weight reclaim and idle-context teardown have nothing left."""
    PAUSE_UTILITIES_LANE = "pause_utilities_lane"
    """Stop the idle image-utilities lane so its CUDA context returns to the card; the last starved-head rung."""


@dataclass(frozen=True)
class ActuatorCommand:
    """One described pressure-relief action, targeted at a card and optionally a specific process."""

    kind: ActuatorCommandKind
    device_index: int | None
    target_process_id: int | None = None


@dataclass(frozen=True)
class HeadReclaimContext:
    """The head a described eviction or context reduction acts on behalf of.

    An EVICT_IDLE_MODEL spares the head's own target slot and its model; a REDUCE_LIVE_CONTEXTS collapses the
    card to ``max_resident``, the depth the verdict's rejected peak sized, protecting the head's model. Carried
    alongside the commands by whoever executes a verdict, so an actuator never has to recover the head from
    ambient state.
    """

    model: str | None
    target_process_id: int
    max_resident: int | None
    beneficiary: str | None = None
    """The id of the job a lane pause taken for this head serves; the reclaim ladder keeps the lane down until
    that job is served or gone. None books the pause with no beneficiary."""
    shortfall_mb: float | None = None
    """The room (MB) the head's verdict lacks, so an idle-model eviction for the head can cover it in one unload.
    None when the verdict has no shortfall."""


class VramActuator(Protocol):
    """The execution surface a caller supplies to run the pressure-relief commands a verdict describes.

    The arbiter reasons in the torch-free parent and executes nothing; the worker component that owns process
    state implements this Protocol and the adapter drives it once per deferred verdict. Each method maps one
    :class:`ActuatorCommandKind` onto the worker mechanism that already performs it (allocator-cache release,
    idle-model eviction, live-context reduction, safety off-GPU cycling) and reports whether it acted.
    """

    def release_cache(self, process_id: int) -> bool:
        """Ask one idle lane to release its cached allocator reservation back to the device."""
        ...

    def evict_idle_model(
        self,
        device_index: int | None,
        *,
        for_head_of_queue: bool,
        head: HeadReclaimContext | None = None,
    ) -> bool:
        """Evict an idle VRAM-resident model on the card to reclaim its weights, sparing ``head`` when given."""
        ...

    def evict_coldest_idle_model(self, device_index: int | None, *, shortfall_mb: float | None = None) -> bool:
        """Unload the one coldest idle inference resident on the card; report whether an unload was issued.

        Never a post-processing lane's models and never a busy or in-progress model. One verified step at a time
        is the ladder's style, and a lane tenant never needs a slot, so the head-shaped sweep is the wrong tool
        for it. With ``shortfall_mb``, the smallest idle resident that covers it alone goes ahead of the coldest.
        """
        ...

    def reduce_live_contexts(self, device_index: int | None, *, head: HeadReclaimContext | None = None) -> bool:
        """Reduce the live inference-context count to the depth ``head`` sized; a no-op without a head."""
        ...

    def pause_vae_lane(self, device_index: int | None) -> bool:
        """Pause an idle VAE service lane so its CUDA context returns to the card."""
        ...

    def pause_component_lane(self, device_index: int | None) -> bool:
        """Pause an idle component service lane so its CUDA context returns to the card."""
        ...

    def restore_vae_lane(self, device_index: int | None) -> bool:
        """Restore a VAE service lane this reclaim path previously paused."""
        ...

    def restore_component_lane(self, device_index: int | None) -> bool:
        """Restore a component service lane this reclaim path previously paused."""
        ...

    def demote_safety_weights(self, device_index: int | None) -> bool:
        """Move the safety process's resident weights to host RAM in place, keeping its context."""
        ...

    def cycle_safety_off_gpu(self, device_index: int | None) -> bool:
        """Cycle the safety model off the GPU to reclaim its context."""
        ...

    def pause_post_process_lane(self, device_index: int | None) -> bool:
        """Stop the idle post-processing lane so its context returns to the card."""
        ...

    def pause_utilities_lane(self, device_index: int | None) -> bool:
        """Stop the idle image-utilities lane so its context returns to the card."""
        ...


@dataclass(frozen=True)
class VramRequest:
    """One priced demand on a device's VRAM, evaluated against the frozen cycle snapshot.

    ``candidate_delta_mb`` is the request's marginal device cost net of any weights already resident in the
    target process. None means the caller could not price it: the arbiter then charges nothing, so an
    unpriceable candidate is never denied by the measured identity. ``sampling_peak_mb`` is only consulted
    for :attr:`VramRequestKind.DISAGG_SAMPLE`, where the concurrent-sampling headroom sums whole-process
    peaks rather than marginal deltas.
    """

    kind: VramRequestKind
    job_label: str
    baseline: str | None
    device_index: int | None
    target_process_id: int | None = None
    candidate_delta_mb: float | None = None
    candidate_held_mb: float = 0.0
    """What the candidate's own job already holds on the target process (MB), netted out of
    ``candidate_delta_mb``: a staged child's encode set and any partial copy of its weights at clearance.

    Only the achievable-ceiling test reads it. An emptied card releases those holdings too, so the job's whole
    need against that ceiling is the outstanding charge plus this figure, while every test against the card as
    it stands keeps the outstanding charge alone. Zero for every request that is not netted that way."""
    candidate_weights_mb: float | None = None
    accepted_work: bool = False
    """Whether the worker already accepted this job from the service and tracks it locally.

    Accepted work whose checkpoint weights fit an emptied card may receive the same bounded measured-load
    attempt as a small prediction miss even when its activation-inclusive prediction is farther above the
    static ceiling. Untracked planning probes and malformed synthetic requests leave this false and retain the
    conservative overshoot allowance.
    """
    candidate_already_resident: bool = False
    """True when the candidate's weights are already materialised in VRAM on the target process, so admitting
    this request adds no new device footprint. A dispatch or preload onto an already-resident idle model moves
    nothing: its weights are already physically inside the device-free reading and its next activation is the
    monolithic status quo the card has already demonstrated it holds. Such a request is admitted directly, the
    same way a disaggregated stage dispatch to a resident lane is never withheld, because a resident model's own
    footprint can legitimately push the device-free reading below the candidate's activation cost, which would
    otherwise deny a dispatch that needs no memory. Set only when the target genuinely holds the weights in
    VRAM; a RAM-staged load whose weights materialise on dispatch leaves it False so the identity prices the
    materialisation."""
    own_planned_unmaterialized_mb: float = 0.0
    """The portion (MB) of the device's outstanding reservations attributable to this request's own target,
    netted out of the identity so a re-ask can never block on itself. A preload that was admitted, recorded a
    reservation, and then had its target reclaimed or its process die before the load materialised leaves that
    reservation outstanding until the overlay reconciles; if the head re-asks the same load while the reservation
    lingers, the unnetted identity would subtract the load's own reservation from its own available room and
    defer forever on its own footprint. Subtracting the target's own outstanding reservation makes the request's
    load count at most once, while every other unit's reservation stays fully charged."""
    own_dispatch_unmaterialized_mb: float = 0.0
    """The portion (MB) of the device's outstanding reservations that is this request's own dispatch-flow
    entry: the staging charge booked when the job was dispatched under the clearance lease, still outstanding
    when the same job is re-priced at its full peak at clearance. The candidate delta already carries that
    job's whole materialisation, so its own staging entry is netted out the same way its own preload plan is;
    it is carried separately because it is not part of the preload share and so must not be folded into that
    share's single netting. Zero for every request that is not re-pricing its own dispatched job."""
    sibling_staging_relief_mb: float = 0.0
    """The part (MB) of other staged waiters' dispatch-flow charges that describes nothing still to come.

    A staging charge stands for the encode a staged job has yet to allocate. Once a waiter's encode is done
    what it holds is inside the device-free reading, so the rest of its charge is netted out here, and while
    it still encodes the part it already holds is. Only the clearance re-price sets it. It is zero for every
    other request and never covers a waiter that has been cleared."""
    is_head_of_queue: bool = False
    head_job_id: str | None = None
    """The head job's stable unique id, paired with the device index to key the measured-attempt one-shot.

    None falls back to :attr:`job_label` (the model), which is unique enough within a single evaluation but not
    across two jobs of the same model, so the scheduler passes the job id proper. Only consulted for the
    measured-attempt escape hatch.
    """
    measured_attempt_in_progress: bool = False
    """True when the scheduler has already begun a measured load attempt for this head (it tagged the job on a
    prior admit). The arbiter then keeps admitting the request so the preload -> dispatch progression completes
    without a fresh one-shot: the attempt is underway and re-gating it mid-load would strand a job the card is
    already loading. Distinct from the first emission, which the one-shot set gates. Left False for every
    ordinary request."""
    measured_attempt_already_spent: bool = False
    """True when this accepted job has already used its measured attempt on this device in an earlier
    execution attempt. Unlike the arbiter's in-memory emission set, this fact is owned by the job tracker and
    therefore survives arbiter replacement. An active continuation takes precedence; otherwise a spent
    job/device pair falls through to the ordinary denial or deferral path."""
    candidate_measured: bool = False
    """Whether the candidate has a trusted measurement of this job's sampling peak (the learned key has
    enough observations). A job the hardware has demonstrated at that peak misses the instantaneous reading
    by the room its own staged encoder holds and the backend will evict, not by an unseen tenant, so its one
    real load waits the card's probe delay rather than the starvation horizon a larger shortfall implies."""
    wddm_paging_active: bool = False
    """Whether the driver is demand-paging the worker's own allocations on this card. A measured attempt is
    judged by what the card reports, and a paging card reports free memory it does not have, so an attempt
    made then decides by dying rather than by measurement."""
    partial_seat_mb: float | None = None
    """The job's whole need (MB) when ComfyUI loads its checkpoint partially, or None when the job has no such
    seat. Set by clearance alone, for an extra-large job without LoRAs off a paging card.

    Consulted only where the full need does not fit the reading: the seat admits once the card has nothing left
    to reclaim and the seat fits, since past that point the full need only fits if another tenant frees room."""
    sampling_reserve_mb: float | None = None
    """The non-weight memory (MB) the job's grant carries, the room the child's load leaves free for the
    activation (:func:`~horde_worker_regen.process_management.scheduling.admission.pricing.sampling_reserve_mb`), or
    None when the request carries none. Set by clearance alone, which hands the figure to the child.

    A partial seat or a measured attempt admits only where the measured free net of the outstanding reservations
    holds this figure. Below it the child's load keeps every weight in host RAM and the activation still goes over
    the card."""
    head_outstanding_mb: float | None = None
    """For a non-head request, the true head of queue's priced outstanding demand (MB) on this device, or None
    when unknown or when this request is itself the head. Head protection: a non-head request that fits is still
    withheld when admitting it would leave less than this room, because the head took precedence and the
    line-skipper may not consume the space the head needs. None skips the check (the head's demand is unknown at
    this seam), degrading to admitting the non-head."""
    first_of_kind: bool = False
    starved_seconds: float = 0.0
    """Seconds this head has waited where waiting could not help, timing the starvation diagnostic, the
    first-party context teardown grace and the measured-load probe; zero when a live job holds the card (the
    head is then queued behind live work, not starved).

    For an undispatched head it is the head-starvation clock. For a staged waiter at clearance it is the
    clearance clock: seconds held with no other grant on its card and no eviction in flight. A rung applied for
    the waiter leaves it running until the rung's room shows in the card's measured free, which restarts it."""
    probe_after_seconds: float = _FIRST_PARTY_TEARDOWN_GRACE_SECONDS
    """How long the head must have starved before the measured-load probe may fire at a converged-empty card.
    The teardown grace by default (once the ladder is empty, waiting longer buys nothing); the scheduler sets
    it from the card's ``measured_load_probe_seconds``. A request with
    :attr:`sole_residency_holder` set does not wait for it."""
    attempt_deadline_seconds: float | None = None
    """For a staged waiter, the :attr:`lease_wait_seconds` reading by which its measured-load probe must be
    eligible, so it comes before the child's lease-acquire timeout makes the same load unpriced. None for a head
    with no lease timeout."""
    lease_wait_seconds: float | None = None
    """For a staged waiter, seconds since its child first asked for clearance, the clock its lease-acquire timeout
    runs on. Nothing but the grant stops it. None outside clearance."""
    sole_residency_holder: bool = False
    """Whether a staged waiter holds its card alone, so waiting cannot change the reading behind its refusal.

    True when the card's teardown (rung-2) residency is for the waiter's own model, the card does not have another
    inference process, neither other work on the card nor a rung applied for the waiter can still free room, and
    the driver is not paging the worker's allocations. Such a waiter does not wait out :attr:`probe_after_seconds`.
    Only clearance sets it."""
    sampling_peak_mb: float | None = None
    active_sampling_peaks_total_mb: float | None = None
    """The live sum (MB) of the in-flight disaggregated sampling peaks at the moment of this request, for
    :attr:`VramRequestKind.DISAGG_SAMPLE`. None defers to the cycle-frozen
    :attr:`DeviceVramState.active_sampling_peaks_total_mb`; the disaggregation orchestrator supplies the live
    figure so a peak booked earlier in the same tick is counted before the cycle snapshot is next refrozen."""
    has_reclaimable_idle_model: bool = False
    """True when an idle resident model on the card could be evicted to reclaim its weights for this request."""
    has_reclaimable_idle_tenancy: bool = False
    """Whether an idle lane on the card holds tenancy with weights on the device that the parent can unload but
    the arbiter cannot name as a resident model: warm components held between jobs, or a slot parked on a preload
    whose dispatch never came. Tenancy that lives only in host RAM does not count, since unloading it returns no
    VRAM. The scheduler reclaims it through its own actuator once the head's hold stands; while it exists the
    card is not converged-empty, so the measured-load probe waits for that reclaim rather than loading over
    it."""
    spared_idle_process_ids: frozenset[int] = frozenset()
    """The idle inference lanes on the card whose resident copy the VRAM sweep spares for this request, such as a
    rung-1 run's copy while the run has a next job. The admission room does not permit a rung on them, and while
    any is listed the card is not converged-empty, so a measured load is not attempted beside a copy the sweep
    keeps."""
    can_reduce_live_contexts: bool = False
    """True when reducing the live inference-context count is a warranted remedy for this head's over-commit."""
    idle_contexts_teardownable: bool = False
    """True when idle sibling inference contexts (a bare CUDA context, neither the head's own target slot nor a
    busy process) exist that a teardown could reclaim for this head. Distinct from ``can_reduce_live_contexts``:
    that flag is the ordinary activation-peak warrant, which a bare-context over-commit (idle siblings holding
    no evictable model or cache) does not trip, so a head whose remaining deficit is exactly those contexts
    would defer forever. This lets a head starved past the teardown grace escalate to a verified context
    teardown regardless of that warrant. Both a preload/whole-card head and a monolithic-dispatch head set it
    when they are the true head of queue; an ordinary (un-starved) dispatch and a line-skip never reach the
    escalation."""
    allow_idle_service_lane_reclaim: bool = False
    """Whether a re-checked PP drain head may borrow one idle disaggregation service-lane context.

    False on the first admission rejection, while existing cache/model reclaim is still being attempted. The
    PP orchestrator enables it only on a fresh measured re-check that remains non-fitting, so a reversible lane
    pause is an escalation after the softer actions rather than a competing first response."""
    lane_reclaim_permitted: bool = True
    """Whether policy lets a starved head stop an idle service lane (post-processing, safety off-GPU, the
    utilities lane) once weight reclaim and idle-context teardown have nothing left. The operator's out for
    the lane rungs; the per-lane flags on the device state still decide whether each lane is pausable now."""
    lane_rung_grade: LaneRungGrade = LaneRungGrade.NO_RUNG
    """How far the head's starvation episode has got with its lane rungs. Only clearance sets it.

    Applying a rung stops the waiter's clock, so the clock cannot space later rungs. A lane process exits
    within a fraction of a second of its pause, and a fresh grace per rung would leave the card idle for the
    whole of each one."""


@dataclass(frozen=True)
class DeviceVramState:
    """The frozen per-device measurement the arbiter prices a cycle's requests against.

    The admission identity reads the truthful device-free reading, the outstanding reservations, the device
    total (to size the noise buffer), and the noise buffer itself. The concurrent-sampling headroom reads the
    device total net of baseline, the fixed per-process overhead, the marginal per-context cost, the live
    context counts, the operator reserve, the lane decode spike, and the in-flight sampling peaks. The
    committed-ledger fields (``committed_vram_mb``, ``committed_is_stale``) and the governor fields
    (``governor_state``, ``reclaim_unresolved``) are retained for the sampling-headroom path, diagnostics, and
    telemetry consumers; the admission path does not read them.
    """

    total_vram_mb: float | None
    """Raw device total VRAM (MB), or None at cold start; used to size the noise buffer and the sampling
    headroom, and to judge structural impossibility."""
    baseline_mb: float
    """The reconciler's measured shared-device baseline (MB); read by the sampling-headroom path only."""
    committed_vram_mb: float
    """The worker's committed-VRAM ledger sum (MB); retained for diagnostics and telemetry, not admission."""
    planned_unmaterialized_mb: float
    """Outstanding reservations (MB): work admitted (preload staged, dispatch admitted) whose allocation the
    device-free reading does not yet reflect, decayed per target as each materialises. Summed across every
    admission flow; the requester's own outstanding reservation is netted out per request via
    :attr:`VramRequest.own_planned_unmaterialized_mb`."""
    committed_is_stale: bool
    """True when a committed-ledger contributor's report has aged past the staleness bound; retained for
    diagnostics and telemetry, not admission."""
    preload_planned_unmaterialized_mb: float = 0.0
    """The preload-flow share (MB) of :attr:`planned_unmaterialized_mb`: charges for admitted loads still
    staged in system RAM, whose VRAM materialisation happens only when their dispatch is later admitted
    against fresh measured truth. Two request classes are priced net of this share because ordering
    guarantees they commit VRAM before any staged load can: a drain-side request (post-processing of an
    already-sampled job, whose completion is what frees the room a staged load waits on) and the true head
    of queue (every staged sibling's dispatch admission necessarily follows the head's). Charging either the
    staged plans is a circular wait, not protection. Dispatch-flow reservations (in-flight sampling about to
    spike) stay fully charged for every requester."""
    noise_buffer_mb: float = _ADMISSION_NOISE_BUFFER_MB
    """The admission noise margin (MB) subtracted from the device-free reading, derived per device at snapshot
    assembly from the total via :func:`admission_noise_buffer_mb` so it scales with card capacity; direct
    construction defaults to the floor."""
    per_process_reserved_mb: Mapping[int, float] = field(default_factory=dict)
    """Live GPU processes' measured allocator reservation (MB) keyed by process id; carried for diagnostics."""
    idle_process_ids: frozenset[int] = frozenset()
    """Process ids whose lane is idle (a valid RELEASE_CACHE target)."""
    busy_process_ids: frozenset[int] = frozenset()
    """Process ids actively working (never a RELEASE_CACHE target); kept for the boundary invariant."""
    num_loaded_inference_processes: int = 0
    """Inference processes holding a model on this card (drives the extra-context count)."""
    safety_context_count: int = 0
    """Number of on-GPU safety contexts on this card."""
    safety_reclaim_allowed: bool = False
    """Whether policy permits moving this card's safety context off-GPU to relieve admission pressure."""
    safety_weights_demotable: bool = False
    """Whether this card's safety process currently holds its weights on the device and policy permits
    demoting them to host RAM in place (the cheap rung below cycling the context off the card)."""
    post_process_context_count: int = 0
    """Number of on-GPU post-processing contexts on this card."""
    vae_lane_context_count: int = 0
    """Number of on-GPU VAE/image-lane contexts on this card."""
    vae_lane_reclaim_allowed: bool = False
    """Whether a VAE service lane on this card is live, idle, and policy-owned by no existing pause."""
    component_lane_context_count: int = 0
    """Number of on-GPU component/text-encode contexts on this card."""
    component_lane_reclaim_allowed: bool = False
    """Whether a component service lane on this card is live, idle, and policy-owned by no existing pause."""
    per_process_overhead_mb: float = 0.0
    """Fixed device overhead (MB) of the first/sole CUDA context."""
    marginal_mb: float = 0.0
    """Marginal device cost (MB) of each additional resident context."""
    vram_reserve_mb: float = 0.0
    """The operator's configured per-step sampling activation margin (MB)."""
    vae_lane_decode_spike_mb: float = 0.0
    """The image lane's concurrent tiled-decode spike (MB) reserved out of sampling headroom."""
    active_sampling_peaks_total_mb: float = 0.0
    """Sum of the in-flight disaggregated sampling peaks (MB) already admitted on this card."""
    governor_state: GovernorState | None = None
    """The device-free governor's committed state for this card, or None when it has not sampled yet; carried
    for diagnostics and telemetry, not admission."""
    device_free_mb: float | None = None
    """The parent's device-level free VRAM (MB) for this card, or None before the first read. The primary
    admission input: a request FITS iff its candidate fits ``device_free_mb - outstanding_reservations -
    noise``. None yields a throttled-diagnostic DEFER, never a denial or a fabricated figure, until
    ``device_free_unavailable`` says no reading is coming."""
    device_free_provenance: ReadingProvenance | None = None
    """How far ``device_free_mb`` describes the card, or None with no reading. Carried so a verdict's reader
    can tell a device-wide figure from a process-local or host-memory one."""
    device_free_unavailable: bool = False
    """True once this card has gone the snapshot builder's reading bound with no device-free reading.
    Admission then takes the predictive path, as it does with no cycle snapshot, because a reading that has
    not arrived inside the bound is not a measurement the request can wait on."""
    foreign_floor_mb: float | None = None
    """The sustained minimum of measured non-worker (OS/desktop/other-process) VRAM usage (MB) on this card,
    or None when it has not yet been established (cold start, or fewer than a full observation window of
    samples). An empty card cannot free this held-by-others floor, so the achievable ceiling a candidate is
    judged impossible against is ``total - noise - foreign_floor``. Computed outside the arbiter where the
    snapshot is built (the arbiter stays a pure function of measured state); None preserves the pre-foreign
    behaviour exactly (``total - noise``)."""
    reclaim_unresolved: bool = False
    """True when the governor's verified reclaim ladder exhausted its rungs while still SATURATED; carried for
    diagnostics and telemetry, not admission."""
    lane_by_process_id: Mapping[int, TenantLane] = field(default_factory=dict)
    """Each live GPU process's tenant class by process id, for the room breakdown a refusal is explained with.
    Inference processes are classed idle or busy by the snapshot builder; the requester's target slot is
    reclassed per request."""
    held_idle_returns_mb: Mapping[int, float] = field(default_factory=dict)
    """For each idle inference process holding a model or components, what an unload or a cache release would
    return (MB). The room permits only that much of such a sibling, since its context is never torn down; an
    idle process absent here is a bare context, whose whole tenancy the teardown returns."""
    utilities_context_count: int = 0
    """Number of on-GPU image-utilities contexts on this card."""
    post_process_reclaim_allowed: bool = False
    """Whether policy permits pausing this card's post-processing lane off-GPU for a starved head now (the lane
    is live, idle, and not already paused)."""
    utilities_reclaim_allowed: bool = False
    """Whether policy permits pausing this card's utilities lane off-GPU for a starved head now."""
    safety_footprint_mb: float = 0.0
    """Safety's whole-device footprint (MB), the figure every safety consumer prices from; used by the room
    breakdown when the safety process has not reported a reservation."""
    safety_residency_fixed: bool = False
    """Whether safety's place on this card is fixed for the session, so no policy can move it off.

    Distinct from ``safety_reclaim_allowed`` being false for a cycle: that is a request policy withholds now
    and may grant later, while this says the card owes safety its footprint for good. The room breakdown
    charges a fixed residency at no less than that footprint and stops naming it as a rung."""

    def sampling_headroom_mb(self) -> float | None:
        """Reproduce the concurrent-sampling headroom (MB), or None when the total is unknown.

        Byte-for-byte with the live scheduler's ``sampling_headroom_mb``: the device total net of the
        measured baseline, minus the fixed first-context overhead, minus the marginal cost of every extra
        resident context, minus the operator reserve, minus the lane decode spike. None (cold start) admits
        rather than wedging on missing telemetry.
        """
        if self.total_vram_mb is None:
            return None
        sampling_total_mb = self.total_vram_mb - self.baseline_mb
        extra_contexts = (
            max(0, self.num_loaded_inference_processes - 1)
            + self.safety_context_count
            + self.post_process_context_count
            + self.vae_lane_context_count
        )
        headroom_mb = (
            sampling_total_mb
            - self.per_process_overhead_mb
            - self.marginal_mb * extra_contexts
            - self.vram_reserve_mb
            - self.vae_lane_decode_spike_mb
        )
        return max(0.0, headroom_mb)

    def achievable_ceiling_mb(self) -> float | None:
        """Return the most VRAM (MB) this card could ever offer one load, or None when the total is unknown.

        An emptied card releases every worker reservation and allocation but cannot reclaim the noise buffer
        nor the sustained foreign floor (VRAM held by the OS/desktop/other processes). The ceiling is
        therefore ``total - noise_buffer - foreign_floor``; a candidate above it can never fit this card
        however much the worker reclaims. An unknown foreign floor contributes zero, preserving the
        pre-foreign ``total - noise_buffer`` boundary.
        """
        if self.total_vram_mb is None:
            return None
        return self.total_vram_mb - self.noise_buffer_mb - (self.foreign_floor_mb or 0.0)


@dataclass(frozen=True)
class MeasuredVramSnapshot:
    """The whole worker's frozen device picture for one control-loop cycle, keyed by device index."""

    devices: Mapping[int, DeviceVramState]

    def device(self, device_index: int | None) -> DeviceVramState | None:
        """Return the per-device state for a card, mapping the single-GPU/worker-wide key (None) to card 0."""
        return self.devices.get(device_index if device_index is not None else 0)


@dataclass(frozen=True)
class VramVerdict:
    """The arbiter's outcome for one request: disposition, reason, detail, and described actuations.

    ``measured`` is always attached so a log line renders the full admission identity the disposition was
    reasoned from.

    The reason/detail split is the same one the whole-card churn governors' holds use, and exists for the same
    consumers. A verdict's text is not only read: it is stored as the deferral's recorded reason, coalesced on
    for the defer line, and compared across a settling window to judge whether a recovery remedy moved the
    block. Measured megabytes drift every cycle while the block stays exactly the same, so a text carrying
    them makes every one of those comparisons report a change and none of them can do its job.
    """

    disposition: VramDisposition
    request_kind: VramRequestKind
    device_index: int | None
    reason: str
    """What the arbiter decided and the structural facts that distinguish it from another block.

    Stable while the same block persists: it never has a measurement, a countdown, or a running total.
    This is what every stored and compared surface takes."""
    measured: AdmissionVerdict
    detail: str = ""
    """This cycle's arithmetic behind :attr:`reason`, for disclosure only; empty when there is none."""
    required_actuations: tuple[ActuatorCommand, ...] = ()
    measured_attempt: bool = False
    """True when this FITS is the measured-attempt escape hatch rather than an ordinary fit: the candidate did
    not fit the instantaneous available reading, but a starved head at a converged-empty card whose demand is
    under the achievable ceiling is admitted for one real load so measured reality decides (see
    :data:`_MEASURED_ATTEMPT_BAND_MB`). The scheduler tags the job on this flag so a subsequent child OOM is
    routed to a terminal scheduling-recovery fault that arms the ceiling hold with real-attempt evidence, rather
    than to the ordinary degraded retry. False for every arithmetic fit and every non-FITS disposition."""
    partial_seat: bool = False
    """True when this FITS admits the job at its :attr:`VramRequest.partial_seat_mb`, so its full charge does
    not fit the card. The child loads what the grant's free figure allows, which the caller books in place of
    the full charge."""
    room: AdmissionRoom | None = None
    """The measured room decomposed by tenant and reclaim rung for a non-admit on a card with a device-free
    reading, so the refusal names who holds the card and what could return it; None for an admit, an
    indeterminate reading, and request kinds the identity does not price."""
    reserve_shortfall_mb: float | None = None
    """How far (MB) the measured free net of the outstanding reservations falls below the job's non-weight
    reserve, when that alone held a partial seat or a measured attempt; None for every other verdict."""
    teardown_grace_open: bool = False
    """True when this DEFER waits out :data:`_FIRST_PARTY_TEARDOWN_GRACE_SECONDS` for the head's own idle sibling
    contexts, whose teardown the arbiter issues once the grace has passed. False for every other verdict."""

    @property
    def admits(self) -> bool:
        """Whether this verdict would let the request proceed (FITS)."""
        return self.disposition is VramDisposition.FITS

    @property
    def stated(self) -> str:
        """Return the verdict as a person should read it: the block, then the arithmetic behind it."""
        return self.reason if not self.detail else f"{self.reason} ({self.detail})"


def _whole_need_mb(request: VramRequest) -> float:
    """Return the job's whole device need (MB): its outstanding charge plus what it already holds on the card."""
    candidate_delta_mb = request.candidate_delta_mb if request.candidate_delta_mb is not None else 0.0
    return candidate_delta_mb + max(0.0, request.candidate_held_mb)


def card_can_seat(request: VramRequest, state: DeviceVramState) -> bool:
    """Return whether the request's whole need is within the card's achievable ceiling.

    An unknown total cannot prove the card too small. The structural DENY, the reroute test and the preload
    target's seat check all read this one comparison, so a card the preload target skips is a card where the
    verdict would deny the same request.
    """
    ceiling_mb = state.achievable_ceiling_mb()
    if ceiling_mb is None:
        return True
    return _whole_need_mb(request) <= ceiling_mb


def _relaxed_verdict(request: VramRequest, device_index: int | None) -> VramVerdict:
    """Build the degraded FITS verdict for a card with no cycle snapshot yet (arbiter not begun this tick).

    Distinct from a snapshot that exists but lacks a device-free reading (which DEFERS): here there is no
    frozen measurement at all, so the caller falls back to its predictive gate exactly as before the arbiter
    was wired.
    """
    measured = evaluate_admission(
        candidate_outstanding_mb=request.candidate_delta_mb if request.candidate_delta_mb is not None else 0.0,
        device_free_mb=None,
        outstanding_reservations_mb=0.0,
        total_vram_mb=None,
    )
    return VramVerdict(
        disposition=VramDisposition.FITS,
        request_kind=request.kind,
        device_index=device_index,
        reason="no device state this cycle (cold start); admitted on the predictive path",
        measured=measured,
    )


class VramArbiter:
    """The single VRAM authority: freezes a measurement per cycle and prices each request against it.

    Used from the parent's single-threaded control loop only. :meth:`begin_cycle` installs the cycle's
    frozen snapshot; :meth:`evaluate` reads it to price a request and never mutates the measurement. The one
    side effect is the starvation and missing-reading diagnostics: a head deferred past the diagnostic horizon
    with no verified progress, or a card asked to admit with no device-free reading, emits a throttled warning
    (once per cycle per device) and advances a counter.
    """

    def __init__(self) -> None:
        """Initialise with no cycle snapshot and zeroed observability counters."""
        self._cycle: MeasuredVramSnapshot | None = None
        self._cycle_seq = 0
        self._starvation_diag_cycle: dict[int, int] = {}
        self._device_free_missing_diag_cycle: dict[int, int] = {}
        # Head jobs (by id) whose measured-load escape hatch has already fired this session, so the one-shot is
        # never re-emitted within an episode: a marked job either runs (leaves the head) or faults terminally
        # (leaves the head), so an id is added once per genuine episode and never re-queried after the job clears.
        self._measured_attempts_started: set[tuple[str, int | None]] = set()
        self.admission_foreign_pressure_defers = 0
        self.first_party_context_defers = 0
        self.starvation_diagnostics = 0
        self.starvation_context_teardowns = 0
        self.device_free_missing_defers = 0
        self.measured_attempts = 0
        """Count of measured-load attempts emitted (a starved head at a converged-empty card admitted for one
        real load despite not fitting the instantaneous reading). Counts first emissions only, not the
        in-progress continuations that have an already-tagged job through preload -> dispatch."""

    def begin_cycle(self, snapshot: MeasuredVramSnapshot) -> None:
        """Freeze the measurement this cycle's requests are priced against."""
        self._cycle = snapshot
        self._cycle_seq += 1

    def refresh_cycle_reservations(self, reservations_by_device: Mapping[int, tuple[float, float]]) -> None:
        """Replace the outstanding reservations of the frozen cycle and keep every measured term.

        A reservation booked after the freeze is otherwise absent from the requests priced later in the same
        cycle, so two loads admitted in one cycle could each be priced as if the other had not been admitted.
        The device readings stay frozen, so the cycle is still priced against one measurement.

        Args:
            reservations_by_device: Per card, the outstanding reservations (MB) and the preload share of them
                (MB). A card without an entry keeps its frozen figures.
        """
        if self._cycle is None:
            return
        devices: dict[int, DeviceVramState] = {}
        for device_index, state in self._cycle.devices.items():
            reservations = reservations_by_device.get(device_index)
            if reservations is None:
                devices[device_index] = state
                continue
            planned_mb, preload_planned_mb = reservations
            devices[device_index] = replace(
                state,
                planned_unmaterialized_mb=planned_mb,
                preload_planned_unmaterialized_mb=preload_planned_mb,
            )
        self._cycle = MeasuredVramSnapshot(devices=devices)

    @property
    def cycle_device_indices(self) -> tuple[int, ...]:
        """The cards of the frozen cycle, empty before the first cycle."""
        return () if self._cycle is None else tuple(self._cycle.devices)

    @property
    def has_cycle(self) -> bool:
        """Whether a cycle snapshot has been installed."""
        return self._cycle is not None

    def evaluate(self, request: VramRequest) -> VramVerdict:
        """Price one request against the frozen cycle snapshot and return its verdict."""
        if self._cycle is None:
            return _relaxed_verdict(request, request.device_index)
        state = self._cycle.device(request.device_index)
        if state is None:
            return _relaxed_verdict(request, request.device_index)

        if request.kind == VramRequestKind.DISAGG_SAMPLE:
            return self._evaluate_sampling(request, state)
        if request.kind in (VramRequestKind.DISAGG_ENCODE, VramRequestKind.DISAGG_DECODE):
            # Stage dispatches to already-resident lane processes are never withheld. The concurrent-sampling
            # gate downstream is the pipeline's real admission point (an encode only leads to sampling if that
            # gate admits the job), so gating the stages adds no admission control; it only serialises the
            # stage overlap the pipeline exists for. Decode in particular DRAINS the pipeline: completing it
            # releases the job's sampler hold, latents, and submit path, which is how memory pressure ends;
            # the image lane's tiled decode and its allocation self-heal bound the transient spike.
            measured = self._measured(request, state)
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="stage dispatch to a resident lane; the sampling gate is the pipeline's admission point",
                measured=measured,
            )
        return self._evaluate_admission(request, state)

    def _measured(self, request: VramRequest, state: DeviceVramState) -> AdmissionVerdict:
        candidate_delta_mb = request.candidate_delta_mb if request.candidate_delta_mb is not None else 0.0
        # Net the request's own outstanding reservation out of the overlay before pricing it. That reservation
        # is this same load admitted on an earlier cycle and not yet materialised; the candidate delta already
        # represents it, so subtracting it from the request's own available room would count the load twice and
        # let a re-ask defer forever on its own footprint. Only the target's own reservation is removed; every
        # other unit's stays.
        overlay_mb = state.planned_unmaterialized_mb
        own_mb = max(0.0, request.own_planned_unmaterialized_mb)
        # A preload-flow charge is a load still in system RAM whose VRAM claim only happens when its dispatch
        # is later re-priced against fresh measured truth. Two request classes are, by ordering, guaranteed to
        # commit VRAM before any such staged load can, so charging them the preload share inverts the
        # dependency and deadlocks the queue behind bookkeeping:
        #
        # - PP_JOB drains the pipeline: completing it is what releases the finished job's holds and frees the
        #   room a staged head waits on (the same reasoning already admits the disaggregated decode
        #   unconditionally).
        # - The true head of queue (preload or monolithic dispatch): every other staged load sits behind it,
        #   and a staged load's materialisation is gated on its own dispatch admission, which cannot precede
        #   the head's. Charging the head a sibling's staged plan therefore parks the head on room that can
        #   only ever be claimed after the head itself runs; nothing clears it but the recovery supervisor.
        #
        # Both are priced against physical truth plus the dispatch-flow reservations only (in-flight sampling
        # really is about to spike). The requester's own preload-flow charge is part of the netted share, so
        # the two subtractions must not stack (that would eat into other units' dispatch-flow charges): the
        # larger of the share and the own charge is removed once.
        nets_preload_share = request.kind == VramRequestKind.PP_JOB or (
            request.is_head_of_queue and request.kind in (VramRequestKind.PRELOAD, VramRequestKind.MONOLITHIC_DISPATCH)
        )
        if nets_preload_share:
            own_mb = max(own_mb, state.preload_planned_unmaterialized_mb)
        own_dispatch_mb = max(0.0, request.own_dispatch_unmaterialized_mb)
        sibling_relief_mb = max(0.0, request.sibling_staging_relief_mb)
        net_reservations_mb = max(0.0, overlay_mb - own_mb - own_dispatch_mb - sibling_relief_mb)
        return evaluate_admission(
            candidate_outstanding_mb=candidate_delta_mb,
            device_free_mb=state.device_free_mb,
            outstanding_reservations_mb=net_reservations_mb,
            total_vram_mb=state.total_vram_mb,
            noise_buffer_mb=state.noise_buffer_mb,
        )

    def measured_deficit_mb(self, request: VramRequest) -> float | None:
        """Return how far ``request`` misses this cycle's measured room (MB), or None when it cannot be priced.

        The same identity :meth:`evaluate` refuses on, exposed so a seam that must decide *before* evaluating
        what reclaim the request may carry (the idle-context teardown flag and its depth) reasons from the
        figure the verdict will use rather than from a structural estimate of it. Positive when the candidate
        does not fit; zero or negative when it does. None without a cycle, without a state for the card, or
        without a device-free reading.
        """
        if self._cycle is None:
            return None
        state = self._cycle.device(request.device_index)
        if state is None:
            return None
        measured = self._measured(request, state)
        headroom = measured.headroom_mb
        if headroom is None:
            return None
        return -headroom

    def _evaluate_admission(self, request: VramRequest, state: DeviceVramState) -> VramVerdict:
        measured = self._measured(request, state)
        if request.candidate_already_resident:
            # The candidate's weights already occupy VRAM on the target process: dispatching (or preloading) onto
            # it materialises nothing. Its footprint is already physically inside the device-free reading and its
            # next activation is the monolithic status quo the card has already served, so there is nothing to
            # admit into. The identity cannot express this no-op, because the resident model's own footprint can
            # push the device-free reading below the candidate's activation cost; pricing it there would withhold
            # a dispatch to an idle, already-loaded model and wedge the head behind a slot that is already open.
            # This is the whole-card analogue of the disaggregated stage dispatch that a resident lane never
            # withholds.
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="candidate already resident on the target process; no new VRAM",
                measured=measured,
                detail=measured.reason(),
            )

        if not measured.available_known and state.device_free_unavailable:
            # No reading has arrived inside the bound, so none is expected. Deferring further would hold every
            # load on this card for as long as the worker runs. The caller's predictive gate still applies.
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="no device-free reading within the reading bound; admitted on the predictive path",
                measured=measured,
            )

        if not measured.available_known:
            # The primary admission input (the device-free reading) is absent for this card. Defer rather than
            # deny or fabricate a figure: the next cycle's reading decides. Throttled diagnostic so a persistent
            # gap is visible without flooding the log.
            self._note_device_free_missing(request)
            return VramVerdict(
                disposition=VramDisposition.DEFER,
                request_kind=request.kind,
                device_index=request.device_index,
                reason=measured.stable_reason(),
                measured=measured,
                detail=measured.reason(),
            )

        if measured.fits:
            head_protection_verdict = self._head_protection_defer(request, measured)
            if head_protection_verdict is not None:
                return head_protection_verdict
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason=measured.stable_reason(),
                measured=measured,
                detail=measured.reason(),
            )

        # The candidate does not fit available room. If it cannot fit even an empty card, no escalation on this
        # card could ever seat it, so it DENIES, unless it clears the ceiling by so little that the prediction
        # itself is the likelier explanation and one real load can settle it. That settlement is only readable on
        # a converged card, so while the card still holds reclaimable state the verdict is a DEFER that routes
        # the reclaim (:meth:`_ceiling_attempt_pending_convergence`): the terminal verdict is reachable only once
        # nothing the worker can free is left, and never on the strength of a pool shape that is still changing.
        # Otherwise it DEFERS: a starved head whose deficit is its own idle sibling contexts escalates to a
        # verified teardown, every other non-fitting demand rides the per-cycle reclaim ladder and re-asks once
        # the room frees.
        partial_seat_verdict = self._partial_seat_admission(request, measured, state)
        if partial_seat_verdict is not None:
            return partial_seat_verdict
        structurally_impossible = not card_can_seat(request, state)
        measured_attempt = self._measured_attempt(request, measured, state, impossible=structurally_impossible)
        if measured_attempt is not None:
            return measured_attempt

        room = self._room(request, state, measured)
        if structurally_impossible and not self._ceiling_attempt_pending_convergence(request, measured, state):
            return VramVerdict(
                disposition=VramDisposition.DENY,
                request_kind=request.kind,
                device_index=request.device_index,
                reason=("candidate exceeds this card's achievable ceiling; no reclaim on this card can seat it"),
                measured=measured,
                detail=self._impossibility_detail(request, state, measured),
                room=room,
            )

        teardown_actuations = self._starvation_context_teardown(request)
        if teardown_actuations is not None:
            self.starvation_context_teardowns += 1
            return VramVerdict(
                disposition=VramDisposition.DEFER,
                request_kind=request.kind,
                device_index=request.device_index,
                reason=(
                    "the head is starved past the teardown grace with weight reclaim exhausted and idle "
                    "sibling contexts holding the deficit; tearing idle contexts down"
                ),
                measured=measured,
                detail=(
                    f"starved {request.starved_seconds:.0f}s against a "
                    f"{_FIRST_PARTY_TEARDOWN_GRACE_SECONDS:.0f}s grace; {measured.reason()}"
                ),
                required_actuations=teardown_actuations,
                room=room,
            )

        teardown_grace_open = self._has_first_party_context_reclaim(request)
        if teardown_grace_open:
            # The deficit is the head's own idle sibling contexts, still within the short teardown grace. The
            # head simply waits out the grace for the verified teardown above rather than routing weight reclaim
            # that frees nothing a bare context holds.
            self.first_party_context_defers += 1

        actuations = self._escalation_ladder(state, request)
        self._note_starvation_diagnostic(request, state, measured)
        return VramVerdict(
            disposition=VramDisposition.DEFER,
            request_kind=request.kind,
            device_index=request.device_index,
            reason=measured.stable_reason(),
            measured=measured,
            detail=measured.reason(),
            required_actuations=actuations,
            room=room,
            teardown_grace_open=teardown_grace_open,
        )

    @staticmethod
    def _room(request: VramRequest, state: DeviceVramState, measured: AdmissionVerdict) -> AdmissionRoom | None:
        """Decompose a non-fitting measured verdict into tenancy by class and the rungs that could return room.

        Reads the same frozen figures the verdict was priced from, so the deficit it reports is the verdict's
        own. None when the identity could not be formed (no device-free reading), since there is no room to
        decompose. Sibling contexts are charged the marginal per-context figure, the same charge the structural
        forecast prices them at, so the two frames name the same number for the same context.
        """
        if measured.device_free_mb is None:
            return None
        return admission_room(
            candidate_mb=measured.candidate_outstanding_mb,
            device_free_mb=measured.device_free_mb,
            total_vram_mb=state.total_vram_mb,
            outstanding_reservations_mb=measured.outstanding_reservations_mb,
            noise_buffer_mb=measured.noise_buffer_mb,
            per_process_reserved_mb=state.per_process_reserved_mb,
            lane_by_process_id=state.lane_by_process_id,
            target_process_id=request.target_process_id,
            context_mb=state.marginal_mb,
            safety_footprint_mb=state.safety_footprint_mb,
            post_process_reclaim_permitted=state.post_process_reclaim_allowed,
            safety_reclaim_permitted=state.safety_reclaim_allowed,
            utilities_reclaim_permitted=state.utilities_reclaim_allowed,
            safety_residency_fixed=state.safety_residency_fixed,
            held_idle_returns_mb=state.held_idle_returns_mb,
            spared_idle_process_ids=request.spared_idle_process_ids,
        )

    def _head_protection_defer(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
    ) -> VramVerdict | None:
        """Withhold a fitting non-head request when admitting it would starve the true head of queue.

        The candidate fits available room, but a non-head request (a line-skip job jumping the queue) may not
        consume room the head needs: the head took precedence, and after this admission the head's own priced
        demand must still fit. When it would not, the non-head DEFERS with no reclaim, holding the physical room
        for the head. Returns None (admit) for the head itself, when the head's demand is unknown at this seam,
        or when the head still fits after this admission.
        """
        if request.is_head_of_queue or request.head_outstanding_mb is None:
            return None
        available_mb = measured.available_mb
        if available_mb is None:
            return None
        remaining_after_admit_mb = available_mb - measured.candidate_outstanding_mb
        if request.head_outstanding_mb <= remaining_after_admit_mb:
            return None
        self.admission_foreign_pressure_defers += 1
        return VramVerdict(
            disposition=VramDisposition.DEFER,
            request_kind=request.kind,
            device_index=request.device_index,
            reason=(
                "the candidate fits available room, but admitting it would leave less than the head of "
                "queue's demand; held for the head"
            ),
            measured=measured,
            detail=(
                f"candidate {measured.candidate_outstanding_mb:.0f} MB fits available {available_mb:.0f} MB, "
                f"but admitting it would leave {remaining_after_admit_mb:.0f} MB against the head's "
                f"{request.head_outstanding_mb:.0f} MB demand; {measured.reason()}"
            ),
        )

    def _measured_attempt(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
        *,
        impossible: bool,
    ) -> VramVerdict | None:
        """Return a measured-load FITS for a head at a converged-empty card, or None to fall through as usual.

        Two triggers reach the same one real load, differing only in which arithmetic refused. ``impossible``
        False is the within-available trigger: a starved head at a card with nothing left to reclaim, whose
        candidate misses the instantaneous reading. ``impossible`` True is the ceiling trigger: the candidate
        exceeds what an emptied card could ever offer, but by so little that the prediction is the likelier
        culprit (:meth:`_ceiling_attempt_eligible`); without it the DENY is terminal and permanent on that card.

        Both triggers rest on the same reasoning. The arithmetic that refused is built on a conservative static
        prediction and (for the within-available trigger) an instantaneous device-free reading that oscillates
        as foreign VRAM breathes. When the card is converged-empty the worker has nothing left to reclaim for
        this head, so refusing only burns an idle card on arithmetic that may be wrong. This admits one real
        load so measured reality decides; every downstream safety (per-step floors, watchdogs, OOM
        classification, whole-card residency) applies unchanged because it rides the ordinary FITS path.

        The one-shot is per job and card: the first eligible evaluation emits the attempt (and logs the
        arithmetic once), while subsequent evaluations on that card take the verdict they would have taken
        without the hatch (a defer for the within-available trigger, the terminal DENY for the ceiling trigger).
        Nothing here retries; the tracker bounds retries and a load that OOMs arms a card-scoped ceiling hold.
        Once the scheduler has tagged the job (``measured_attempt_in_progress``), the arbiter keeps admitting it
        so the preload -> dispatch progression completes without a second one-shot. Returns None for every
        request the escape hatch does not cover, so the caller's ordinary teardown/ladder/defer path runs.

        A request carrying a non-weight reserve is held with a DEFER instead while the measured free net of the
        outstanding reservations is below it (:meth:`_reserve_hold_verdict`), and its one-shot is not spent.
        """
        if not request.is_head_of_queue:
            return None
        if request.kind not in (VramRequestKind.PRELOAD, VramRequestKind.MONOLITHIC_DISPATCH):
            return None
        if request.measured_attempt_in_progress:
            reserve_shortfall_mb = self._non_weight_reserve_shortfall_mb(request, measured)
            if reserve_shortfall_mb is not None:
                return self._reserve_hold_verdict(
                    request,
                    measured,
                    state,
                    reserve_shortfall_mb=reserve_shortfall_mb,
                    held_admission="measured load attempt",
                )
            return self._measured_attempt_verdict(request, measured, first_emission=False)
        if request.measured_attempt_already_spent:
            return None
        if impossible:
            if not self._ceiling_attempt_eligible(request, measured, state):
                return None
        elif not self._measured_attempt_eligible(request, measured, state):
            return None
        key = (request.head_job_id or request.job_label, request.device_index)
        if key in self._measured_attempts_started:
            return None
        reserve_shortfall_mb = self._non_weight_reserve_shortfall_mb(request, measured)
        if reserve_shortfall_mb is not None:
            return self._reserve_hold_verdict(
                request,
                measured,
                state,
                reserve_shortfall_mb=reserve_shortfall_mb,
                held_admission="measured load attempt",
            )
        self._measured_attempts_started.add(key)
        self.measured_attempts += 1
        if impossible:
            ceiling_mb = state.achievable_ceiling_mb() or 0.0
            whole_need_mb = _whole_need_mb(request)
            overshoot_mb = whole_need_mb - ceiling_mb
            allowance_mb = self._ceiling_attempt_allowance_mb(ceiling_mb)
            # The two admitting branches of _ceiling_attempt_candidate_eligible, in its order.
            admitted_by = (
                f"within the {allowance_mb:.0f} MB allowance"
                if overshoot_mb <= allowance_mb
                else (
                    f"past the {allowance_mb:.0f} MB allowance, admitted because the job is accepted work whose "
                    f"resident weights ({request.candidate_weights_mb or 0.0:.0f} MB) fit the ceiling"
                )
            )
            logger.warning(
                f"VRAM: attempting a measured load of head-of-queue {request.job_label}: predicted candidate "
                f"{whole_need_mb:.0f} MB is above this card's achievable ceiling "
                f"{ceiling_mb:.0f} MB by {overshoot_mb:.0f} MB, {admitted_by}; the card is empty with "
                "nothing left to reclaim, so one real load decides whether the prediction or the card is wrong. "
                f"measured: {measured.reason()}",
            )
        else:
            available_mb = measured.available_mb if measured.available_mb is not None else 0.0
            logger.warning(
                f"VRAM: attempting a measured load of head-of-queue {request.job_label}: candidate "
                f"{measured.candidate_outstanding_mb:.0f} MB vs available {available_mb:.0f} MB, a "
                f"{measured.candidate_outstanding_mb - available_mb:.0f} MB shortfall within the "
                f"{_MEASURED_ATTEMPT_BAND_MB:.0f} MB band; the card is empty with nothing left to reclaim and "
                f"the static prediction may be conservative, so one real load decides. measured: "
                f"{measured.reason()}",
            )
        return self._measured_attempt_verdict(request, measured, first_emission=True)

    @staticmethod
    def _ceiling_attempt_allowance_mb(ceiling_mb: float) -> float:
        """Return how far (MB) above the achievable ceiling a candidate may sit and still earn one load attempt.

        Proportional to the ceiling so the tolerance means the same thing on a small card as on a large one,
        capped so a large card cannot open a multi-GB attempt window. See
        :data:`_CEILING_ATTEMPT_OVERSHOOT_FRACTION` and :data:`_CEILING_ATTEMPT_OVERSHOOT_CAP_MB`.
        """
        return min(max(0.0, ceiling_mb) * _CEILING_ATTEMPT_OVERSHOOT_FRACTION, _CEILING_ATTEMPT_OVERSHOOT_CAP_MB)

    def _ceiling_attempt_eligible(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
    ) -> bool:
        """Whether a candidate over the achievable ceiling still earns one real load instead of a DENY.

        The ceiling is measured; the candidate is predicted. A predicted figure that clears a measured ceiling
        by a small margin is far more likely to be prediction error than a model the card genuinely cannot
        hold, and the cost of believing the prediction is total: the DENY is terminal, the ceiling hold that
        follows can only lift on a candidate below the ceiling, and the prediction never moves, so the card is
        priced out of that model permanently. One real load resolves it: the load either succeeds (the card
        held it, and the learned peak records the truth) or OOMs (the strongest possible evidence, which arms
        the hold on measurement rather than on arithmetic).

        Three conditions bound it. The overshoot must sit inside
        :meth:`_ceiling_attempt_allowance_mb`, so an absurd demand (twice the card) denies outright with no
        doomed attempt. The card must be converged-empty, so the attempt runs against the most room the card
        will ever offer and cannot disturb live work. And no other card may be able to seat the candidate:
        rerouting to a card that fits it is strictly better than attempting on one that may not.
        """
        ceiling_mb = state.achievable_ceiling_mb()
        if ceiling_mb is None:
            return False
        if not self._ceiling_attempt_candidate_eligible(request, ceiling_mb):
            return False
        if not self._card_converged_empty(request, measured):
            return False
        return not self.any_other_device_can_seat(request, exclude_device_index=request.device_index)

    def _ceiling_attempt_pending_convergence(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
    ) -> bool:
        """Whether an over-ceiling candidate is still owed the convergence its one real load is judged on.

        The mirror of :meth:`_ceiling_attempt_eligible`: the same candidate, the same allowance, the same
        reroute test, but on a card that has *not* yet converged. Such a head is refused the attempt on a
        condition it does not control, and the terminal DENY sits ahead of the very teardown that would satisfy
        it, so the head could never reach the state its own attempt is judged from. Whether it was served then
        depended on whether some other mechanism happened to collapse the pool first, which makes servability a
        property of the pool's shape rather than of the card.

        True holds the terminal verdict back and lets the caller's teardown and ladder rungs run, so the card is
        driven toward converged-empty deliberately. It cannot loop: every rung it routes strictly reduces what
        the card holds, and once nothing reclaimable is left this returns False and the head takes either the
        attempt or the DENY on a settled card.
        """
        if not request.is_head_of_queue:
            return False
        if request.kind not in (VramRequestKind.PRELOAD, VramRequestKind.MONOLITHIC_DISPATCH):
            return False
        ceiling_mb = state.achievable_ceiling_mb()
        if ceiling_mb is None:
            return False
        if not (
            self._ceiling_attempt_candidate_eligible(request, ceiling_mb)
            or self._partial_seat_eligible(request, state)
        ):
            return False
        if self._card_converged_empty(request, measured):
            return False
        return not self.any_other_device_can_seat(request, exclude_device_index=request.device_index)

    @staticmethod
    def _partial_seat_eligible(request: VramRequest, state: DeviceVramState) -> bool:
        """Whether a staged dispatch has a partial-load seat the emptied card could hold.

        A paging card is excluded here as well as at pricing, since the seat fit is judged by the card's own
        reading and a paging card reports memory it does not have.
        """
        if request.partial_seat_mb is None or request.kind is not VramRequestKind.MONOLITHIC_DISPATCH:
            return False
        if request.wddm_paging_active:
            return False
        ceiling_mb = state.achievable_ceiling_mb()
        return ceiling_mb is not None and request.partial_seat_mb <= ceiling_mb

    def _partial_seat_admission(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
    ) -> VramVerdict | None:
        """Return a FITS at the job's partial-load seat, or None to fall through to the ceiling paths.

        The card must have nothing left to reclaim, so the seat is taken only once the most room the card can
        give is in the reading: before that the full charge keeps driving the reclaim, and a fuller load samples
        faster. The seat's outstanding part, net of what the job already holds, must then fit the reading.

        A seat that fits only by netting holdings larger than its weight share can still leave the card short of
        the job's non-weight reserve. That seat is held with a DEFER (:meth:`_reserve_hold_verdict`), since the
        child's load keeps the reserve free and cannot keep room the card does not have.
        """
        if not self._partial_seat_eligible(request, state) or request.partial_seat_mb is None:
            return None
        if not self._card_converged_empty(request, measured):
            return None
        seat_outstanding_mb = max(0.0, request.partial_seat_mb - max(0.0, request.candidate_held_mb))
        seat_measured = self._measured(replace(request, candidate_delta_mb=seat_outstanding_mb), state)
        if not seat_measured.fits:
            return None
        reserve_shortfall_mb = self._non_weight_reserve_shortfall_mb(request, seat_measured)
        if reserve_shortfall_mb is not None:
            return self._reserve_hold_verdict(
                request,
                measured,
                state,
                reserve_shortfall_mb=reserve_shortfall_mb,
                held_admission="partial-load seat",
            )
        return VramVerdict(
            disposition=VramDisposition.FITS,
            request_kind=request.kind,
            device_index=request.device_index,
            reason=(
                "partial-load seat: the full charge does not fit a card with nothing left to reclaim, and the "
                "share of the weights ComfyUI loads beside the job's activation fits the reading"
            ),
            measured=seat_measured,
            detail=seat_measured.reason(),
            partial_seat=True,
        )

    @staticmethod
    def _non_weight_reserve_shortfall_mb(request: VramRequest, measured: AdmissionVerdict) -> float | None:
        """Return how far (MB) the measured free net of reservations falls below the request's reserve, or None.

        None when the request carries no reserve, the card has no reading, or the room holds the reserve. The
        noise margin is not charged here: it covers the reading's drift and the prediction's error, while the
        reserve is room the child's own load keeps free out of what the reading shows.
        """
        reserve_mb = request.sampling_reserve_mb
        if reserve_mb is None or measured.device_free_mb is None:
            return None
        room_mb = measured.device_free_mb - measured.outstanding_reservations_mb
        shortfall_mb = reserve_mb - room_mb
        return shortfall_mb if shortfall_mb > 0.0 else None

    def _reserve_hold_verdict(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
        *,
        reserve_shortfall_mb: float,
        held_admission: str,
    ) -> VramVerdict:
        """Build the DEFER for a partial seat or measured attempt whose non-weight reserve does not fit.

        The child sizes its load to leave the reserve free, so with less than the reserve on the card it loads
        nothing and its activation alone goes over the card. The head keeps waiting with the ladder a non-fitting
        demand gets, since room only arrives when another tenant frees it.
        """
        free_mb = measured.device_free_mb if measured.device_free_mb is not None else 0.0
        room_mb = free_mb - measured.outstanding_reservations_mb
        self._note_starvation_diagnostic(request, state, measured)
        return VramVerdict(
            disposition=VramDisposition.DEFER,
            request_kind=request.kind,
            device_index=request.device_index,
            reason=(
                f"{held_admission} held: the measured free net of reservations is below the job's non-weight "
                "reserve, which the child's load keeps free"
            ),
            measured=measured,
            detail=(
                f"non-weight reserve {room_mb + reserve_shortfall_mb:.0f} MB vs device-free {free_mb:.0f} - "
                f"reservations {measured.outstanding_reservations_mb:.0f} = {room_mb:.0f} MB; {measured.reason()}"
            ),
            required_actuations=self._escalation_ladder(state, request),
            room=self._room(request, state, measured),
            reserve_shortfall_mb=reserve_shortfall_mb,
        )

    def _ceiling_attempt_candidate_eligible(self, request: VramRequest, ceiling_mb: float) -> bool:
        """Whether an over-ceiling candidate is bounded enough to earn convergence and one real attempt.

        Planning probes and work not yet owned by the worker retain the prediction-error allowance. Once the
        worker has accepted a job, a checkpoint whose resident weights fit the emptied-card ceiling also earns
        one attempt: activation-inclusive predictions are intentionally conservative and cannot become an
        immutable downstream refusal for work intake already promised. The remaining measured-attempt guards
        still require a true head, a converged empty card, no better card, and a job/card one-shot.
        """
        overshoot_mb = _whole_need_mb(request) - ceiling_mb
        if overshoot_mb <= 0.0:
            return False
        if request.wddm_paging_active:
            # The one real load is an experiment the card's own reading grades. With the driver already paging
            # the worker's allocations out, the reading is the thing that is wrong, and the load's extra
            # allocations (a LoRA patch's temporaries, the activations) fail natively instead of reporting.
            return False
        if overshoot_mb <= self._ceiling_attempt_allowance_mb(ceiling_mb):
            return True
        return (
            request.accepted_work
            and request.candidate_weights_mb is not None
            and 0.0 < request.candidate_weights_mb <= ceiling_mb
        )

    def _measured_attempt_eligible(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        state: DeviceVramState,
    ) -> bool:
        """Whether the measured-attempt trigger holds: a starved head at a converged-empty card.

        The candidate is already known not to fit and not to be structurally impossible. Two conditions
        remain: the head has waited out its probe delay (:meth:`_probe_due`), and the card is converged-empty for
        make-room.

        The shortfall's size is deliberately not one of them. A band expresses how far the arithmetic may be
        wrong before waiting is the better bet, and waiting is only a bet on a card whose available reading can
        still improve. On a converged card nothing is left to reclaim, so the reading is final and the choice is
        exactly two-way: take the one real load, or hold the head against a figure that will never move. Sizing
        that choice by the shortfall parks a head permanently whenever the conservative prediction misses by a
        little more than the band, which is a wedge with no bound rather than a refusal with a reason. The
        demand is still bounded from above by the achievable ceiling, which is what separates a possible load
        from an impossible one; the band continues to describe the uncertainty the ceiling allowance is sized
        from (see :data:`_CEILING_ATTEMPT_OVERSHOOT_CAP_MB`).
        """
        if not self._probe_due(request, measured):
            return False
        if measured.available_mb is None:
            return False
        if not self._card_converged_empty(request, measured):
            return False
        room = self._room(request, state, measured)
        # A permitted rung that would close the deficit (a service lane, or what an idle sibling's release or
        # unload returns) is a real remedy still on the ladder; the speculative load waits for it (reclaim before
        # speculation), so the probe never pre-empts a pause or a release.
        return room is None or not room.closable

    @classmethod
    def _probe_due(cls, request: VramRequest, measured: AdmissionVerdict) -> bool:
        """Whether the head has waited long enough for its one real load.

        It has once it has starved for its probe delay. A staged waiter also has once its lease wait reaches
        its deadline while it is starved, however often room a rung returned has restarted its starved clock,
        because its child's timeout counts from the start of the wait. A waiter whose starved clock is stopped is
        queued behind work that can still free room, and the deadline does not admit it beside that work.
        """
        if request.starved_seconds >= cls._probe_delay_seconds(request, measured):
            return True
        deadline_seconds = request.attempt_deadline_seconds
        lease_wait_seconds = request.lease_wait_seconds
        if deadline_seconds is None or lease_wait_seconds is None:
            return False
        return request.starved_seconds > 0.0 and lease_wait_seconds >= deadline_seconds

    @staticmethod
    def _probe_delay_seconds(request: VramRequest, measured: AdmissionVerdict) -> float:
        """How long the head must have starved before its one real load, sized by how far it misses.

        A shortfall inside :data:`_MEASURED_ATTEMPT_BAND_MB` is the shape a conservative prediction makes, and
        once the ladder is empty waiting on it buys nothing, so the card's configured probe delay applies (the
        teardown grace by default). A larger shortfall on a card the worker reads as converged is likelier a
        tenant the ledger cannot see (a child whose unload returned nothing, a foreign process). Admitting a
        load into it is the one way this path can produce an out-of-memory, so the head keeps the long
        diagnostic horizon and the reclaim and attribution machinery has its window first.

        A staged waiter (one with an :attr:`VramRequest.attempt_deadline_seconds`) takes the probe delay at any
        shortfall. At its lease-acquire timeout its child makes the same load unpriced, so a longer wait only
        idles the card for the same outcome. A staged waiter that holds its card alone
        (:attr:`VramRequest.sole_residency_holder`) does not wait at all. The delay lets churn settle, and that
        waiter's card does not have another process to cause any.
        """
        if request.attempt_deadline_seconds is not None:
            return 0.0 if request.sole_residency_holder else request.probe_after_seconds
        headroom = measured.headroom_mb
        shortfall_mb = -headroom if headroom is not None else float("inf")
        if shortfall_mb <= _MEASURED_ATTEMPT_BAND_MB or request.candidate_measured:
            return request.probe_after_seconds
        return max(request.probe_after_seconds, _STARVATION_DIAGNOSTIC_SECONDS)

    @staticmethod
    def _card_converged_empty(request: VramRequest, measured: AdmissionVerdict) -> bool:
        """Whether the card has nothing left for make-room to reclaim for this head: converged-empty.

        The make-room has converged when no worker reservation is outstanding (the requester's own staged plan
        is already netted out of ``measured.outstanding_reservations_mb``), no idle resident model can be evicted
        (``has_reclaimable_idle_model``, computed for the head, is True whenever any other inference process
        holds an evictable VRAM-resident model), and no idle sibling CUDA context can be torn down
        (``idle_contexts_teardownable``). A busy sibling holding the card is excluded by the caller's
        starvation gate: a head queued behind live work reports zero starved-seconds, so reaching here past the
        probe delay already means no busy worker holds the card. The delay is zero for
        :attr:`VramRequest.sole_residency_holder`, which is set only when the card does not have a sibling or other
        work on it. In that state every reclaim rung the
        arbiter's ladder and the head escalation offer is exhausted, so a remaining shortfall is held by foreign
        VRAM or is an artefact of the conservative prediction, not by anything the worker can free.

        The live-context count (``num_loaded_inference_processes``) is deliberately not consulted: it counts
        live inference processes, not VRAM-resident models, so the always-present target process would make it
        non-zero on a genuinely empty card. Resident-model presence is read through the reclaim signal instead,
        which is exactly the make-room question this predicate asks.

        A copy the sweep spares (``spared_idle_process_ids``) also keeps the card from converging. Make-room
        cannot take it, but the worker holds it and frees it when its owner (a rung-1 run) ends, so the shortfall
        is not foreign VRAM or a conservative prediction, and a measured load beside it would only overcommit.
        """
        return (
            measured.outstanding_reservations_mb <= _CONVERGED_EMPTY_RESERVATION_EPSILON_MB
            and not request.has_reclaimable_idle_model
            and not request.has_reclaimable_idle_tenancy
            and not request.spared_idle_process_ids
            and not request.idle_contexts_teardownable
        )

    def _measured_attempt_verdict(
        self,
        request: VramRequest,
        measured: AdmissionVerdict,
        *,
        first_emission: bool,
    ) -> VramVerdict:
        """Build the measured-attempt FITS verdict (first emission or an in-progress continuation)."""
        prefix = "measured load attempt" if first_emission else "measured load attempt (in progress)"
        return VramVerdict(
            disposition=VramDisposition.FITS,
            request_kind=request.kind,
            device_index=request.device_index,
            reason=(
                f"{prefix}: candidate does not fit the instantaneous reading but the card is empty and the "
                f"demand is under the achievable ceiling; admitting one real load to let measured reality decide"
            ),
            measured=measured,
            detail=measured.reason(),
            measured_attempt=True,
        )

    def _evaluate_sampling(self, request: VramRequest, state: DeviceVramState) -> VramVerdict:
        measured = self._measured(request, state)
        # The empty-ledger first-of-kind admit mirrors the live gate: a single over-peak sampling is the
        # monolithic status quo (the driver streams: slow but correct), so denying it would wedge a small card.
        if request.first_of_kind:
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="first concurrent sampling of its kind: empty ledger admits",
                measured=measured,
            )
        headroom_mb = state.sampling_headroom_mb()
        peak_mb = request.sampling_peak_mb
        if headroom_mb is None or peak_mb is None:
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="sampling headroom or peak unsizable: admitted rather than wedging on telemetry",
                measured=measured,
            )
        active_total_mb = (
            request.active_sampling_peaks_total_mb
            if request.active_sampling_peaks_total_mb is not None
            else state.active_sampling_peaks_total_mb
        )
        demand_mb = active_total_mb + peak_mb
        if demand_mb <= headroom_mb:
            return VramVerdict(
                disposition=VramDisposition.FITS,
                request_kind=request.kind,
                device_index=request.device_index,
                reason="sampling demand is within the concurrent-sampling headroom",
                measured=measured,
                detail=(
                    f"active {active_total_mb:.0f} + peak {peak_mb:.0f} = {demand_mb:.0f} MB within headroom "
                    f"{headroom_mb:.0f} MB"
                ),
            )
        return VramVerdict(
            disposition=VramDisposition.DEFER,
            request_kind=request.kind,
            device_index=request.device_index,
            reason="sampling demand exceeds the concurrent-sampling headroom",
            measured=measured,
            detail=(
                f"active {state.active_sampling_peaks_total_mb:.0f} + peak {peak_mb:.0f} = {demand_mb:.0f} MB "
                f"exceeds headroom {headroom_mb:.0f} MB"
            ),
            required_actuations=self._escalation_ladder(state, request),
        )

    def _escalation_ladder(self, state: DeviceVramState, request: VramRequest) -> tuple[ActuatorCommand, ...]:
        """Describe the pressure-relief ladder for a non-fitting demand, in escalation order.

        Only commands that could still free device memory are emitted. RELEASE_CACHE targets idle lanes (a
        busy lane is never a target, and the request's own target slot is never asked to release the cache it
        is about to load into); EVICT_IDLE_MODEL is emitted only when an idle resident model exists to evict,
        and a PP_JOB takes the single-step EVICT_COLDEST_IDLE_MODEL in its place;
        REDUCE_LIVE_CONTEXTS only when a warranted context reduction is available. A PP_JOB with no eviction,
        safety demotion or service-lane borrow on the ladder is offered one lane move whose return alone covers
        the deficit: PAUSE_UTILITIES_LANE first, since that lane shares the service pool with post-processing and
        so is idle while it runs, then CYCLE_SAFETY_OFF_GPU, which costs a process rebuild and leaves every safety
        check on the CPU until the restore. Both wait for the cheaper rungs to be priced on an earlier evaluation
        and neither is spent on a deficit it cannot close. An empty ladder therefore
        means the arbiter's own per-cycle reclamation is structurally exhausted: nothing the caller could run
        this cycle would free memory. The commands are described for the caller to execute; the arbiter runs
        none of them.
        """
        commands: list[ActuatorCommand] = []
        weight_reclaim_offered = False
        for pid in sorted(state.idle_process_ids):
            if pid in state.busy_process_ids or pid == request.target_process_id:
                continue
            commands.append(
                ActuatorCommand(
                    kind=ActuatorCommandKind.RELEASE_CACHE,
                    device_index=None,
                    target_process_id=pid,
                ),
            )
        if request.has_reclaimable_idle_model:
            evict_kind = (
                ActuatorCommandKind.EVICT_COLDEST_IDLE_MODEL
                if request.kind is VramRequestKind.PP_JOB
                else ActuatorCommandKind.EVICT_IDLE_MODEL
            )
            commands.append(ActuatorCommand(kind=evict_kind, device_index=None))
            weight_reclaim_offered = True
        if request.can_reduce_live_contexts:
            commands.append(ActuatorCommand(kind=ActuatorCommandKind.REDUCE_LIVE_CONTEXTS, device_index=None))
        if state.safety_context_count > 0 and state.safety_weights_demotable:
            # Offered to every request kind: it keeps the safety process and its context, so unlike the
            # process-cycling rung below it needs no cooldown and costs the next evaluation only a re-stage.
            commands.append(ActuatorCommand(kind=ActuatorCommandKind.DEMOTE_SAFETY_WEIGHTS, device_index=None))
            weight_reclaim_offered = True
        service_lane_added = False
        if request.kind is VramRequestKind.PP_JOB and request.allow_idle_service_lane_reclaim and not commands:
            # PP cannot pause its own lane. Offer one idle disaggregation service context in the verified
            # ladder's existing VAE -> component order. The caller caps this at one successful loan for the
            # drain episode and restores only a pause whose actuator reported that it actually acquired.
            if state.vae_lane_context_count > 0 and state.vae_lane_reclaim_allowed:
                commands.append(ActuatorCommand(kind=ActuatorCommandKind.PAUSE_VAE_LANE, device_index=None))
                service_lane_added = True
            elif state.component_lane_context_count > 0 and state.component_lane_reclaim_allowed:
                commands.append(ActuatorCommand(kind=ActuatorCommandKind.PAUSE_COMPONENT_LANE, device_index=None))
                service_lane_added = True
        if request.kind is VramRequestKind.PP_JOB and not service_lane_added and not weight_reclaim_offered:
            if (
                state.utilities_context_count > 0
                and state.utilities_reclaim_allowed
                and self._lane_move_closes_deficit(state, request, RoomRungKind.UTILITIES_LANE)
            ):
                commands.append(ActuatorCommand(kind=ActuatorCommandKind.PAUSE_UTILITIES_LANE, device_index=None))
            elif (
                state.safety_context_count > 0
                and state.safety_reclaim_allowed
                and self._lane_move_closes_deficit(state, request, RoomRungKind.SAFETY_OFF_GPU)
            ):
                commands.append(ActuatorCommand(kind=ActuatorCommandKind.CYCLE_SAFETY_OFF_GPU, device_index=None))
        if not commands:
            lane_rung = self._starved_head_lane_rung(state, request)
            if lane_rung is not None:
                commands.append(lane_rung)
        return tuple(commands)

    def _starved_head_lane_rung(self, state: DeviceVramState, request: VramRequest) -> ActuatorCommand | None:
        """One service-lane rung for a starved head whose deficit the cheaper rungs cannot close, or None.

        Reached only with an otherwise empty ladder: no idle cache, no idle resident model, no warranted
        context reduction. The lanes' contexts are physically inside the device-free reading the head is
        refused on, and each has an owner-guarded pause with a restore, so a head short by what a lane holds
        has a real remedy the ladder can name. Cheapest first: the post-processing lane, safety off the card,
        the utilities lane; one per evaluation, so the card gives lanes up one at a time and the next
        evaluation prices the result. The first rung of a starvation episode waits out the teardown grace
        (the same clock the idle-context teardown waits out). A later rung waits only for the previous one's
        grade (:attr:`VramRequest.lane_rung_grade`), since the episode has already waited the grace once.
        Offered only when the permitted rungs together would close the deficit (a lane paused for a head that
        still cannot fit is churn), and never when policy withholds lane reclaim. A copy the sweep spares is not
        a permitted rung (:attr:`VramRequest.spared_idle_process_ids`), so a deficit only its eviction closes
        does not take a lane.
        """
        if request.kind not in (VramRequestKind.PRELOAD, VramRequestKind.MONOLITHIC_DISPATCH):
            return None
        if not request.is_head_of_queue or not request.lane_reclaim_permitted:
            return None
        if request.lane_rung_grade is LaneRungGrade.AWAITING_GRADE:
            return None
        if (
            request.lane_rung_grade is LaneRungGrade.NO_RUNG
            and request.starved_seconds < _FIRST_PARTY_TEARDOWN_GRACE_SECONDS
        ):
            return None
        measured = self._measured(request, state)
        room = self._room(request, state, measured)
        if room is None or not room.closable:
            return None
        if state.post_process_context_count > 0 and state.post_process_reclaim_allowed:
            return ActuatorCommand(kind=ActuatorCommandKind.PAUSE_POST_PROCESS_LANE, device_index=None)
        if state.safety_context_count > 0 and state.safety_reclaim_allowed:
            return ActuatorCommand(kind=ActuatorCommandKind.CYCLE_SAFETY_OFF_GPU, device_index=None)
        if state.utilities_context_count > 0 and state.utilities_reclaim_allowed:
            return ActuatorCommand(kind=ActuatorCommandKind.PAUSE_UTILITIES_LANE, device_index=None)
        return None

    def _lane_move_closes_deficit(
        self,
        state: DeviceVramState,
        request: VramRequest,
        rung_kind: RoomRungKind,
    ) -> bool:
        """Whether the permitted ``rung_kind`` rung alone would cover this request's measured deficit.

        Reads the room breakdown the verdict is priced from, so the deficit and the lane's promised return are the
        same figures the starved-head closability test uses. A fixed safety residency lists no rung and so never
        qualifies.
        """
        room = self._room(request, state, self._measured(request, state))
        if room is None or room.deficit_mb <= 0:
            return False
        return any(
            rung.kind is rung_kind and rung.permitted and rung.promised_mb >= room.deficit_mb for rung in room.rungs
        )

    @staticmethod
    def _has_first_party_context_reclaim(request: VramRequest) -> bool:
        """Whether a head's remaining deficit could be relieved by tearing its own idle sibling contexts down.

        A bare CUDA context returns its VRAM only when the process exits, so the per-cycle ladder's
        weight-eviction rungs (release cache, evict idle model) cannot reclaim it. A head whose remaining
        over-commit is exactly its own idle sibling contexts holds a first-party reclaim the ordinary ladder
        cannot describe; the ordinary activation-peak warrant behind ``can_reduce_live_contexts`` does not trip
        on a bare-context over-commit, so without this the head would defer indefinitely on space it could
        itself free. This decides only reachability of that reclaim (whether such contexts exist and the caller
        is a head whose seam owns the teardown), not the timing: the short teardown grace gates when it fires.

        Both the preload/whole-card path and a monolithic-dispatch head reach it. Ordinary staged dispatch still
        never collapses the pool (``can_reduce_live_contexts`` stays False for a dispatch, so the ordinary
        activation-peak warrant never tears a context down); the starved-head escalation is the one exception,
        the same as the preload seam.
        """
        if request.kind not in (VramRequestKind.PRELOAD, VramRequestKind.MONOLITHIC_DISPATCH):
            return False
        return request.is_head_of_queue and request.idle_contexts_teardownable

    def _starvation_context_teardown(self, request: VramRequest) -> tuple[ActuatorCommand, ...] | None:
        """Return a context-teardown actuation once a starved first-party head clears the short teardown grace.

        The reclaim itself (idle sibling contexts the head could free) is decided by
        :meth:`_has_first_party_context_reclaim`; this adds the timing gate. Because the caller only reaches this
        with the candidate not fitting available room and the deficit held by the head's own idle sibling
        contexts, no other remedy can arrive: the escalation is evidence-based, not a long wait. Once such a head
        has been the undispatched head of an idle device past :data:`_FIRST_PARTY_TEARDOWN_GRACE_SECONDS` (a
        short grace that rides out state churn, not the 60s diagnostic threshold), it escalates to a single
        REDUCE_LIVE_CONTEXTS command: the caller reduces the live inference-context count, tearing the idle
        contexts down while protecting the head's own target slot and every busy process, and the freed room is
        verified at device level before the head is admitted (the escalation never force-admits). Returns None
        while the head is younger than the grace or has no such reclaim.
        """
        if not self._has_first_party_context_reclaim(request):
            return None
        if request.starved_seconds < _FIRST_PARTY_TEARDOWN_GRACE_SECONDS:
            return None
        return (ActuatorCommand(kind=ActuatorCommandKind.REDUCE_LIVE_CONTEXTS, device_index=None),)

    def _note_device_free_missing(self, request: VramRequest) -> None:
        """Emit the missing-device-free diagnostic, throttled per cycle per card, and advance its counter.

        A card asked to admit with no device-free reading yet cannot be priced by the primary identity, so
        the request DEFERS. This records that gap so an absence that lasts to the reading bound is visible in
        the log and the counter without flooding either.
        """
        device_key = request.device_index if request.device_index is not None else 0
        self.device_free_missing_defers += 1
        if self._device_free_missing_diag_cycle.get(device_key) == self._cycle_seq:
            return
        self._device_free_missing_diag_cycle[device_key] = self._cycle_seq
        logger.warning(
            f"VRAM admission for {request.job_label} deferred: no device-free reading for card {device_key} "
            "this cycle. Admission neither denies nor fabricates a free figure on a missing measurement; it "
            "waits for the next device reading.",
        )

    def _note_starvation_diagnostic(
        self,
        request: VramRequest,
        state: DeviceVramState,
        measured: AdmissionVerdict,
    ) -> None:
        """Emit the starvation diagnostic for a long-deferred idle-device head, throttled per cycle per card.

        Fires only for a head-of-queue request that has been the undispatched head of an idle device past
        :data:`_STARVATION_DIAGNOSTIC_SECONDS`. It is observability, not an admit: the caller still defers. The
        warning names the full measured arithmetic so a post-mortem of a parked head reads the exact inequality;
        the structural-queue-wedge recovery supervisor is what actually reroutes the job.
        """
        del state
        if not request.is_head_of_queue or request.starved_seconds < _STARVATION_DIAGNOSTIC_SECONDS:
            return
        device_key = request.device_index if request.device_index is not None else 0
        if self._starvation_diag_cycle.get(device_key) == self._cycle_seq:
            return
        self._starvation_diag_cycle[device_key] = self._cycle_seq
        self.starvation_diagnostics += 1
        logger.warning(
            f"Head-of-queue {request.job_label} deferred {request.starved_seconds:.0f}s "
            f">= {_STARVATION_DIAGNOSTIC_SECONDS:.0f}s with no verified progress; it stays queued for the "
            f"structural-wedge recovery supervisor to reroute. Measured: {measured.reason()}.",
        )

    @staticmethod
    def _impossibility_detail(
        request: VramRequest,
        state: DeviceVramState,
        measured: AdmissionVerdict,
    ) -> str:
        """Spell out the achievable-ceiling arithmetic behind a structural-impossibility DENY."""
        ceiling_mb = state.achievable_ceiling_mb() or 0.0
        total_mb = state.total_vram_mb or 0.0
        foreign_mb = state.foreign_floor_mb or 0.0
        return (
            f"candidate {_whole_need_mb(request):.0f} MB against an achievable ceiling of {ceiling_mb:.0f} MB "
            f"(total {total_mb:.0f} - noise {state.noise_buffer_mb:.0f} - foreign floor {foreign_mb:.0f}); "
            f"{measured.reason()}"
        )

    def device_state(self, device_index: int | None) -> DeviceVramState | None:
        """Return the frozen per-device state for a card this cycle, or None when unpriced.

        Lets a caller that received a DENY read the exact measured arithmetic (total, noise, foreign floor)
        the disposition was reasoned from, without reaching into the snapshot itself.
        """
        if self._cycle is None:
            return None
        return self._cycle.device(device_index)

    def any_other_device_can_seat(self, request: VramRequest, *, exclude_device_index: int | None) -> bool:
        """Whether some card other than ``exclude_device_index`` could ever seat this candidate.

        Applies :func:`card_can_seat` to every other card's frozen state with this request's price: True as soon
        as one card can seat it (a real reroute target), False when every other card fails the same
        achievable-ceiling test (or there is no other card). A single-driving-device worker has no other card,
        so this is always False there. Used by the caller to decide whether an unroutable head must be faulted
        terminally rather than deferred toward a reroute that cannot arrive.
        """
        if self._cycle is None:
            return False
        exclude_key = exclude_device_index if exclude_device_index is not None else 0
        return any(
            card_can_seat(request, state)
            for device_index, state in self._cycle.devices.items()
            if device_index != exclude_key
        )
