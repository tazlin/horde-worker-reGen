"""The preload gate ladder: whether one pending job may stage its model this cycle, and onto which slot.

The preload pass walks the pending queue and asks, per job, the questions that stand before the resource
budget: is the job serviceable at all, is its model quarantined, is a copy already resident where the job can
use it, is the host below its RAM floor, which slot may take the load without displacing work another job
needs, and is that slot held by an exclusive job, a growth hold, a model change or the per-card load
serialization gate. Each answer is a decision over the :class:`SchedulingSnapshot` and returns a
:class:`PreloadGatePlan`: the decision, the slot chosen, and the commands (a fault, a process cycle) the
executor runs. The budget step and the send follow an admitting plan on the scheduler.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass, replace

from horde_worker_regen.process_management.ipc.messages import HordeProcessState, ModelLoadState
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType, WorkerCapability
from horde_worker_regen.process_management.models.model_sizing import ModelSizeTier
from horde_worker_regen.process_management.resources.resource_budget import (
    BudgetVerdict,
    StreamForecast,
    effective_inference_reserve_mb,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    VramArbiter,
    VramRequest,
    VramRequestKind,
    card_can_seat,
)
from horde_worker_regen.process_management.scheduling.admission import pricing
from horde_worker_regen.process_management.scheduling.admission.commands import (
    FaultCause,
    FaultJob,
    ReplaceProcess,
    SchedulerCommand,
)
from horde_worker_regen.process_management.scheduling.admission.materialization import (
    ContextReduction,
    MaterializationRequest,
    build_materialization_request,
)
from horde_worker_regen.process_management.scheduling.admission.snapshot import (
    JobSnapshot,
    SchedulingSnapshot,
    SlotSnapshot,
)
from horde_worker_regen.process_management.scheduling.dispatch_affinity import head_aged_past_anti_starvation
from horde_worker_regen.process_management.scheduling.governance.preload_admission import (
    AdmissionDecision,
    PreloadSlotSnapshot,
    card_preload_order,
    compute_preload_disallowed_processes,
    preload_concurrency_blocked,
    select_follower_room_process_id,
    select_head_room_process_id,
)


class PreloadPassControl(enum.Enum):
    """What one pending job's preload decision means for the rest of the scheduling pass."""

    NEXT_JOB = enum.auto()
    """This job does not need anything, was faulted, or stood down for the establish-rate limiter; consider the next
    one."""
    STOP_PASS = enum.auto()
    """A gate deferred or consumed this cycle (RAM floor, no slot, serialization, budget); stop the pass."""
    PRELOAD_SENT = enum.auto()
    """A preload was issued for this job; the pass is done and reports success."""


def pass_control_for(decision: AdmissionDecision) -> PreloadPassControl:
    """Map an admission decision onto the pass control it implies."""
    match decision:
        case AdmissionDecision.ADMIT | AdmissionDecision.PRESTAGE:
            return PreloadPassControl.PRELOAD_SENT
        case (
            AdmissionDecision.NEXT_JOB
            | AdmissionDecision.QUARANTINED
            | AdmissionDecision.UNSERVICEABLE
            | AdmissionDecision.ALREADY_LOADED
            | AdmissionDecision.DEFER_RESIDENCY_GOVERNOR
        ):
            return PreloadPassControl.NEXT_JOB
        case _:
            return PreloadPassControl.STOP_PASS


_WORKER_WIDE_STOPS = frozenset(
    {
        AdmissionDecision.DEFER_RAM_PRESSURE,
        AdmissionDecision.STOP_PASS,
    },
)
"""The stops that describe the host rather than one card, so no card can proceed past them."""

_HEAD_ESCALATION_STOPS = frozenset(
    {
        AdmissionDecision.NO_TARGET,
        AdmissionDecision.DEFER_BUDGET,
    },
)
"""The two stops that mean the head's own escalation is running: the head-room fallback found no slot to
free, or its reclaim ladder is working through the card on its behalf. Both spend pool-wide resources for
the head, so a later job's load must not race them."""


def stop_is_card_scoped(decision: AdmissionDecision, *, is_head_blocker: bool) -> bool:
    """Whether a stopping decision belongs to one card, so the pass may continue over jobs targeting others.

    A card is its own memory and load-serialization domain. Most stops are a statement about the card the
    preload would have landed on, and on a multi-card worker a job that would load elsewhere is unaffected by
    them; the remainder are about the host, or about an escalation being run for the head, and stop
    everything. One preload per cycle remains the ceiling either way: a continued pass is looking for the one
    job that can still be staged.

    | Decision               | Scope       | Why                                                            |
    | ---------------------- | ----------- | -------------------------------------------------------------- |
    | DEFER_RAM_PRESSURE     | worker-wide | The host RAM danger floor: every load routes through host RAM   |
    | STOP_PASS              | worker-wide | A preload send failed; the pool's state is no longer trusted    |
    | NO_TARGET, head        | worker-wide | The head-room fallback is spent: every slot left is one the head needs |
    | DEFER_BUDGET, head     | worker-wide | Its reclaim ladder is evicting for the head; a later load spends that |
    | DEFER_VRAM_GROWTH_HOLD | card        | The target card sits near its paging cliff                      |
    | EXCLUSIVE_IN_PROGRESS  | card        | An exclusive job holds the target card to itself                |
    | DEFER_POST_PROCESSING  | card        | The post-processing lane's card is owed a drain window          |
    | DEFER_CONCURRENCY      | card        | Loads are serialized per device, not worker-wide                |
    | REPLACE_PROCESS        | card        | One slot on one card is being cycled for its model change       |
    | NO_TARGET, later job   | card        | This job found no slot it may use; it withholds no other card   |
    | DEFER_BUDGET, later job| card        | Priced against the target card's own measured free and reserve  |

    A card-scoped stop for the head is still card-scoped: the head is waiting for that one card, and a load
    onto a card it is not waiting for takes nothing from it.

    ``EXCLUSIVE_IN_PROGRESS`` does not stop the target card. The pass goes on over that card for the card's
    exclusive admit (:func:`is_exclusive_beneficiary`), on one card as well as on several.

    Args:
        decision: The recorded decision for the job whose plan stopped the pass.
        is_head_blocker: Whether that job is the queue head, whose escalations outrank later jobs' loads.
    """
    if is_head_blocker and decision in _HEAD_ESCALATION_STOPS:
        return False
    return decision not in _WORKER_WIDE_STOPS


def is_exclusive_beneficiary(job: JobSnapshot, device_index: int | None) -> bool:
    """Return whether ``job`` is the exclusive admit holding ``device_index``.

    After an ``EXCLUSIVE_IN_PROGRESS`` refusal the pass goes on over the held card for this job alone. A job
    refused for the hold can be queued ahead of the card's exclusive admit. A pass that stopped at the refusal
    would never preload the admit. The admit must be planned for this card, so an exclusive admit for another
    card does not pass.
    """
    return job.admitted_exclusive and job.admitted_exclusive_device_index == device_index


@dataclass(frozen=True)
class PreloadGatePlan:
    """One pending job's answer from the gate ladder.

    ``ADMIT`` means every gate passed and the budget step decides next; any other decision is final for this
    cycle. ``commands`` are the actions the decision requires before the pass continues. ``notice`` is the
    operator line an edge-triggered decision wants logged once, and ``records_admission`` is False for the one
    exit that never considered the job (an aux-gated job yielding to a sibling that can sample).
    """

    decision: AdmissionDecision
    job_id: str
    reason: str
    target_process_id: int | None
    commands: tuple[SchedulerCommand, ...] = ()
    is_head_blocker: bool = False
    disallowed_process_ids: frozenset[int] = frozenset()
    """The slots the preload may not displace, for the re-selection an admission that retires the target needs."""
    notice: str | None = None
    records_admission: bool = True
    cold_copy: bool = False
    """Whether the plan loads a single-card cold copy of a model already resident on a busy lane
    (:func:`single_card_cold_copy_may_serve`). Such a load is admitted only where it fits the card as it stands.
    The budget step runs no reclaim for it, and a refusal leaves the head waiting on its resident lane."""

    @property
    def admits(self) -> bool:
        """Whether the gates passed and the budget step is next."""
        return self.decision is AdmissionDecision.ADMIT

    @property
    def pass_control(self) -> PreloadPassControl:
        """What the pass does after this plan, before any budget step."""
        return pass_control_for(self.decision)


@dataclass(frozen=True)
class PreloadPassStep:
    """One executed gate plan: what the pass does next, on which card it happened, and whose plan it was."""

    control: PreloadPassControl
    decision: AdmissionDecision
    """The final decision, which a budget step or a failed send can move away from the plan's own."""
    device_index: int | None
    """The card the preload would have landed on, or None when no target was named (or one card is driven)."""
    is_head_blocker: bool

    @property
    def stops_every_card(self) -> bool:
        """Whether this stop is about the host or the queue, so no other card may be tried this cycle."""
        return not stop_is_card_scoped(self.decision, is_head_blocker=self.is_head_blocker)


def loaded_or_loading_models(snapshot: SchedulingSnapshot) -> frozenset[str | None]:
    """Every model a slot holds (None for an empty slot) plus every model the map records as loaded or loading.

    The empty-slot None is kept deliberately: the pass's fast exit compares this set with the pending models,
    and an empty slot keeps that comparison from short-circuiting the head's clocks.
    """
    models: set[str | None] = {slot.model for slot in snapshot.slots.values()}
    models.update(
        name
        for name, entry in snapshot.model_map.items()
        if entry.load_state.is_loaded() or entry.load_state is ModelLoadState.LOADING
    )
    return frozenset(models)


def pending_models(snapshot: SchedulingSnapshot) -> frozenset[str | None]:
    """Models required by pending jobs."""
    return frozenset(snapshot.queue.jobs[job_id].model for job_id in snapshot.queue.pending_in_placement_order)


def preload_head(snapshot: SchedulingSnapshot) -> str | None:
    """The first pending job that is neither in progress nor awaiting auxiliary preparation.

    An aux-unprepared job never anchors preload as the priority head: it holds no sampling reservation and
    nothing prices around it, so the first job eligible to hold capacity is the head that may escalate eviction.
    """
    return next(
        (
            job_id
            for job_id in snapshot.queue.pending_in_placement_order
            if job_id not in snapshot.queue.in_progress and not snapshot.queue.jobs[job_id].requires_aux_preparation
        ),
        None,
    )


def preload_restarts_head_starvation(snapshot: SchedulingSnapshot, job_id: str, process_id: int) -> bool:
    """Return whether a preload of ``job_id`` onto ``process_id`` restarts the timed head's starvation clock.

    Only a preload for the head, or one on a card that can seat the head (:func:`cards_able_to_seat`), is progress
    for the head. A load for another job on any other card leaves the head as starved as before. Restarting the
    clock there would hold it below the limits its readers act on, head protection's release among them, for as
    long as that other card keeps loading. On one card every preload is on the head's card.
    """
    timed_head_id = snapshot.ledgers.head_admission.starvation_job_id
    if timed_head_id is None or timed_head_id == job_id:
        return True
    timed_head = snapshot.queue.jobs.get(timed_head_id)
    slot = snapshot.slots.get(process_id)
    if timed_head is None or slot is None:
        return True
    preload_card = snapshot.routing_device_index(slot)
    return preload_card is None or preload_card in cards_able_to_seat(snapshot, timed_head)


def every_pending_model_accounted_for(snapshot: SchedulingSnapshot, loaded_models: frozenset[str | None]) -> bool:
    """Whether the pass can exit before considering any job: every pending model is resident where its job can use it.

    Set equality alone is not enough on a multi-GPU host, where a model can be loaded on a card that cannot
    serve the job that wants it, so each pending job must also find its copy on a card eligible for it.
    """
    return loaded_models == pending_models(snapshot) and all(
        model_loaded_for_job(snapshot, job_id, loaded_models) for job_id in snapshot.queue.pending_in_placement_order
    )


def model_loaded_for_job(snapshot: SchedulingSnapshot, job_id: str, loaded_models: frozenset[str | None]) -> bool:
    """Whether the job's model already counts as resident or loading for this job's routing.

    Single-GPU: the card-blind membership test. Multi-GPU: a copy only counts when it sits on a card eligible
    to serve this job; a model resident solely on a card that cannot serve it leaves the job needing its own
    copy, since dispatch will not seat it on the ineligible copy and counting that copy here would withhold
    the preload that gives it one. A job with no eligible card at all keeps the card-blind answer; the
    eligibility fault path owns that case. A map entry whose owning process is gone records no residency.
    """
    job = snapshot.queue.jobs[job_id]
    model = job.model
    if model is None:
        return False
    if not snapshot.multi_gpu_routing_active:
        return model in loaded_models
    allowed = job.eligible_cards
    if not allowed:
        return model in loaded_models
    if any(slot.model == model and slot.device_index in allowed for slot in snapshot.slots.values()):
        return True
    entry = snapshot.model_map.get(model)
    if entry is None:
        return False
    if not (entry.load_state.is_loaded() or entry.load_state is ModelLoadState.LOADING):
        return False
    owner = snapshot.slots.get(entry.process_id)
    return owner is not None and owner.device_index in allowed


def model_copy_count(snapshot: SchedulingSnapshot, model: str) -> int:
    """How many inference slots hold the model, across every card."""
    return sum(
        1
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE and slot.model == model
    )


def model_demand_count(snapshot: SchedulingSnapshot, model: str) -> int:
    """How many pending and in-progress jobs name the model: the work a copy of it could be given."""
    return sum(1 for job in snapshot.queue.jobs.values() if job.model == model)


def duplicate_copies_permitted(snapshot: SchedulingSnapshot, model: str) -> int:
    """How many copies of the model the worker may hold at once.

    Two ceilings, whichever binds first. The queue's own demand: a copy the queue has no job for is a load
    and a lane spent on nothing, so a model with two jobs outstanding earns at most two copies. And the card
    count: copies past one per card land on lanes that share a card with a copy already there, so they add
    weight uploads and VRAM without adding a card that can sample.
    """
    return min(model_demand_count(snapshot, model), snapshot.card_count)


@dataclass(frozen=True)
class ResidentWaitComparison:
    """Represents the two start-to-first-step estimates for a head whose model is resident on a busy lane.

    ``wait_seconds`` is the busy lane's remaining sampling plus the resident dispatch overhead. ``cold_seconds``
    is the cold dispatch overhead on another lane. Neither counts the busy lane's decode tail and result report
    (the wait is understated) nor the second copy's disk-to-RAM read (the cold start is understated).
    """

    wait_seconds: float
    cold_seconds: float

    @property
    def cold_starts_sooner(self) -> bool:
        """Whether the cold copy reaches its first step before the resident lane would."""
        return self.cold_seconds < self.wait_seconds


def resident_wait_or_cold(snapshot: SchedulingSnapshot, job_id: str) -> ResidentWaitComparison | None:
    """Compare waiting for the job's busy resident lane with a cold start elsewhere, or None when not comparable.

    Defined only when exactly one inference slot holds the job's model and that slot is sampling with a trusted
    remaining figure, and the performance model knows both the resident and the cold dispatch overhead for the
    job's signature. Any unknown figure leaves the question unanswered, which keeps the single-copy rule.
    """
    job = snapshot.queue.jobs[job_id]
    if job.model is None or job.resident_overhead_seconds is None or job.cold_overhead_seconds is None:
        return None
    copies = [
        slot
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE and slot.model == job.model
    ]
    if len(copies) != 1:
        return None
    remaining_seconds = copies[0].remaining_sampling_seconds
    if remaining_seconds is None:
        return None
    return ResidentWaitComparison(
        wait_seconds=remaining_seconds + job.resident_overhead_seconds,
        cold_seconds=job.cold_overhead_seconds,
    )


def cold_copy_target(snapshot: SchedulingSnapshot, job_id: str) -> int | None:
    """Return the empty idle inference lane a single-card cold copy may load onto, or None.

    Only a lane holding no model qualifies. The copy is an optimisation of a head that already has a resident
    lane, so it never displaces another lane's model to find room. It also never takes a lane the preload guards
    or another commitment holds (:func:`preload_disallowed_processes`, :func:`lanes_committed_elsewhere`).
    """
    job = snapshot.queue.jobs[job_id]
    excluded = preload_disallowed_processes(snapshot, job) | lanes_committed_elsewhere(snapshot, job.model)
    return next(
        (
            slot.process_id
            for slot in snapshot.slots.values()
            if slot.process_type is HordeProcessType.INFERENCE
            and WorkerCapability.IMAGE_GEN in slot.capabilities
            and slot.is_unoccupied
            and slot.can_accept_job
            and not slot.reserved_for_disaggregation
            and slot.process_id not in excluded
            and slot.process_id not in snapshot.draining_process_ids
        ),
        None,
    )


def single_card_cold_copy_may_serve(snapshot: SchedulingSnapshot, job_id: str) -> bool:
    """Whether the queue head may have a second copy of its model loaded on one card, to start sooner than waiting.

    The head's model sits on a lane that is still sampling. A copy on an idle lane is worth loading only when it
    reaches its first step before the busy lane would (:func:`resident_wait_or_cold`), and only where it can
    sample beside that lane at all. A model holding or needing the whole card rules it out, as does an extra-large
    model (the overlap gate never seats an extra-large job beside another) or a card whose sampling cap leaves no
    room for a second job. It also needs an empty idle lane (:func:`cold_copy_target`).
    Whether the copy fits the card as it stands is the budget step's question, asked with no reclaim behind it.
    """
    job = snapshot.queue.jobs[job_id]
    model = job.model
    if model is None or preload_head(snapshot) != job_id:
        return False
    entry = snapshot.model_map.get(model)
    if entry is not None and entry.load_state is ModelLoadState.LOADING:
        return False
    copies = [
        slot
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE and slot.model == model
    ]
    if len(copies) != 1 or any(copy.can_accept_job for copy in copies):
        return False
    if None not in pricing.cards_able_to_start_job(snapshot):
        return False
    if model in snapshot.whole_card_held_models or snapshot.card(None).whole_card_model is not None:
        return False
    if pricing.size_tier(snapshot, model) >= ModelSizeTier.EXTRA_LARGE:
        return False
    if cold_copy_target(snapshot, job_id) is None:
        return False
    comparison = resident_wait_or_cold(snapshot, job_id)
    if comparison is None or not comparison.cold_starts_sooner:
        return False
    payload = snapshot.queue.payloads[job_id]
    forecast = pricing.forecast_streaming(snapshot, payload, snapshot.services.model_metadata.get_baseline(model))
    return not forecast.needs_exclusive_residency


def duplicate_copy_may_serve(snapshot: SchedulingSnapshot, job_id: str) -> bool:
    """Whether a second copy of the job's already-resident model may be preloaded.

    On one card a duplicate is waste unless it starts the queue head sooner than its busy resident lane would
    (:func:`single_card_cold_copy_may_serve`). Across cards the single-copy rule inverts when no eligible copy can
    start the job now: the queued job would otherwise wait a whole sampling window for weights an idle card
    could be given. A copy can start the job only when its lane accepts work and its card can start a job
    (:func:`~pricing.cards_able_to_start_job`): an idle lane beside a sibling sampling on a card capped at one runs
    nothing until that sibling ends. A duplicate across cards is considered only when at least one eligible copy
    exists, none of them can start the job, no copy is still loading (a load in flight is about to provide a
    serving copy), and the copies already held are inside the bound (:func:`duplicate_copies_permitted`) that
    keeps a burst of one model from taking the whole pool. Whether it lands stays the rest of the ladder's
    decision.
    """
    job = snapshot.queue.jobs[job_id]
    if job.model is None:
        return False
    if not snapshot.multi_gpu_routing_active:
        return single_card_cold_copy_may_serve(snapshot, job_id)
    entry = snapshot.model_map.get(job.model)
    if entry is not None and entry.load_state is ModelLoadState.LOADING:
        return False
    allowed = job.eligible_cards
    if not allowed:
        return False
    copies = [slot for slot in snapshot.slots.values() if slot.model == job.model and slot.device_index in allowed]
    if not copies:
        return False
    startable_cards = pricing.cards_able_to_start_job(snapshot)
    if any(copy.can_accept_job and copy.device_index in startable_cards for copy in copies):
        return False
    return model_copy_count(snapshot, job.model) < duplicate_copies_permitted(snapshot, job.model)


def first_available_inference_slot(
    snapshot: SchedulingSnapshot,
    *,
    disallowed: Iterable[int] = (),
    device_index: int | None = None,
) -> SlotSnapshot | None:
    """The first image-generation slot that can take a load, empty slots first, or None.

    Mirrors the process map's first-available selection: a pinned disaggregation sampler is never a target,
    an unoccupied idle slot is the cheapest, and otherwise any slot that can accept a job.
    """
    excluded = set(disallowed)
    capable = [slot for slot in snapshot.slots.values() if WorkerCapability.IMAGE_GEN in slot.capabilities]
    for slot in capable:
        if device_index is not None and slot.device_index != device_index:
            continue
        if slot.reserved_for_disaggregation or slot.process_id in excluded:
            continue
        if slot.state in (HordeProcessState.WAITING_FOR_JOB, HordeProcessState.PRELOADED_MODEL) and slot.model is None:
            return slot
    for slot in capable:
        if device_index is not None and slot.device_index != device_index:
            continue
        if slot.reserved_for_disaggregation or slot.process_id in excluded:
            continue
        if slot.can_accept_job:
            return slot
    return None


def head_is_starving(snapshot: SchedulingSnapshot, head: JobSnapshot) -> bool:
    """Whether the queued head has aged past the anti-starvation fraction of its ttl."""
    return head_aged_past_anti_starvation(
        now=snapshot.now,
        popped_at=head.popped_at,
        ttl=head.ttl,
        fallback_ttl=snapshot.recent_job_ttl,
    )


def slots_holding_the_head_model(snapshot: SchedulingSnapshot, job_id: str, disallowed: Iterable[int]) -> list[int]:
    """Slots holding the queue head's model that a preload for ``job_id`` must not take, else an empty list.

    A preload placed on the head's own warm slot displaces the copy the head is waiting to run: a priority
    inversion that is worst exactly when the head reaching its anti-starvation window is what pushed a later
    job's preload past it. A slot the head's copy is on is refused outright whenever another idle slot can
    take the preload; with no other slot free the refusal holds only while the head is starving, so a
    single-slot worker still swaps models between jobs. A preload for the head itself, or for the model the
    head needs, displaces nothing and is never refused. The head here is the queue's own first job, since the
    inversion is about the job the horde is waiting on.
    """
    head_id = next(iter(snapshot.queue.pending_in_pop_order), None)
    if head_id is None:
        return []
    head = snapshot.queue.jobs[head_id]
    job = snapshot.queue.jobs[job_id]
    if head.model is None or head_id == job_id or head.model == job.model:
        return []
    excluded = set(disallowed)
    holders = [
        slot.process_id
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE
        and slot.model == head.model
        and slot.process_id not in excluded
    ]
    if not holders:
        return []
    alternative = first_available_inference_slot(snapshot, disallowed=[*excluded, *holders])
    if alternative is not None or head_is_starving(snapshot, head):
        return holders
    return []


def card_inference_load(snapshot: SchedulingSnapshot, device_index: int) -> int:
    """How many of a card's inference slots are busy: the least-loaded routing tie-breaker."""
    return sum(
        1
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE and slot.device_index == device_index and slot.is_busy
    )


def cards_serving_model_at_capacity(snapshot: SchedulingSnapshot, model: str | None) -> frozenset[int]:
    """The cards holding the model whose busy lanes have reached their sampling cap.

    A further copy of the model on such a card would sit idle behind the job already running there, so
    placement ranks these last (:func:`card_preload_order`). With ``max_threads`` above one and a lane free,
    the card is not here and keeps its sticky preference.
    """
    if model is None:
        return frozenset()
    serving = {slot.device_index for slot in snapshot.slots.values() if slot.model == model}
    return frozenset(
        device_index
        for device_index in serving
        if device_index is not None
        and card_inference_load(snapshot, device_index) >= pricing.card_concurrency_cap(snapshot, device_index)
    )


def lanes_committed_elsewhere(snapshot: SchedulingSnapshot, model: str | None) -> frozenset[int]:
    """The inference lanes a preload of ``model`` may not take, because each is committed to work not yet begun.

    A lane owning a dispatched job is committed to it until its first step. A lane the model map records as loading
    another model is committed to that load until the child reports it or the map expires the entry. A child reads
    its control messages one at a time, and the parent books a preload at the send, so a lane still reads idle
    while its load waits in the pipe. A second preload sent then runs ahead of the job the first one is for. A
    preload of the model the lane is already loading is the same load. A lane holding a rung-1 run's copy
    (:func:`~pricing.copy_belongs_to_dominant_run`) is committed to the run's next job, so a preload of another model
    does not take it while the run stands. Unlike the displacement guards (:func:`preload_disallowed_processes`),
    no fallback overrides this.
    """
    loading_by_process = {
        entry.process_id: name
        for name, entry in snapshot.model_map.items()
        if entry.load_state is ModelLoadState.LOADING
    }
    return frozenset(
        slot.process_id
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE
        and (
            slot.current_job_id is not None
            or loading_by_process.get(slot.process_id, model) != model
            or (
                slot.model != model
                and pricing.copy_belongs_to_dominant_run(snapshot, slot.model, snapshot.routing_device_index(slot))
            )
        )
    )


def slots_unable_to_seat(snapshot: SchedulingSnapshot, job: JobSnapshot) -> frozenset[int]:
    """The inference slots a preload of the job skips because their card could never seat it.

    A slot is skipped when its card cannot seat the job at the verdict's price and some other inference slot on an
    eligible card can seat it at the price it will have when free (``JobSnapshot.unseatable_when_free_process_ids``).
    A busy card prices an extra-large job sampler-only, and that discount ends with the card's running job, so the
    head does not wait for a card that can seat it only while busy. A preload has no reroute. A head placed on
    a card that cannot seat it is denied there on every pass, and the whole-card demand reserves that card for it.
    When the job cannot be seated on any eligible card, the check does not skip a slot, and the preload budget step
    faults the head as unroutable.
    """
    unseatable = job.unseatable_process_ids
    if not unseatable:
        return frozenset()
    seatable_elsewhere = any(
        slot.process_type is HordeProcessType.INFERENCE
        and slot.device_index in job.eligible_cards
        and slot.process_id not in unseatable
        and slot.process_id not in job.unseatable_when_free_process_ids
        for slot in snapshot.slots.values()
    )
    return unseatable if seatable_elsewhere else frozenset()


def cards_able_to_seat(snapshot: SchedulingSnapshot, job: JobSnapshot) -> frozenset[int]:
    """The cards the job can use: its eligible cards less each card whose every inference slot cannot seat it.

    The seat question belongs to :func:`slots_unable_to_seat`, so a card drops out only while another eligible card
    can seat the job once free. When a card that can seat it does not exist, every eligible card stays, so the
    starvation clock of such a head still stops and restarts on the eligible cards. The clock's stop condition
    (``InferenceScheduler._update_head_starvation_timer``) and the preloads that restart it
    (:func:`preload_restarts_head_starvation`) both read the head's cards from here. On one card the seat
    check does not mark a slot, so the set is the eligible one.
    """
    unseatable = slots_unable_to_seat(snapshot, job)
    if not unseatable:
        return job.eligible_cards
    slots_by_card: dict[int, list[int]] = {}
    for slot in snapshot.slots.values():
        if (
            slot.process_type is HordeProcessType.INFERENCE
            and slot.device_index is not None
            and slot.device_index in job.eligible_cards
        ):
            slots_by_card.setdefault(slot.device_index, []).append(slot.process_id)
    unseatable_cards = frozenset(
        device_index
        for device_index, process_ids in slots_by_card.items()
        if all(process_id in unseatable for process_id in process_ids)
    )
    return job.eligible_cards - unseatable_cards


def select_preload_target(snapshot: SchedulingSnapshot, job_id: str, disallowed: Iterable[int] = ()) -> int | None:
    """The inference slot to preload the job's model onto, choosing the card on a multi-GPU host, or None.

    Single-GPU: the first available slot. Multi-GPU: among the cards eligible for this job, the same
    sticky-then-least-loaded policy dispatch uses (a card already holding the model first, then the card
    running the fewest jobs, then the most measured free VRAM), taking the first available slot on the best
    card. A card holding the model with no spare sampling capacity ranks last instead of first, so a second
    copy the queue is waiting on goes to a card that can run it. Lanes committed to other work
    (:func:`lanes_committed_elsewhere`) and slots carrying the queue head's own copy are excluded first on
    either topology, and on a multi-GPU host so are slots whose card cannot seat the job
    (:func:`slots_unable_to_seat`).
    """
    job = snapshot.queue.jobs[job_id]
    excluded = sorted(
        set(disallowed) | lanes_committed_elsewhere(snapshot, job.model) | slots_unable_to_seat(snapshot, job)
    )
    head_slots = slots_holding_the_head_model(snapshot, job_id, excluded)
    if head_slots:
        excluded = [*excluded, *head_slots]
    if not snapshot.multi_gpu_routing_active:
        slot = first_available_inference_slot(snapshot, disallowed=excluded)
        return slot.process_id if slot is not None else None
    eligible = set(job.eligible_cards)
    if not eligible:
        return None
    cards_already_serving_model = {slot.device_index for slot in snapshot.slots.values() if slot.model == job.model}
    placement_order = card_preload_order(
        eligible,
        cards_already_serving_model=cards_already_serving_model,
        card_busy_counts={device_index: card_inference_load(snapshot, device_index) for device_index in eligible},
        card_free_vram_mb={device_index: snapshot.cards[device_index].measured_free_mb for device_index in eligible},
        cards_serving_at_concurrency_cap=cards_serving_model_at_capacity(snapshot, job.model),
    )
    for device_index in placement_order:
        slot = first_available_inference_slot(snapshot, disallowed=excluded, device_index=device_index)
        if slot is not None:
            return slot.process_id
    return None


def select_head_room_target(snapshot: SchedulingSnapshot, job_id: str) -> int | None:
    """An eligible idle slot to free for a starved head, overriding the affinity and queued-model guards, or None.

    Never overrides card eligibility, never takes live work (a pinned disaggregation sampler is live work even
    while it idles between stages), a lane committed to other work (:func:`lanes_committed_elsewhere`) or a lane
    on a card that cannot seat the job (:func:`slots_unable_to_seat`), and prefers the cheapest displacement.
    """
    job = snapshot.queue.jobs[job_id]
    eligible = job.eligible_cards if snapshot.multi_gpu_routing_active else None
    committed = lanes_committed_elsewhere(snapshot, job.model) | slots_unable_to_seat(snapshot, job)
    slots = tuple(
        PreloadSlotSnapshot(process_id=slot.process_id, model_name=slot.model, can_accept_job=slot.can_accept_job)
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE
        and (eligible is None or slot.device_index in eligible)
        and not slot.reserved_for_disaggregation
        and slot.process_id not in committed
    )
    return select_head_room_process_id(
        slots,
        in_progress_models=pricing.in_progress_models(snapshot),
        pending_models={
            model
            for model in (snapshot.queue.jobs[job_id].model for job_id in snapshot.queue.pending_in_placement_order)
            if model is not None
        },
    )


def cards_under_sampling_cap(snapshot: SchedulingSnapshot) -> frozenset[int]:
    """The cards running fewer inference jobs than their sampling cap, so a copy landing there can run."""
    return frozenset(
        device_index
        for device_index in snapshot.cards
        if device_index is not None
        and card_inference_load(snapshot, device_index) < pricing.card_concurrency_cap(snapshot, device_index)
    )


def models_spared_from_displacement(snapshot: SchedulingSnapshot, head_job_id: str | None) -> frozenset[str]:
    """The models a follower's copy may never displace: the queue's head and the pass's own head.

    Both are the job the worker is next committed to serving. The queue's own first job is the one the horde
    is waiting on, and the preload pass's head is the one the budget escalates for; taking either's warm copy
    to serve a job behind it is the priority inversion :func:`slots_holding_the_head_model` already refuses on
    the ordinary path.
    """
    head_ids = (next(iter(snapshot.queue.pending_in_pop_order), None), head_job_id)
    return frozenset(
        model
        for head_id in head_ids
        if head_id is not None and (model := snapshot.queue.jobs[head_id].model) is not None
    )


def select_follower_room_target(
    snapshot: SchedulingSnapshot,
    job_id: str,
    *,
    head_job_id: str | None,
) -> int | None:
    """An idle lane holding a less wanted model that a queued follower's copy may displace, or None.

    Multi-GPU only, and only for a job whose model is resident but busy everywhere it may run
    (:func:`duplicate_copy_may_serve`), whose bound on copies has already been applied. Candidate lanes are
    idle, on a card eligible for this job and still under its sampling cap, hold no model an in-progress job
    is using, are not being drained for RAM reclaim, are not a pinned disaggregation sampler, are not committed
    to other work (:func:`lanes_committed_elsewhere`), are not on a card that cannot seat the job
    (:func:`slots_unable_to_seat`), do not have a head's copy, and are not a ready seat
    (:func:`~pricing.ready_seat_process_ids`), since dispatch runs after this pass and would start a job there
    at once.
    :func:`select_follower_room_process_id` ranks what is left by outstanding demand.
    """
    job = snapshot.queue.jobs[job_id]
    if not snapshot.multi_gpu_routing_active or job.model is None:
        return None
    eligible = job.eligible_cards & cards_under_sampling_cap(snapshot)
    if not eligible:
        return None
    spared = models_spared_from_displacement(snapshot, head_job_id)
    live = pricing.in_progress_models(snapshot)
    ready_seats = pricing.ready_seat_process_ids(snapshot)
    committed = lanes_committed_elsewhere(snapshot, job.model) | slots_unable_to_seat(snapshot, job)
    candidates = tuple(
        PreloadSlotSnapshot(
            process_id=slot.process_id,
            model_name=slot.model,
            can_accept_job=slot.can_accept_job,
            retained_resident_since=slot.retained_resident_since,
        )
        for slot in snapshot.slots.values()
        if slot.process_type is HordeProcessType.INFERENCE
        and slot.device_index in eligible
        and slot.can_accept_job
        and not slot.reserved_for_disaggregation
        and slot.process_id not in snapshot.draining_process_ids
        and slot.process_id not in committed
        and slot.model not in live
        and slot.model not in spared
        and slot.process_id not in ready_seats
    )
    if not candidates:
        return None
    return select_follower_room_process_id(
        candidates,
        loading_model_demand=model_demand_count(snapshot, job.model),
        model_demand={
            slot.model_name: model_demand_count(snapshot, slot.model_name)
            for slot in candidates
            if slot.model_name is not None
        },
    )


def preload_disallowed_processes(snapshot: SchedulingSnapshot, job: JobSnapshot) -> set[int]:
    """The slots this job's preload may not displace.

    The queued-model guard, model-process affinity and the RAM-draining marks compose in
    :func:`compute_preload_disallowed_processes`; a job that is not the admitted exclusive one may also not
    take a slot whose card an exclusive job holds. On a multi-GPU host no preload takes a lane another pending
    job is about to start on (:func:`~pricing.ready_seat_process_ids`), whichever regime the queued-model guard
    is in. The pass runs before dispatch in the same cycle, so the load would take the lane from a job about to
    start on it. The guards only exclude targets and never wedge the queue, since the head-room fallback
    deliberately overrides them.
    """
    inference_slots = [slot for slot in snapshot.slots.values() if slot.process_type is HordeProcessType.INFERENCE]
    disallowed = compute_preload_disallowed_processes(
        queued_model_process_ids=sorted(snapshot.lifecycle.processes_with_model_for_queued_job),
        busy_process_ids=[slot.process_id for slot in snapshot.slots.values() if slot.is_busy],
        prefer_busy_only=pricing.loaded_inference_count(snapshot, None)
        < len(snapshot.queue.pending_in_placement_order) + len(snapshot.queue.in_progress),
        inference_process_models={slot.process_id: slot.model for slot in inference_slots},
        wanted_models=pricing.wanted_models(snapshot),
        max_inference_processes=snapshot.max_inference_processes,
        draining_process_ids=snapshot.draining_process_ids,
    )
    if snapshot.multi_gpu_routing_active:
        disallowed.update(pricing.ready_seat_process_ids(snapshot))
    if not job.admitted_exclusive:
        disallowed.update(
            slot.process_id
            for slot in inference_slots
            if snapshot.card(snapshot.routing_device_index(slot)).exclusive_job_in_progress
        )
    return disallowed


def preloading_count(snapshot: SchedulingSnapshot, device_index: int | None) -> int:
    """How many processes are mid-preload on the card (or worker-wide for None)."""
    return sum(
        1
        for slot in snapshot.slots.values()
        if (device_index is None or slot.device_index == device_index)
        and slot.state is HordeProcessState.PRELOADING_MODEL
    )


def decide_preload_gates(
    snapshot: SchedulingSnapshot,
    job_id: str,
    *,
    head_job_id: str | None,
    loaded_models: frozenset[str | None],
) -> PreloadGatePlan:
    """Run one pending job through the gate ladder, up to and including target selection.

    The gates, in order: aux preparation (yields to a sibling able to sample), unserviceable (faults),
    quarantine (faults), already resident for this job's routing, the absolute RAM danger floor, target
    selection over the disallowed set with the head-room and follower-room fallbacks, the exclusive-job hold on
    the target's card, the pending post-processing hold on the lane's card, the aux-gated occupied-slot refusal,
    the growth hold, cycle-on-model-change (replaces the child), and the per-card load serialization gate. An
    admitting plan names the target; the budget step follows.

    Args:
        snapshot: The cycle's snapshot.
        job_id: The pending job to consider.
        head_job_id: The queue head (see :func:`preload_head`), which alone may escalate to displacing another
            queued model.
        loaded_models: The models already resident or loading (see :func:`loaded_or_loading_models`).

    A single-card cold copy (:func:`single_card_cold_copy_may_serve`) is held to its empty target with no
    fallback, and any gate that would stop it reads instead as the already-resident exit with no commands. The
    head keeps its resident lane, and the pass goes on as it would without the copy.
    """
    gate_plan = _decide_preload_gate_ladder(snapshot, job_id, head_job_id=head_job_id, loaded_models=loaded_models)
    if not gate_plan.cold_copy or gate_plan.admits:
        return gate_plan
    return PreloadGatePlan(
        decision=AdmissionDecision.ALREADY_LOADED,
        job_id=job_id,
        reason=f"model already resident and a cold copy was not loaded ({gate_plan.reason})",
        target_process_id=None,
    )


def _decide_preload_gate_ladder(
    snapshot: SchedulingSnapshot,
    job_id: str,
    *,
    head_job_id: str | None,
    loaded_models: frozenset[str | None],
) -> PreloadGatePlan:
    """Run the gate ladder :func:`decide_preload_gates` describes, marking a single-card cold copy's plans."""
    job = snapshot.queue.jobs[job_id]
    if job.model is None:
        raise ValueError(f"job.model is None ({snapshot.queue.payloads[job_id]})")
    # Set once the already-resident gate has let a single-card copy through. Every plan after it includes the mark.
    cold_copy = False

    def plan(
        decision: AdmissionDecision,
        reason: str,
        *,
        target: int | None = None,
        commands: tuple[SchedulerCommand, ...] = (),
        notice: str | None = None,
        records_admission: bool = True,
        is_head_blocker: bool = False,
        disallowed: frozenset[int] = frozenset(),
    ) -> PreloadGatePlan:
        return PreloadGatePlan(
            decision=decision,
            job_id=job_id,
            reason=reason,
            target_process_id=target,
            commands=commands,
            is_head_blocker=is_head_blocker,
            disallowed_process_ids=disallowed,
            notice=notice,
            records_admission=records_admission,
            cold_copy=cold_copy,
        )

    # An aux-unprepared job must not compete for capacity: staging its model reserves a lane and prices VRAM
    # around work that cannot sample yet, so any job able to run outranks it. With no such sibling the
    # reservation costs nobody anything, and withholding it only serializes the checkpoint load behind the
    # auxiliary download the load could have run alongside.
    aux_gated = job.requires_aux_preparation
    if aux_gated and head_job_id is not None:
        return plan(
            AdmissionDecision.NEXT_JOB, "aux-gated job yields to a sibling able to sample", records_admission=False
        )

    payload = snapshot.queue.payloads[job_id]
    if job.unserviceable_reason is not None:
        commands = () if job.in_progress else (FaultJob(payload, FaultCause.UNSERVICEABLE, job.unserviceable_reason),)
        return plan(AdmissionDecision.UNSERVICEABLE, job.unserviceable_reason, commands=commands)

    if job.model in snapshot.lifecycle.quarantined_models:
        reason = "model load quarantined"
        commands = () if job.in_progress else (FaultJob(payload, FaultCause.QUARANTINED, reason),)
        return plan(AdmissionDecision.QUARANTINED, reason, commands=commands)

    already_loaded = model_loaded_for_job(snapshot, job_id, loaded_models)
    if already_loaded and not duplicate_copy_may_serve(snapshot, job_id):
        return plan(AdmissionDecision.ALREADY_LOADED, "model already resident or loading")
    cold_copy = already_loaded and not snapshot.multi_gpu_routing_active

    # Loading a new model routes its weights through system RAM first, so admitting one while the host is
    # already below its danger floor is the OS OOM kill, not progress. The governor's tick has already
    # degraded the host this cycle; this only defers the load.
    if snapshot.budget_active and snapshot.host_ram.pressure.under_pressure:
        return plan(
            AdmissionDecision.DEFER_RAM_PRESSURE,
            "system RAM danger floor",
            notice=(
                f"RAM danger floor reached: deferring preload of {job.model} ({snapshot.host_ram.pressure.reason()}). "
                "Shedding idle footprint and pausing pops."
            ),
        )

    # A cold copy is an optimisation for a head that already has a resident lane, so it never escalates as the
    # head and takes neither the displacement fallback nor head-priority pricing and reclaim.
    is_head_blocker = head_job_id is not None and job_id == head_job_id and not cold_copy
    # The commitment and the seat check join the plan's disallowed set as well as every selector below, so a
    # target re-selected after admission retired the chosen one is held to them too.
    disallowed = (
        frozenset(preload_disallowed_processes(snapshot, job))
        | lanes_committed_elsewhere(snapshot, job.model)
        | slots_unable_to_seat(snapshot, job)
    )
    admit_reason = "gates passed"
    if cold_copy:
        comparison = resident_wait_or_cold(snapshot, job_id)
        if comparison is not None:
            admit_reason = (
                f"gates passed (a cold copy starts in {comparison.cold_seconds:.1f}s against "
                f"{comparison.wait_seconds:.1f}s waiting for the busy resident lane)"
            )
        target = cold_copy_target(snapshot, job_id)
    else:
        target = select_preload_target(snapshot, job_id, disallowed)
    if target is None and is_head_blocker:
        # Affinity is provisioned against the inference-process ceiling, so with more resident models than
        # running processes it can pin every slot and starve a genuinely queued head. The head must make
        # progress whether or not the budget is active, so fall back to a displacement target that spares live
        # work. A slot retaining weights a queued job reuses is not spared here: the placement order has
        # already moved that job ahead of this one.
        target = select_head_room_target(snapshot, job_id)
    if target is None and duplicate_copy_may_serve(snapshot, job_id):
        # The same guard starves a follower with no fallback of its own: a job whose model is resident only on
        # lanes that are busy is owed a copy, and on a full pool every lane holds the last copy of some wanted
        # model, so target selection finds nothing. Copies follow demand, so a lane whose model the queue is
        # asking for less than this one may be taken. Reached only after the head's own fallback has declined,
        # which considers strictly more lanes, so this can only ever add a target for a follower.
        target = select_follower_room_target(snapshot, job_id, head_job_id=head_job_id)
        if target is not None:
            admit_reason = "gates passed (displacing a lower-demand idle copy)"
    if target is None:
        return plan(
            AdmissionDecision.NO_TARGET,
            "no idle inference slot available",
            is_head_blocker=is_head_blocker,
            disallowed=disallowed,
        )

    slot = snapshot.slots[target]
    scope_card = snapshot.card(snapshot.routing_device_index(slot))
    if scope_card.exclusive_job_in_progress and not job.admitted_exclusive:
        return plan(
            AdmissionDecision.EXCLUSIVE_IN_PROGRESS,
            "exclusive over-budget job in progress on target card",
            target=target,
        )

    # A pending post-processing chain is owed the next drain window on the lane's own card: a load started
    # there keeps the card never-idle and the chain never gets its turn. The lane is one card's tenant, so
    # this holds that card's loads and no other's, matching the dispatch-side overlap hold. On a single-GPU
    # host the pass has already exited before reaching any job, so this is inert there by construction.
    if (
        snapshot.pending_post_processing_reserve_mb > 0.0
        and snapshot.post_processing_lane_card_index is not None
        and slot.device_index == snapshot.post_processing_lane_card_index
    ):
        return plan(
            AdmissionDecision.DEFER_POST_PROCESSING,
            "pending post-processing is owed the next drain window on the target card",
            target=target,
        )

    # Displacing a resident model, cycling a process or evicting to make room are all costs paid on behalf of a
    # job that cannot sample until its auxiliary files land, and the model thrown away may be one a
    # dispatchable job still wants.
    if aux_gated and not slot.is_unoccupied:
        return plan(AdmissionDecision.NEXT_JOB, "aux-gated preload would displace an occupied slot", target=target)

    # While the target card's device-level free VRAM sits below the soft floor, bringing a model to a slot that
    # does not already hold it would grow a footprint already near the WDDM paging cliff. A job already in
    # progress is exempt, because its preload is part of live work on the card. The plan records whether the
    # declined job is the pass's head, and a cold copy of the head does not count as the head. When the head is
    # declined, the scheduler unloads the retained copy of a released whole-card residency.
    if scope_card.growth_held and not job.in_progress:
        return plan(
            AdmissionDecision.DEFER_VRAM_GROWTH_HOLD,
            "device-free governor holding VRAM growth (device near paging cliff)",
            target=target,
            is_head_blocker=is_head_blocker,
        )

    if (
        slot.state is not HordeProcessState.WAITING_FOR_JOB
        and slot.model is not None
        and snapshot.config.cycle_process_on_model_change
        and not snapshot.shutting_down
    ):
        return plan(
            AdmissionDecision.REPLACE_PROCESS,
            "cycling process for model change",
            target=target,
            commands=(ReplaceProcess(target),),
        )

    # Serialize preloads per card, not worker-wide: two checkpoints loading onto one device stack their
    # disk-read and allocation spikes, while a load onto an idle card is independent of one on another card.
    preloading = preloading_count(snapshot, snapshot.routing_device_index(slot))
    if preload_concurrency_blocked(
        num_preloading=preloading,
        max_concurrent_inference_processes=snapshot.max_concurrent_inference_processes,
        very_fast_disk_mode=bool(snapshot.config.very_fast_disk_mode),
    ):
        return plan(
            AdmissionDecision.DEFER_CONCURRENCY,
            "preload concurrency gate",
            target=target,
            notice=f"Already preloading {preloading} models, waiting for one to finish before preloading {job.model}",
        )

    return plan(
        AdmissionDecision.ADMIT,
        admit_reason,
        target=target,
        is_head_blocker=is_head_blocker,
        disallowed=disallowed,
    )


# ---- the budget step's pricing


@dataclass(frozen=True)
class PricedPreload:
    """A preload priced for the arbiter, with the predictive verdict and forecast its diagnostics read."""

    priced: MaterializationRequest
    predictive: BudgetVerdict
    """The static budget's verdict: its rejected peak sizes the context reduction, and its ``fits`` annotates a
    defer the measured arbiter takes against a candidate the static forecast called a fit."""
    forecast: StreamForecast
    context_reduction: ContextReduction

    @property
    def max_resident(self) -> int | None:
        """The context-reduction depth after the measured widening."""
        return self.priced.max_resident


def preload_candidate_delta_mb(
    snapshot: SchedulingSnapshot,
    job_id: str,
    process_id: int | None,
    *,
    co_tenant_discount: bool = True,
) -> float | None:
    """The VRAM (MB) a preload of the job charges the card at admission.

    Without the clearance lease a preload is the VRAM moment (the child loads the weights when the job starts),
    so it is priced at the job's full marginal sampling charge. Under the lease a preload only stages the job
    in system RAM and the weights load inside the leased sample call, so the charge is capped at the staging
    encode footprint, the same figure a staged dispatch books; the full fit-or-evict runs at clearance. Pricing
    the stage at the full peak would park the next model's disk read behind the current sample on every model
    switch, which is exactly the work the stage exists to overlap. ``co_tenant_discount`` is passed to
    :func:`pricing.candidate_delta_mb`.
    """
    job = snapshot.queue.jobs[job_id]
    delta_mb = pricing.candidate_delta_mb(
        snapshot,
        snapshot.queue.payloads[job_id],
        job.baseline,
        process_id=process_id,
        disaggregated=job.disaggregation_class_eligible,
        co_tenant_discount=co_tenant_discount,
    )
    if delta_mb is None or not bool(snapshot.config.gpu_sampling_lease_enabled):
        return delta_mb
    return min(delta_mb, pricing.staging_charge_mb(job.baseline))


def preload_slot_can_seat(
    snapshot: SchedulingSnapshot,
    job_id: str,
    process_id: int,
    *,
    when_free: bool = False,
) -> bool:
    """Whether the slot's card could ever seat a preload of the job, by the arbiter's ceiling test.

    The request has the price :func:`price_preload` gives the arbiter for this slot
    (:func:`preload_candidate_delta_mb`, with no holdings), so the result matches the structural DENY on this
    card. With ``when_free`` the price drops the co-tenant discount, which is the price the card will have once
    its running jobs end and the lane is free to take the job. A card with no arbiter state this cycle can seat,
    as the verdict admits on a missing measurement.
    """
    slot = snapshot.slots[process_id]
    device_index = snapshot.routing_device_index(slot)
    state = snapshot.card(device_index).arbiter_state
    if state is None:
        return True
    job = snapshot.queue.jobs[job_id]
    request = VramRequest(
        kind=VramRequestKind.PRELOAD,
        job_label=str(job.model),
        baseline=job.baseline,
        device_index=device_index,
        target_process_id=process_id,
        candidate_delta_mb=preload_candidate_delta_mb(snapshot, job_id, process_id, co_tenant_discount=not when_free),
    )
    return card_can_seat(request, state)


def predictive_vram_verdict(snapshot: SchedulingSnapshot, job_id: str, device_index: int | None) -> BudgetVerdict:
    """The static VRAM budget's verdict for the job against the card's measured free and the committed reserve.

    Priced sampler-only on the same terms as the measured candidate (:func:`pricing.candidate_delta_mb`), so
    the two verdicts agree about a job joining an extra-large co-tenant.
    """
    job = snapshot.queue.jobs[job_id]
    payload = snapshot.queue.payloads[job_id]
    return snapshot.services.vram_budget.check_job(
        payload,
        job.baseline,
        snapshot.card(device_index).measured_free_mb,
        committed_reserve_mb=snapshot.committed_vram_reserve_mb,
        disaggregated=job.disaggregation_class_eligible
        or pricing.prices_sampler_only_on_card(snapshot, payload, device_index),
    )


def context_reduction_demand(
    snapshot: SchedulingSnapshot,
    predictive: BudgetVerdict,
    forecast: StreamForecast,
    *,
    is_head_blocker: bool,
    device_index: int | None,
) -> ContextReduction:
    """The head's context-reduction depth and whether reducing live contexts is a warranted remedy.

    A moderate head's weights fit after a model eviction but its activation peak does not while this many
    contexts are live (each extra context retains VRAM the allocator never returns). Reducing the live
    inference-process count to the largest that still seats the rejected peak plus its structural reserve is
    the remedy. The depth keys on the honest streaming floor, not the operator's configured margin, so only a
    genuinely card-filling peak pushes the co-resident count below the live pool; a demand resting on untrusted
    (unmeasured-fallback) overhead figures is not warranted. The warrant is measured, never an operator
    preference: ``whole_card_exclusive_residency`` governs exclusive residencies, and a context reduction is
    not one.
    """
    max_resident: int | None = None
    if predictive.predicted_mb is not None:
        total_vram_mb = snapshot.card(device_index).total_vram_mb
        structural_reserve_mb = (
            effective_inference_reserve_mb(total_vram_mb, 0.0, platform=snapshot.platform)
            if total_vram_mb is not None
            else predictive.reserve_mb
        )
        max_resident = pricing.max_coresident_for_peak_mb(
            snapshot,
            predictive.predicted_mb,
            structural_reserve_mb,
            device_index=device_index,
        )
    demanded = (
        is_head_blocker
        and max_resident is not None
        and pricing.loaded_inference_count(snapshot, device_index) > max_resident
    )
    warranted = pricing.whole_card_warranted(
        forecast,
        marginal_overhead_mb=pricing.marginal_process_overhead_mb(snapshot, None),
    )
    return ContextReduction(max_resident=max_resident, can_reduce_live_contexts=demanded and warranted)


def price_preload(
    snapshot: SchedulingSnapshot,
    job_id: str,
    process_id: int,
    *,
    arbiter: VramArbiter,
    is_head_blocker: bool,
    forecast: StreamForecast,
) -> PricedPreload:
    """Price a preload onto the slot: the predictive verdict, the context reduction it sizes, the arbiter request."""
    slot = snapshot.slots[process_id]
    device_index = snapshot.routing_device_index(slot)
    predictive = predictive_vram_verdict(snapshot, job_id, device_index)
    context_reduction = context_reduction_demand(
        snapshot,
        predictive,
        forecast,
        is_head_blocker=is_head_blocker,
        device_index=device_index,
    )
    priced = build_materialization_request(
        snapshot,
        job_id,
        process_id,
        arbiter=arbiter,
        is_head_of_queue=is_head_blocker,
        head_outstanding_mb=None,
        candidate_delta_override_mb=preload_candidate_delta_mb(snapshot, job_id, process_id),
        kind=VramRequestKind.PRELOAD,
        context_reduction=context_reduction,
        forecast=forecast,
        prepared_head_reprices_activation=False,
    )
    return PricedPreload(priced=priced, predictive=predictive, forecast=forecast, context_reduction=context_reduction)


# ---- the RAM verdict


class RamChargeKind(enum.Enum):
    """Which marginal accounting priced a preload's system-RAM staging charge."""

    WHOLE = enum.auto()
    """The whole checkpoint, with no reusable pages on the target."""
    PAGE_REUSE = enum.auto()
    """The whole checkpoint net of the pages the idle target retained from its unloaded model."""
    COMPONENT = enum.auto()
    """The UNet-only residual a disaggregation-class sampler stages; the text encoders and VAE never enter it."""


@dataclass(frozen=True)
class RamAdmission:
    """The system-RAM budget's verdict for a preload and the accounting that produced it."""

    verdict: BudgetVerdict
    """The physical-RAM verdict at the load's marginal accounting."""
    kind: RamChargeKind
    commit_verdict: BudgetVerdict | None = None
    """The verdict for the checkpoint mapping against available commit, or None when it is not priced
    (:func:`decide_commit_admission`)."""

    @property
    def commit_bound(self) -> bool:
        """Whether physical RAM fits the load and commit alone refuses it."""
        return self.verdict.fits and self.commit_verdict is not None and not self.commit_verdict.fits

    @property
    def fits(self) -> bool:
        """Whether the staging charge fits available host RAM above the danger floor, and its mapping fits commit."""
        return self.verdict.fits and not self.commit_bound

    def reason(self) -> str:
        """Return a short explanation for logging the decision, naming commit when commit refused the load."""
        commit = self.commit_verdict
        if commit is None or not self.commit_bound or commit.predicted_mb is None or commit.available_mb is None:
            return self.verdict.reason()
        available = "n/a" if self.verdict.available_mb is None else f"{self.verdict.available_mb:.0f}"
        return (
            f"job needs ~{commit.predicted_mb:.0f} MB + {commit.reserve_mb:.0f} MB reserve "
            f"vs {available} MB available (commit-bound: {commit.available_mb:.0f} MB committable): does NOT fit"
        )


def decide_commit_admission(snapshot: SchedulingSnapshot, job_id: str, process_id: int) -> BudgetVerdict | None:
    """Judge the checkpoint mapping a load makes against the host's available commit.

    A child maps the checkpoint as a copy-on-write view, which on Windows charges the whole file to commit at map
    time however few of its pages are resident. The charge is therefore the checkpoint's file size plus the job's
    feature RAM (private allocations charge commit too), with no page-reuse or component credit. The staging
    charge can be a learned resident-set peak, which does not see the mapping, so it does not price commit. The
    reserve, the danger floor and the outstanding planned RAM are the RAM verdict's own.

    Returns:
        The verdict, or None when the load is not priced against commit: the host reports no commit figure
        (POSIX), the checkpoint's size is unknown, or the target already holds the checkpoint and maps nothing.
    """
    committable_mb = snapshot.host_ram.available_commit_mb
    job = snapshot.queue.jobs[job_id]
    if committable_mb is None or job.model is None or job.checkpoint_file_mb is None:
        return None
    if job.model in snapshot.slots[process_id].checkpoint_models_held:
        return None
    return snapshot.services.ram_budget.check_job(
        snapshot.queue.payloads[job_id],
        job.baseline,
        committable_mb,
        committed_reserve_mb=snapshot.services.reserve_ledger.total_ram_mb(),
        danger_floor_mb=snapshot.host_ram.danger_floor_mb,
        staging_charge_mb=job.checkpoint_file_mb + job.feature_ram_mb,
        outstanding_planned_mb=snapshot.host_ram.outstanding_planned_mb,
    )


def component_charge_mb(snapshot: SchedulingSnapshot, job_id: str, process_id: int) -> float | None:
    """The UNet-only RAM staging charge (MB) for the job onto the slot, or None to price the whole checkpoint.

    None whenever the component charge does not apply: the job is not disaggregation-class, or no
    component-identity sidecar can be read for its checkpoint (a ``.ckpt`` pickle never carries one), so a
    model that lacks a sidecar is never admitted more strictly than the whole-checkpoint path. A checkpoint
    whose identity the residency map shows already staged on the slot is charged 0.0: its pages are resident,
    so the stage materialises nothing (the RAM analogue of the resident-weight credit on the VRAM side).
    """
    job = snapshot.queue.jobs[job_id]
    if job.component_charge_mb is None or job.model is None:
        return None
    if job.model in snapshot.slots[process_id].checkpoint_models_held:
        return 0.0
    return job.component_charge_mb


def decide_ram_admission(snapshot: SchedulingSnapshot, job_id: str, process_id: int) -> RamAdmission:
    """Judge a preload's staging charge against available host RAM, at its marginal accounting.

    A disaggregation-class job with a sidecar is charged its UNet-only component; otherwise the whole
    checkpoint is charged net of the reusable pages an idle target retained from its unloaded model (the credit
    is gated on the danger floor inside the budget so it never admits into a floor breach). The two are
    alternative marginal accountings of the same load, so the component charge supersedes the credit.
    Either checkpoint charge includes the job's feature RAM, so admission prices the whole job's demand.

    A swap onto a slot that kept its pages is priced at the checkpoint's learned swap growth once that
    evidence is trusted, in place of the credit heuristic; swaps are most loads on a worker whose models
    stay resident, so this is where learning has evidence.

    Where the host reports commit, the load's checkpoint mapping is judged against it as well
    (:func:`decide_commit_admission`), and the admission fits only when both verdicts do.
    """
    job = snapshot.queue.jobs[job_id]
    slot = snapshot.slots[process_id]
    commit_verdict = decide_commit_admission(snapshot, job_id, process_id)
    component = component_charge_mb(snapshot, job_id, process_id)
    is_component = component is not None
    features = job.feature_ram_mb
    if not is_component and slot.reuse_credit_mb > 0.0 and job.swap_charge_mb is not None:
        whole = None if job.staging_charge_mb is None else job.staging_charge_mb + features
        learned = snapshot.services.ram_budget.check_job(
            snapshot.queue.payloads[job_id],
            job.baseline,
            snapshot.host_ram.available_mb,
            committed_reserve_mb=snapshot.services.reserve_ledger.total_ram_mb(),
            danger_floor_mb=snapshot.host_ram.danger_floor_mb,
            staging_charge_mb=job.swap_charge_mb + features,
            outstanding_planned_mb=snapshot.host_ram.outstanding_planned_mb,
        )
        if whole is not None and learned.predicted_mb is not None and learned.predicted_mb < whole:
            learned = replace(
                learned,
                uncredited_predicted_mb=whole,
                reusable_credit_mb=whole - learned.predicted_mb,
            )
        return RamAdmission(verdict=learned, kind=RamChargeKind.PAGE_REUSE, commit_verdict=commit_verdict)
    verdict = snapshot.services.ram_budget.check_job(
        snapshot.queue.payloads[job_id],
        job.baseline,
        snapshot.host_ram.available_mb,
        committed_reserve_mb=snapshot.services.reserve_ledger.total_ram_mb(),
        reusable_credit_mb=0.0 if is_component else slot.reuse_credit_mb,
        danger_floor_mb=snapshot.host_ram.danger_floor_mb,
        disaggregated=is_component,
        component_charge_mb=None if component is None else component + features,
        staging_charge_mb=None if job.staging_charge_mb is None else job.staging_charge_mb + features,
        outstanding_planned_mb=snapshot.host_ram.outstanding_planned_mb,
    )
    if is_component:
        kind = RamChargeKind.COMPONENT
    elif verdict.reusable_credit_mb > 0.0:
        kind = RamChargeKind.PAGE_REUSE
    else:
        kind = RamChargeKind.WHOLE
    return RamAdmission(verdict=verdict, kind=kind, commit_verdict=commit_verdict)


def preload_ram_stage_mb(snapshot: SchedulingSnapshot, job_id: str, process_id: int) -> float:
    """The checkpoint RAM (MB) a preload stages onto the slot at its admitted accounting, without feature RAM.

    This is the planned RAM the scheduler books when it sends the preload. Feature RAM is booked at dispatch,
    against the process that allocates it, so a stage and its job's features are never one entry.
    """
    predicted = decide_ram_admission(snapshot, job_id, process_id).verdict.predicted_mb
    if predicted is None:
        return 0.0
    return max(0.0, predicted - snapshot.queue.jobs[job_id].feature_ram_mb)


# ---- the idle-lane warm


STAGED_LANE_STATES: frozenset[HordeProcessState] = frozenset({HordeProcessState.INFERENCE_PRIMED})
"""The states of a lane holding a job it has not started sampling: staged for clearance, or loading after it."""


@dataclass(frozen=True)
class IdleLaneWarm:
    """Represents one warm request: an idle lane re-reading its held checkpoint's pages ahead of a pending job."""

    process_id: int
    model: str
    job_id: str
    """The pending job the warm is for; the scheduler sends at most one warm per (process, job) pair."""
    room_mb: float
    """The host RAM (MB) the warm was judged against: available memory less the protected checkpoints."""


def _staged_lane_models(snapshot: SchedulingSnapshot) -> set[str]:
    """The models of lanes that own a job they have not started sampling."""
    models: set[str] = set()
    for slot in snapshot.slots.values():
        if slot.state not in STAGED_LANE_STATES or slot.current_job_id is None:
            continue
        job = snapshot.queue.jobs.get(slot.current_job_id)
        model = job.model if job is not None and job.model is not None else slot.model
        if model is not None:
            models.add(model)
    return models


def _checkpoint_sizes_mb(snapshot: SchedulingSnapshot) -> dict[str, float]:
    """Each queued or running model's whole-checkpoint staging charge (MB), where one is known."""
    sizes: dict[str, float] = {}
    for job in snapshot.queue.jobs.values():
        if job.model is not None and job.staging_charge_mb is not None:
            sizes.setdefault(job.model, job.staging_charge_mb)
    return sizes


WARM_IDLE_LANE_STATES: frozenset[HordeProcessState] = frozenset(
    {HordeProcessState.WAITING_FOR_JOB, HordeProcessState.PRELOADED_MODEL},
)
"""The states of a lane with no job that may take a warm. ``PRELOADED_MODEL`` counts as busy for dispatch, but a
lane parked on a finished preload holds its model in RAM with nothing running, which is the case a warm is for."""


def _lane_idles_holding(snapshot: SchedulingSnapshot, slot: SlotSnapshot, model: str) -> bool:
    """Whether the lane is idle, holds ``model`` in RAM by the model map's record, and has no other load coming."""
    if not (slot.is_alive and slot.can_accept_job) or slot.current_job_id is not None:
        return False
    if slot.state not in WARM_IDLE_LANE_STATES or slot.model != model:
        return False
    entry = snapshot.model_map.get(model)
    if entry is None or entry.process_id != slot.process_id or entry.load_state is not ModelLoadState.LOADED_IN_RAM:
        return False
    return not any(
        other.process_id == slot.process_id and other.load_state is ModelLoadState.LOADING
        for name, other in snapshot.model_map.items()
        if name != model
    )


def select_idle_lane_warms(
    snapshot: SchedulingSnapshot,
    *,
    warmed: frozenset[tuple[int, str]],
) -> list[IdleLaneWarm]:
    """Return the idle lanes to warm this cycle, in queue order, while each warm's read fits the host.

    A lane holding a model keeps its weights as views over the checkpoint file, and the host may drop those
    pages while the lane idles; a warm has the child read them back before the job is dispatched. The pass runs
    after the cycle's dispatch, so a pending job whose model sits on a lane that could take it now has already
    been seated, and a job still pending here is one the cycle could not start.

    A warm that evicts the pages of the lane that loads next trades one cold read for another. The protected
    models are therefore those of staged lanes (:data:`STAGED_LANE_STATES`, owning a job) and of every earlier
    pending job; each job's model joins the set before the job is judged, warmed or not. A cleared or sampling
    lane's model is not protected: its weights are on the device, and its pages are needed again only by a later
    job of that model, which the walk covers. The room for a warm is the host's admissible memory (free plus
    reclaimable cache, as psutil reports it, lowered to available commit where the host reports one) less the
    whole checkpoints of the protected models other than the
    job's own, and the warm needs room for its whole checkpoint: the parent cannot see which pages are cached,
    and a staged lane's uncached pages are read at clearance and need the room. The walk stops at the first
    warm that does not fit. A checkpoint's size is the job's ``staging_charge_mb``, the figure
    :func:`decide_ram_admission` prices a preload's staging at; a model with no known size is not warmed and
    charges the room nothing.

    A candidate lane accepts jobs, owns no job, is in :data:`WARM_IDLE_LANE_STATES`, is seated with the job's
    model, and is the model map's ``LOADED_IN_RAM`` holder of it with no load of another model in flight. A lane
    is warmed at most once per pending job (``warmed`` holds the pairs already sent), and a lane with a warm
    outstanding for any pending job, or chosen earlier in this walk, is not warmed again until that job leaves
    the queue.

    Args:
        snapshot: The cycle's snapshot, taken after the dispatch pass.
        warmed: The (process id, job id) pairs warmed in earlier cycles whose job is still pending.

    Returns:
        The warms to send, in queue order.
    """
    pending_ids = [
        job_id
        for job_id in snapshot.queue.pending_in_pop_order
        if job_id in snapshot.queue.jobs and not snapshot.queue.jobs[job_id].in_progress
    ]
    owned_job_ids = {slot.current_job_id for slot in snapshot.slots.values() if slot.current_job_id is not None}
    pending_set = set(pending_ids)
    busy_warming = {process_id for process_id, job_id in warmed if job_id in pending_set}
    sizes = _checkpoint_sizes_mb(snapshot)
    protected = _staged_lane_models(snapshot)
    warms: list[IdleLaneWarm] = []
    for job_id in pending_ids:
        job = snapshot.queue.jobs[job_id]
        if job.model is None or job_id in owned_job_ids:
            continue
        model = job.model
        protected.add(model)
        lane = next(
            (
                slot
                for process_id, slot in sorted(snapshot.slots.items())
                if (process_id, job_id) not in warmed
                and process_id not in busy_warming
                and _lane_idles_holding(snapshot, slot, model)
            ),
            None,
        )
        own_mb = sizes.get(model)
        if lane is None or own_mb is None:
            continue
        room_mb = snapshot.host_ram.admissible_mb - sum(
            sizes.get(protected_model, 0.0) for protected_model in protected if protected_model != model
        )
        if room_mb < own_mb:
            break
        busy_warming.add(lane.process_id)
        warms.append(IdleLaneWarm(process_id=lane.process_id, model=model, job_id=job_id, room_mb=room_mb))
    return warms
