"""The immutable picture of the worker that one scheduling cycle decides from.

Every field is something the preload, dispatch or clearance pipeline reads from a collaborator today. Building
it once at the start of a cycle, and again only at a declared phase boundary, is what makes those pipelines
decisions rather than sequences of reads interleaved with actuations: two gates in one cycle can no longer see
two different cards.

The snapshot carries values, not collaborators. The three pricing services it does carry (model metadata, the
learned footprint store, the context overhead model) are read-only within a cycle and are consumed only by pure
pricing functions. The committed reserve ledger is passed through in the same way until its planned charges are folded
into the card snapshot.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse

from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.messages import HordeControlFlag, HordeProcessState, ModelLoadState
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType, WorkerCapability
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import PauseOwner, ProcessLifecycleManager
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.device_free_governor import GovernorState
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    RamBudget,
    RamPressureVerdict,
    VramBudget,
)
from horde_worker_regen.process_management.resources.vram_arbiter import DeviceVramState
from horde_worker_regen.process_management.resources.vram_footprints import LearnedFootprintStore
from horde_worker_regen.process_management.scheduling.context_overhead_model import ContextOverheadModel
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    DominanceRung,
    WholeCardPhase,
    WholeCardResidencyLedger,
)
from horde_worker_regen.process_management.scheduling.ledgers.dispatch_holds import DispatchHoldLedger
from horde_worker_regen.process_management.scheduling.ledgers.head_admission import (
    HeadAdmissionLedger,
    LatestPreloadAdmission,
)
from horde_worker_regen.process_management.scheduling.ledgers.ram_reclaim import (
    RamReclaimLedger,
    staging_reuse_credit_mb,
)
from horde_worker_regen.process_management.scheduling.ledgers.retention import (
    RETENTION_STALE_HOLD_SECONDS,
    RetentionLedger,
)
from horde_worker_regen.process_management.scheduling.ledgers.safety_placement import SafetyPlacementLedger

if TYPE_CHECKING:
    # The pricing module imports this one, so the verdict's type is named for the checker only.
    from horde_worker_regen.process_management.scheduling.admission.pricing import CardDominance


def job_key(job: ImageGenerateJobPopResponse) -> str | None:
    """The string id the snapshot keys a job by, or None for a job without one."""
    return str(job.id_) if job.id_ is not None else None


@dataclass(frozen=True)
class SlotSnapshot:
    """One child process as the pipelines see it."""

    process_id: int
    os_pid: int | None
    device_index: int
    process_type: HordeProcessType
    capabilities: WorkerCapability
    """The work kinds the process serves; preload targets are chosen among the image-generation capable."""
    state: HordeProcessState
    model: str | None
    baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None
    last_control_flag: HordeControlFlag | None
    reserved_mb: int | None
    allocated_mb: int | None
    ram_usage_bytes: int
    retained_resident_model: str | None
    retained_resident_since: float | None
    """When the slot's retention episode began, or None when it holds nothing (or nothing stamped it yet).

    The only dispatch-recency reading the slot carries: a retention episode starts when a job leaves the slot
    holding its weights, so an older stamp is a slot whose model has gone longer without work."""
    retention_granted_model: str | None
    is_busy: bool
    can_accept_job: bool
    is_alive: bool
    is_unoccupied: bool
    current_job_id: str | None
    held_component_count: int
    resident_weight_models: frozenset[str]
    """Models whose weights are in VRAM on this slot right now, as the model map answers it."""
    aimdo_mb: int | None
    parked_preload: bool
    """Whether the slot has sat on a completed preload past the retention stale horizon with no job."""
    reserved_for_disaggregation: bool
    """Whether the slot is pinned as an in-flight disaggregated job's sampler: live work even while it idles."""
    reuse_credit_mb: float
    """The retained, reusable resident RSS (MB) a preload onto this slot can reuse instead of allocating."""
    checkpoint_models_held: frozenset[str]
    """Checkpoints staged in the slot's RAM component cache, by bare model name."""
    staged_short_of_sampling: bool = False
    """Whether the slot owns a dispatched job it has not started sampling: a clearance waiter or one cleared
    and still loading."""
    clearance_wait_entered: bool = False
    """Whether the slot is staged and its child has entered its clearance wait for the job it owns, so its
    encode is done and the device-free reading already holds everything it will hold until cleared."""
    remaining_sampling_seconds: float | None = None
    """Seconds left in the slot's denoise loop, extrapolated from its step heartbeat, or None while the slot
    is not sampling or its rate cannot yet be trusted (before its second step and a minimum share of its steps)."""
    device_copy_departing: bool = False
    """Whether a VRAM unload sent to the slot is still unserved. ``resident_weight_models`` and ``reserved_mb``
    then describe memory that is leaving: they still count as occupancy, and they do not credit a candidate."""


@dataclass(frozen=True)
class CardSnapshot:
    """One card's measured and governed state."""

    device_index: int | None
    """The card, or None for the worker-wide view a single-GPU host schedules against."""
    total_vram_mb: float | None
    measured_free_mb: float | None
    governor_state: GovernorState
    growth_held: bool
    arbiter_state: DeviceVramState | None
    """The arbiter's frozen measurement for this cycle, or None before the arbiter has a cycle."""
    whole_card_model: str | None
    """The model a whole-card residency holds this card for, or None."""
    whole_card_phase: WholeCardPhase | None
    max_concurrent_inference: int | None
    target_process_count: int | None
    config: reGenBridgeData
    """The card's effective config: its per-card resolution on a multi-GPU host, else the global config."""
    reserved_by_pid: Mapping[int, float]
    """The live GPU processes' measured allocator reservation (MB) by process id, the figure planned
    reserve charges decay against."""
    foreign_floor_mb: float | None
    """The sustained VRAM the OS, desktop or other processes hold on the card, or None when unmeasured."""
    exclusive_job_in_progress: bool
    """Whether an exclusive over-budget job is pending or in progress in this card's scope (worker-wide for
    the card-agnostic view), which suppresses unrelated staging onto it."""
    dominance: CardDominance | None = None
    """The card's dominance verdict over its offered set, or None before its total is known. Computed by the
    scheduler when one of its inputs changes, never per cycle."""


@dataclass(frozen=True)
class JobSnapshot:
    """A pending or in-progress job as the gates judge it."""

    job_id: str
    model: str | None
    baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None
    in_progress: bool
    admitted_exclusive: bool
    admitted_over_budget: bool
    aux_models_prepared: bool
    degraded_dispatch_pending: bool
    disaggregation_class_eligible: bool
    """Whether the job belongs to the disaggregation class (sampler-only pricing), by the wired predicate."""
    tracked: bool
    """Whether the tracker holds a record for the job (accepted work rather than a speculative offer)."""
    measured_attempt_devices: frozenset[int | None]
    """Cards (or the worker-wide key) on which the job has an active measured-load attempt."""
    measured_attempt_spent_devices: frozenset[int | None]
    """Cards (or the worker-wide key) on which the job has ever started a measured-load attempt."""
    eligible_cards: frozenset[int]
    """Cards whose effective config can serve the job; every card on a single-GPU host."""
    requires_aux_preparation: bool
    """Whether the job names LoRAs or textual inversions its files are not yet prepared for."""
    popped_at: float | None
    """When the worker popped the job, on the tracker's clock, or None when untracked."""
    ttl: float | None
    """The horde's time-to-live for the job in seconds, or None when it supplied none."""
    unserviceable_reason: str | None
    """Why no serving card can ever host the job's model minimum, or None when some card can."""
    component_charge_mb: float | None
    """The UNet-only RAM staging charge (MB) for a disaggregation-class job whose checkpoint carries a
    component-identity sidecar, else None: the whole checkpoint is priced. Excludes feature RAM."""
    staging_charge_mb: float | None = None
    """The whole checkpoint's RAM staging charge (MB): trusted measured peak, else file bytes, else the
    context seed. Excludes feature RAM."""
    checkpoint_file_mb: float | None = None
    """The checkpoint file's size (MB), or None when it cannot be resolved or statted. A mapped file charges its
    whole size to commit, which no resident-set reading sees, so the commit verdict prices this figure."""
    feature_ram_mb: float = 0.0
    """RAM (MB) the job's features allocate in every process, added to whichever checkpoint charge applies."""
    swap_charge_mb: float | None = None
    """The trusted learned RAM growth (MB) of swapping this checkpoint onto a slot that kept its pages, else
    None. Excludes feature RAM."""
    resident_overhead_seconds: float | None = None
    """The learned dispatch-to-first-step seconds for the job's signature on a lane already holding its model in
    VRAM, or None until the performance model has enough observations (or none is wired)."""
    cold_overhead_seconds: float | None = None
    """The learned dispatch-to-first-step seconds for the job's signature on a lane not holding its model in VRAM,
    or None until the performance model has enough observations (or none is wired)."""
    admitted_exclusive_device_index: int | None = None
    """The planned card of the job's exclusive admit, or None when the job is not admitted exclusively or the
    admit has no card."""
    unseatable_process_ids: frozenset[int] = frozenset()
    """The inference slots on the job's eligible cards whose card could never seat a preload of the job.

    On these cards the preload price exceeds the achievable ceiling, which is the arbiter's structural DENY.
    Filled for pending jobs on a multi-GPU host only, since a single-GPU host has no other card to skip to."""
    unseatable_when_free_process_ids: frozenset[int] = frozenset()
    """The inference slots on the job's eligible cards whose card could not seat a preload of the job once free.

    Priced without the co-tenant discount a busy card gives an extra-large job, which ends with the card's running
    job. Filled only for a job with an unseatable slot, since the preload target reads it only then."""


@dataclass(frozen=True)
class QueueSnapshot:
    """The queue in placement order, with the in-progress set and each job's gate facts."""

    pending_in_placement_order: tuple[str, ...]
    pending_in_pop_order: tuple[str, ...]
    """The pending queue in the order the tracker holds it, which the lookahead and demand reads use."""
    in_progress: tuple[str, ...]
    jobs: Mapping[str, JobSnapshot]
    payloads: Mapping[str, ImageGenerateJobPopResponse]
    """The pop responses themselves, for the pricing functions that read the payload."""

    def head(self) -> str | None:
        """The first pending job no process is running: the head of the queue."""
        return next((job_id for job_id in self.pending_in_placement_order if job_id not in self.in_progress), None)


@dataclass(frozen=True)
class ModelMapEntry:
    """One model-map entry: which process claims the model and how far its load has got."""

    model: str
    load_state: ModelLoadState
    process_id: int


@dataclass(frozen=True)
class LifecycleSnapshot:
    """The lifecycle manager's flags the gates read."""

    safety_gpu_paused: bool
    safety_pause_owner: PauseOwner | None
    safety_transition_pending: bool
    safety_gpu_card: int | None
    post_process_gpu_paused: bool
    safety_pool_failing: bool
    pending_safety_starts: bool
    pending_safety_start_devices: frozenset[int]
    quarantined_models: frozenset[str]
    """The queued models whose loads are quarantined."""
    processes_with_model_for_queued_job: frozenset[int]


@dataclass(frozen=True)
class HostRamSnapshot:
    """System RAM as the RAM gates read it."""

    available_mb: float
    total_mb: float
    reserve_mb: float
    danger_floor_mb: float
    pressure: RamPressureVerdict
    """The governor's verdict for this tick, or a live reading before the first tick."""
    outstanding_planned_mb: float = 0.0
    """Admitted RAM (MB) the available reading does not yet reflect, net of what has materialised."""
    available_commit_mb: float | None = None
    """The host's available commit (MB), against which a load that maps a checkpoint is also priced. None where
    a mapping is not charged to commit (POSIX), so the RAM gates price physical RAM alone."""

    @property
    def admissible_mb(self) -> float:
        """Physical available RAM (MB), lowered to available commit where the host reports one."""
        if self.available_commit_mb is None:
            return self.available_mb
        return min(self.available_mb, self.available_commit_mb)

    @property
    def commit_bound(self) -> bool:
        """Whether available commit, not physical RAM, sets :attr:`admissible_mb`."""
        return self.available_commit_mb is not None and self.available_commit_mb < self.available_mb


@dataclass(frozen=True)
class HeadAdmissionView:
    """The head-admission ledger's fields the gates read, frozen for the cycle."""

    starvation_job_id: str | None
    starvation_since: float
    barrier_job_id: str | None
    ram_defer_job_id: str | None
    recovery_hold_since: float
    last_preload_admission: LatestPreloadAdmission | None
    model_recently_missing: bool
    heavy_head_admitted_at: float


@dataclass(frozen=True)
class DispatchHoldView:
    """The dispatch-hold ledger's fields the gates read, frozen for the cycle."""

    hold_since: Mapping[str, float]
    reclaim_requested: frozenset[str]
    pp_defer_holds: frozenset[str]
    clearance_hold_ids: frozenset[str]
    clearance_granted_ids: frozenset[str] = frozenset()
    """In-progress jobs the clearance gate has granted their load-and-sample window."""
    closable_holds: frozenset[str] = frozenset()
    """Held jobs whose latest room breakdown the permitted reclaim rungs cover (``room_closable``), so the hold
    releases once that reclaim lands rather than waiting on the probe or on foreign VRAM."""


@dataclass(frozen=True)
class RetentionView:
    """The retention ledger's fields the gates read, frozen for the cycle."""

    wddm_paging_active: bool
    slot_dispatch_history: Mapping[int, tuple[str, ...]]
    pending_eviction_process_ids: frozenset[int]


@dataclass(frozen=True)
class SafetyPlacementView:
    """The safety-placement ledger's fields the gates read, frozen for the cycle."""

    reclaim_pause_requested: bool
    weights_demoted: bool


@dataclass(frozen=True)
class RamReclaimView:
    """The RAM-reclaim ledger's fields the gates read, frozen for the cycle."""

    cycle_at: float
    pending_reuse_credit_process_ids: frozenset[int]


@dataclass(frozen=True)
class LedgerViews:
    """Every ledger's read view for the cycle."""

    head_admission: HeadAdmissionView
    dispatch_holds: DispatchHoldView
    retention: RetentionView
    safety_placement: SafetyPlacementView
    ram_reclaim: RamReclaimView


@dataclass(frozen=True)
class PricingServices:
    """Read-only collaborators the pure pricing functions consume.

    Each is stable within a cycle: the metadata and overhead model change only on a config reload, the footprint
    store only when a child reports, and the reserve ledger only when the executor applies a plan.
    """

    model_metadata: ModelMetadata
    footprint_store: LearnedFootprintStore | None
    overhead: ContextOverheadModel
    reserve_ledger: CommittedReserveLedger
    vram_budget: VramBudget
    """The predictive VRAM budget: the static peak estimate and the configured reserve a preload is sized from."""
    ram_budget: RamBudget
    """The system-RAM budget a preload's staging charge is judged against."""


@dataclass(frozen=True)
class SchedulingSnapshot:
    """Everything one scheduling cycle decides from."""

    now: float
    multi_gpu_routing_active: bool
    cards: Mapping[int | None, CardSnapshot]
    slots: Mapping[int, SlotSnapshot]
    queue: QueueSnapshot
    model_map: Mapping[str, ModelMapEntry]
    lifecycle: LifecycleSnapshot
    host_ram: HostRamSnapshot
    config: reGenBridgeData
    budget_active: bool
    vram_reserve_mb: float
    safety_footprint_mb: float
    """The device VRAM (MB) the safety process costs while it sits on the GPU: the one safety price."""
    safety_on_gpu_permitted: bool
    context_constant_mb: float
    """The per-process CUDA-context charge (MB) the committed ledger and the learned store net out."""
    max_inference_processes: int
    max_concurrent_inference_processes: int
    draining_process_ids: frozenset[int]
    """Inference slots draining for host RAM reclaim: fed no new work until recycled."""
    shutting_down: bool
    recent_job_ttl: float | None
    """The most recent ttl the horde supplied, the fallback for a job that carries none."""
    committed_vram_reserve_mb: float
    """The reserve ledger's combined committed VRAM (MB) across every flow, charged against any card."""
    models_with_results: frozenset[str]
    """Models that have completed at least one job on this worker, the trust gate for measured footprints."""
    whole_card_held_models: frozenset[str]
    """Models holding a whole-card residency somewhere, which pressure eviction never takes."""
    dominant_runs: Mapping[str, int | None]
    """The models a rung-1 run holds, each mapped to the card it holds (None on a single-GPU host)."""
    pop_claim_model: str | None
    """The model the standing claim over the pop offer names, or None when the offer is unclaimed."""
    platform: str
    """The ``sys.platform`` token the prices are shaped for: the admission margin's fraction and ComfyUI's
    reserve both differ on Windows, and every pricing frame reads the one token the scheduler was given."""
    post_processing_lane_card_index: int | None
    """The card the idle post-processing lane sits on, or None when no lane is free to take a chain.

    The card ``pending_post_processing_reserve_mb`` was measured for, so the two are read as a pair: a lane
    is a card's tenant, and a chain waiting for it competes for that card's VRAM and no other's."""
    pending_post_processing_reserve_mb: float
    """The smallest known pending post-processing chain peak (MB), or 0.0 when nothing is pending or no
    estimate is known. Unknown estimates read as nothing pending: every memory gate here restricts only on
    evidence."""
    ledgers: LedgerViews
    services: PricingServices

    @property
    def card_count(self) -> int:
        """How many cards the worker routes across; 1 when routing is card-agnostic."""
        if not self.multi_gpu_routing_active:
            return 1
        return sum(1 for key in self.cards if key is not None)

    def card(self, device_index: int | None) -> CardSnapshot:
        """The card a slot's memory is scoped to, or the worker-wide view when routing is card-agnostic."""
        key = device_index if self.multi_gpu_routing_active else None
        return self.cards[key]

    def config_for(self, device_index: int | None) -> reGenBridgeData:
        """The effective config for a card: its per-card resolution when one exists, else the global."""
        card = self.cards.get(device_index)
        return card.config if card is not None else self.config

    def routing_device_index(self, slot: SlotSnapshot) -> int | None:
        """The card a slot's memory is scoped to: its device on a multi-GPU host, the whole worker otherwise."""
        return slot.device_index if self.multi_gpu_routing_active else None

    def slots_of_type(self, process_type: HordeProcessType) -> tuple[SlotSnapshot, ...]:
        """The slots of one process type, in process-id order."""
        return tuple(slot for slot in self.slots.values() if slot.process_type is process_type)

    def model_loaded(self, model: str) -> bool:
        """Whether the model map records the model as loaded on some process."""
        entry = self.model_map.get(model)
        return entry is not None and entry.load_state is ModelLoadState.LOADED_IN_VRAM


def snapshot_slot(
    process_info: HordeProcessInfo,
    horde_model_map: HordeModelMap,
    *,
    now: float,
    reserved_for_disaggregation: bool = False,
    checkpoint_models_held: frozenset[str] = frozenset(),
    remaining_sampling_seconds: float | None = None,
) -> SlotSnapshot:
    """Freeze one process record, answering weight residency through the model map for the models it names."""
    job = process_info.current_inference_job()
    candidates = {name for name, info in horde_model_map.root.items() if info.process_id == process_info.process_id}
    candidates.update(
        name for name in (process_info.loaded_horde_model_name, process_info.retained_resident_model) if name
    )
    return SlotSnapshot(
        process_id=process_info.process_id,
        os_pid=process_info.os_pid,
        device_index=process_info.device_index,
        process_type=process_info.process_type,
        capabilities=process_info.capabilities,
        state=process_info.last_process_state,
        model=process_info.loaded_horde_model_name,
        baseline=process_info.loaded_horde_model_baseline,
        last_control_flag=process_info.last_control_flag,
        reserved_mb=process_info.process_reserved_mb,
        allocated_mb=process_info.process_allocated_mb,
        ram_usage_bytes=process_info.ram_usage_bytes,
        retained_resident_model=process_info.retained_resident_model,
        retained_resident_since=process_info.retained_resident_since,
        retention_granted_model=process_info.retention_granted_model,
        is_busy=process_info.is_process_busy(),
        can_accept_job=process_info.can_accept_job(),
        is_alive=process_info.is_process_alive(),
        is_unoccupied=process_info.is_unoccupied(),
        current_job_id=job_key(job) if job is not None else None,
        held_component_count=len(process_info.held_components or ()),
        resident_weight_models=frozenset(
            name for name in candidates if horde_model_map.weights_resident_on_process(name, process_info)
        ),
        aimdo_mb=process_info.process_aimdo_mb,
        parked_preload=process_info.is_parked_preload(now=now, dwell_seconds=RETENTION_STALE_HOLD_SECONDS),
        reserved_for_disaggregation=reserved_for_disaggregation,
        reuse_credit_mb=staging_reuse_credit_mb(process_info),
        checkpoint_models_held=checkpoint_models_held,
        staged_short_of_sampling=process_info.is_staged_short_of_sampling(),
        clearance_wait_entered=process_info.is_waiting_on_clearance(),
        remaining_sampling_seconds=remaining_sampling_seconds,
        device_copy_departing=process_info.device_copy_departing,
    )


def snapshot_ledgers(
    *,
    head_admission: HeadAdmissionLedger,
    dispatch_holds: DispatchHoldLedger,
    retention: RetentionLedger,
    safety_placement: SafetyPlacementLedger,
    ram_reclaim: RamReclaimLedger,
) -> LedgerViews:
    """Freeze the five ledgers' gate-facing fields."""
    return LedgerViews(
        head_admission=HeadAdmissionView(
            starvation_job_id=head_admission.starvation_job_id,
            starvation_since=head_admission.starvation_since,
            barrier_job_id=head_admission.barrier_job_id,
            ram_defer_job_id=head_admission.ram_defer_job_id,
            recovery_hold_since=head_admission.recovery_hold_since,
            last_preload_admission=head_admission.last_preload_admission,
            model_recently_missing=head_admission.model_recently_missing,
            heavy_head_admitted_at=head_admission.heavy_head_admitted_at,
        ),
        dispatch_holds=DispatchHoldView(
            hold_since=dict(dispatch_holds.hold_since),
            reclaim_requested=frozenset(dispatch_holds.reclaim_requested),
            pp_defer_holds=frozenset(dispatch_holds.pp_defer_holds),
            clearance_hold_ids=frozenset(dispatch_holds.clearance_hold_ids),
            clearance_granted_ids=frozenset(dispatch_holds.clearance_granted_ids),
            closable_holds=frozenset(
                job_id
                for job_id in dispatch_holds.hold_since
                if dispatch_holds.room_inputs.get(job_id, {}).get("room_closable") is True
            ),
        ),
        retention=RetentionView(
            wddm_paging_active=retention.wddm_paging_active,
            slot_dispatch_history=retention.slot_dispatch_history(),
            pending_eviction_process_ids=retention.pending_eviction_process_ids(),
        ),
        safety_placement=SafetyPlacementView(
            reclaim_pause_requested=safety_placement.reclaim_pause_requested,
            weights_demoted=safety_placement.weights_demoted,
        ),
        ram_reclaim=RamReclaimView(
            cycle_at=ram_reclaim.cycle_at,
            pending_reuse_credit_process_ids=frozenset(ram_reclaim.pending_reuse_credits),
        ),
    )


def build_scheduling_snapshot(
    *,
    now: float,
    process_map: ProcessMap,
    job_tracker: JobTracker,
    pending_in_placement_order: Iterable[ImageGenerateJobPopResponse],
    horde_model_map: HordeModelMap,
    process_lifecycle: ProcessLifecycleManager,
    card_runtimes: Mapping[int, CardRuntime],
    bridge_data: reGenBridgeData,
    model_metadata: ModelMetadata,
    footprint_store: LearnedFootprintStore | None,
    overhead: ContextOverheadModel,
    reserve_ledger: CommittedReserveLedger,
    vram_budget: VramBudget,
    ram_budget: RamBudget,
    whole_card_ledger: WholeCardResidencyLedger,
    whole_card_phase: Callable[[int | None], tuple[str | None, WholeCardPhase]],
    measured_free_mb: Callable[[int | None], float | None],
    reported_total_mb: Callable[[int | None], float | None],
    governor_state: Callable[[int | None], GovernorState],
    platform: str = sys.platform,
    growth_held: Callable[[int | None], bool],
    arbiter_state: Callable[[int | None], DeviceVramState | None],
    foreign_floor_mb: Callable[[int | None], float | None],
    eligible_cards: Callable[[ImageGenerateJobPopResponse], set[int]],
    disaggregation_class_eligible: Callable[[ImageGenerateJobPopResponse], bool],
    unserviceable_reason: Callable[[ImageGenerateJobPopResponse], str | None],
    component_charge_mb: Callable[[ImageGenerateJobPopResponse], float | None],
    staging_charge_mb: Callable[[ImageGenerateJobPopResponse], float | None],
    checkpoint_file_mb: Callable[[ImageGenerateJobPopResponse], float | None],
    feature_ram_mb: Callable[[ImageGenerateJobPopResponse], float],
    swap_charge_mb: Callable[[ImageGenerateJobPopResponse], float | None],
    checkpoint_models_held: Callable[[int], frozenset[str]],
    host_ram: HostRamSnapshot,
    budget_active: bool,
    vram_reserve_mb: float,
    safety_footprint_mb: float,
    safety_on_gpu_permitted: bool,
    context_constant_mb: float,
    max_inference_processes: int,
    max_concurrent_inference_processes: int,
    draining_process_ids: frozenset[int],
    shutting_down: bool,
    recent_job_ttl: float | None,
    models_with_results: frozenset[str],
    post_processing_lane_card_index: int | None,
    pending_post_processing_reserve_mb: float,
    ledgers: LedgerViews,
    remaining_sampling_seconds: Callable[[HordeProcessInfo], float | None] | None = None,
    dispatch_overhead_seconds: Callable[[ImageGenerateJobPopResponse, bool], float | None] | None = None,
    dominance: Callable[[int | None], CardDominance | None] | None = None,
    pop_claim_model: str | None = None,
    preload_slot_can_seat: PreloadSeatCheck | None = None,
) -> SchedulingSnapshot:
    """Freeze the worker for one cycle.

    Takes the collaborators explicitly so the builder is testable without a scheduler; the scheduler's
    ``snapshot`` method is the one production caller and supplies its own accessors for the per-card
    measurements. ``remaining_sampling_seconds``, ``dispatch_overhead_seconds`` (job, resident at dispatch) and
    ``dominance`` are optional. Without them every slot and job carries None for those figures and every card
    carries no dominance verdict. ``pop_claim_model`` is the model the standing claim over the pop offer names,
    and without it the snapshot reads the offer as unclaimed. ``preload_slot_can_seat`` prices a pending job's
    preload on a slot from the frozen snapshot. It fills ``JobSnapshot.unseatable_process_ids`` and
    ``unseatable_when_free_process_ids`` on a multi-GPU host, and without it every job reads as seatable everywhere.
    """
    multi_gpu = len(card_runtimes) > 1
    card_keys: list[int | None] = [None]
    if multi_gpu:
        card_keys.extend(sorted(card_runtimes))
    cards: dict[int | None, CardSnapshot] = {}
    reserved_by_pid_all = {
        info.process_id: (info.device_index, float(info.process_reserved_mb))
        for info in process_map.values()
        if info.process_reserved_mb is not None
    }
    for key in card_keys:
        runtime = card_runtimes.get(key) if key is not None else None
        held_model, phase = whole_card_phase(key)
        cards[key] = CardSnapshot(
            device_index=key,
            total_vram_mb=reported_total_mb(key),
            measured_free_mb=measured_free_mb(key),
            governor_state=governor_state(key),
            growth_held=growth_held(key),
            arbiter_state=arbiter_state(key),
            whole_card_model=held_model,
            whole_card_phase=phase if held_model is not None else None,
            max_concurrent_inference=(
                runtime.live_thread_limit(
                    base_threads=bridge_data.max_threads, live_threads=max_concurrent_inference_processes
                )
                if runtime is not None
                else None
            ),
            target_process_count=runtime.target_process_count if runtime is not None else None,
            config=runtime.config if runtime is not None else bridge_data,
            reserved_by_pid={
                pid: reserved
                for pid, (device, reserved) in reserved_by_pid_all.items()
                if key is None or device == key
            },
            foreign_floor_mb=foreign_floor_mb(key),
            exclusive_job_in_progress=job_tracker.has_exclusive_job_in_progress(key),
            dominance=dominance(key) if dominance is not None else None,
        )

    in_progress_jobs = list(job_tracker.jobs_in_progress)
    pending_jobs = list(pending_in_placement_order)
    pop_order = tuple(key for key in (job_key(job) for job in job_tracker.jobs_pending_inference) if key)
    payloads: dict[str, ImageGenerateJobPopResponse] = {}
    jobs: dict[str, JobSnapshot] = {}
    in_progress_ids: list[str] = []
    pending_ids: list[str] = []
    for job, is_in_progress in [(job, True) for job in in_progress_jobs] + [(job, False) for job in pending_jobs]:
        key = job_key(job)
        if key is None:
            continue
        if key in jobs:
            if not is_in_progress:
                pending_ids.append(key)
            continue
        payloads[key] = job
        tracked = job_tracker.get_tracked_job(job.id_) if job.id_ is not None else None
        has_aux = bool(job.payload.loras) or bool(job.payload.tis)
        jobs[key] = JobSnapshot(
            job_id=key,
            model=job.model,
            baseline=model_metadata.get_baseline(job.model) if job.model is not None else None,
            in_progress=is_in_progress,
            admitted_exclusive=job_tracker.is_admitted_exclusive(job),
            admitted_over_budget=job_tracker.is_admitted_over_budget(job),
            aux_models_prepared=job_tracker.are_job_aux_models_prepared(job),
            degraded_dispatch_pending=job_tracker.is_degraded_dispatch_pending(job),
            disaggregation_class_eligible=disaggregation_class_eligible(job),
            tracked=tracked is not None,
            measured_attempt_devices=frozenset(
                device for device in card_keys if job_tracker.is_measured_attempt_on_device(job, device)
            ),
            measured_attempt_spent_devices=frozenset(
                device for device in card_keys if job_tracker.has_spent_measured_attempt_on_device(job, device)
            ),
            eligible_cards=frozenset(eligible_cards(job)),
            requires_aux_preparation=has_aux and not job_tracker.are_job_aux_models_prepared(job),
            popped_at=tracked.time_popped if tracked is not None else None,
            ttl=float(job.ttl) if job.ttl is not None else None,
            unserviceable_reason=unserviceable_reason(job),
            component_charge_mb=component_charge_mb(job),
            staging_charge_mb=staging_charge_mb(job),
            checkpoint_file_mb=checkpoint_file_mb(job),
            feature_ram_mb=feature_ram_mb(job),
            swap_charge_mb=swap_charge_mb(job),
            resident_overhead_seconds=(
                dispatch_overhead_seconds(job, True) if dispatch_overhead_seconds is not None else None
            ),
            cold_overhead_seconds=dispatch_overhead_seconds(job, False)
            if dispatch_overhead_seconds is not None
            else None,
            admitted_exclusive_device_index=tracked.admitted_exclusive_device_index if tracked is not None else None,
        )
        (in_progress_ids if is_in_progress else pending_ids).append(key)

    queued_models = {job.model for job in pending_jobs if job.model is not None}
    # The waiting cards are read only while a safety start is pending, as the recovery hold reads them: the
    # lifecycle manager computes the set on demand and a stand-in need not answer when nothing is pending.
    pending_safety_starts = process_lifecycle.has_pending_safety_starts() is True
    pending_devices = (
        frozenset(process_lifecycle.pending_safety_start_device_indices()) if pending_safety_starts else frozenset()
    )
    lifecycle = LifecycleSnapshot(
        safety_gpu_paused=bool(process_lifecycle.is_safety_gpu_paused),
        safety_pause_owner=process_lifecycle.safety_pause_owner,
        safety_transition_pending=process_lifecycle.safety_placement_transition_pending is True,
        safety_gpu_card=process_lifecycle.safety_gpu_card_index(),
        post_process_gpu_paused=bool(process_lifecycle.is_post_process_gpu_paused),
        safety_pool_failing=process_lifecycle.safety_pool_failing is True,
        pending_safety_starts=pending_safety_starts,
        pending_safety_start_devices=pending_devices,
        quarantined_models=frozenset(
            model for model in queued_models if process_lifecycle.is_model_load_quarantined(model)
        ),
        processes_with_model_for_queued_job=frozenset(process_lifecycle.get_processes_with_model_for_queued_job()),
    )

    snapshot = SchedulingSnapshot(
        now=now,
        multi_gpu_routing_active=multi_gpu,
        cards=cards,
        slots={
            process_id: snapshot_slot(
                info,
                horde_model_map,
                now=now,
                reserved_for_disaggregation=process_map.is_reserved_for_disaggregation(process_id),
                checkpoint_models_held=checkpoint_models_held(process_id),
                remaining_sampling_seconds=(
                    remaining_sampling_seconds(info) if remaining_sampling_seconds is not None else None
                ),
            )
            for process_id, info in sorted(process_map.items())
        },
        queue=QueueSnapshot(
            pending_in_placement_order=tuple(pending_ids),
            pending_in_pop_order=pop_order,
            in_progress=tuple(in_progress_ids),
            jobs=jobs,
            payloads=payloads,
        ),
        model_map={
            name: ModelMapEntry(model=name, load_state=info.horde_model_load_state, process_id=info.process_id)
            for name, info in horde_model_map.root.items()
        },
        lifecycle=lifecycle,
        host_ram=host_ram,
        config=bridge_data,
        budget_active=budget_active,
        vram_reserve_mb=vram_reserve_mb,
        safety_footprint_mb=safety_footprint_mb,
        safety_on_gpu_permitted=safety_on_gpu_permitted,
        context_constant_mb=context_constant_mb,
        max_inference_processes=max_inference_processes,
        max_concurrent_inference_processes=max_concurrent_inference_processes,
        draining_process_ids=draining_process_ids,
        platform=platform,
        shutting_down=shutting_down,
        recent_job_ttl=recent_job_ttl,
        committed_vram_reserve_mb=reserve_ledger.total_vram_mb(),
        models_with_results=models_with_results,
        whole_card_held_models=frozenset(
            state.model for _, state in whole_card_ledger.held() if state.model is not None
        ),
        dominant_runs={
            state.model: device_index
            for device_index, state in whole_card_ledger.held()
            if state.model is not None and state.rung is DominanceRung.CANNOT_CO_SAMPLE
        },
        pop_claim_model=pop_claim_model,
        post_processing_lane_card_index=post_processing_lane_card_index,
        pending_post_processing_reserve_mb=pending_post_processing_reserve_mb,
        ledgers=ledgers,
        services=PricingServices(
            model_metadata=model_metadata,
            footprint_store=footprint_store,
            overhead=overhead,
            reserve_ledger=reserve_ledger,
            vram_budget=vram_budget,
            ram_budget=ram_budget,
        ),
    )
    if not multi_gpu or preload_slot_can_seat is None:
        return snapshot
    return _with_unseatable_slots(snapshot, preload_slot_can_seat)


class PreloadSeatCheck(Protocol):
    """Whether a slot's card could seat a preload of the job, at the verdict's price or at its price once free."""

    def __call__(self, snapshot: SchedulingSnapshot, job_id: str, process_id: int, *, when_free: bool = False) -> bool:
        """Return whether the slot's card could seat a preload of the job."""
        ...


def _with_unseatable_slots(
    snapshot: SchedulingSnapshot,
    preload_slot_can_seat: PreloadSeatCheck,
) -> SchedulingSnapshot:
    """Return the snapshot with each pending job's unseatable slots filled in.

    The price is read from the finished snapshot, so the seat check prices a slot exactly as the preload verdict
    on that slot would.
    """
    in_progress = set(snapshot.queue.in_progress)
    inference_slots = [slot for slot in snapshot.slots.values() if slot.process_type is HordeProcessType.INFERENCE]
    jobs = dict(snapshot.queue.jobs)
    for job_id, job in snapshot.queue.jobs.items():
        if job_id in in_progress or job.model is None:
            continue
        eligible_slots = [slot.process_id for slot in inference_slots if slot.device_index in job.eligible_cards]
        unseatable = frozenset(
            process_id for process_id in eligible_slots if not preload_slot_can_seat(snapshot, job_id, process_id)
        )
        if not unseatable:
            continue
        jobs[job_id] = replace(
            job,
            unseatable_process_ids=unseatable,
            unseatable_when_free_process_ids=frozenset(
                process_id
                for process_id in eligible_slots
                if not preload_slot_can_seat(snapshot, job_id, process_id, when_free=True)
            ),
        )
    return replace(snapshot, queue=replace(snapshot.queue, jobs=jobs))
