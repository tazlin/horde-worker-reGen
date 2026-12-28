"""Schedules model preloading, inference start, and model unloading."""

from __future__ import annotations

import enum
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import psutil
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from loguru import logger

from horde_worker_regen.bridge_data.gpu_config import fleet_image_models
from horde_worker_regen.compute_mode import is_cpu_only_install
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime, safety_permitted_card_indices
from horde_worker_regen.process_management.gpu.gpu_eligibility import (
    CardEligibilityVerdict,
    held_job_eligibility,
)
from horde_worker_regen.process_management.ipc.action_ledger import LedgerEventType
from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeControlMessage,
    HordeControlModelMessage,
    HordeEvictComponentsControlMessage,
    HordeInferenceControlMessage,
    HordePreloadInferenceModelMessage,
    HordeProcessState,
    HordeWarmInferenceModelMessage,
    ModelLoadState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind, WorkerEventSink
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo, LineSkip, NextJobAndProcess
from horde_worker_regen.process_management.jobs.job_tracker import JobFaultOrigin, JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import (
    ALLOCATOR_CACHE_CAPABLE_PROCESS_TYPES,
    MEMORY_REPORT_INTERVAL_SECONDS,
    HordeProcessType,
)
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo, ReleaseCacheGrade
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    PENDING_GPU_START_PROGRESS_EPSILON_MB,
    PauseOwner,
    ProcessLifecycleManager,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.component_residency_map import ComponentResidencyMap
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap, StaleEntryReason
from horde_worker_regen.process_management.models.lru_cache import LRUCache
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.models.model_sizing import ModelSizeTier, model_size_tier
from horde_worker_regen.process_management.resources.admission_identity import (
    TenantLane,
    admission_margin_mb,
)
from horde_worker_regen.process_management.resources.device_free_governor import GovernorState
from horde_worker_regen.process_management.resources.device_memory_source import DeviceMemoryReading
from horde_worker_regen.process_management.resources.foreign_vram_floor import (
    ForeignVramFloorTracker,
    ManagedVramTenant,
    floor_with_known_tenant_mb,
)
from horde_worker_regen.process_management.resources.model_serviceability import (
    WholeCardSeat,
    constrained_max_power,
    held_back_from_offer,
    max_power_to_pixels,
    model_serviceability_verdicts,
    serviceability_arithmetic,
)
from horde_worker_regen.process_management.resources.reclaim_ladder import (
    CacheReleaseTarget,
    IdleResidentModel,
    LadderCandidates,
    LaneReclaimCandidate,
    ReclaimRung,
    ReclaimRungKind,
    VerifiedReclaimLadder,
    build_reclaim_ladder,
    smallest_covering_resident,
    teardown_verification_settle_seconds,
)
from horde_worker_regen.process_management.resources.resource_budget import (
    _SEEDED_MARGINAL_CONTEXT_OVERHEAD_MB,
    BudgetVerdict,
    CommittedReserveLedger,
    JobFeatureRam,
    RamBudget,
    RamHeadroom,
    RamPressureVerdict,
    StreamForecast,
    VramBudget,
    WholeCardResidencyState,
    assess_ram_pressure,
    forecast_weight_streaming,
    is_model_locally_unservable_for,
    platform_context_constant_mb,
    predict_checkpoint_staging_ram_mb,
    predict_context_ram_mb,
    predict_job_decode_spike_mb,
    predict_job_feature_ram_mb,
    predict_job_footprint_mb,
    predict_job_post_processing_vram_mb,
    predict_job_sampler_only_vram_mb,
    predict_job_sampling_vram_mb,
    predict_job_unet_only_ram_mb,
    predict_job_weight_mb,
    ram_headroom,
    ram_pressure_floor_mb,
)
from horde_worker_regen.process_management.resources.run_metrics import (
    ChurnKind,
    DecisionKind,
    DecisionSink,
    DecisionVerdict,
    FlatScalarMap,
    ResourceStateKind,
    ResourceStateSink,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    ActuatorCommand,
    ActuatorCommandKind,
    DeviceVramState,
    HeadReclaimContext,
    LaneRungGrade,
    MeasuredVramSnapshot,
    VramArbiter,
    VramDisposition,
    VramRequest,
    VramRequestKind,
    VramVerdict,
)
from horde_worker_regen.process_management.resources.vram_attribution import _REPORT_STALENESS_SECONDS
from horde_worker_regen.process_management.resources.vram_footprints import (
    SAFETY_PROCESS_BASELINE,
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    ResolutionBucket,
    card_total_gb,
    job_class_key,
    learned_post_process_vram_mb,
    plausible_sampling_peak_mb,
    sampling_footprint_key,
    view_card_total_gb,
)
from horde_worker_regen.process_management.scheduling.admission import pricing
from horde_worker_regen.process_management.scheduling.admission.clearance import (
    ClearanceBooking,
    ClearanceDecision,
    ClearancePlan,
    StagedWaiterClock,
    StarvedLaneRungEpisode,
    decide_clearance_admit,
    decide_clearance_stage_admit,
)
from horde_worker_regen.process_management.scheduling.admission.commands import FaultCause, FaultJob
from horde_worker_regen.process_management.scheduling.admission.executor import PlanExecutor
from horde_worker_regen.process_management.scheduling.admission.materialization import (
    MaterializationRequest,
    build_materialization_request,
)
from horde_worker_regen.process_management.scheduling.admission.preload import (
    PreloadGatePlan,
    PreloadPassControl,
    PreloadPassStep,
    RamChargeKind,
    cards_able_to_seat,
    decide_preload_gates,
    decide_ram_admission,
    every_pending_model_accounted_for,
    is_exclusive_beneficiary,
    loaded_or_loading_models,
    pass_control_for,
    preload_candidate_delta_mb,
    preload_head,
    preload_ram_stage_mb,
    preload_restarts_head_starvation,
    preload_slot_can_seat,
    price_preload,
    select_idle_lane_warms,
)
from horde_worker_regen.process_management.scheduling.admission.snapshot import (
    HostRamSnapshot,
    SchedulingSnapshot,
    build_scheduling_snapshot,
    snapshot_ledgers,
)
from horde_worker_regen.process_management.scheduling.card_earning import (
    CARD_EARNING_READ_REUSE_SECONDS,
    CardEarningAccumulator,
    CardEarningRestart,
    CardTick,
)
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
    TAIL_OVERLAP_MIN_PROGRESS_FOR_ESTIMATE,
    ActiveSampler,
    ClearanceInputs,
    ClearanceWaiter,
)
from horde_worker_regen.process_management.scheduling.concurrent_overlap import (
    RunningSampler,
    concurrent_overlap_permitted,
    performance_mode_headway_scale,
    prices_sampler_only_beside,
)
from horde_worker_regen.process_management.scheduling.context_overhead_model import ContextOverheadModel
from horde_worker_regen.process_management.scheduling.diagnostic_throttle import (
    DiagnosticThrottle,
    diagnostic_mb_bucket,
    suppressed_suffix,
)
from horde_worker_regen.process_management.scheduling.dispatch_affinity import (
    _AFFINITY_MAX_SKIPS,
    AffinitySkipState,
    affinity_budget_seconds,
    affinity_skip_allowed,
    affinity_skip_disclosure,
    head_aged_past_anti_starvation,
    record_affinity_skip,
    utilities_lane_hold_expired,
)
from horde_worker_regen.process_management.scheduling.governance import (
    AdmissionDecision,
    CardProcessSnapshot,
    HostMemorySnapshot,
    InferenceSlotSnapshot,
    RamGovernorState,
    RamReclaimOutcome,
    ResourceGovernor,
    WholeCardGovernorHold,
    WholeCardPopClaim,
    WholeCardPopClaimTracker,
    WholeCardResidency,
    WholeCardResidencyMachine,
    card_preload_order,
    decide_ram_reclaim_outcome,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    HEAVY_HEAD_LOAD_GRACE_SECONDS,
    WHOLE_CARD_DRAIN_SETTLE_SECONDS,
    WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
    WHOLE_CARD_RESTORE_GRACE_SECONDS,
    DominanceRung,
    DominantRunEndCause,
    PopClaimExemption,
    PopClaimHold,
    PopClaimHoldDecision,
    PopClaimHoldReason,
    PopClaimValue,
    PopClaimValueVerdict,
    ReleasedTeardownCopies,
    WholeCardClaimPolicy,
    WholeCardGrantKind,
    convergence_blockers,
    pop_claim_hold_decision,
    pop_claim_value_verdict,
    post_process_context_fits,
    residency_has_holder,
)
from horde_worker_regen.process_management.scheduling.host_commit import measure_available_commit_mb
from horde_worker_regen.process_management.scheduling.ledgers import retention
from horde_worker_regen.process_management.scheduling.ledgers.dispatch_holds import (
    DispatchDecline,
    DispatchHoldLedger,
    HoldLiveness,
    HoldRemedy,
    PostProcessingTurn,
    hold_remedy,
    residency_hold_detail,
)
from horde_worker_regen.process_management.scheduling.ledgers.head_admission import (
    DISPATCH_STALL_MIN_SECONDS,
    HEAD_PROTECTION_MAX_STARVE_SECONDS,
    HEAD_RAM_DEFER_BARRIER_CAP_SECONDS,
    HEAD_RAM_DEFER_BARRIER_SECONDS,
    MISSING_MODEL_LATCH_FALLBACK_SECONDS,
    SAFETY_RECOVERY_HOLD_TTL_SECONDS,
    HeadAdmissionLedger,
    HeadRamDeferStep,
    LatestPreloadAdmission,
    SafetyRecoveryHoldStep,
    StagingDeferReason,
    head_waits_behind_work,
)
from horde_worker_regen.process_management.scheduling.ledgers.ram_reclaim import (
    FRESH_INFERENCE_CHILD_BASELINE_MB,
    RamCycleReason,
    RamReclaimLedger,
    ReuseCreditKind,
    idle_lanes_over_ram_ceiling,
    select_ram_cycle_victim,
    staging_reuse_credit_mb,
    stale_ram_unload_replace_bytes,
)
from horde_worker_regen.process_management.scheduling.ledgers.retention import (
    PendingRetentionEviction,
    RetentionDenialReason,
    RetentionFit,
    RetentionLedger,
    RetentionUnpriceable,
    idle_lane_component_charges_mb,
    idle_resident_reclaimable_mb,
    retained_resident_charges_mb,
    sibling_context_count,
    sibling_retained_resident_present,
)
from horde_worker_regen.process_management.scheduling.ledgers.safety_check_window import (
    SAFETY_CHECK_CPU_SECONDS_SEED,
    SafetyCheckWindow,
    SafetyCheckWindowLedger,
)
from horde_worker_regen.process_management.scheduling.ledgers.safety_placement import (
    MEMORY_PRESSURE_PAUSE_OWNERS,
    SAFETY_BACKLOG_PRIORITY_DEPTH,
    SAFETY_GPU_LOAD_CHARGE_MB,
    SAFETY_PLACEMENT_RESTORE_DWELL_FACTOR,
    SafetyPlacementInputs,
    SafetyPlacementLedger,
)
from horde_worker_regen.process_management.scheduling.model_affinity import affinity_active
from horde_worker_regen.process_management.scheduling.performance_model import PerformanceModel, signature_from_job
from horde_worker_regen.process_management.scheduling.slot_duty import SlotDutyAccumulator, SlotDutyBucket
from horde_worker_regen.process_management.scheduling.workload_flow import (
    DISPATCH_ADMISSION_FLOW,
    GPU_START_FLOW,
    POST_PROCESS_RESERVE_FLOW,
    PRELOAD_ADMISSION_FLOW,
    SAFETY_CHECK_FLOW,
    WorkloadKind,
)
from horde_worker_regen.telemetry_spans import span_preload_model
from horde_worker_regen.utils.config_coercion import config_number
from horde_worker_regen.utils.job_utils import job_batch_amount
from horde_worker_regen.utils.vram_quota import effective_post_process_vram_quota_mb

if TYPE_CHECKING:
    from horde_model_reference.component_identity import ComponentIdentitySidecar

    from horde_worker_regen.bridge_data.data_model import reGenBridgeData
    from horde_worker_regen.utils.wddm_paging_monitor import WorkerPagingFigures


_PRELOAD_ADMISSION_VERDICTS: dict[AdmissionDecision, DecisionVerdict] = {
    AdmissionDecision.ADMIT: DecisionVerdict.ADMIT,
    AdmissionDecision.ALREADY_LOADED: DecisionVerdict.NO_OP,
    AdmissionDecision.QUARANTINED: DecisionVerdict.DENY,
    AdmissionDecision.UNSERVICEABLE: DecisionVerdict.DENY,
    AdmissionDecision.NEXT_JOB: DecisionVerdict.WITHHOLD,
    AdmissionDecision.STOP_PASS: DecisionVerdict.WITHHOLD,
}
"""Preload-admission decisions whose recorded verdict is not a plain defer.

Only the resolving and terminal decisions are mapped: everything else holds the job for a later cycle and
records as ``DEFER``, which is what the coalescing recorder collapses while the hold persists."""

_AFFINITY_SCAN_TRACE_SECONDS = 30.0
"""Throttle window for the empty-affinity-scan diagnostic line.

The scan runs every scheduling cycle and empty is its common answer; one line per window while retained
weights exist keeps the gate that empties the scan visible without flooding the log."""


_DEVICE_FREE_READING_BOUND_SECONDS = 3 * MEMORY_REPORT_INTERVAL_SECONDS
"""How long a card may go without a device-free reading before admission stops waiting on one.

Every source of the reading answers within one child report interval of a process holding the card, so
three intervals without one means no source will answer for this card."""


_RESIDENCY_GRACE_SECONDS = 30.0
"""How long a model stays protected from RAM eviction after its last live demand, in the
models-exceed-processes regime. Bridges the gap between a model's consecutive jobs so a
process does not disk-reload the very model it just used when the next job for it has not yet
been popped."""

_DEFAULT_VRAM_RESERVE_MB = 2048.0
"""Fallback VRAM reserve (MB) used until the live config value is read. Matches the
``vram_reserve_mb`` config default; covers transient spikes such as tiled VAE decode."""

_PP_OVERLAP_MEASURED_MARGIN_MB = 1024.0
"""Measured free-VRAM margin (MB) the post-processing/sampling co-residency admission path holds back on
top of the reserve and the sampling peak (and, for a not-yet-allocated pending chain, its predicted
reserve). The static co-residency gate prices against the card's reported total (safe under WDDM
demand-paging, which falsifies the driver's free figure); when it withholds, this second path consults the
parent's measured device-free reading, which during an active chain already reflects the chain's real
allocations and so is more accurate than the ledger's worst-case reserve. The margin absorbs allocator
fragmentation and foreign churn so the measured admission does not over-commit the card. Only consulted when
the driver is not paging: under active paging the measured free is a lie and the static fence stands."""

_DEFAULT_RAM_RESERVE_MB = 4096.0
"""Fallback system-RAM reserve (MB) used until the live config value is read. Matches the
``ram_reserve_mb`` config default; keeps resident-in-RAM weights from forcing the OS to page."""

_RELEASE_CACHE_MIN_RECLAIMABLE_MB = 256.0
"""Minimum reclaimable allocator cache (MB) a GPU process must hold to qualify as a RELEASE_CACHE target.

A RELEASE_CACHE actuation runs ``torch.cuda.empty_cache`` on the lane, which returns only the allocator's
reserved-but-unallocated blocks (``process_reserved_mb - process_allocated_mb``); a process whose reservation
is its resident weights or components (a component/VAE/post-process lane holding encoders, allocated close to
reserved) has no such cache, so asking it to release frees nothing. Requiring this measured margin keeps a
resident-weight lane out of the release-target set so the escalation ladder does not emit a rung that can
never yield, which would otherwise keep the ladder non-empty forever and defer a head that reclaim can
never actually relieve. An idle inference lane whose model is in host RAM is the exception. Its reservation is
its cached components' device weights, which the release also moves to host RAM, so the whole reservation is
measured against this."""

_CONTEXT_REDUCTION_MIN_INTERVAL_SECONDS = 60.0
"""Minimum gap between live-context reductions on one card.

Each reduction costs the cold start of the process it stops plus the cold start of the regrowth that unwinds
it, and the head whose peak was rejected asks again every scheduling cycle. Rate-limiting the relief keeps a
head that cannot be admitted from buying one teardown per cycle; it does not change what the reduction does
when it is taken. Paired with the restore dwell, so a reduction and its regrowth cannot chase each other."""


_LANE_RUNG_PROCESS_TYPES: dict[ActuatorCommandKind, HordeProcessType] = {
    ActuatorCommandKind.PAUSE_POST_PROCESS_LANE: HordeProcessType.POST_PROCESS,
    ActuatorCommandKind.CYCLE_SAFETY_OFF_GPU: HordeProcessType.SAFETY,
    ActuatorCommandKind.PAUSE_UTILITIES_LANE: HordeProcessType.UTILITIES,
}
"""The process type whose exit grades each starved-head lane rung.

Each pause ends every process of its lane through the lane's replacement state machine, safety included (it
comes back as a CPU process under a new launch), so the rung's memory has returned once none of the launches
present at the pause is active."""


class VaeLanePauseRequester(enum.StrEnum):
    """Which subsystem is asking to pause the VAE lane, and therefore which decode-drain rule applies.

    The value is the log-facing subsystem name. The distinction is not cosmetic: it selects how much of the
    disaggregated pipeline counts as "still needs this lane" in
    :meth:`InferenceScheduler._vae_lane_pause_deferred_for_decode`.
    """

    RECLAIM_LADDER = "Reclaim ladder"
    """Pausing to relieve VRAM pressure now; only a queued or in-flight decode withholds the pause."""
    WHOLE_CARD_RESIDENCY = "Whole-card residency"
    """Pausing to clear a card it cannot claim until in-flight work drains; a sampling job withholds it too."""


class _WholeCardDemandOutcome(enum.Enum):
    """How the whole-card residency decision resolves a budget-gated head's preload.

    Returned by :meth:`InferenceScheduler._decide_whole_card_demand` so the budget-admission orchestrator
    can map each outcome to proceed/defer without re-deriving the residency state.
    """

    FALL_THROUGH = enum.auto()
    """No whole-card reservation applies (not demanded, or declined as untrustworthy); continue to the
    ordinary VRAM/RAM verdict."""
    PRESTAGE = enum.auto()
    """The head's weights are pre-staging into spare RAM while a live job drains; skip the verdict and
    send the preload now (convergence collapses the card to sole residency before it samples)."""
    DEFER = enum.auto()
    """The reservation is mid-teardown (idle siblings stopping, safety cycling off-GPU, freed VRAM
    draining); defer this cycle and re-evaluate against the reduced topology next tick."""
    DEFER_GOVERNOR = enum.auto()
    """The establish-rate limiter holds the card's next residency off. The head stands down this cycle and keeps
    asking, and the card is free for other work meanwhile."""


class _DispatchWholeCardDemand(enum.Enum):
    """Whether a job dispatched as the head would be given the whole card."""

    NOT_DEMANDED = enum.auto()
    """The forecast does not show a need for the whole card."""
    DISAGGREGATION_CLASS = enum.auto()
    """A disaggregation-class job does not claim the card."""
    NOT_WARRANTED = enum.auto()
    """The demand rests on an unmeasured figure, so the card is not reserved for it."""
    DEMANDED = enum.auto()
    """The job is given the card."""


@dataclass(frozen=True)
class _ReusedPopClaimValue:
    """Represents a claim's measured value with when it was read and the earning window it was read from.

    Attributes:
        value: The measured value and its verdict.
        read_at: The scheduler's clock at the read.
        restart: The earning window's last restart at the read. A later restart makes the value stale at once.
    """

    value: PopClaimValue
    read_at: float
    restart: CardEarningRestart | None


@dataclass(frozen=True)
class IdleResidentCandidate:
    """Represents the coldest idle inference resident a single-step eviction would unload."""

    process_id: int
    model_name: str


@dataclass(frozen=True)
class _PostProcessingOverlap:
    """One job's sampling peak priced against the post-processing lane's work on its card."""

    chain_running: bool
    """Whether a chain is running. False prices the smallest pending chain against an idle lane."""
    chain_mb: float
    """The running chain's committed VRAM, or the pending chain's estimate."""
    sampling_peak_mb: float | None
    static_affordable: bool
    """Whether the peak, the chain and the live contexts fit the card's reported total."""
    unmaterialized_chain_mb: float
    """The part of the chain the measured device-free reading does not yet show."""

    def hold_message(self, model: str | None) -> str:
        """The gate's log line for a job this overlap holds."""
        if self.chain_running:
            return (
                f"Holding dispatch of {model}: an in-flight post-processing chain "
                f"({self.chain_mb:.0f}MB committed) and this job's sampling peak cannot share the card; "
                "dispatching when the chain finishes."
            )
        return (
            f"Holding dispatch of {model}: pending post-processing "
            f"({self.chain_mb:.0f}MB estimated) needs the next drain window and this job's "
            "sampling peak cannot share the card; dispatching after the lane gets its turn."
        )


@dataclass(frozen=True)
class _MaterializationOutcome:
    """The result of pricing a job's VRAM materialisation through the MONOLITHIC_DISPATCH arbiter identity.

    Returned by :meth:`InferenceScheduler._evaluate_materialization_admission` so the dispatch and clearance
    gates share one admission core while each keeps its own hold bookkeeping and diagnostics. Carries the
    arbiter verdict plus the terms the callers' decision-sink lines report, and whether the non-admit path
    already routed an eviction through the single reclaim owner (so the caller attributes the hold's release to
    reclaim versus the card freeing on its own).
    """

    verdict: VramVerdict
    candidate_delta_mb: float | None
    device_index: int | None
    actuations_requested: tuple[ActuatorCommand, ...]
    actuations_applied: tuple[ActuatorCommand, ...]
    other_card_can_seat: bool = False
    """True when the verdict is a DENY and another card's achievable ceiling covers the same request
    (:meth:`VramArbiter.any_other_device_can_seat`). False for every other verdict."""


@dataclass(frozen=True)
class _ClearanceRungAwaitingRoom:
    """Represents a reclaim rung clearance applied for a staged waiter whose room has not yet arrived."""

    device_index: int | None
    """The card the rung acted on, whose measured free is read for the room."""
    device_free_at_send_mb: float | None
    """The card's measured free (MB) when the first unrealised rung was sent, or None when it was unread."""


class _ClearanceBookingMoment(enum.StrEnum):
    """When a cleared job's dispatch booking is re-booked, as the booking log line reports it."""

    STAGE_GRANT = "stage grant"
    SAMPLE_GRANT = "sample grant"
    ENCODE_BOUNDARY = "encode boundary"


class _EncodeBoundaryState(enum.Enum):
    """Where a granted job stands against the encode boundary report at the grant."""

    ARRIVED = enum.auto()
    """The boundary report had arrived, so the grant books against it."""
    PENDING = enum.auto()
    """The child is still encoding, so the booking holds the window's charge until the report arrives."""
    NOT_AWAITED = enum.auto()
    """The grant books against the lane's current report, because the encode ran on another lane or the need cannot
    be priced."""


@dataclass(frozen=True)
class _PendingBoundaryBooking:
    """A granted job whose booking is held until the encode boundary report arrives."""

    process_id: int
    """The lane the job was granted on."""
    process_launch_identifier: int
    """The launch the grant was issued to. The pending booking is dropped once that launch is replaced."""
    booking: ClearanceBooking
    """What the grant books once the boundary report arrives."""
    pre_encode_reserved_mb: float | None
    """The lane's lowest reservation (MB) since dispatch, which does not include encoder bytes. None when unknown."""
    floor_mb: float
    """The window's charge (MB) held whole until the boundary report arrives."""


@dataclass(frozen=True)
class _ClearanceBookingChange:
    """The effect of one grant on the job's dispatch booking, for the decision record."""

    before_mb: float
    """The job's outstanding dispatch booking (MB) before the grant."""
    after_mb: float
    """The job's outstanding dispatch booking (MB) after the grant."""
    boundary_arrived: bool
    """Whether the job's encode boundary report had arrived at the grant."""


_WorkerFootprintSource = Literal[
    "the driver's per-process usage",
    "the ledger, since the driver reports no per-process usage",
    "the ledger, since the driver lists no worker pid",
]


@dataclass(frozen=True, slots=True)
class _WorkerFootprintReading:
    """The worker's device memory that one foreign reading subtracts, with where the figure came from.

    The source is logged with each floor move. A floor that rises when a job ends, while the ledger figure is
    far below the card's use, shows the ledger branch missing memory the worker's processes hold.
    """

    footprint_mb: float
    """The worker's device memory (MB) subtracted from the card's use."""
    source: _WorkerFootprintSource
    """Which figure the footprint is."""
    listed_pids: int
    """How many of the worker's pids on the card the driver listed with a usage figure."""


def _round_or_none(value: float | None) -> float | None:
    """``value`` rounded to one decimal for a decision record, or None when there is no figure."""
    return None if value is None else round(value, 1)


def _mb_or_none(value: float | None) -> str:
    """``value`` as a whole-megabyte figure for a log line, or ``None`` when there is no figure."""
    return "None" if value is None else f"{value:.0f}MB"


class InferenceScheduler:
    """Owns model preloading, inference start, and model unloading logic."""

    _state: WorkerState
    _process_map: ProcessMap
    _horde_model_map: HordeModelMap
    _component_residency_map: ComponentResidencyMap | None
    _job_tracker: JobTracker
    _process_lifecycle: ProcessLifecycleManager
    _runtime_config: RuntimeConfig
    _model_metadata: ModelMetadata
    _max_threads_ceiling: int
    _max_inference_processes: int
    _lru: LRUCache
    _performance_model: PerformanceModel | None
    _card_earning: CardEarningAccumulator | None

    _preload_delay_notified: bool
    _pending_line_skip: NextJobAndProcess | None
    _idle_lane_warmed: set[tuple[int, str]]
    """The (process id, job id) pairs an idle-lane warm was sent for, kept while the job stays pending."""
    _model_last_in_demand: dict[str, float]
    _vram_budget: VramBudget
    _ram_budget: RamBudget
    _reserve_ledger: CommittedReserveLedger
    _ram_pressure_notified: bool
    _diagnostics: DiagnosticThrottle
    _last_budget_defer_reason: str | None
    _last_budget_defer_decision: AdmissionDecision | None
    _context_reduction_at: dict[int | None, float]
    _post_processing_lane_commitments_provider: Callable[[], int]
    _pool_protected_models_provider: Callable[[], frozenset[str]]
    _on_pool_pressure_eviction: Callable[[str], None]

    def __init__(
        self,
        *,
        state: WorkerState,
        process_map: ProcessMap,
        horde_model_map: HordeModelMap,
        component_residency_map: ComponentResidencyMap | None = None,
        job_tracker: JobTracker,
        process_lifecycle: ProcessLifecycleManager,
        runtime_config: RuntimeConfig,
        model_metadata: ModelMetadata,
        card_runtimes: dict[int, CardRuntime] | None = None,
        max_concurrent_inference_processes: int,
        max_inference_processes: int,
        lru: LRUCache,
        performance_model: PerformanceModel | None = None,
        card_earning: CardEarningAccumulator | None = None,
        reserve_ledger: CommittedReserveLedger | None = None,
        post_processing_lane_commitments_provider: Callable[[], int] | None = None,
        pool_protected_models_provider: Callable[[], frozenset[str]] | None = None,
        on_pool_pressure_eviction: Callable[[str], None] | None = None,
        decision_sink: DecisionSink | None = None,
        resource_state_sink: ResourceStateSink | None = None,
        clock: Callable[[], float] | None = None,
        platform: str = sys.platform,
    ) -> None:
        """Initialize the scheduler with references to the components it needs to manage.

        Args:
            state (WorkerState): The worker's state object, containing all of the mutable flags
                relating to the worker's active state and lifecycle.
            process_map (ProcessMap): The worker's ProcessMap, which tracks all active processes and
                their states.
            horde_model_map (HordeModelMap): The worker's HordeModelMap, which tracks the load state of all models
                and which processes they are loaded on.
            component_residency_map (ComponentResidencyMap | None): The per-process view of components staged in
                each child's RAM cache. Read by the RAM-pressure component-eviction rung to reclaim idle,
                unprotected staged components before the coarser whole-RAM unload. ``None`` (unit tests, and a
                worker whose budgeted cache is disabled) skips that rung and takes the legacy path unchanged.
            job_tracker (JobTracker): The worker's JobTracker, which tracks all jobs in-flight
                and is responsible for managing their state transitions.
            process_lifecycle (ProcessLifecycleManager): The worker's ProcessLifecycleManager, which is responsible
                for launching, monitoring, and killing processes as needed.
            runtime_config (RuntimeConfig): Holds the current bridge configuration snapshot.
            model_metadata (ModelMetadata): Provides lookups against the stable-diffusion model reference.
            card_runtimes (dict[int, CardRuntime] | None): The per-card runtime plan, keyed by stable device
                index, used to route a job to a card that can serve it on a multi-GPU host. ``None`` or a
                single entry means single-GPU: dispatch takes the original card-agnostic path unchanged.
            max_concurrent_inference_processes (int): The maximum number of inference processes to run at once.
            max_inference_processes (int): The maximum number of inference processes to have launched at once,
                including those that are preloading or downloading models.
            lru (LRUCache): The worker's LRU cache, used to track recently used models for unloading decisions.
            performance_model (PerformanceModel | None): Supplies an expected sampling time per dispatched
                job for the audit ledger (and, in a later phase, slow-job remediation). May be ``None``.
            card_earning (CardEarningAccumulator | None): The per-card earning accumulator the manager owns. The
                scheduler gives it each card's lanes and whole-card grant once per tick. ``None`` (unit tests
                driving the scheduler alone) does not record card time.
            reserve_ledger (CommittedReserveLedger | None): The shared committed-VRAM/RAM ledger every
                workload flow contributes to, so image generation and alchemy cannot independently admit
                against the same free VRAM. When ``None`` (unit tests driving the scheduler alone) a private
                ledger is created, so the scheduler still accounts for its own post-processing reserve.
            post_processing_lane_commitments_provider (Callable[[], int] | None): Optional count of
                non-JobTracker work already committed to the shared post-processing lane, such as
                graph-backed alchemy forms waiting for or running on that lane.
            pool_protected_models_provider (Callable[[], frozenset[str]] | None): Optional source of the
                fixed model pool's currently-seated models. Their weights gain residency protection so the
                scheduler does not evict what the pool is advertising, except under true RAM pressure where a
                seat with no live job yields. ``None`` (unit tests, and a worker running no pool) reads an
                empty set, so seat protection is inert and residency behaves exactly as before the pool existed.
            on_pool_pressure_eviction (Callable[[str], None] | None): Optional callback invoked with each
                seated idle model whose staged components the RAM-pressure rung yields, so the manager can tell
                the pool a seat was reclaimed. ``None`` (unit tests, and until wired) is a no-op.
            decision_sink (DecisionSink | None): Optional callback the manager injects to record
                dispatch-residency admission decisions (holds and their release) to the stats export.
                ``None`` in unit tests and until wired; emission is a no-op then.
            resource_state_sink (ResourceStateSink | None): Optional callback the manager injects to record a
                dispatch hold standing and releasing, with the measured room it was judged against, as
                edge-triggered resource-state records. ``None`` in unit tests and until wired.
            clock (Callable[[], float] | None): The wall-clock source for every scheduling and governance
                window the scheduler owns: residency grace and cooldown, the churn governors' rolling windows
                and their deferral record, head starvation and the dispatch barriers, and the reclaim rate
                limits. It is injectable so a harness can drive those windows on its own timeline instead of
                having to spend the real seconds they are sized in. Timestamps shared with other components (a
                process's spawn time, IPC report ages, action-ledger entries) stay on the real clock, since
                they are compared against stamps this scheduler does not write. ``None`` reads the real clock
                through a fresh lookup on every call, so a test that patches ``time.time`` still governs it.
            platform (str): The ``sys.platform`` token every price is shaped for. The admission margin's
                fraction and ComfyUI's inference reserve both differ on Windows, so a replay or a row sized
                against one platform's figures pins it here and reads the same on any host.
        """
        self._clock: Callable[[], float] = clock if clock is not None else lambda: time.time()
        # The sys.platform token every price is shaped for; a replay pins it so goldens read alike on any host.
        self._platform = platform

        # The ledgers read the clock through the scheduler rather than capturing the callable, so a clock
        # swapped after construction (the test harnesses do this) moves every ledger with it.
        def ledger_clock() -> float:
            return self._clock()

        self._state = state
        self._process_map = process_map
        self._horde_model_map = horde_model_map
        self._component_residency_map = component_residency_map
        self._job_tracker = job_tracker
        self._process_lifecycle = process_lifecycle
        self._runtime_config = runtime_config
        self._model_metadata = model_metadata
        self._post_processing_lane_commitments_provider = post_processing_lane_commitments_provider or (lambda: 0)
        # The fixed model pool's seat set and the pool's pressure-eviction notifier. Both default inert so a
        # worker running no pool (and every standalone unit test) keeps the pre-pool residency behaviour.
        self._pool_protected_models_provider = pool_protected_models_provider or (lambda: frozenset())
        self._on_pool_pressure_eviction = on_pool_pressure_eviction or (lambda _model_name: None)
        # Seat models whose staged components the RAM-pressure rung has already yielded, so the pool notifier
        # and the summary log fire only on the rising edge of a seat's yield rather than every pressure tick.
        self._pool_pressure_yielded_models: frozenset[str] = frozenset()
        # Injected by the manager: records dispatch-residency admission decisions (holds and their release)
        # to the stats export, coalesced on the receiving side. None in unit tests and until wired.
        self._decision_sink = decision_sink
        # Injected by the manager: records a dispatch hold standing and releasing, with the room breakdown it
        # was judged against. None in unit tests and until wired.
        self._resource_state_sink = resource_state_sink
        # Per-card runtime plan for multi-GPU routing. A single entry (or None) means single-GPU, where the
        # dispatch path stays card-agnostic and byte-identical to before multi-GPU existed.
        self._card_runtimes: dict[int, CardRuntime] = card_runtimes if card_runtimes is not None else {}
        # The constructor value is the provisioned ceiling; the *live* concurrent cap is read from
        # the runtime config (see the _max_concurrent_inference_processes property) so it can change
        # at runtime without resizing the inference semaphore.
        self._max_threads_ceiling = max_concurrent_inference_processes
        self._max_inference_processes = max_inference_processes
        self._lru = lru
        self._performance_model = performance_model
        self._card_earning = card_earning
        # A claim's measured value, reused for a few seconds per (model, card). The claim is read several
        # times per tick while a card is held, and each fresh read walks a day of buckets.
        self._pop_claim_value_reuse: dict[tuple[str, int], _ReusedPopClaimValue] = {}
        # Optional sink for between-jobs reload/respawn events, set by the manager to
        # WorkerRunMetrics.record_churn. None in unit tests that drive the scheduler directly.
        self._churn_observer: Callable[[ChurnKind], None] | None = None
        # Optional sink for the worker event ring, set by the manager to WorkerRunMetrics.record_event on
        # the same terms as the churn observer: None in unit tests, which then record nothing.
        self._event_sink: WorkerEventSink | None = None

        # The ledger-driven admission overlay. The baseline provider yields the reconciler's measured
        # shared-device baseline (MB) per card, wired by the manager (None until wired, and in standalone unit
        # tests: the overlay then reads baseline 0, so capacity is the raw total and the measured gate matches
        # the predictive gate).
        self._admission_baseline_provider: Callable[[int | None], float | None] | None = None
        # The device-free governor's growth hold per card, set each tick by the parent. True while a card is at
        # PRESSURE or SATURATED (device-level free VRAM below the soft floor): the scheduler must not grow the
        # card's VRAM footprint (no new model brought to VRAM on a process that does not already hold it, no
        # safety GPU restore, no paused-lane restart). In-flight sampling is never touched by this hold; it is
        # a truthful WDDM-cliff brake, orthogonal to the ledger admission gate. Empty (no hold) in standalone
        # unit tests, where the parent never wires the governor.
        self._vram_growth_hold_by_device: dict[int, bool] = {}
        # The device-free governor's committed state per card, pushed each governor tick by the parent alongside
        # the growth hold. Retention reads the STATE (not the derived hold boolean): weights only stay resident
        # while the card is HEALTHY, since a PRESSURE or SATURATED card is one the verified reclaim ladder is or
        # may soon be taking residents back from. Empty (defaults to HEALTHY) in standalone unit tests, where the
        # parent never wires the governor.
        self._governor_states_by_device: dict[int, GovernorState] = {}
        # Count of verified reclaim-ladder shortfalls the engine reported (a rung freed less than half its
        # promised device memory). Recorded here as a calibration counter: at reclaim time the freed figure is
        # not a footprint peak and no complete (baseline, resolution, stage) key is reconstructable, so the
        # raise-only footprint store does not apply and the signal is kept as a count. Calibration visibility.
        self._reclaim_calibration_events = 0
        # The single VRAM arbiter, injected by the manager. It is the live authority for the gated
        # preload/overlap/disaggregation/post-processing seams, pricing each demand against the cycle-frozen
        # measurement. None until wired (and in standalone unit tests), where those seams fall back to their
        # measured floors.
        self._vram_arbiter: VramArbiter | None = None
        # Whether the arbiter above is one this scheduler made for itself rather than the manager's. Nothing
        # else freezes a private arbiter's cycle, so the scheduler must re-freeze it from live state on each
        # consult; an injected one is driven by the control loop and must be left on the cycle it froze.
        self._owns_private_vram_arbiter = False
        # The worker's single verified reclaim ladder, injected by the manager. The scheduler books a live-
        # context reduction with it as a restore obligation, so the engine that already owns the LIFO unwind of
        # ladder-issued pauses also owns growing the inference pool back when the card recovers. None until
        # wired (and in standalone unit tests), where a reduction is simply not booked.
        self._reclaim_ladder: VerifiedReclaimLadder | None = None
        self._device_free_missing_since: dict[int, float] = {}
        self._device_free_unavailable_announced: set[int] = set()
        # The truthful per-card device-free reading source, injected by the manager (parent NVML). The
        # manager-driven cycle passes its explicit reading map to build_vram_arbiter_snapshot; this provider is
        # the fallback for a self-primed snapshot (a scheduler consult before or outside a manager tick), so the
        # measured-truth identity keeps its primary input there too. None (unwired) leaves the reading absent,
        # and admission defers with the missing-reading diagnostic.
        self._device_reading_provider: Callable[[int], DeviceMemoryReading | None] | None = None
        self._available_ram_mb_provider: Callable[[], float] | None = None
        self._available_commit_mb_provider: Callable[[], float | None] | None = None
        # The head-preload context the current deferred verdict's actuations act on, set immediately before the
        # adapter runs a verdict's commands and cleared once they have. None outside that window.

        # The holds the dispatch, post-processing defer and clearance gates place on jobs that fit the queue
        # but not yet the card, with their session counters.
        self._dispatch_holds = DispatchHoldLedger(ledger_clock)
        # The clearance clock per staged job: when clearance began holding it while waiting could not help (no
        # other grant on its card, no eviction in flight). Absent while either holds. It times the waiter's
        # measured-load probe, which must come before the child's lease-acquire timeout samples it unpriced. A
        # rung that clearance applies leaves the clock running. The room the rung returns restarts it from the
        # moment that room arrives.
        self._clearance_starved_since: dict[str, float] = {}
        # The rung clearance last applied per staged job whose room has not yet arrived. An accepted command frees
        # nothing by itself, so only a rise in the card's measured free restarts the clock.
        self._clearance_rungs_awaiting_room: dict[str, _ClearanceRungAwaitingRoom] = {}
        # When each staged job's child first asked for clearance, which bounds the waiter's measured-load probe. A
        # reclaim never stops it, since the child's lease-acquire timeout runs from the start of its wait.
        self._clearance_held_since: dict[str, float] = {}
        # Granted jobs whose child was still encoding at the grant, keyed by job id. Each is re-booked when the job's
        # encode boundary report arrives, since the lane's report before then includes the encoder.
        self._pending_boundary_bookings: dict[str, _PendingBoundaryBooking] = {}
        # The lane rung last applied per staged job in its current starvation episode. The next rung is spaced by
        # this rung's grade. It ends with the episode, wherever the clock is stopped for anything other than the
        # job's own reclaim.
        self._lane_rung_episodes: dict[str, StarvedLaneRungEpisode] = {}
        # Card scopes whose current overlap episode has already logged that two-phase clearance replaces the
        # overlap headway. A scope leaves the set when the gate next finds nothing sampling there.
        self._headway_priced_by_clearance_noted: set[int | None] = set()

        # When the exclusive-admit dispatch hold last disclosed itself, per card scope. The hold is re-evaluated
        # every dispatch selection, so the notice is throttled to keep a sustained hold from repeating a line
        # the operator has already read.

        # The bounded affinity line-skip window for the currently-tracked displaced head. Resident-model jobs
        # may pass a cold FIFO head only while it is inside this window (a wall-clock budget derived from the
        # job ttl plus a hard skip ceiling). The window advances only on committed dispatch (see
        # :meth:`start_inference`), so the information_only look-ahead never mutates it; dispatch selection reads
        # it purely. When the window is spent the head reclaims the slot via the same fall-through as a
        # non-forecast head. Calibration visibility only.
        self._affinity_skip_state = AffinitySkipState()
        # The head id whose anti-starvation age override was last logged, so the "resident bypass yields"
        # notice is edge-triggered (once per head) rather than repeated every scheduling cycle it engages.
        self._anti_starvation_logged_head_id: str | None = None

        # Retention tallies, per-slot dispatch history (the evidence grants are issued on; scheduler-side because
        # it describes the slot's traffic and must outlive a replaced child) and in-flight evictions.
        self._retention = RetentionLedger(ledger_clock)
        # The (model, slot) pair last logged for a retained-copy reorder, so the notice is edge-triggered.
        self._retention_affinity_logged_edge: tuple[str | None, int] | None = None
        # Wall-clock stamp of the last empty-affinity-scan trace, so the per-cycle scan logs its emptiness at
        # most once per throttle window while retained weights exist to protect.
        self._affinity_scan_trace_last = 0.0

        # The learned-footprint store, injected by the manager (one shared instance, the same the message
        # dispatcher observes into). Admission pricing of a job's sampling peak reads it so a measured
        # activation high-water raises the static per-model seed the predictor returns; a static seed
        # systematically undershoots the reserved peak (calibration saw ~11GB against a 6158MB seed). None
        # until wired (and in standalone unit tests), where every estimate falls back to the static seed.
        self._footprint_store: LearnedFootprintStore | None = None
        # Each card's dominance verdict, recomputed only when an input it depends on changes, and the pooled
        # sampling keys of the offered baselines, rebuilt only when the offer changes, so the per-read change test
        # is a handful of lookups.
        self._card_dominance: dict[int | None, pricing.CardDominance] = {}
        self._dominance_sample_keys: dict[
            int, tuple[frozenset[str], tuple[tuple[str, tuple[FootprintKey, ...]], ...]]
        ] = {}

        # Pipeline-disaggregation hooks, wired by the manager via set_disaggregation_hooks. The predicate
        # decides whether a job takes the disaggregated path (so its verdicts charge the UNet-only sampler
        # figure); the router registers an eligible job with the orchestrator, pinned to the process it was
        # scheduled onto, in place of the monolithic START_INFERENCE. Defaults keep the scheduler on the pure
        # monolithic path (every job disaggregated=False) for unit tests that drive it alone.
        self._is_disaggregatable_job: Callable[[ImageGenerateJobPopResponse], bool] = lambda _job: False
        # The stable class-eligibility predicate (no liveness/residency coupling): forecasting and VRAM
        # charging use this, so a job that *will* run disaggregated is always priced sampler-only, even during
        # a whole-card window when the lane is transiently paused. Defaults monolithic for standalone tests.
        self._is_disaggregation_class_eligible: Callable[[ImageGenerateJobPopResponse], bool] = lambda _job: False
        # The process argument is None for a job staged ahead of a pin: its model's only copy is on a lane
        # pinned to the job in front of it, so it is admitted with the sampler unresolved and binds when that
        # pin releases.
        self._register_disaggregated_job: (
            Callable[[ImageGenerateJobPopResponse, HordeProcessInfo | None], Awaitable[bool]] | None
        ) = None
        # Read-only disaggregation diagnostics for the dispatch-stall classifier: the job pinning a given
        # process as its sampler, and the current in-flight sampling peaks. Defaults (no owner, empty peaks)
        # keep the classifier's disaggregation branch inert for standalone tests that never wire them.
        self._disaggregation_pin_owner: Callable[[int], str | None] = lambda _pid: None
        self._disaggregation_sampling_peaks: Callable[[], dict[str, float]] = dict
        # How many disaggregated jobs currently need the VAE lane for a decode (queued or dispatched to it),
        # wired by the manager from the orchestrator. The reclaim-ladder VAE-lane pause reads it so the lane is
        # not stopped out from under a decode whose sample already finished (which would reroute the job
        # monolithic and discard that sampling). Defaults to zero so a standalone scheduler never withholds a
        # pause for a decode it has no orchestrator to see. ``_vae_pause_deferred_for_decode`` edge-latches the
        # one INFO line so a sustained pressure run logs the deferral once, re-arming when a pause next proceeds.
        self._vae_decode_pending_count: Callable[[], int] = lambda: 0
        # The same wiring one stage wider: jobs sampling or awaiting decode, i.e. everything still bound for the
        # lane. The whole-card residency reads this instead, because it cannot claim the card until that work
        # drains anyway, so pausing under a sampling job only costs the sample. See VaeLanePauseRequester.
        self._vae_lane_bound_job_count: Callable[[], int] = lambda: 0
        # Staging a pin-waiting head ahead of its sampler starts its text encode against the sample in front of
        # it instead of after it. The encode charge it books at register is returned at bind (covered by the
        # reservation tests); the fake harness cannot reach the staging path with a single served model, since
        # `resolve_card_concurrency` collapses that pool to one process, so a multi-model harness case is the
        # remaining prediction to add. Kept as a switch so the path can be held off without a code change.
        self._stage_ahead_of_pin_enabled: bool = True
        self._vae_pause_deferred_for_decode = False

        # Evidence clocks, one-shot requests and tallies for runtime safety placement. The placement
        # reconciler is the only code that turns a request into a lifecycle pause or restore, so reclaim,
        # residency and the policy cannot issue overlapping safety rebuilds.
        self._safety_placement = SafetyPlacementLedger(ledger_clock)
        # How long each queued safety check has waited for room on its card. The booking that keeps new
        # work out of that room lives in the reserve ledger under SAFETY_CHECK_FLOW.
        self._safety_check_window = SafetyCheckWindowLedger(ledger_clock)
        # The most recent host-RAM verdict, kept so a pop-hold edge can be logged with the reading behind it.
        self._last_ram_verdict: RamPressureVerdict | None = None
        self._last_ram_headroom: RamHeadroom | None = None

        self._preload_delay_notified = False
        self._pending_line_skip = None
        self._idle_lane_warmed = set()
        self._model_last_in_demand = {}

        # Constructed with safe defaults; the live reserves are synced from the (reloadable) config each
        # scheduling cycle by _vram_budget_active(), which also tolerates partially-mocked test config.
        self._vram_budget = VramBudget(reserve_mb=_DEFAULT_VRAM_RESERVE_MB)
        self._ram_budget = RamBudget(reserve_mb=_DEFAULT_RAM_RESERVE_MB)
        self._reserve_ledger = reserve_ledger if reserve_ledger is not None else CommittedReserveLedger()
        self._ram_pressure_notified = False
        self._last_budget_defer_reason = None
        self._last_budget_defer_decision = None
        self._context_reduction_at = {}
        # Reuse credits awaiting reconciliation and the clocks bounding RAM reclaim actuations.
        self._ram_reclaim = RamReclaimLedger(ledger_clock)
        # Torch-free component-charge plumbing for disaggregation-class RAM staging. The checkpoint path per
        # model is stable once the reference is loaded, so it is resolved once and cached; the component-
        # identity sidecar is cached per model keyed on the checkpoint's on-disk size, so a replaced checkpoint
        # re-reads while an unchanged one is not re-parsed every sub-second cycle. The weights root is resolved
        # once (a filesystem walk) and reused. The fallback-logged set gates the missing-sidecar debug notice to
        # once per model so the loop cannot spam it.
        self._checkpoint_path_cache: dict[str, Path | None] = {}
        self._component_sidecar_cache: dict[str, tuple[int, ComponentIdentitySidecar]] = {}
        self._component_charge_fallback_logged: set[str] = set()
        self._weights_root: Path | None = None
        self._diagnostics = DiagnosticThrottle(self._clock)
        # Sustained per-card minimum of measured foreign (non-worker) VRAM usage, folded into each device
        # state's achievable ceiling so a model that can never fit even an emptied card is DENIED rather than
        # deferred forever. Driven once per snapshot build from measured device truth; see
        # build_vram_arbiter_device_state. The tracker runs on a monotonic clock exposed via
        # _foreign_floor_clock so tests can hand-advance the observation window.
        self._foreign_vram_floor = ForeignVramFloorTracker()
        self._foreign_floor_clock: Callable[[], float] = time.monotonic
        # The last sustained floor logged per card, so a move is logged once with the reading that produced it.
        self._logged_foreign_floor_mb: dict[int, float | None] = {}
        # The worker's managed text backend is a known tenant of its card: its measured footprint is a standing
        # floor there before the learned window has observed it. Wired by the manager; no tenant until then and
        # in standalone unit tests. The charged map holds each card's charged footprint so the charge and its
        # release are logged once, on the edge.
        self._managed_tenant_provider: Callable[[], ManagedVramTenant | None] = lambda: None
        self._charged_tenant_mb_by_device: dict[int, float] = {}
        # Whether a lane holds a sampling slot on its card's clearance controller, which the manager owns. Until
        # wired every lane reads as holding one, the answer for a card with no controller.
        self._lane_holds_sampling_slot: Callable[[HordeProcessInfo], bool] = lambda _process_info: True
        # The job tracker lifts a conditional ceiling hold by re-reading the card's current achievable ceiling;
        # wire that read here (the scheduler owns the foreign-floor tracker) so the tracker's live predicate
        # need not reach back into the scheduler.
        self._job_tracker.set_achievable_ceiling_provider(self.achievable_ceiling_mb)
        # A deferred GPU start judges whether its card could ever give back the room it waits for against the
        # same standing floor, and a supervised safety rebuild places safety through the same chooser the
        # placement reconciler pushes.
        self._process_lifecycle.set_standing_floor_provider(self.current_foreign_floor_mb)
        self._process_lifecycle.set_safety_card_chooser(self._choose_safety_gpu_card)
        # A GPU start is booked in the reservation ledger the admissions price against, and the start gate nets
        # the same outstanding reservations out of its free reading.
        self._process_lifecycle.set_gpu_start_booking(self.book_gpu_start)
        self._process_lifecycle.set_outstanding_reservations_mb_provider(self.gpu_start_outstanding_reservations_mb)
        # One-shot log throttle, keyed by model, for the "declined a whole-card residency" notice (a teardown
        # demand the warrant gate did not trust; see _whole_card_warranted / _log_whole_card_declined).
        self._whole_card_declined_notified: dict[str, bool] = {}
        # The same one-shot throttle for the "refused a process-count reduction" notice (a reduction with no
        # context left to reclaim; see WholeCardResidencyMachine.residency_demanded).
        self._whole_card_reduction_suppressed_notified: dict[str, bool] = {}
        # Per-context VRAM overhead model: owns the startup-measured per-process and marginal context costs
        # and derives the figures the streaming forecast needs (see ContextOverheadModel). The manager feeds
        # it the probe measurements via set_measured_*, and its attribution tick feeds the truthful
        # NVML-derived bare-context readings via capture_idle_context_residency /
        # invalidate_idle_context_floor (per-child VRAM views are per-process artefacts under WDDM and are
        # never decomposed as device truth).
        self._overhead = ContextOverheadModel()
        # Whole-card exclusive-residency records, keyed by the device index a residency is held on. A heavy
        # model claims a card by stopping that card's idle sibling contexts (and cycling safety off-GPU on the
        # safety card); keying per card lets two heavy models on different cards each hold their own residency.
        # A single-GPU worker uses exactly one entry under the None key, identical to the prior scalar fields.
        # All reads/writes go through the ledger (see WholeCardResidencyLedger; _residency_state delegates).
        self._whole_card_ledger = WholeCardResidencyMachine()
        self._residencies_displacing_safety: set[int | None] = set()
        """Cards whose held residency moves safety off although the operator keeps it on-GPU, latched per residency
        (:meth:`_residency_cannot_fit_beside_safety`)."""
        # The per-tick resource governor: the process manager ticks it once per control-loop iteration via
        # run_governance_tick(), independent of queue depth, so governance never depends on a particular
        # scheduling path executing (or on the inference queue being non-empty). It owns the RAM governor's
        # multi-tick bookkeeping (shed cards, draining processes), exposed under the historical attribute
        # names through the _ram_pressure_shed_cards / _processes_draining_for_ram properties.
        self._executor = PlanExecutor(host=self)
        self._governor = ResourceGovernor(host=self, executor=self._executor)
        # Edge-trigger latch for the disclosure that whole-card residency is off because its config flag
        # never resolved to a value (as distinct from resolving to False, which is an operator choice).
        self._whole_card_flag_unresolved_disclosed: bool = False
        # What the pop claim last disclosed and why the last claim ended; the claim itself is live from the ledger.
        self._pop_claim_tracker = WholeCardPopClaimTracker()
        # Per-card edge-trigger latch for the whole-card minimum hold's disclosure: the residency model whose
        # floor was last reported as holding a queued head of another model off that card. Cleared when the
        # residency restores, so each episode's floor is stated once.
        self._min_hold_disclosed: dict[int | None, str | None] = {}
        # The job each inference lane last reported sampling for, so a rung-1 run is granted once per job at its
        # first step and a lane that keeps sampling the same job does not re-ask.
        self._dominant_run_sampled_job: dict[int, str] = {}
        # Clocks, latches and records about the head of the queue: its idle-device starvation, the RAM-defer
        # barrier, the safety-recovery admission hold, the last admission decision, staging deferrals, the
        # missing-model latch, the dispatch-stall diagnostic and the heavy-head load grace.
        self._head_admission = HeadAdmissionLedger(ledger_clock)

        # Capacity-normalized wall-clock accounting: every control-loop tick attributes each configured
        # inference slot's elapsed time to SAMPLING or to the gate/supply state that kept it empty, so
        # "active vs idle vs gated" is a direct read over any window. Fed once per control-loop tick
        # (record_slot_duty); snapshotted into the stats stream and the periodic duty-cycle log line.
        self._slot_duty = SlotDutyAccumulator()
        self._slot_duty_current_hold: SlotDutyBucket | None = None

        # The head whose dispatch is currently held for post-processing-peak headroom (job id, shortfall MB),
        # or None. Set when a dispatch defers (the peak overflows the contended card now but fits it alone and
        # an in-flight sibling will free room); read by the dispatch-stall diagnostic so a held head reads as
        # an explained wait. Cleared the moment any job dispatches.

    def set_churn_observer(self, observer: Callable[[ChurnKind], None]) -> None:
        """Register the sink for between-jobs reload/respawn events (see :data:`ChurnKind`)."""
        self._churn_observer = observer

    def set_event_sink(self, sink: WorkerEventSink) -> None:
        """Register the sink for this scheduler's worker-ring events (a preload starting)."""
        self._event_sink = sink

    def set_admission_baseline_provider(self, provider: Callable[[int | None], float | None]) -> None:
        """Register the source of the measured shared-device baseline (MB) per card for the admission overlay.

        The manager's :meth:`ProcessManager.latest_baseline_estimate_mb`; called with a device index (None for
        the single-GPU / worker-wide case). Until wired (and in standalone unit tests) the overlay reads a
        baseline of 0, so capacity is the raw device total and the measured gate never denies what the
        predictive gate admits.
        """
        self._admission_baseline_provider = provider

    def set_managed_tenant_provider(self, provider: Callable[[], ManagedVramTenant | None]) -> None:
        """Register the source of the worker's managed text backend as a known VRAM tenant.

        Read whenever a card's floor is read. The provider returns the serving backend's card and measured
        footprint, or None while no managed backend is serving with a measured footprint on a known card.
        """
        self._managed_tenant_provider = provider

    def set_sampling_slot_provider(self, lane_holds_sampling_slot: Callable[[HordeProcessInfo], bool]) -> None:
        """Register the source of whether an inference lane holds a sampling slot on its card's clearance controller.

        Read by the overlap rule under the clearance lease to tell a lane in its load-and-sample window from one
        still waiting for its grant (:meth:`_running_sampler_jobs`).
        """
        self._lane_holds_sampling_slot = lane_holds_sampling_slot

    def serviceability_baseline_mb(self, device_index: int | None) -> float | None:
        """Return the unreclaimable device load (MB) model serviceability judges a card against.

        The reconciler's shared-device baseline, raised to the managed text backend's footprint on the card it
        serves from. The baseline is VRAM attributed to no worker child, so once captured beside a serving
        backend it already contains it and the two are not added. The pop offer and the preload gate's
        unserviceable-job fault both read this, so neither advertises nor keeps a model that cannot fit beside
        the tenant.
        """
        baseline_mb = (
            self._admission_baseline_provider(device_index) if self._admission_baseline_provider is not None else None
        )
        return floor_with_known_tenant_mb(baseline_mb, self._managed_tenant_footprint_mb(device_index))

    def set_disaggregation_hooks(
        self,
        *,
        is_disaggregatable: Callable[[ImageGenerateJobPopResponse], bool],
        is_disaggregation_class_eligible: Callable[[ImageGenerateJobPopResponse], bool],
        register_disaggregated: Callable[[ImageGenerateJobPopResponse, HordeProcessInfo | None], Awaitable[bool]],
        pin_owner: Callable[[int], str | None] | None = None,
        sampling_peaks: Callable[[], dict[str, float]] | None = None,
        vae_decode_pending_count: Callable[[], int] | None = None,
        vae_lane_bound_job_count: Callable[[], int] | None = None,
    ) -> None:
        """Wire the pipeline-disaggregation predicates and router (see the ``_is_disaggregatable_job`` attr).

        ``is_disaggregatable`` is the dispatch-time predicate (class-eligible AND role processes live AND no
        whole-card residency held): at the dispatch seam an eligible job is routed to ``register_disaggregated``
        (which pins the process the scheduler chose as its sampler) instead of being sent monolithic inference.
        ``is_disaggregation_class_eligible`` is the stable class predicate used by residency forecasting and
        VRAM charging, so a job that will run disaggregated is priced sampler-only regardless of transient lane
        state (a whole-card window pauses the lane without flipping the forecast to the monolithic footprint).

        ``pin_owner`` maps a process id to the job pinning it as its sampler, and ``sampling_peaks`` returns the
        in-flight sampling peaks; both are read-only, used only by the dispatch-stall classifier to name a head
        held behind a pinned sampler lane. ``vae_decode_pending_count`` returns how many disaggregated jobs need
        the VAE lane for a decode now, read by the reclaim-ladder VAE-lane pause so the lane is not stopped out
        from under a queued or in-flight decode; ``vae_lane_bound_job_count`` is the wider count (sampling as
        well as decoding) that the whole-card residency's lane pause reads instead. All four are optional so
        standalone tests need not wire the orchestrator.
        """
        self._is_disaggregatable_job = is_disaggregatable
        self._is_disaggregation_class_eligible = is_disaggregation_class_eligible
        self._register_disaggregated_job = register_disaggregated
        if pin_owner is not None:
            self._disaggregation_pin_owner = pin_owner
        if sampling_peaks is not None:
            self._disaggregation_sampling_peaks = sampling_peaks
        if vae_decode_pending_count is not None:
            self._vae_decode_pending_count = vae_decode_pending_count
        if vae_lane_bound_job_count is not None:
            self._vae_lane_bound_job_count = vae_lane_bound_job_count

    def _disaggregation_sibling_charge_mb(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        device_index: int | None,
    ) -> float:
        """The image lane's concurrent VAE-decode spike (MB) to charge against co-residency when disaggregating.

        Prefers the job's *bounded* tiled-decode activation (``predict_job_decode_spike_mb``): the lane
        decodes the previous job's latent while this one samples, so only that decode working set (not the
        lane's whole allocator-guard quota) is the concurrent commitment. Charging the full quota over-commits
        the card and denies a second sampler it can physically hold, collapsing the pipeline. Falls back to the
        full lane quota when the pinned hordelib does not yet expose the decode-spike figure (conservative:
        safe but not optimally packed).
        """
        decode_spike_mb = predict_job_decode_spike_mb(job, str(baseline) if baseline is not None else None)
        if decode_spike_mb is not None:
            return decode_spike_mb
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        return effective_post_process_vram_quota_mb(total_vram_mb)

    def latest_host_memory_governance_snapshot(self) -> HostMemorySnapshot | None:
        """Return the latest host-memory governance input snapshot, or None before the first tick."""
        verdict = self._governor.last_ram_verdict
        if verdict is None:
            return None
        return self._build_host_memory_snapshot(verdict)

    def _record_churn(self, kind: ChurnKind) -> None:
        """Report one churn event to the observer if one is registered (no-op otherwise)."""
        if self._churn_observer is not None:
            self._churn_observer(kind)

    @property
    def _max_concurrent_inference_processes(self) -> int:
        """The live concurrent-inference cap (effective ``max_threads``), bounded by the ceiling.

        This is one card's worth of concurrency: ``max_threads`` is a per-card figure, and every driven card
        runs its own process pool sized by it. For the whole worker's ceiling use
        :meth:`worker_wide_concurrency_ceiling`.
        """
        return self._runtime_config.effective_max_threads

    def card_thread_limit(self, card: CardRuntime) -> int:
        """Return the live sampling limit for one card before an explicit lease slot cap."""
        live = self._runtime_config.effective_max_threads
        if not self._multi_gpu_routing_active:
            return live
        return card.live_thread_limit(base_threads=self._runtime_config.bridge_data.max_threads, live_threads=live)

    def worker_wide_concurrency_ceiling(self) -> int:
        """The number of jobs this worker may have sampling at once across every card it drives.

        On a single-GPU host this is the live concurrent-inference cap unchanged. Each driven card has its
        own process pool, its own inference semaphore and its own copy of ``max_threads``, so the worker-wide
        answer on a multi-card host is the sum over cards; using one card's figure for the whole worker caps
        the worker at a single card's work no matter how many cards sit idle.

        The live cap (which a supervisor or governor can lower at runtime) is a single worker-wide number:
        no per-card live value exists. It is therefore applied to every card as the same absolute change
        from that card's configured ``max_threads``, floored at one job per card and bounded by what the
        card's semaphores were provisioned for.
        """
        live_cap = self._runtime_config.effective_max_threads
        if not self._multi_gpu_routing_active:
            return live_cap
        return sum(self.card_thread_limit(card) for card in self._card_runtimes.values())

    def _expected_sampling_seconds(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
    ) -> float | None:
        """The performance model's expected sampling seconds for a job, or ``None`` when unavailable.

        Returns ``None`` when no model is wired, the baseline is unknown, or the job's signature has no
        seeded or calibrated rate yet (cold start), so the absence of an expectation is never an error.
        """
        if self._performance_model is None:
            return None
        signature = signature_from_job(job, str(baseline) if baseline is not None else None)
        if signature is None:
            return None
        return self._performance_model.expected_sampling_seconds(signature)

    def _expected_dispatch_overhead_seconds(self, job: ImageGenerateJobPopResponse, resident: bool) -> float | None:
        """Return the performance model's learned dispatch-to-first-step seconds for a job, or ``None`` when unknown.

        Args:
            job: The job whose signature is looked up.
            resident: Whether the lane it would run on holds its model in VRAM at dispatch.
        """
        if self._performance_model is None or job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        signature = signature_from_job(job, str(baseline) if baseline is not None else None)
        if signature is None:
            return None
        return self._performance_model.expected_overhead_seconds(signature, resident=resident)

    def _log_stream_forecast(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast,
        *,
        admitted_candidate_mb: float | None = None,
    ) -> None:
        """Log the stream forecast when its decision or materially-relevant measurements change.

        ``admitted_candidate_mb`` is the price the preload gate puts to the arbiter, which under the clearance
        lease is capped at the staging charge and so can differ from the forecast's weights plus reserve. The
        line carries it so the arbiter's decline figure can be read against the forecast.
        """
        if not forecast.known:
            return

        job_id = str(job.id_) if job.id_ is not None else None
        state_key = (
            job.model,
            job_id,
            diagnostic_mb_bucket(admitted_candidate_mb) if admitted_candidate_mb is not None else None,
            diagnostic_mb_bucket(forecast.weights_mb),
            diagnostic_mb_bucket(forecast.reserve_mb),
            diagnostic_mb_bucket(forecast.free_now_mb),
            diagnostic_mb_bucket(forecast.free_after_model_evict_mb),
            diagnostic_mb_bucket(forecast.free_if_alone_mb),
            self._process_map.num_loaded_inference_processes(),
            diagnostic_mb_bucket(self._per_process_overhead_mb()),
            diagnostic_mb_bucket(forecast.marginal_process_overhead_mb),
            forecast.fits_coresident,
            forecast.needs_exclusive_residency,
            forecast.needs_process_count_reduction,
            forecast.streams_unavoidably,
            forecast.measured_retires_whole_card_intent,
        )
        suppressed_count = self._diagnostics.suppressed_count(f"stream_forecast:{job_id}", state_key)
        if suppressed_count is None:
            return

        marginal = self._overhead.marginal_breakdown(config_override_mb=self._config_overhead_override_mb())
        marginal_chosen = f"{marginal.chosen_mb:.0f}" if marginal.chosen_mb is not None else "?"
        marginal_probe = f"{marginal.probe_mb:.0f}" if marginal.probe_mb is not None else "?"
        marginal_floor = f"{marginal.idle_floor_mb:.0f}" if marginal.idle_floor_mb is not None else "?"
        # ``unreclaimable`` and ``max_resident`` are what attribute a process-count-reduction verdict: the
        # first is the share of the after-model-evict deduction that stopping inference siblings cannot give
        # back, the second the context count the budget says already fits. A reduction demanded while
        # max_resident already covers the live processes is a deficit made of the unreclaimable charges.
        # An extra-large model the dominance verdict leaves off rung 2 on measured evidence takes no teardown
        # although its tier suggests one, so the line includes the evidence behind the release.
        measured_note = ""
        if forecast.measured_retires_whole_card_intent:
            measured_note = (
                f" [whole-card intent retired: the sampling peak measured over "
                f"{forecast.sampling_peak_observations} observations fits beside a sibling context]"
            )
        candidate_note = ""
        if admitted_candidate_mb is not None:
            candidate_note = f" [preload priced at {admitted_candidate_mb:.0f} MB]"
        logger.debug(
            f"Stream forecast for {job.model}: {forecast.reason()}{candidate_note}{measured_note} "
            f"[free_now={forecast.free_now_mb}, after_model_evict={forecast.free_after_model_evict_mb}, "
            f"alone={forecast.free_if_alone_mb}, "
            f"unreclaimable={forecast.unreclaimable_charge_mb:.0f}MB, live_procs="
            f"{self._process_map.num_loaded_inference_processes()}, "
            f"overhead/proc={self._per_process_overhead_mb():.0f}MB, "
            f"marginal/ctx={marginal_chosen}MB(src={marginal.source},probe={marginal_probe},"
            f"idle_floor={marginal_floor})] -> "
            f"coresident={forecast.fits_coresident}, "
            f"needs_exclusive={forecast.needs_exclusive_residency}, "
            f"needs_process_count_reduction={forecast.needs_process_count_reduction}"
            f"(max_resident={forecast.max_resident_processes()}), "
            f"streams_unavoidably={forecast.streams_unavoidably}"
            f"{suppressed_suffix(suppressed_count)}",
        )

    def _log_next_models_for_vram_unload(
        self,
        next_n_models: list[str],
        *,
        under_pressure: bool,
        for_head_of_queue: bool,
    ) -> None:
        """Log the unload guard's next-model view without repeating it every reclaim attempt."""
        in_progress_models = tuple(sorted(str(job.model) for job in self._job_tracker.jobs_in_progress))
        state_key = (
            tuple(next_n_models),
            in_progress_models,
            under_pressure,
            for_head_of_queue,
            self._max_inference_processes,
        )
        suppressed_count = self._diagnostics.suppressed_count("vram_unload_next_models", state_key)
        if suppressed_count is None:
            return
        logger.debug(f"Next n models: {next_n_models}{suppressed_suffix(suppressed_count)}")

    def _budget_active(self) -> bool:
        """Whether the measured VRAM/RAM budget gates preload/dispatch this cycle.

        Disabled by config (``enable_vram_budget=false``) restores the prior availability-only
        behavior. Both reserves are synced from the (live-reloadable) config here. Tests construct the
        scheduler with a mocked bridge_data whose attributes are Mocks rather than real values; in that
        case (or any partial config) fall back to the pre-budget behavior instead of acting on a
        non-numeric reserve.
        """
        bridge_data = self._runtime_config.bridge_data
        enabled = bridge_data.enable_vram_budget
        vram_reserve = config_number(bridge_data.vram_reserve_mb)
        ram_reserve = config_number(bridge_data.ram_reserve_mb)
        if not isinstance(enabled, bool) or vram_reserve is None or ram_reserve is None:
            return False
        if not enabled:
            return False
        self._vram_budget.set_reserve_mb(vram_reserve)
        self._ram_budget.set_reserve_mb(ram_reserve)
        return True

    def _is_model_locally_unservable(self, model: str | None, *, device_index: int | None = None) -> bool:
        """Return whether ``model`` is held back as locally unservable on a card (the shared breaker policy).

        Delegates to :func:`is_model_locally_unservable_for` so dispatch and the popper's model selection
        apply one identical policy: a model held back here is neither dispatched nor popped, so the worker
        stops dropping a model the device genuinely cannot run. ``device_index`` scopes the streak to the card
        the admit targets on a multi-GPU host; None is the single-GPU / worker-wide reading.
        """
        return is_model_locally_unservable_for(
            self._runtime_config.bridge_data,
            self._job_tracker,
            model,
            device_index=device_index,
        )

    def _log_overbudget_admit(self, job: ImageGenerateJobPopResponse) -> None:
        """Log a foreign-pressure physical-fit admit with the residency/measurement picture.

        Captures, in one greppable line, the model admitted outside the worker's own admission capacity
        because it physically fits the device-free read, whether it runs exclusively, its prior over-budget
        fault streak, and the per-slot residency plus device-wide free VRAM at admit time.
        """
        exclusive = self._job_tracker.is_admitted_exclusive(job)
        fault_count = self._job_tracker.get_model_overbudget_fault_count(job.model)
        logger.opt(colors=True).warning(
            "<fg #f0beff>VRAM budget cannot fit head-of-queue model {} even after reclaiming all idle "
            f"VRAM/RAM, but it physically fits measured device-free VRAM; admitting it "
            f"({'exclusive' if exclusive else 'shared'}, prior_overbudget_faults={fault_count}) rather than "
            "wedging the queue. {}</>",
            job.model,
            self._process_map.residency_snapshot(),
        )

    def _mark_overbudget_admit(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast | None,
        *,
        device_index: int | None = None,
    ) -> None:
        """Tag ``job`` as an over-budget physical-fit admit, opening the heavy-head load grace on first admit.

        Records the load-grace start the first time the job is admitted (so its multi-gigabyte load is not
        mistaken for a structural wedge; see :meth:`heavy_head_load_grace_active`). When over-budget
        exclusive mode is configured *and* the forecast shows the model's footprint dominates the card,
        also marks it exclusive so the scheduler suppresses concurrent pre-staging and dispatch for its
        duration, leaving the device un-contended while it completes.

        Exclusivity guards a heavy model against a concurrent sibling load pushing its weights into
        host-RAM streaming; that risk needs a footprint that dominates the device *on a card too small
        to host a sibling beside it* (see :attr:`StreamForecast.admit_requires_isolation`). A card-light
        model can reach this path purely through reserve arithmetic (free VRAM depressed by retained
        sibling contexts), and a card-dominating model on a roomy card co-resides safely; isolating
        either caps a multi-thread card at one job for the admit's whole lifetime while blocking every
        other preload. An unsized or missing forecast keeps the conservative isolation.
        """
        if not self._job_tracker.is_admitted_over_budget(job):
            self._head_admission.note_heavy_head_admitted()
        self._job_tracker.mark_admitted_over_budget(job)
        if self._runtime_config.bridge_data.overbudget_exclusive_mode and (
            forecast is None or forecast.admit_requires_isolation
        ):
            self._job_tracker.mark_admitted_exclusive(job, device_index=device_index)

    def set_measured_per_process_overhead_mb(
        self,
        overhead_mb: int | float,
        *,
        device_index: int | None = None,
    ) -> None:
        """Record the startup-measured per-process VRAM overhead (MB) for the streaming forecast.

        Args:
            overhead_mb: The measured first/sole-context cost (MB).
            device_index: The card it was measured on, so that card's forecasts price its own context; None
                records the worker-wide figure every card-less caller and every unmeasured card reads.
        """
        self._overhead.set_per_process_overhead_mb(overhead_mb, device_index=device_index)

    def set_measured_marginal_overhead_mb(
        self,
        marginal_mb: int | float,
        *,
        device_index: int | None = None,
    ) -> None:
        """Record the startup-measured *marginal* per-additional-context VRAM cost (MB) from the probe.

        Hard data (the probe's second-context delta) available from the first scheduling tick, so it fixes the
        startup-window over-count without waiting for siblings to reach idle. 0 (or unmeasurable) leaves the
        scheduler on its idle-residency fallback.

        Args:
            marginal_mb: The measured per-additional-context cost (MB).
            device_index: The card it was measured on; None records the worker-wide figure.
        """
        self._overhead.set_marginal_overhead_mb(marginal_mb, device_index=device_index)

    def _config_overhead_override_mb(self) -> float | None:
        """Return the coerced ``vram_per_process_overhead_mb`` config override, or None when unset/non-numeric.

        Tolerant of partially-mocked config: a non-numeric reading coerces to None so the overhead model falls
        back to its measured figures.
        """
        return config_number(self._runtime_config.bridge_data.vram_per_process_overhead_mb)

    def _per_process_overhead_mb(self, device_index: int | None = None) -> float:
        """Return the per-process VRAM overhead (MB) to assume: configured override, else measured, else 0.

        An explicit ``vram_per_process_overhead_mb`` config value (> 0) wins so operators can tune; otherwise
        the startup-measured figure is used. This is the *first/sole* context cost (it includes the one-time
        CUDA runtime allocation), used to size ``free_if_alone``; the per-additional-context cost is
        :meth:`_marginal_process_overhead_mb`.

        Args:
            device_index: The card being priced, so a heterogeneous host charges each card its own measured
                context cost. None (or a card the probe could not measure) reads the worker-wide maximum.
        """
        return self._overhead.per_process_mb(
            config_override_mb=self._config_overhead_override_mb(),
            device_index=device_index,
        )

    def capture_idle_context_residency(
        self,
        *,
        device_used_mb: float,
        baseline_mb: float,
        device_index: int | None = None,
    ) -> None:
        """Record the tenants' bare-context total when every inference process is idle with no model resident.

        That measurement is the true combined cost of the GPU tenants' contexts (the one-time CUDA runtime
        plus one context each), which the forecast needs to size ``free_after_model_evict`` without
        multiplying the one-time cost by the process count. Inspects the process map for the clean
        precondition (every live inference process up, idle, and holding no model, and no GPU tenant busy)
        and feeds a confirmed reading to the overhead model, which keeps the relevant extremes.

        Fed by the parent's attribution tick, which owns the truthful NVML device-used reading and the
        reconciled shared-baseline estimate: per-child VRAM views are per-process artefacts under WDDM and
        must never be decomposed as if they were device truth.

        Args:
            device_used_mb: Truthful device-wide used VRAM (MB) from the parent-side NVML read.
            baseline_mb: The reconciler's shared-device baseline estimate (MB) for the card.
            device_index: The card the reading belongs to; None for the single-GPU/worker-wide case.
        """
        inference_count = 0
        for process_info in self._process_map.values():
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED):
                continue
            # Any busy GPU tenant (an in-flight safety evaluation, a post-processing form) is transient VRAM
            # the residual would misread as context cost, so the clean window requires full quiescence.
            if process_info.is_process_busy():
                return
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            inference_count += 1
            # A clean baseline requires every live inference process up, idle, and holding no model: any model
            # resident (even one offloaded to RAM but still tracked) means the reading includes weight VRAM.
            if (
                process_info.last_process_state != HordeProcessState.WAITING_FOR_JOB
                or process_info.loaded_horde_model_name is not None
            ):
                return
        if inference_count < 1:
            return
        decomposed = self._process_map.bare_context_total_mb(
            device_used_mb=device_used_mb,
            baseline_mb=baseline_mb,
            device_index=device_index,
        )
        if decomposed is None:
            return
        context_total_mb, context_count = decomposed
        if context_total_mb <= 0:
            # The baseline estimate absorbed the context cost (it was captured with tenants already up): there
            # is no attributable residual to latch, and the marginal correctly falls back to probe/seed.
            return
        self._overhead.observe_idle_residency(
            context_total_mb=context_total_mb,
            context_count=context_count,
            device_index=device_index,
        )

    def invalidate_idle_context_floor(
        self,
        *,
        device_used_mb: float,
        baseline_mb: float,
        device_index: int | None = None,
    ) -> None:
        """Lower a latched effective idle floor once the device proves it was not a sustained reading.

        Complements :meth:`capture_idle_context_residency`. The capture keeps the worst clean all-idle
        reading; a transient spike would otherwise pin the per-context marginal high for the whole session
        and route ordinary models into teardown/exclusive admits. Unlike the capture this does not require
        the clean precondition: resident weights are netted out via the byte-exact reservations, and any
        residual transient VRAM only makes the correction conservative, so a bare-context reading below the
        latched floor (with at least as many tenants live) is unambiguous proof it was too high.

        Args:
            device_used_mb: Truthful device-wide used VRAM (MB) from the parent-side NVML read.
            baseline_mb: The reconciler's shared-device baseline estimate (MB) for the card.
            device_index: The card the reading belongs to; None for the single-GPU/worker-wide case.
        """
        decomposed = self._process_map.bare_context_total_mb(
            device_used_mb=device_used_mb,
            baseline_mb=baseline_mb,
            device_index=device_index,
        )
        if decomposed is None:
            return
        context_total_mb, context_count = decomposed
        self._overhead.observe_device_residency(
            context_total_mb=max(0.0, context_total_mb),
            context_count=context_count,
            device_index=device_index,
        )

    def _marginal_process_overhead_mb(self, device_index: int | None = None) -> float | None:
        """Return the per-additional-context VRAM cost (MB), or None to fall back to the first-context overhead.

        Prefers the probe's directly-measured second-context delta (hard data, available from the first tick,
        so it also covers the startup window where siblings have not yet reached idle). Failing that (the probe
        could not measure it on this backend), derives it from the measured all-contexts idle residency.
        Returns None when neither is available, in which case the forecast conservatively reuses the
        first-context overhead per additional context.

        Args:
            device_index: The card being priced, so a heterogeneous host charges each card its own measured
                per-context cost. None (or a card with no measurement) reads the worker-wide figures.
        """
        return self._overhead.marginal_mb(
            config_override_mb=self._config_overhead_override_mb(),
            device_index=device_index,
        )

    def resolved_context_constant_mb(self) -> float:
        """Return the per-process CUDA-context VRAM charge (MB) for the committed-VRAM attribution ledger.

        The measured per-additional-context marginal when the overhead model has one, else the platform seed
        (243 MB Windows / 144 MB Linux / the generic fallback), resolved by
        :func:`platform_context_constant_mb`. Consumed by the observational committed-VRAM ledger, drift
        reconciliation, and reclaim-ladder lane pricing, not by admission.
        """
        return platform_context_constant_mb(self._marginal_process_overhead_mb())

    def _forecast_streaming(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        device_index: int | None = None,
    ) -> StreamForecast:
        """Return the weight-streaming forecast for loading ``job``'s model given the device's measured state.

        Combines the measured free VRAM and total VRAM (from the children's reports), the configured reserve
        floor, and the per-process overhead so the scheduler can tell a model that only streams because of
        co-resident siblings (curable by exclusive residency) from one that streams even alone.

        Args:
            job: The job whose model load is being forecast.
            baseline: The model's known image-generation baseline (or its string form), or None when unknown.
            device_index: When given, forecast against that one card's measured free/total VRAM and its live
                inference- and safety-context counts (the per-card forecast on a multi-GPU host); when None,
                the worker-wide reading. The per-context overhead is a CUDA-runtime/arch constant and stays
                worker-wide either way (per-card overhead probing is a hordelib-side follow-up).
        """
        configured_floor = self._runtime_config.bridge_data.vram_reserve_mb
        floor_mb = (
            float(configured_floor)
            if isinstance(configured_floor, (int, float))
            and not isinstance(
                configured_floor,
                bool,
            )
            else 0.0
        )
        # The structural floor (free once every process's context materialises) is keyed off the *live*
        # inference-process count, not the configured ceiling. Using the live count is what lets the
        # teardown converge: once idle siblings are stopped for a whole-card job the forecast re-evaluates
        # against the reduced contexts and admits the model, instead of perpetually demanding more teardown
        # against a ceiling that is no longer running. Processes are staged up front (or once a model is on
        # disk), so by the time a job is scheduled the live count already reflects the real contention.
        num_processes = self._process_map.num_loaded_inference_processes(device_index=device_index)
        # The safety process holds a CUDA context *and* resident classifier weights on the card when
        # safety_on_gpu is set; that VRAM is not reclaimable by stopping idle inference siblings, so the
        # forecast must charge it against the achievable-free figures (sole residency for a heavy model then
        # implies moving safety off-GPU too). It is priced at :meth:`_safety_footprint_mb`, the same figure
        # admission, placement, and reclaim charge, rather than as one more marginal context: the marginal
        # prices an empty context and would under-count safety's weights. Charge it only when safety is
        # *actually* on the GPU right now: once a whole-card job has paused it off-GPU its footprint is
        # freed, so continuing to charge it would keep the structural floor (free_after_model_evict) below
        # the model's demand forever and the whole-card branch would defer the model every tick without ever
        # loading it. The safety process is pinned to a single card, so on a per-card forecast it is charged
        # only against the card it actually sits on.
        safety_on_gpu = self._safety_on_gpu_permitted and (not self._process_lifecycle.is_safety_gpu_paused)
        num_safety_contexts = self._process_map.num_safety_processes(device_index=device_index) if safety_on_gpu else 0
        safety_context_charge_mb = num_safety_contexts * self._safety_footprint_mb()
        # The dedicated post-processing lane holds a CUDA context (and its resident post-processing models)
        # on the card it is pinned to; like safety, that is a real device-wide commitment idle
        # inference siblings cannot reclaim, so it is charged as an extra resident context here (at the
        # marginal per-context cost, the lane holding no learned at-rest figure of its own). Charge it only
        # while the lane is actually on the card: once a whole-card job has stopped the lane off-GPU its context
        # is freed, so continuing to charge it would keep the structural floor below the model's demand and
        # defer the head forever (the same reasoning as the paused safety context above).
        num_post_process_contexts = (
            0
            if self._process_lifecycle.is_post_process_gpu_paused
            else self._process_map.num_post_process_processes(device_index=device_index)
        )
        # The teardown is demanded by the card's dominance verdict (rung 2: the model cannot sample beside one
        # context with the floor charged) or by the operator's pin, never by the size tier. The tier is carried
        # for the questions that read it.
        whole_card_pinned = self._whole_card_pinned(job.model, baseline, device_index=device_index)
        verdict = pricing.model_dominance(
            self.card_dominance(device_index),
            self._footprint_store,
            job.model,
            baseline,
        )
        wants_whole_card = whole_card_pinned or (verdict is not None and verdict.cannot_co_reside)
        # A disaggregated job's sampler holds only the UNet, so its forecast charges the sampler-only figure
        # (keeping two samplers co-resident where the whole-job charge collapses them), and the image lane's
        # concurrent decode spike is charged as a sibling context. Class-eligibility (not the liveness-coupled
        # dispatch predicate) is used so a job that will run disaggregated is charged sampler-only even during a
        # whole-card window when the lane is transiently paused.
        disaggregated = self._is_disaggregation_class_eligible(job)
        measured_resident_mb, measured_observation_count = self._measured_resident_footprint_mb(
            job.model, baseline, device_index=device_index
        )
        return forecast_weight_streaming(
            job,
            str(baseline) if baseline is not None else None,
            free_now_mb=self._measured_free_vram_mb(device_index=device_index),
            total_vram_mb=self._process_map.get_reported_total_vram_mb(device_index=device_index),
            per_process_overhead_mb=self._per_process_overhead_mb(device_index),
            num_inference_processes=num_processes,
            configured_reserve_floor_mb=floor_mb,
            platform=self._platform,
            num_extra_resident_contexts=num_post_process_contexts,
            safety_context_charge_mb=safety_context_charge_mb,
            learned_resident_footprint_mb=self._learned_resident_footprint_mb(
                job.model, baseline, device_index=device_index
            ),
            measured_resident_footprint_mb=measured_resident_mb,
            measured_observation_count=measured_observation_count,
            committed_reserve_mb=self._committed_vram_reserve_mb(device_index=device_index),
            marginal_process_overhead_mb=self._marginal_process_overhead_mb(device_index),
            wants_whole_card=wants_whole_card,
            disaggregated=disaggregated,
            disaggregation_sibling_charge_mb=(
                self._disaggregation_sibling_charge_mb(job, baseline, device_index=device_index)
                if disaggregated
                else 0.0
            ),
            admission_noise_mb=self.card_admission_margin_mb(
                device_index,
                self._process_map.get_reported_total_vram_mb(device_index=device_index),
            ),
            whole_card_pinned=whole_card_pinned,
            unpausable_tenancy_mb=self._unpausable_tenancy_mb(device_index),
            whole_card_tier=self._model_size_tier(job.model) >= ModelSizeTier.EXTRA_LARGE,
            sampling_peak_observations=verdict.peak.observation_count if verdict is not None else 0,
        )

    def _unpausable_tenancy_mb(self, device_index: int | None) -> float:
        """Device tenancy (MB) on the card that no sole-residency teardown returns.

        The standing foreign floor (VRAM the OS, desktop, other processes or the managed text backend hold),
        plus the utilities lane at its measured reservation and a context when policy withholds lane reclaim
        (with it permitted the lane is a rung like the others). Safety and the post-processing lane are not
        here: the residency conversion pauses both. The forecast's alone frame subtracts this so a whole-card
        claim is retired only against room the dispatch will actually find.
        """
        tenancy_mb = max(0.0, self.current_foreign_floor_mb(device_index) or 0.0)
        if self._starved_head_lane_reclaim_permitted(device_index) and self._starved_head_utilities_pause_permitted(
            device_index,
        ):
            return tenancy_mb
        marginal_mb = self._marginal_process_overhead_mb(device_index)
        if marginal_mb is None or marginal_mb <= 0.0:
            marginal_mb = _SEEDED_MARGINAL_CONTEXT_OVERHEAD_MB
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.UTILITIES:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            tenancy_mb += max(0.0, float(process_info.process_reserved_mb or 0)) + marginal_mb
        return tenancy_mb

    # ---- runtime safety placement ----------------------------------------------------------------------
    # Pricing, card choice, evidence gathering and the one reconciler that moves safety on and off the GPU.
    # The per-card evidence snapshot with its predicates and the evidence ledger live in
    # :mod:`horde_worker_regen.process_management.scheduling.ledgers.safety_placement`.

    @property
    def safety_placement(self) -> SafetyPlacementLedger:
        """Evidence clocks, one-shot requests and tallies for runtime safety placement."""
        return self._safety_placement

    def _safety_footprint_mb(self) -> float:
        """The device VRAM (MB) the safety process costs while it sits on the GPU: the single safety price.

        :data:`SAFETY_GPU_LOAD_CHARGE_MB` is the static seed and any measured
        :attr:`FootprintStage.SAFETY` watermark raises it, the same raise-only overlay every other stage's
        pricing uses. The learned figure is already safety's *whole device* footprint (its at-rest allocation
        plus the platform context constant, as the observation seam records it), directly
        comparable with the seed, so no context term is added on top of it here.

        Every consumer of the safety charge routes through this accessor (the arbiter's ``SAFETY_LOAD``
        request, both runtime-placement predicates, the streaming forecast's safety term, the residency
        charge-back, and the reclaim rung's promise), so admission, placement, forecasting, and reclaim can
        never disagree about what safety costs the card.
        """
        store = self._footprint_store
        card_gb = self._safety_card_gb()
        if store is None or card_gb is None:
            return SAFETY_GPU_LOAD_CHARGE_MB
        return store.estimate_mb(
            FootprintKey(
                model_baseline=SAFETY_PROCESS_BASELINE,
                resolution_bucket=None,
                platform=sys.platform,
                card_total_gb=card_gb,
                stage=FootprintStage.SAFETY,
            ),
            static_seed_mb=SAFETY_GPU_LOAD_CHARGE_MB,
        )

    def _safety_card_gb(self) -> int | None:
        """The card-size class safety's learned figures are read under, or None while no safety process has reported.

        Safety's figures are learned on the card the safety process sits on, which is fixed for a session, so a
        consumer pricing another card still reads the safety process's card.
        """
        safety_process = self._process_map.get_safety_process()
        if safety_process is None:
            return None
        return card_total_gb(safety_process.total_vram_mb)

    def _arbiter_admits_safety_gpu_load(self, device_index: int | None) -> bool:
        """Whether the safety process may (re)load onto the GPU now, the VRAM arbiter deciding the memory question.

        Charges :meth:`_safety_footprint_mb` against the card's measured admission floor as a
        :attr:`VramRequestKind.SAFETY_LOAD`: a FITS verdict admits, a DEFER or DENY keeps safety off-GPU this
        cycle so the load re-asks. An unwired or cold arbiter admits, matching the
        every-gate-admits-on-missing-telemetry contract. No actuations run here (reclaim is single-owner, driven
        only by the preload path).
        """
        arbiter = self._vram_arbiter
        if arbiter is None or not arbiter.has_cycle:
            return True
        verdict = arbiter.evaluate(
            VramRequest(
                kind=VramRequestKind.SAFETY_LOAD,
                job_label="safety_load",
                baseline=None,
                device_index=device_index,
                candidate_delta_mb=self._safety_footprint_mb(),
            ),
        )
        return verdict.admits

    def _safety_check_process(self) -> HordeProcessInfo | None:
        """The live on-GPU safety process a check's growth can be priced on, or None when there is none.

        None while safety is on the CPU, paused off the card, mid-rebuild or absent. Nothing is booked then,
        so a claim can never stand in the way of the safety process's own start.
        """
        if (
            not self._safety_on_gpu_permitted
            or self._process_lifecycle.is_safety_gpu_paused
            or self._process_lifecycle.safety_placement_transition_pending is True
        ):
            return None
        safety_process = self._process_map.get_safety_process()
        if safety_process is None or safety_process.last_process_state == HordeProcessState.PROCESS_STARTING:
            return None
        return safety_process

    def _safety_check_peak_mb(self) -> float:
        """The safety process's whole device footprint (MB) at the peak of an evaluation.

        Seeded at :data:`SAFETY_GPU_LOAD_CHARGE_MB` and raised by the allocator peaks the child's memory
        reports carry (:attr:`FootprintStage.SAFETY_CHECK`).
        """
        store = self._footprint_store
        card_gb = self._safety_card_gb()
        if store is None or card_gb is None:
            return SAFETY_GPU_LOAD_CHARGE_MB
        return store.estimate_mb(
            FootprintKey(
                model_baseline=SAFETY_PROCESS_BASELINE,
                resolution_bucket=None,
                platform=sys.platform,
                card_total_gb=card_gb,
                stage=FootprintStage.SAFETY_CHECK,
            ),
            static_seed_mb=SAFETY_GPU_LOAD_CHARGE_MB,
        )

    def _safety_check_growth_mb(self, safety_process: HordeProcessInfo) -> float:
        """How much more than it holds now the safety process needs on the card for one evaluation (MB).

        The peak footprint less the context and what the process reports reserved, so the figure follows the
        process whether its weights are resident or demoted.
        """
        held_mb = self.resolved_context_constant_mb() + float(safety_process.process_reserved_mb or 0.0)
        return max(0.0, self._safety_check_peak_mb() - held_mb)

    def _safety_check_units(self) -> set[str]:
        """The jobs whose safety check may still hold a booking: those waiting for or in a check.

        Empty while no on-GPU safety process is live, which drops every booking by omission.
        """
        if self._safety_check_process() is None:
            self._safety_check_window.prune(())
            return set()
        waiting = {
            str(job_info.sdk_api_job_info.id_)
            for job_info in self._job_tracker.jobs_pending_safety_check
            if job_info.sdk_api_job_info.id_ is not None
        }
        self._safety_check_window.prune(waiting)
        checking = {
            str(job_info.sdk_api_job_info.id_)
            for job_info in self._job_tracker.jobs_being_safety_checked
            if job_info.sdk_api_job_info.id_ is not None
        }
        return waiting | checking

    def safety_check_patience_seconds(self) -> float:
        """How long a safety check waits for room on the card before it is sent to the CPU.

        As long as a CPU check takes on this worker. A longer wait costs more than the fallback it avoids.
        """
        measured = self._state.avg_safety_cpu_seconds
        return measured if measured > 0 else SAFETY_CHECK_CPU_SECONDS_SEED

    def safety_check_window(self, job_id: str) -> SafetyCheckWindow:
        """Decide whether the safety check for ``job_id`` may run on the device now, and book its room.

        An evaluation grows the on-GPU safety process by more than it holds at rest, and no other reservation
        covers that growth, so samplers are admitted into it and the check then finds the card full. The check
        asks here first. Its growth is booked under :data:`SAFETY_CHECK_FLOW` from this call until the
        dispatcher handles its verdict, which keeps every preload, dispatch and clearance out of that room. A
        check that does not fit waits with its booking standing, so the card drains to it as running jobs
        finish. After
        :meth:`safety_check_patience_seconds` it is sent to the CPU, where it needs no room.

        Unpriced cases open at once with nothing booked: safety off the card, no arbiter cycle, or a process
        that already holds its peak.
        """
        safety_process = self._safety_check_process()
        arbiter = self._vram_arbiter
        if safety_process is None or arbiter is None or not arbiter.has_cycle:
            self._release_safety_check_claim(job_id, on_cpu=False)
            return SafetyCheckWindow.OPEN
        growth_mb = self._safety_check_growth_mb(safety_process)
        if growth_mb <= 0:
            self._release_safety_check_claim(job_id, on_cpu=False)
            return SafetyCheckWindow.OPEN

        device_index = safety_process.device_index
        own_planned_mb = self._reserve_ledger.planned_charge_for_unit(
            SAFETY_CHECK_FLOW,
            job_id,
            self._process_map.reserved_by_pid(device_index),
        )
        verdict = arbiter.evaluate(
            VramRequest(
                kind=VramRequestKind.SAFETY_CHECK,
                job_label="safety_check",
                baseline=None,
                device_index=device_index,
                candidate_delta_mb=growth_mb,
                own_planned_unmaterialized_mb=own_planned_mb,
            ),
        )
        if own_planned_mb <= 0:
            self._reserve_ledger.set_planned(
                SAFETY_CHECK_FLOW,
                job_id,
                vram_mb=growth_mb,
                target_process_id=safety_process.process_id,
                reserved_at_admit_mb=float(safety_process.process_reserved_mb or 0.0),
            )
        if verdict.admits:
            waited = self._safety_check_window.resolve(job_id, on_cpu=False)
            if waited is not None:
                logger.info(
                    f"Safety check for job {job_id[:8]} has room on the card after waiting {waited:.1f}s.",
                )
            self._diagnostics.forget("safety_check_wait")
            return SafetyCheckWindow.OPEN

        waited = self._safety_check_window.waited(job_id)
        patience = self.safety_check_patience_seconds()
        if waited >= patience:
            self._release_safety_check_claim(job_id, on_cpu=True)
            self._diagnostics.forget("safety_check_wait")
            logger.info(
                f"Safety check for job {job_id[:8]} waited {waited:.1f}s for {growth_mb:.0f}MB on the card and "
                f"runs on the CPU, which takes about {patience:.1f}s.",
            )
            return SafetyCheckWindow.CPU
        suppressed = self._diagnostics.suppressed_count("safety_check_wait", job_id)
        if suppressed is not None:
            logger.info(
                f"Safety check for job {job_id[:8]} waits for {growth_mb:.0f}MB on the card. Its room is booked, "
                f"so no new work is admitted into it while running jobs finish.{suppressed_suffix(suppressed)}",
            )
        return SafetyCheckWindow.WAIT

    def _release_safety_check_claim(self, job_id: str, *, on_cpu: bool) -> None:
        """Drop ``job_id``'s booking and close its wait."""
        self._reserve_ledger.release(SAFETY_CHECK_FLOW, job_id)
        self._safety_check_window.resolve(job_id, on_cpu=on_cpu)

    @property
    def safety_check_window_ledger(self) -> SafetyCheckWindowLedger:
        """The wait records and counts for safety checks, for tests and the stats export."""
        return self._safety_check_window

    @property
    def _safety_permitted_cards(self) -> frozenset[int]:
        """The driven cards whose effective config permits hosting the on-GPU safety process."""
        return safety_permitted_card_indices(self._card_runtimes)

    @property
    def _safety_on_gpu_permitted(self) -> bool:
        """Whether any driven card permits an on-GPU safety process.

        The scheduler's placement and VRAM-accounting decisions read this rather than the global
        ``safety_on_gpu``: a card that withholds the permission is never charged for (or handed) a safety
        context, and no card permitting it is the same as the flag being globally off. A scheduler wired
        without a card plan reads the global flag, which is the same answer a card with no override gives.
        """
        if not self._card_runtimes:
            return bool(self._runtime_config.bridge_data.safety_on_gpu)
        return bool(self._safety_permitted_cards)

    def _choose_safety_gpu_card(self) -> int | None:
        """Return the driven card safety should be placed on: the one with the most verified headroom.

        The single placement identity, consumed both at spawn (pushed to the lifecycle manager, which pins the
        safety process there) and when the runtime placement policy re-promotes safety onto the GPU, so the
        two never disagree about which card safety lands on. Headroom per card is its truthful measured
        device-free VRAM when reported (that figure already nets out whatever is resident and sampling on the
        card right now); absent a measured reading it falls back to the card total less its standing foreign
        floor and the largest sampling peak that card is committed to. The card with the greatest headroom
        wins, ties resolving to the lowest index so the choice is stable. A card whose achievable ceiling
        (total net of noise and its standing foreign floor, the managed text backend included) cannot hold the
        safety footprint is chosen only when no card can: its room will not come back however much the worker
        evicts. Only cards whose effective config permits an on-GPU safety process are candidates, and the
        result is None when no card permits it. On a single-GPU host this is the one card, and with no headroom
        evidence at all it is the lowest-index card, both byte-identical to the historical fixed pin.
        """
        permitted = self._safety_permitted_cards
        if not permitted:
            return None
        safety_footprint_mb = self._safety_footprint_mb()
        best_index: int | None = None
        best_headroom_mb = float("-inf")
        best_fitting_index: int | None = None
        best_fitting_headroom_mb = float("-inf")
        for device_index in sorted(permitted):
            measured_free_mb = self._measured_free_vram_mb(device_index=device_index)
            if measured_free_mb is not None:
                headroom_mb = measured_free_mb
            else:
                total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
                if total_vram_mb is None:
                    continue
                headroom_mb = (
                    total_vram_mb
                    - (self.current_foreign_floor_mb(device_index) or 0.0)
                    - (self._largest_active_sampling_peak_mb(device_index) or 0.0)
                )
            if headroom_mb > best_headroom_mb:
                best_headroom_mb = headroom_mb
                best_index = device_index
            room_mb = self.achievable_ceiling_mb(device_index)
            safety_fits_card = room_mb is None or room_mb >= safety_footprint_mb
            if safety_fits_card and headroom_mb > best_fitting_headroom_mb:
                best_fitting_headroom_mb = headroom_mb
                best_fitting_index = device_index
        if best_fitting_index is not None:
            return best_fitting_index
        return best_index if best_index is not None else min(permitted)

    def _safety_gpu_card(self) -> int | None:
        """Return the card safety currently occupies, or the card it would be placed on when off-GPU.

        When safety is on-GPU this is the card it is physically pinned to (from the lifecycle manager), so
        residency and fit checks reason about the real card. When safety is off-GPU it is the headroom-aware
        candidate (:meth:`_choose_safety_gpu_card`) it would land on at the next re-promotion. None on a
        host with no driven cards.
        """
        if not self._card_runtimes:
            return None
        current_card = self._process_lifecycle.safety_gpu_card_index()
        if current_card is not None and current_card in self._card_runtimes:
            return current_card
        return self._choose_safety_gpu_card()

    def _safety_residency_fixed(self) -> bool:
        """Whether safety's place on its card is fixed, so no owner may move it off to make room.

        The one predicate behind that guarantee; the lifecycle manager defines it
        (:attr:`ProcessLifecycleManager.safety_residency_fixed`) because it owns both the pinned card and the
        card plan, and every consumer here reads it rather than re-deriving the condition: the placement
        reconciler requests no owner and accrues no pressure evidence, the whole-card residency stops
        displacing safety, the arbiter state withholds both safety rungs, and the admission room charges the
        footprint as tenancy no candidate can be admitted against.

        It holds only where the worker drives more than one card. With a sibling card the memory a demotion
        would return is never the only place the work can run, so the trade is a whole safety rebuild and a
        window without an on-GPU classifier in exchange for capacity the fleet already had; with one card the
        demotion is the only way to make room at all, so single-GPU keeps the demote/restore policy unchanged.

        Read as an identity against True because a partially-mocked lifecycle manager hands back a truthy
        object for every attribute, and this one withholds the reclaim rungs the rest of the suite exercises.
        """
        return self._process_lifecycle.safety_residency_fixed is True

    def _safety_residency_fixed_on(self, device_index: int | None) -> bool:
        """Whether ``device_index`` is the card a fixed safety residency holds.

        The worker-wide key (``None``) reads as safety's card, matching every other per-card predicate here:
        a caller that names no device is asking about the one memory domain it knows of.
        """
        if not self._safety_residency_fixed():
            return False
        return device_index is None or device_index == self._process_lifecycle.safety_gpu_card_index()

    def _runtime_safety_placement_enabled(self) -> bool:
        """Whether the runtime safety-placement policy may act (safety configured on-GPU on a real device).

        The policy can only ever degrade the operator's placement (GPU to CPU), never promote it, so it is inert
        unless some driven card's effective ``safety_on_gpu`` grants the maximum permission. On a CPU-only
        install safety is always off-GPU already, so there is nothing to place.
        """
        return self._safety_on_gpu_permitted and not is_cpu_only_install()

    def _sampling_peak_jobs_for_card(self, device_index: int | None) -> list[ImageGenerateJobPopResponse]:
        """The jobs whose sampling peak a card is committed to: those running on it and those it may be given.

        Cards are independent VRAM domains, so a peak that can only ever land on a sibling card says nothing
        about this one. In-progress jobs are attributed by the card their inference process sits on, and queued
        jobs by whether the card's effective config can serve them at all (an unknown fact never excludes a
        card, so this only narrows on a genuine mismatch). The worker-wide key (``None``) and a single-GPU host
        keep the whole set, which is the same answer.
        """
        queued_jobs = self._job_tracker.jobs_pending_inference
        if device_index is None or not self._multi_gpu_routing_active:
            return [*self._job_tracker.jobs_in_progress, *queued_jobs]
        eligible_queued = [job for job in queued_jobs if device_index in self._eligible_card_indices(job)]
        return [*self._jobs_in_progress_on_card(device_index), *eligible_queued]

    def _largest_active_sampling_peak(self, device_index: int | None) -> tuple[float, str] | None:
        """The heaviest learned solo sampling peak (MB) a card is committed to, with the model that carries it.

        Each job's static sampling-peak seed is raised by any learned SAMPLE-stage watermark for its footprint
        before the maximum is taken, so callers price the heaviest activation peak from measured high-waters
        rather than a seed the hardware has already overshot. Returns None when no job on the card can be
        priced (nothing sampling there), in which case the card is committed to no peak at all.
        """
        heaviest: tuple[float, str] | None = None
        seen: set[int] = set()
        for job in self._sampling_peak_jobs_for_card(device_index):
            if id(job) in seen:
                continue
            seen.add(id(job))
            if job.model is None:
                continue
            baseline = self._model_metadata.get_baseline(job.model)
            static_peak_mb = predict_job_sampling_vram_mb(job, baseline)
            if static_peak_mb is None:
                continue
            peak_mb = self._learned_sampling_peak_mb(
                job,
                baseline,
                static_seed_mb=static_peak_mb,
                stage=FootprintStage.SAMPLE,
                device_index=self._job_card_index(job, device_index),
            )
            if heaviest is None or peak_mb > heaviest[0]:
                heaviest = (peak_mb, job.model)
        return heaviest

    def _largest_active_sampling_peak_mb(self, device_index: int | None = None) -> float | None:
        """The heaviest learned solo sampling peak (MB) a card is committed to, or None when it has none."""
        heaviest = self._largest_active_sampling_peak(device_index)
        return None if heaviest is None else heaviest[0]

    def _resident_committed_mb_for_model(self, device_index: int | None, model: str) -> float:
        """The device memory (MB) a card's inference process already holds for ``model``, contexts included.

        Priced the way the committed-VRAM ledger prices a lane: the process's measured allocator reservation
        plus the resolved context constant, so what the card has already paid for the model is not counted a
        second time when forecasting the peak it still has to absorb. Zero when no process on the card holds the
        model with a priced reservation, which leaves the caller forecasting the whole peak.
        """
        context_constant_mb = self.resolved_context_constant_mb()
        committed_mb = 0.0
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.loaded_horde_model_name != model or process_info.process_reserved_mb is None:
                continue
            committed_mb = max(committed_mb, context_constant_mb + float(process_info.process_reserved_mb))
        return committed_mb

    def _safety_placement_marginal_need_mb(self, device_index: int | None) -> float:
        """The device VRAM (MB) the card still has to find for the heaviest peak it is committed to.

        The peak a card is committed to is not new demand in full: the process that will sample it already holds
        its weights and its context, and those bytes read as used in the card's measured free, not as room the
        peak needs again. Charging the whole peak instead is what makes a modeled non-fit permanent on a small
        card, so placement forecasts the marginal step from what is resident to what the peak will reach. Zero
        when the card is committed to no peak, or when what it already holds covers it.
        """
        heaviest = self._largest_active_sampling_peak(device_index)
        if heaviest is None:
            return 0.0
        peak_mb, model = heaviest
        return max(0.0, peak_mb - self._resident_committed_mb_for_model(device_index, model))

    def _safety_placement_inputs(self, device_index: int | None) -> SafetyPlacementInputs:
        """Gather the per-card evidence both placement predicates read, as one snapshot for one cycle."""
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        return SafetyPlacementInputs(
            device_index=device_index,
            measured_free_mb=self._measured_free_vram_mb(device_index=device_index),
            marginal_need_mb=self._safety_placement_marginal_need_mb(device_index),
            noise_buffer_mb=self.card_admission_margin_mb(device_index, total_vram_mb),
            governor_state=self.governor_state(device_index),
            safety_footprint_mb=self._safety_footprint_mb(),
            reclaimable_idle_mb=idle_resident_reclaimable_mb(self._process_map.values(), device_index),
        )

    def _safety_placement_dwell_seconds(self) -> float:
        """Seconds of continuous evidence a safety demotion must have before it is worth actuating.

        A placement flip ends the safety process and brings a replacement up, so it costs the worker every
        second of that rebuild in safety unavailability, during which finished images cannot be cleared. The
        dwell is that measured cost (:meth:`ProcessLifecycleManager.safety_readiness_latency_seconds`): pressure
        that has not persisted on the order of what relieving it costs is not worth relieving this way. Counting
        control cycles instead prices the flip at a fraction of a second, which is how a respawn window comes to
        decide the next flip.
        """
        return self._process_lifecycle.safety_readiness_latency_seconds()

    def _safety_placement_restore_dwell_seconds(self) -> float:
        """Seconds of continuous forecast headroom a safety restore must have (never below the demotion dwell)."""
        return self._safety_placement_dwell_seconds() * SAFETY_PLACEMENT_RESTORE_DWELL_FACTOR

    def _note_safety_restore_hold(self, reason: str, inputs: SafetyPlacementInputs) -> None:
        """Disclose (edge-triggered) which gate keeps a paused safety process off the card this cycle.

        The gates after an admitting forecast return without a word, so a card that keeps safety on the CPU
        for a session shows nothing but the inputs line. The reason is the key: a changed gate logs at once,
        an unchanged one only on the repeat interval.
        """
        suppressed = self._diagnostics.suppressed_count("safety_restore_hold", reason)
        if suppressed is None:
            return
        logger.debug(
            f"Runtime safety placement: restore held by {reason} ({inputs.describe()})."
            f"{suppressed_suffix(suppressed)}",
        )

    def _reconcile_runtime_safety_placement(self, *, update_policy: bool = True) -> None:
        """Apply the single reconciled safety placement chosen from every resource-governance request.

        Runtime placement policy, whole-card residency, and the reclaim ladder contribute demand rather than
        cycling the process independently. This method is the sole caller of the lifecycle safety pause and
        restore actuators. A live residency is a restore veto even when another request initiated the pause,
        and the device-free governor similarly vetoes growth back onto the card. Accepted post-processing work
        defers restoration under a depth-and-age bound rather than absolutely (see
        :meth:`SafetyPlacementLedger.post_processing_defers_restore`), so a steady trickle cannot hold safety off
        the card for the whole run.

        The policy demotes only on measured pressure on safety's own card, sustained for a dwell measured in
        seconds against what the flip costs, and restores only once that card's measured free covers safety
        beside the peak it is committed to, sustained for the longer restore dwell. Every owner's restore earns
        that same forecast, so a residency or ladder pause is not handed back into the pressure that took it.
        The policy's own demotion takes safety's weights first. A dwell of pressure demotes them to host RAM in
        place where :meth:`_safety_weights_demotable` allows, and the process leaves the card only when pressure
        outlasts another dwell with the weights already demoted. The ladder orders its rungs the same way.
        Whole-card and reclaim requests do not wait for the demotion dwell. The reclaim request is one-shot and
        is consumed only after an off-GPU safety process reaches readiness. No placement flip is issued while a
        prior intentional rebuild remains unready, and no evidence accrues across that window either, so the
        rebuild cannot decide the flip that follows it.

        Args:
            update_policy: Whether to advance the placement evidence clocks. Reclaim may ask this reconciler to
                apply a freshly filed request immediately without manufacturing an extra policy observation.
        """
        # A config reload can withdraw the permission of the card safety is sitting on. Getting it off that
        # card is the same "safety must leave here" request as memory pressure, so it goes through the one
        # placement actuator; the bring-up then re-reads the permission, which is what keeps safety off until
        # a card grants it again. Checked ahead of the policy gate because withdrawing every card's
        # permission is exactly what turns that gate off.
        self._process_lifecycle.demote_safety_from_unpermitted_card()

        ledger = self._safety_placement
        if not self._runtime_safety_placement_enabled():
            ledger.reset()
            return

        safety_paused = self._process_lifecycle.is_safety_gpu_paused
        safety_backlog_depth = self._job_tracker.safety_backlog_depth
        safety_card = self._safety_gpu_card()
        pp_backlog_depth = self._job_tracker.post_processing_backlog_depth
        ledger.track_post_processing_backlog(pp_backlog_depth)

        # The headroom-aware placement choice only takes effect at a bring-up, and pushing it while safety is
        # resident would migrate the process on its next respawn for reasons unrelated to that respawn. Pushed
        # only when a spawn could actually use it (safety off-GPU, or not yet placed). Single-GPU keeps the
        # historical fixed pin (None), so its spawn path is byte-identical.
        if len(self._card_runtimes) > 1 and self._process_lifecycle.safety_gpu_card_index() is None:
            self._process_lifecycle.set_desired_safety_card(self._choose_safety_gpu_card())

        inputs = self._safety_placement_inputs(safety_card)
        ledger.log_inputs(inputs, safety_paused=safety_paused)

        if self._safety_residency_fixed():
            # Nothing here may move safety off its card, so the policy stops deciding placement and keeps only
            # the two things that still mean something: the backlog exclusion that gives the card time to
            # catch up on checks, and the promotion of weights a pre-fixed cycle left in host RAM. Evidence is
            # dropped rather than accrued, so a spell of pressure cannot arm a demotion the moment the card
            # count or the safety pin changes.
            self._reconcile_safety_backlog_exclusion(safety_card, depth=safety_backlog_depth)
            ledger.freeze_evidence()
            ledger.reclaim_pause_requested = False
            self._promote_safety_weights_if_room(safety_card, inputs=inputs, residency_veto=False)
            return
        ledger.clear_backlog_exclusion(depth=safety_backlog_depth)

        residency_veto = self._held_residency_requests_safety_off_gpu()
        # The move waits for the residency's siblings to drain as well as for the safety backlog: their jobs
        # end with safety checks that the CPU process would stretch, and the residency waits on that drain.
        residency_may_initiate = residency_veto and (
            safety_paused or (safety_backlog_depth == 0 and not self._held_residency_siblings_busy())
        )

        transition_pending = self._process_lifecycle.safety_placement_transition_pending is True
        if transition_pending:
            # An intentional rebuild is the actuation of a decision already taken. The card it is reshaping says
            # nothing about whether the next flip is warranted, so evidence is frozen and restarts from scratch
            # once the rebuild proves readiness; otherwise the respawn window itself decides the next flip.
            ledger.freeze_evidence()
        elif update_policy:
            # A backlog waiting on safety resets the pressure clock outright: evicting safety while the worker
            # is behind on safety checks stalls exactly the stage it is behind on. So does a whole-card
            # residency on safety's card: filling that card is what the residency is, it already owns safety's
            # placement while it holds the card, and a pressure-owned pause taken alongside it would outlive it.
            ledger.advance_evidence(
                inputs,
                safety_paused=safety_paused,
                pressure_counts=not residency_veto and safety_backlog_depth == 0,
            )
        placement_wants_off = not safety_paused and ledger.dwell_met(
            ledger.pressure_since,
            self._safety_placement_dwell_seconds(),
        )
        requested_owner: PauseOwner | None = None
        if residency_may_initiate:
            requested_owner = PauseOwner.WHOLE_CARD
        elif ledger.reclaim_pause_requested:
            requested_owner = PauseOwner.RECLAIM_LADDER
        elif placement_wants_off:
            requested_owner = PauseOwner.RUNTIME_SAFETY_PLACEMENT

        if transition_pending:
            return

        if safety_paused:
            # The demotion lived in the process that was just ended; its replacement starts resident.
            ledger.weights_demoted = False
            if ledger.reclaim_pause_requested:
                # The off-GPU child reached readiness, so the ladder's one-shot request has materialised. Other
                # live requests still keep it off; absent one, restoration is reconsidered on the next cycle.
                ledger.reclaim_pause_requested = False
                return
            if requested_owner is not None or residency_veto:
                self._note_safety_restore_hold(
                    "another active request requires the card" if requested_owner is not None else "a residency veto",
                    inputs,
                )
                return
            pause_owner = self._process_lifecycle.safety_pause_owner
            if pause_owner is None:
                return
            shallow_backlog = 0 < safety_backlog_depth <= SAFETY_BACKLOG_PRIORITY_DEPTH
            if shallow_backlog and pause_owner is not PauseOwner.RECLAIM_LADDER:
                # Placement inertia: the off-GPU process is left to drain a shallow backlog rather than paying a
                # rebuild for it. A ladder pause is exempt because it was taken for a head, not for the backlog,
                # and a CPU check takes many times its GPU time, so a backlog of one or two is the steady state
                # of that placement and would hold the restore off for as long as images keep arriving.
                self._note_safety_restore_hold("a shallow safety backlog drains on the CPU", inputs)
                return
            if ledger.post_processing_defers_restore(pp_backlog_depth):
                self._note_safety_restore_hold("the post-processing backlog", inputs)
                return
            if self.is_vram_growth_held(safety_card):
                self._note_safety_restore_hold("the VRAM growth hold", inputs)
                return
            if pause_owner in MEMORY_PRESSURE_PAUSE_OWNERS and not ledger.dwell_met(
                ledger.headroom_since,
                self._safety_placement_restore_dwell_seconds(),
            ):
                headroom_held = (
                    "no headroom yet"
                    if ledger.headroom_since is None
                    else f"{self._clock() - ledger.headroom_since:.0f}s so far"
                )
                self._note_safety_restore_hold(
                    f"the restore dwell ({self._safety_placement_restore_dwell_seconds():.0f}s of forecast "
                    f"headroom; {headroom_held})",
                    inputs,
                )
                # A pause taken because the card was short of memory is part of why the instantaneous gates
                # now pass: the memory it returned is the memory they are reading. Restoring on that alone
                # hands the card straight back into the pressure that evicted safety, and each round trip ends
                # the safety process twice. The forecast headroom clock is the evidence that the room is durable
                # and covers the peak the card is committed to. A whole-card residency's pause is not in this
                # set: it ends when its own model drains, and holding its restore to a memory forecast would
                # leave a card that hosts one heavy resident without an on-GPU safety process for the session.
                return
            if not self._arbiter_admits_safety_gpu_load(safety_card):
                # The forecast counts idle retained residents as room the card can produce, and it has held for
                # the dwell, but the arbiter prices the load against measured free alone and nothing else asks
                # the residents to leave once the queue is empty. Without this, a card that retains between
                # jobs keeps safety on the CPU for the rest of the session. One eviction per cycle, coldest
                # first, never a model a queued or running job needs; the next cycle re-asks the arbiter.
                victim = self.reclaim_coldest_idle_resident(device_index=safety_card)
                if victim is not None:
                    logger.info(
                        f"Runtime safety placement: unloaded idle resident model {victim} from card {safety_card} "
                        "(its RAM copy is kept) so the safety process can return to the GPU "
                        f"({inputs.describe()})."
                    )
                else:
                    self._note_safety_restore_hold(
                        "the arbiter withholds the load and no idle resident is evictable", inputs
                    )
                return
            headroom_since = ledger.headroom_since or self._clock()
            if not self._process_lifecycle.restore_safety_on_gpu(owner=pause_owner):
                return
            ledger.headroom_since = None
            if pause_owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT:
                ledger.promotions += 1
                logger.info(
                    f"Runtime safety placement: restoring safety to card {safety_card} after "
                    f"{self._clock() - headroom_since:.0f}s of measured free at or above the "
                    f"{inputs.restore_requirement_mb():.0f}MB it needs to survive the peak that card is "
                    f"committed to ({inputs.describe()}).",
                )
            return

        if requested_owner is None:
            self._promote_safety_weights_if_room(safety_card, inputs=inputs, residency_veto=residency_veto)
            return
        pressure_since = ledger.pressure_since or self._clock()
        # Demotable weights are by definition not yet demoted, so the dwell after this one reaches the move.
        # A demotion the child never received falls through to the move rather than retrying it every cycle.
        weights_first = requested_owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT and self._safety_weights_demotable(
            safety_card
        )
        if weights_first and self.demote_safety_weights(safety_card):
            ledger.pressure_since = None
            ledger.weight_demotions += 1
            logger.info(
                f"Runtime safety placement: demoting safety's weights to host RAM on card {safety_card} after "
                f"{self._clock() - pressure_since:.0f}s of sustained memory pressure there "
                f"({inputs.describe()}). The process and its context stay on the card. Moving it off would cost "
                f"about {self._safety_placement_dwell_seconds():.0f}s of safety unavailability and happens only if "
                "the pressure outlasts another dwell.",
            )
            return
        if not self._process_lifecycle.pause_safety_on_gpu(owner=requested_owner):
            return
        ledger.pressure_since = None
        if requested_owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT:
            ledger.demotions += 1
            logger.info(
                f"Runtime safety placement: moving safety off card {safety_card} after "
                f"{self._clock() - pressure_since:.0f}s of sustained memory pressure there "
                f"({inputs.describe()}). Restoring it costs about "
                f"{self._safety_placement_dwell_seconds():.0f}s of safety unavailability, which is the dwell "
                f"this pressure had to outlast.",
            )

    def _promote_safety_weights_if_room(
        self,
        device_index: int | None,
        *,
        inputs: SafetyPlacementInputs,
        residency_veto: bool,
    ) -> None:
        """Promote demoted safety weights back onto the device on a cycle the card measurably has room for them.

        Room is the arbiter admitting safety's load now on a card that is not pressured this cycle. No headroom
        dwell is read: that clock runs only while the process is off the card, and a flip that keeps the process
        and its context costs too little to earn a forecast. The demotion dwell bounds the flip rate instead,
        since promoted weights are demoted again only after sustained pressure.

        Args:
            device_index: The card safety occupies.
            inputs: This cycle's placement evidence for that card.
            residency_veto: Whether a held whole-card residency keeps safety's footprint off the card.
        """
        if not self._safety_placement.weights_demoted or residency_veto:
            return
        if self._process_lifecycle.is_safety_gpu_paused:
            # A rebuilt safety process starts resident; the demotion died with the old one.
            self._safety_placement.weights_demoted = False
            return
        if (
            inputs.is_pressured()
            or self.is_vram_growth_held(device_index)
            or not self._arbiter_admits_safety_gpu_load(device_index)
        ):
            return
        safety_process = self._process_map.get_safety_process()
        if safety_process is None:
            self._safety_placement.weights_demoted = False
            return
        if safety_process.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.PROMOTE_SAFETY_WEIGHTS)):
            self._safety_placement.weights_demoted = False
            logger.info("Card recovered; promoting the safety process's weights back onto the device.")

    def _reconcile_safety_backlog_exclusion(self, device_index: int | None, *, depth: int) -> None:
        """Hold new dispatches off safety's card while its check backlog is deep, releasing once it drains.

        The relief valve a fixed residency needs. With safety unable to leave the card, a backlog of pending
        checks has no placement remedy at all, so the pressure is taken off the only other way: the card stops
        being offered new inference work until it has caught up. Jobs already running there finish, and every
        sibling card keeps taking work throughout, so the worker slows on one card rather than stopping.

        Armed above :data:`SAFETY_BACKLOG_PRIORITY_DEPTH` and released only at a drained backlog, because a
        depth that dips for a cycle is the lane breathing rather than the lane recovering; releasing on the
        dip re-fills the card and arms the exclusion again next cycle.
        """
        if depth > SAFETY_BACKLOG_PRIORITY_DEPTH:
            self._safety_placement.arm_backlog_exclusion(device_index, depth=depth)
        elif depth == 0:
            self._safety_placement.clear_backlog_exclusion(depth=depth)

    # ---- end runtime safety placement ------------------------------------------------------------------

    # ---- whole-card exclusive residency -----------------------------------------------------------------
    # Reserving the device for a model whose weights plus activations would stream if it shared the card. The
    # per-card state and its pure queries live in ``scheduling/governance/whole_card.py``; what remains here
    # needs the scheduler's collaborators (forecast, lifecycle, tracker) or actuates.

    def _whole_card_residency_enabled(self) -> bool:
        """Whether preventative whole-card exclusive residency is on (config, tolerant of mocked config).

        The identity test against True is deliberate: a config surface that has not resolved the flag hands
        back None, and a None here would otherwise silently read as "operator turned it off". That case is
        disclosed once, because a worker that quietly forgoes whole-card residency streams heavy models
        instead of failing visibly, which is very hard to attribute after the fact.
        """
        enabled = self._runtime_config.bridge_data.whole_card_exclusive_residency
        if enabled is None and not self._whole_card_flag_unresolved_disclosed:
            self._whole_card_flag_unresolved_disclosed = True
            logger.warning(
                "Whole-card exclusive residency is disabled because its config flag never resolved to a "
                "value. Heavy models will load co-resident with sibling contexts and may stream their "
                "weights. Set `whole_card_exclusive_residency` explicitly to choose the behaviour.",
            )
        return enabled is True

    def _whole_card_safety_off_gpu_enabled(self) -> bool:
        """Whether a whole-card job should move the safety process off-GPU (config + safety actually on-GPU)."""
        return self._runtime_config.bridge_data.whole_card_residency_safety_off_gpu and self._safety_on_gpu_permitted

    def _whole_card_cooldown_seconds(self) -> float:
        """Operator-configured seconds to hold a whole-card residency after its last job drains."""
        return float(self._runtime_config.bridge_data.whole_card_residency_cooldown_seconds)

    def _whole_card_max_hold_seconds(self) -> float:
        """Longest one whole-card residency may own the card and the offer, from operator configuration.

        Coerced defensively because a partially-mocked configuration would otherwise put a non-numeric value
        into a comparison on the pop path; a value that is not a number reads as the feature being off.
        """
        configured = self._runtime_config.bridge_data.whole_card_residency_max_hold_seconds
        if isinstance(configured, bool) or not isinstance(configured, (int, float)):
            return 0.0
        return float(configured)

    def _whole_card_pinned(
        self,
        model_name: str | None,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        device_index: int | None,
    ) -> bool:
        """Whether the operator pinned ``model_name`` (by name or by its baseline id) as whole-card on this card."""
        return pricing.pinned_by(pricing.whole_card_pins(self._card_bridge_data(device_index)), model_name, baseline)

    def _whole_card_warranted(self, forecast: StreamForecast) -> bool:
        """Whether a teardown demand is trustworthy enough to reserve the card.

        Reserving the card stops siblings, moves safety off-GPU and holds the device through a cooldown, so it
        must not fire on a measurement artifact. A card-demanding model warrants it outright; otherwise the
        per-context cost must have been measured, since the unmeasured fallback charges the one-time CUDA runtime
        against every context and can manufacture a demand for a model that co-resides with room to spare.
        """
        return pricing.whole_card_warranted(forecast, marginal_overhead_mb=self._marginal_process_overhead_mb())

    def _residency_should_pause_safety(self, device_index: int | None) -> bool:
        """Whether a whole-card residency on this card should also move the single safety process off-GPU.

        Requires safety configured-and-on-GPU (:meth:`_whole_card_safety_off_gpu_enabled`) and that this is
        the card the one safety process is pinned to (:meth:`_safety_gpu_card`, headroom-chosen, not a fixed
        index). A residency on a non-safety card never disturbs safety. The worker-wide key (``None``,
        single-GPU) always qualifies.

        A fixed safety residency (:meth:`_safety_residency_fixed`) outranks the operator's flag: the residency
        takes the card it can get, and a whole-card model that cannot fit beside safety's fixed charge is
        seated on a sibling card instead of evicting the classifier.

        With the flag off, safety stays on the card unless the held residency's model cannot fit beside it
        (:meth:`_residency_cannot_fit_beside_safety`). That residency would otherwise park its head until the
        runtime safety placement moves safety after its sustained-pressure dwell, idling the card for the
        dwell and then losing the GPU safety process all the same.
        """
        if not self._safety_on_gpu_permitted or self._safety_residency_fixed_on(device_index):
            return False
        if not self._whole_card_safety_off_gpu_enabled() and not self._residency_cannot_fit_beside_safety(
            device_index,
        ):
            return False
        if device_index is None or not self._card_runtimes:
            return True
        return device_index == self._safety_gpu_card()

    def _residency_cannot_fit_beside_safety(self, device_index: int | None) -> bool:
        """Whether the residency held on this card is for a job that cannot fit beside safety's context.

        The residency's jobs are priced at the need clearance admits them at (:meth:`_residency_head_need_mb`),
        and the heaviest of them must fit the emptied card's room with safety's footprint still on it, or the
        live reading net of the noise buffer. A residency is granted on its weights alone, since a model whose
        weights fit the card can run there. Clearance holds a job whose need does not fit, so a test on the
        weights kept safety on the card while clearance held the job for the room safety took. With no queued
        job for the model, or an unsized card, the forecast's weight fit decides. The answer is latched for the
        residency, since once safety leaves the live reading would say the job fits and bring safety straight
        back. False with no residency or no forecast, so the operator's keep-safety-on-GPU choice stands wherever
        the job fits.

        The weight fit is checked before any partial seat. The teardown completes only when the whole weights and
        the reserve fit (:meth:`_whole_card_teardown_exhausted`), so a seat that fits beside safety does not let
        the head load while safety stays on the card.
        """
        state = self._whole_card_ledger.state_for(device_index)
        if state.model is None or state.forecast is None:
            self._residencies_displacing_safety.discard(device_index)
            return False
        if device_index in self._residencies_displacing_safety:
            return True
        weights_fit_beside_safety = state.forecast.fits_alone_beside(
            self._safety_footprint_mb(),
        ) or self._whole_card_weights_fit_live(state.forecast, device_index=device_index, model=state.model)
        if weights_fit_beside_safety:
            room_mb = state.forecast.sole_residency_room_mb(self._safety_footprint_mb())
            need_mb = (
                None
                if room_mb is None
                else self._residency_head_need_mb(state.model, room_mb=room_mb, device_index=device_index)
            )
            if room_mb is None or need_mb is None or need_mb <= room_mb:
                return False
            if self._residency_need_fits_live(state, need_mb, device_index=device_index):
                return False
        self._residencies_displacing_safety.add(device_index)
        return True

    def _residency_head_need_mb(self, model: str, *, room_mb: float, device_index: int | None) -> float | None:
        """The need (MB) clearance admits the heaviest queued or running job of ``model`` at, or None with none.

        A job is priced at its sampling need (:meth:`_sampling_peak_mb`). One whose need exceeds ``room_mb`` but
        that clearance would seat partially (:func:`pricing.partial_seat_mb`, at the largest weight share a seat
        asks) is priced at its seat, since clearance admits it there beside safety.
        """
        snapshot: SchedulingSnapshot | None = None
        needs: list[float] = []
        for job in (*self._job_tracker.jobs_pending_inference, *self._job_tracker.jobs_in_progress):
            if job.model != model:
                continue
            need_mb = self._sampling_peak_mb(job, device_index=device_index)
            if need_mb is None:
                continue
            if need_mb > room_mb:
                snapshot = snapshot if snapshot is not None else self.snapshot()
                baseline = self._model_metadata.get_baseline(model)
                seat_mb = pricing.partial_seat_mb(
                    snapshot,
                    job,
                    str(baseline) if baseline is not None else None,
                    device_index=device_index,
                    weight_fraction=pricing.PARTIAL_SEAT_FALLBACK_WEIGHT_FRACTION,
                )
                if seat_mb is not None and seat_mb <= room_mb:
                    need_mb = seat_mb
            needs.append(need_mb)
        return max(needs) if needs else None

    def _residency_need_fits_live(
        self, state: WholeCardResidency, need_mb: float, *, device_index: int | None
    ) -> bool:
        """Whether the live reading, net of the noise buffer, already holds the job with safety on the card.

        Weights the model already has on the card are inside the reading, so they are netted out of the need.
        """
        assert state.model is not None and state.forecast is not None
        free_now = self._measured_free_vram_mb(device_index=device_index)
        if free_now is None:
            return False
        held_mb = 0.0
        if self._whole_card_model_weights_resident(state.model, device_index=device_index):
            held_mb = state.forecast.weights_mb or 0.0
        return free_now - state.forecast.admission_noise_mb >= need_mb - held_mb

    def _safety_clear_of_residency_card(self, device_index: int | None) -> bool:
        """Whether safety satisfies this residency's card-local teardown leg.

        A residency that does not displace safety is clear by definition. When it does, a globally paused
        safety process is clear, but so is a live safety process now pinned to another card. Reading only the
        global pause flag would strand a residency after headroom-aware placement moved safety elsewhere.
        """
        if not self._residency_should_pause_safety(device_index):
            return True
        if self._process_lifecycle.is_safety_gpu_paused:
            return True
        safety_card = self._safety_gpu_card()
        return device_index is not None and safety_card != device_index

    def _held_residency_requests_safety_off_gpu(self) -> bool:
        """Return whether any live residency requires safety to remain off its card."""
        return any(
            self._residency_should_pause_safety(device_index)
            for device_index, _ in self._whole_card_ledger.teardown_held()
        )

    def _held_residency_siblings_busy(self) -> bool:
        """Whether a held residency still has a sibling inference process on its card with work in hand.

        The residency cannot claim the card until those siblings drain, and their jobs end with a safety
        check. Moving safety to the CPU before they drain makes each of those checks take tens of seconds
        in place of a fraction of one, which lengthens the very drain the residency is waiting on. The
        residency's own holder and its pre-stage target are not siblings: they are busy loading the model
        the residency is for. A sibling that holds only a completed preload has no work in hand either. The
        preload predicts a dispatch the held residency withholds, so no safety check of its can come before the
        residency ends, and waiting on it would keep safety on the card for nothing.
        """
        for device_index, state in self._whole_card_ledger.teardown_held():
            if state.model is None or not self._residency_should_pause_safety(device_index):
                continue
            for process in self._process_map.values():
                if process.process_type is not HordeProcessType.INFERENCE:
                    continue
                if device_index is not None and process.device_index != device_index:
                    continue
                if process.loaded_horde_model_name == state.model or process.process_id == state.prestage_process_id:
                    continue
                if process.is_process_busy() and not process.holds_only_a_preload():
                    return True
        return False

    def _residency_should_pause_post_process(self, device_index: int | None) -> bool:
        """Whether a whole-card residency on this card should also stop the dedicated post-processing lane.

        Requires the lane to be enabled and to sit on the residency's card: its permanent CUDA context (and any
        warm upscaler models) is real device-wide VRAM that a sibling teardown cannot reclaim, so on a card too
        tight to host a whole-card model beside it (Flux on 16GB) the lane must vacate the card exactly as safety
        does. A residency on a card the lane does not occupy leaves it untouched. The worker-wide key (``None``,
        single-GPU) always qualifies: the lane shares the one card.
        """
        if not self._process_lifecycle.post_process_lane_enabled():
            return False
        if device_index is None or not self._card_runtimes:
            return True
        return device_index == self._process_lifecycle.post_process_lane_card_index()

    def _residency_should_pause_vae_lane(self, device_index: int | None) -> bool:
        """Whether a whole-card residency on this card should also stop the dedicated VAE lane.

        Mirrors :meth:`_residency_should_pause_post_process`: the lane's permanent CUDA context is real
        device-wide VRAM a sibling teardown cannot reclaim, so on a card too tight to host a whole-card model
        beside it the lane must vacate the card exactly as safety and the post-processing lane do. Requires
        the lane to be enabled and to sit on the residency's card; the worker-wide key (``None``, single-GPU)
        always qualifies.
        """
        if not self._process_lifecycle.vae_lane_enabled():
            return False
        if device_index is None or not self._card_runtimes:
            return True
        return device_index == self._process_lifecycle.vae_lane_card_index()

    def _residency_should_pause_component_lane(self, device_index: int | None) -> bool:
        """Whether a whole-card residency on this card should also stop the dedicated component lane.

        Mirrors :meth:`_residency_should_pause_vae_lane`: the component lane's permanent CUDA context and its
        resident text encoders are real device-wide VRAM a sibling teardown cannot reclaim, so on a card too
        tight to host a whole-card model beside it the lane must vacate the card exactly as safety, the
        post-processing lane, and the VAE lane do. Requires the lane to be enabled and to sit on the
        residency's card; the worker-wide key (``None``, single-GPU) always qualifies.
        """
        if not self._process_lifecycle.component_lane_enabled():
            return False
        if device_index is None or not self._card_runtimes:
            return True
        return device_index == self._process_lifecycle.component_lane_card_index()

    def _post_process_context_fits_with_residency(
        self,
        forecast: StreamForecast,
        *,
        device_index: int | None,
    ) -> bool:
        """Whether the residency model can load with the post-processing lane's bare context alive."""
        if not self._residency_should_pause_post_process(device_index):
            return True
        return post_process_context_fits(forecast, self._whole_card_ledger.target_process_count(forecast))

    def _pause_post_process_for_residency_if_idle(
        self,
        device_index: int | None,
        *,
        forecast: StreamForecast,
    ) -> bool:
        """Reclaim the post-processing lane for residency without stranding supported PP work.

        A lane context that cannot coexist with the whole-card model is paused under the residency's own
        owner, which is what brings it back at release; the offer follows the paused lane on its own, so no
        post-processing work is accepted while the card is held. The pause is per residency, since the
        conflict is with this model, and the worker's other models keep their post-processing once it drains.
        """
        if not self._residency_should_pause_post_process(device_index):
            return False
        if self._post_process_context_fits_with_residency(forecast, device_index=device_index):
            return self.unload_post_process_models_from_vram(device_index=device_index)
        if self._process_lifecycle.is_post_process_gpu_paused or self._job_tracker.post_processing_backlog_depth > 0:
            return False
        return self._process_lifecycle.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD)

    def _pause_vae_lane_for_residency_if_drained(self, device_index: int | None) -> bool:
        """Stop the VAE lane off the residency's card once no disaggregated job still needs it.

        The establishment pass withholds this pause while any job dispatched before the residency is still
        sampling or awaiting its decode, so the lane can still be on the card once the residency is held.
        Retried every convergence cycle for the same reason the sibling scale-down is: the room the residency
        wants is only actually freed when the lane's context goes. Idempotent once the lane is paused under
        this owner, and it never takes over another owner's pause.

        Args:
            device_index: Card holding the residency; None is the single-GPU / worker-wide case.

        Returns:
            True when this call initiated the pause.
        """
        if not self._residency_should_pause_vae_lane(device_index):
            return False
        if self._process_lifecycle.vae_lane_pause_owner is PauseOwner.WHOLE_CARD:
            return False
        if self._vae_lane_pause_deferred_for_decode(requester=VaeLanePauseRequester.WHOLE_CARD_RESIDENCY):
            return False
        return self._process_lifecycle.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD)

    def _decide_whole_card_demand(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        forecast: StreamForecast,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        is_head_blocker: bool,
        target_device_index: int | None,
    ) -> _WholeCardDemandOutcome:
        """Decide whether the head should claim the whole card, driving the residency side effects.

        The forecast judges whether loading this model beside the resident siblings would drive the device into
        weight streaming; when it would, and the model fits with the card to itself, it is given sole residency
        before it loads. Only the head may claim the card. A disaggregation-class job never does, since its
        sampler co-resides by design and the teardown would stop the lanes it runs on. See
        :class:`_WholeCardDemandOutcome` for how each result maps to the admission verdict.
        """
        # A disaggregation-class job never demands exclusive device residency: it runs as a UNet-only sampler
        # whose sampler-only footprint co-resides with the encode lane and other samplers by design. Coupled
        # with sampler-only charging in the forecast, this breaks the loop where a whole-card window (which
        # pauses the lane) would otherwise flip the job to its monolithic footprint and re-demand the card,
        # starving the encode lane. Decided on class-eligibility, not liveness, so the contract holds even
        # while the lane is transiently paused.
        if self._is_disaggregation_class_eligible(job):
            return _WholeCardDemandOutcome.FALL_THROUGH
        # A model needs the teardown path either because it is weight-dominant (needs sole residency) or
        # because the live sibling process contexts have squeezed its bounded weights off the card though it
        # co-resides once the process count is reduced. Both are served by the same machinery: establish
        # residency, stop idle siblings down to max_resident_processes, and admit once the weights fit.
        live_inference_processes = self._process_map.num_loaded_inference_processes(
            device_index=target_device_index,
        )
        whole_card_demanded = self._whole_card_ledger.residency_demanded(
            forecast,
            enabled=self._whole_card_residency_enabled(),
            is_head_blocker=is_head_blocker,
            live_inference_process_count=live_inference_processes,
        )
        if not whole_card_demanded:
            # Only the head could have claimed the card, so only the head's refusal is worth naming: a
            # deeper-queue job reads the same forecast every tick and never had a claim to lose.
            if is_head_blocker and forecast.needs_process_count_reduction:
                self._log_whole_card_reduction_suppressed(
                    job,
                    forecast,
                    live_inference_processes=live_inference_processes,
                )
            return _WholeCardDemandOutcome.FALL_THROUGH
        if not self._whole_card_warranted(forecast):
            # The teardown demand is not trustworthy (a card-light model on a host with no measured
            # per-context cost): decline the reservation and fall through to ordinary eviction rather than
            # reserving the device on an over-counted-context phantom.
            self._log_whole_card_declined(job, forecast)
            return _WholeCardDemandOutcome.FALL_THROUGH
        if self._dispatch_hold_has_no_remedy(job):
            # A residency cannot seat a head held by the dispatch gate with no remedy, so none is granted.
            return _WholeCardDemandOutcome.FALL_THROUGH

        held = self._whole_card_ledger.get(target_device_index)
        governor_hold = self._whole_card_governor_defers(
            job,
            device_index=target_device_index,
            establishing_anew=held is None or held.model is None,
        )
        if governor_hold is not None:
            # The rate limiter brakes how fast this card may be rotated; it never says the head cannot be served.
            # The head waits for the card (it re-asks every cycle until the window lets it through) and is never
            # admitted co-resident, since the forecast has already said its weights stream beside the siblings.
            # The card is not parked meanwhile, since the preload pass goes on to the jobs behind the head.
            self._last_budget_defer_reason = governor_hold.reason
            return _WholeCardDemandOutcome.DEFER_GOVERNOR

        first_time = not self._job_tracker.is_admitted_exclusive(job)
        self._job_tracker.mark_admitted_exclusive(job, device_index=target_device_index)
        if self._should_prestage_whole_card_head(
            job,
            available_process,
            device_index=target_device_index,
        ):
            # A live job still holds the device, but the heavy head's weights can begin loading into a spare
            # process's RAM right now: preload_model is a RAM-only load (weights move to VRAM at sampling
            # time), so it does not contend with the in-flight job's VRAM. Record the residency; the caller sends
            # the preload once the RAM admission admits it. _converge_whole_card_residency then collapses the live
            # process count to sole VRAM residency before the staged model samples. The heavy disk->RAM load
            # overlaps the in-flight job instead of waiting for the device to drain first.
            self._begin_whole_card_residency(
                job,
                forecast,
                announce=first_time,
                device_index=target_device_index,
                target_process=available_process,
            )
            return _WholeCardDemandOutcome.PRESTAGE

        # Claim the device: stop idle siblings to the model's max-resident count and, on the very edge, move
        # safety off-GPU too. Announces (once) why, for the operator. Held through the cooldown so a burst of
        # heavy jobs reuses one residency instead of churning per job.
        self._establish_whole_card_residency(
            job,
            forecast,
            announce=first_time,
            device_index=target_device_index,
            target_process=available_process,
        )
        # Evict the idle resident models on the *other* processes (sparing the slot that will load this
        # model, and never a live in-progress model) so their VRAM returns to the driver. A live sibling is
        # left to drain; the preload simply waits until the device is clear.
        self.unload_models_from_vram(
            available_process,
            under_pressure=True,
            for_head_of_queue=True,
            device_index=target_device_index,
        )
        if not self._whole_card_teardown_exhausted(forecast, device_index=target_device_index):
            # Still tearing down idle siblings, cycling safety off-GPU, or waiting for their freed VRAM to
            # drain: defer and let a later tick re-evaluate against the reduced topology.
            return _WholeCardDemandOutcome.DEFER
        # Teardown is structurally exhausted (already at the target process count, safety settled). The card is
        # now cleared to sole residency, so the head's weights are priced against a drained card: fall through
        # to the measured arbiter evaluation, which admits when the weights fit the cleared card (the
        # activation peak is the sampling gate's concern, not preload admission) and denies when even the
        # cleared card cannot hold them (an unserviceable model the offering seam should have excluded).
        return _WholeCardDemandOutcome.FALL_THROUGH

    def _should_prestage_whole_card_head(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        *,
        device_index: int | None = None,
    ) -> bool:
        """Whether a whole-card head should preload into a spare's RAM while a live job still holds the device.

        A preload is RAM-only, so the multi-GB disk read overlaps the in-flight job instead of starting after the
        drain. Worthwhile only when a live job holds the card, the head is not already resident or loading, and an
        idle spare exists. Host RAM is not judged here: the RAM preload admission the pre-stage passes before it is
        sent is the one RAM test, and its deferral leaves the residency recorded for the head to re-ask.
        """
        if device_index is None:
            live_jobs_on_device = len(self._job_tracker.jobs_in_progress)
        else:
            live_jobs_on_device = len(self._jobs_in_progress_on_card(device_index))
        if live_jobs_on_device == 0:
            return False
        if self._is_model_forecast_to_load(job.model):
            return False
        return not available_process.is_process_busy()

    def _begin_whole_card_residency(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast,
        *,
        announce: bool,
        device_index: int | None = None,
        target_process: HordeProcessInfo | None = None,
    ) -> None:
        """Record a residency for a head pre-staging into RAM, without claiming the card yet.

        The same bookkeeping as an establishment (cooldown, restore, wedge grace) minus the teardown, which
        :meth:`_converge_whole_card_residency` performs once the head is staged and the device frees. The spare
        the pre-stage loads into is remembered so the convergence shrink can spare a slot that does not yet
        include the model name.
        """
        self._end_run_superseded_by(device_index, superseding_model=job.model)
        self._whole_card_ledger.record_grant(
            device_index,
            model=job.model,
            forecast=forecast,
            cooldown_until=self._clock() + self._whole_card_cooldown_seconds(),
            now=self._clock(),
            establish_grace_seconds=WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
            # The demand path grants only for rung 2 or the operator's pin, which overrides to rung 2.
            rung=DominanceRung.CANNOT_CO_RESIDE,
        )
        if target_process is not None:
            self._whole_card_ledger.state_for(device_index).prestage_process_id = target_process.process_id
        if announce:
            logger.opt(colors=True).info(
                "<fg #f0beff>Pre-staging whole-card head {} into a spare process's RAM while the "
                f"in-flight job finishes; the device will be reserved for it (idle siblings stopped"
                f"{' and safety moved off-GPU' if self._residency_should_pause_safety(device_index) else ''}) "
                f"once it frees, so its weights are loaded before it samples instead of after. "
                "{}</>",
                job.model,
                self._process_map.residency_snapshot(),
            )

    def _establish_whole_card_residency(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast,
        *,
        announce: bool,
        target_override: int | None = None,
        device_index: int | None = None,
        target_process: HordeProcessInfo | None = None,
    ) -> None:
        """Claim the device for a whole-card model: stop idle siblings and move safety and the lanes off the card.

        Sibling CUDA contexts are only reclaimed by the process exiting, so the live inference count is reduced
        to the largest that still leaves room for the weights plus the activation reserve. Only idle siblings are
        stopped. ``target_override`` sizes the depth from a rejected admission peak instead of the forecast.
        ``target_process`` is the slot this head will load on and is spared from the shrink, since a head not
        yet staged anywhere carries no model name for the protected-model rule to match.

        The head re-asks every cycle while it is parked, so a re-ask for the residency the card already holds
        only extends the cooldown. ``announce`` marks a job's first ask; a later ask from the same head leaves
        the pop claim's empty-pop run alone. Once the teardown is structurally complete a re-ask returns there.
        Before that the shrink and the lane pauses are retried (each is a no-op once taken), since a sibling or
        lane that was busy at the establishment may have drained since, and the reservation line is written
        only when this call established the residency or actually stopped something.
        """
        self._end_run_superseded_by(device_index, superseding_model=job.model)
        grant_kind = self._whole_card_ledger.record_grant(
            device_index,
            model=job.model,
            forecast=forecast,
            cooldown_until=self._clock() + self._whole_card_cooldown_seconds(),
            now=self._clock(),
            establish_grace_seconds=WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
            new_demand=announce,
            rung=DominanceRung.CANNOT_CO_RESIDE,
        )
        if target_override is not None:
            self._whole_card_ledger.tighten_target(device_index, target_override)
        established = grant_kind is WholeCardGrantKind.ESTABLISH
        teardown_settled = self._whole_card_ledger.state_for(device_index).structural_complete_at != 0.0
        if not established and teardown_settled and target_override is None:
            return

        # ``target_override`` lets a caller size the depth from the admission verdict's rejected peak rather
        # than the forecast's lighter resident-weight estimate, for the activation-peak context over-commit the
        # weight-based gates leave co-resident. A forecast that cannot size the card yields no target: the
        # scale-down is skipped and the live count stands, the same absent-target contract the converge path
        # and the ledger's target_process_count follow.
        target = target_override if target_override is not None else forecast.max_resident_processes()
        current = self._process_map.num_loaded_inference_processes(device_index=device_index)
        after = current
        if target is not None and target < current:
            after = self._scale_sparing(
                target,
                device_index=device_index,
                protected_model=job.model,
                spared_process_id=target_process.process_id if target_process is not None else None,
            )

        # The note says a move is being asked for; a safety process another owner already holds off the card
        # (the reclaim ladder's rung, most often) has nothing left to move, so the line must not claim it.
        safety_pause_requested = (
            self._residency_should_pause_safety(device_index)
            and self._job_tracker.safety_backlog_depth == 0
            and not self._held_residency_siblings_busy()
            and not self._process_lifecycle.is_safety_gpu_paused
        )
        post_process_paused = self._pause_post_process_for_residency_if_idle(
            device_index,
            forecast=forecast,
        )
        # The disaggregated pipeline's VAE lane holds an equivalent bare CUDA context; stop it off-GPU on the
        # residency's card so the heavy model's weights are not tipped into host-RAM streaming by it. New
        # disagg dispatch is suppressed while a residency is active, but a job dispatched before it is still
        # sampling or decoding, and the residency cannot claim the card until that job drains anyway; pausing
        # under it buys nothing and discards the sample the lane's short decode hold cannot outlast. The pause
        # is retried each cycle by _converge_whole_card_residency once that work drains. A no-op unless
        # disaggregation is enabled and the lane sits on this card.
        vae_lane_paused = False
        if self._residency_should_pause_vae_lane(device_index) and not self._vae_lane_pause_deferred_for_decode(
            requester=VaeLanePauseRequester.WHOLE_CARD_RESIDENCY,
        ):
            vae_lane_paused = self._process_lifecycle.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD)
        # The disaggregated pipeline's component (text-encode) lane holds an equivalent bare CUDA context plus
        # resident encoders; stop it off-GPU on the residency's card for the same reason as the VAE lane.
        # Stopping it also drops the lane out of the disaggregation liveness predicate, so new jobs route
        # monolithic while the residency holds. A no-op unless disaggregation is enabled and the lane sits here.
        component_lane_paused = False
        if self._residency_should_pause_component_lane(device_index):
            component_lane_paused = self._process_lifecycle.pause_component_off_gpu(owner=PauseOwner.WHOLE_CARD)

        # Moving safety off the card is a policy that holds on every tick of the residency, so it only adds a note.
        if established or after < current or post_process_paused or vae_lane_paused or component_lane_paused:
            safety_note = " and requesting safety off-GPU" if safety_pause_requested else ""
            total_mb = forecast.total_vram_mb
            card_phrase = f"the whole ~{total_mb / 1024:.0f}GB card" if total_mb else "nearly the whole card"
            logger.opt(colors=True).warning(
                "<fg #f0beff>Whole-card residency: reserving the device for {} "
                f"(inference processes {current} -> {after} of {self._max_inference_processes}, target "
                f"{target}){safety_note}. Its weights + activations need {card_phrase}; co-resident "
                f"siblings/safety would force the driver to stream activations to host RAM and run several "
                "times slower. {}</>",
                job.model,
                self._process_map.residency_snapshot(),
            )

    def _grant_dominant_runs_at_first_step(self) -> None:
        """Grant or extend a rung-1 run (:meth:`_note_dominant_run`) for each job that has reached its first step.

        The run's claim narrows the offer, so it engages once the model is loaded and sampling. Engaged at the
        dispatch commit, it narrows intake for the whole load, and a load that never lands leaves the worker asking
        for a model it is not serving. A lane reports ``INFERENCE_STARTING`` at its first step whether or not the
        sampling lease cleared it, so this one reading covers both paths. Each job is counted once.
        """
        sampling: dict[int, str] = {}
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if process_info.last_process_state is not HordeProcessState.INFERENCE_STARTING:
                continue
            job = process_info.current_inference_job()
            if job is None or job.model is None:
                continue
            job_id = str(job.id_)
            sampling[process_info.process_id] = job_id
            if self._dominant_run_sampled_job.get(process_info.process_id) != job_id:
                self._note_dominant_run(job.model, process_info)
        self._dominant_run_sampled_job = sampling

    def _dominant_run_grantable(self, model: str, device_index: int | None) -> bool:
        """Whether ``model`` may hold a rung-1 run on the card, which needs a rung-1 verdict and no other grant.

        A card holding a grant for another model is left to that grant, and rung 2 is granted by the demand path
        alone.
        """
        if not self._budget_active() or not self._whole_card_residency_enabled():
            return False
        held = self._whole_card_ledger.get(device_index)
        if (
            held is not None
            and held.model is not None
            and (held.model != model or held.rung is DominanceRung.CANNOT_CO_RESIDE)
        ):
            return False
        verdict = pricing.model_dominance(
            self.card_dominance(device_index),
            self._footprint_store,
            model,
            self._model_metadata.get_baseline(model),
        )
        return verdict is not None and verdict.rung is DominanceRung.CANNOT_CO_SAMPLE

    def _note_dominant_run(self, model: str, process_with_model: HordeProcessInfo) -> None:
        """Grant a rung-1 model a run on its card, or extend the run it already holds.

        A run is the residency grant on rung 1: it claims the offer for the model and keeps its weights between
        consecutive jobs, so the worker keeps earning on the loaded weights instead of swapping to another large
        model and back. It tears nothing down.
        """
        device_index = self._routing_device_index(process_with_model)
        if not self._dominant_run_grantable(model, device_index):
            return
        now = self._clock()
        grant_kind = self._whole_card_ledger.record_grant(
            device_index,
            model=model,
            forecast=None,
            cooldown_until=now + self._whole_card_cooldown_seconds(),
            now=now,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        if grant_kind is WholeCardGrantKind.ESTABLISH:
            logger.info(
                f"Dominant-model run for {model} on device {device_index if device_index is not None else 0}: no "
                "offered model can sample beside it, so the offer narrows to it and its weights stay on the card "
                "between its jobs; nothing is torn down.",
            )

    def _end_dominant_run(
        self,
        device_index: int | None,
        *,
        run_model: str | None,
        cause: DominantRunEndCause,
        reason: str,
        message: str,
        job_id: str | None = None,
        extra_detail: dict[str, str | int | float | bool | None] | None = None,
        log_level: Literal["INFO", "DEBUG"] = "INFO",
    ) -> None:
        """End the rung-1 run on ``device_index``: clear it, log ``message`` and record the run-end ledger row.

        Every run end goes through here so the line and the ``DOMINANT_RUN_ENDED`` row are written together for
        every cause, which the duty and recovery analyses count runs by.
        """
        self._whole_card_ledger.record_run_end(device_index)
        logger.log(log_level, message)
        detail: dict[str, str | int | float | bool | None] = {
            "device_index": device_index,
            "run_model": run_model,
            "cause": str(cause),
        }
        if extra_detail is not None:
            detail.update(extra_detail)
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.DOMINANT_RUN_ENDED,
            job_id=job_id,
            reason=reason,
            detail=detail,
        )

    def _end_run_superseded_by(self, device_index: int | None, *, superseding_model: str | None) -> None:
        """End a rung-1 run on ``device_index`` that a rung-2 grant for a different model is about to replace.

        The grant overwrites the card's state, so the run's end is recorded first. A rung-2 grant for the run's
        own model is the teardown starting on the same weights and is left to the grant.
        """
        state = self._whole_card_ledger.get(device_index)
        if (
            state is None
            or state.model is None
            or state.rung is not DominanceRung.CANNOT_CO_SAMPLE
            or state.model == superseding_model
        ):
            return
        self._end_dominant_run(
            device_index,
            run_model=state.model,
            cause=DominantRunEndCause.SUPERSEDED,
            reason="rung-2 residency for a different model took the card",
            message=(
                f"Dominant-model run for {state.model} ended because a whole-card residency for "
                f"{superseding_model} takes the card."
            ),
            extra_detail={"superseding_model": superseding_model},
        )

    def _weights_belong_to_dominant_run(
        self,
        model: str,
        *,
        device_index: int | None,
        dispatched_job: ImageGenerateJobPopResponse,
    ) -> bool:
        """Whether ``dispatched_job``'s weights belong to a rung-1 run that has a next job.

        Read through :func:`pricing.copy_belongs_to_dominant_run`, with the dispatch committing now left out of the
        pending jobs. The first job of a run counts as well when another job for its model is pending. Its run is
        granted at its first step, after this verdict, and the weights it keeps belong to the run from then on.
        """
        snapshot = self.snapshot()
        besides_job_id = str(dispatched_job.id_)
        if pricing.copy_belongs_to_dominant_run(snapshot, model, device_index, besides_job_id=besides_job_id):
            return True
        if model in snapshot.dominant_runs or not self._dominant_run_grantable(model, device_index):
            return False
        return model in self._pending_models_besides(dispatched_job)

    def note_terminal_job_fault(self, model: str | None) -> None:
        """Release the pop claim held for ``model`` because one of its jobs faulted terminally.

        Fed by the job tracker's terminal-fault observer, which reports generation faults only. A claimed model
        whose jobs fault would otherwise keep the offer narrowed to more of the same failure.
        """
        if not self._whole_card_ledger.note_terminal_fault(model, now=self._clock()):
            return
        self._pop_claim_tracker.note_terminal_fault_release()
        self._disclose_pop_claim_edge()

    def _converge_whole_card_residency(self) -> None:
        """Collapse each held residency to sole VRAM residency once its model has a holder.

        Runs every scheduling cycle. Waits for the pre-staged head to have a holder so the shrink cannot kill the
        spare it is loading into, then stops the other idle siblings (including ones holding a model queued behind
        the head, which the generic scale-down guard would otherwise protect) and retries the lane pauses that
        establishment withheld while a decode was in flight. Idempotent at the target.
        """
        for device_index, state in self._whole_card_ledger.teardown_held():
            model = state.model
            if model is None or not self._whole_card_residency_has_holder(model, device_index):
                continue
            forecast = state.forecast
            target = self._whole_card_ledger.effective_target(state)
            # A forecast that cannot size the card names no depth to converge on, so the pool is left where it
            # is rather than collapsed to sole residency on a figure nobody measured. The rest of the
            # convergence (moving the service lanes off the card) is unaffected by the missing depth.
            live_count = self._process_map.num_loaded_inference_processes(device_index=device_index)
            if target is not None and live_count > target:
                self._scale_sparing(
                    target,
                    device_index=device_index,
                    protected_model=model,
                    spared_process_id=state.prestage_process_id,
                )
            if forecast is not None:
                self._pause_post_process_for_residency_if_idle(device_index, forecast=forecast)
            self._pause_vae_lane_for_residency_if_drained(device_index)
            # The teardown gate holds the head until the component lane has left the card, so the pause has to
            # be ordered here as well as at establishment: a pre-staged head only ever claims the card through
            # this loop, and a leg nobody acts on never passes, which keeps the drain backstop from starting.
            if self._residency_should_pause_component_lane(device_index):
                self._process_lifecycle.pause_component_off_gpu(owner=PauseOwner.WHOLE_CARD)

    def _reprice_held_whole_card_residencies(self) -> None:
        """Tighten held residency targets from current pricing without rewriting their grant forecasts.

        New allocator evidence and live reservation changes can show that a residency granted for two contexts
        now safely holds only one. Each governance tick re-forecasts pending or active jobs for the held model
        and keeps the strictest target. A target never grows mid-hold. Any resulting context reduction is booked
        with the verified reclaim ladder as the single restore obligation; the residency's own release still
        performs the physical regrowth and discharges that debt.
        """
        for device_index, state in self._whole_card_ledger.teardown_held():
            model = state.model
            if model is None:
                continue
            matching_jobs = [
                job
                for job in (*self._job_tracker.jobs_in_progress, *self._job_tracker.jobs_pending_inference)
                if job.model == model
            ]
            targets = [
                target
                for job in matching_jobs
                if (
                    target := self._whole_card_ledger.target_process_count(
                        self._forecast_streaming(
                            job,
                            self._model_metadata.get_baseline(model),
                            device_index=device_index,
                        )
                    )
                )
                is not None
            ]
            if not targets:
                continue
            self._whole_card_ledger.tighten_target(device_index, min(targets))
            effective_target = self._whole_card_ledger.effective_target(state)
            live_count = self._process_map.num_loaded_inference_processes(device_index=device_index)
            if effective_target is None or live_count <= effective_target:
                continue
            # A tightened target can arrive while the head is still pre-staging into a slot that does not yet
            # carry its model name, so the shrink is told which slot that is, the same as the convergence shrink.
            after = self._scale_sparing(
                effective_target,
                device_index=device_index,
                protected_model=model,
                spared_process_id=state.prestage_process_id,
            )
            if after >= live_count:
                continue
            if self._reclaim_ladder is not None:
                self._reclaim_ladder.record_context_reduction(device_index)
            logger.info(
                f"Re-priced held whole-card residency for {model} on device {device_index}: "
                f"inference processes {live_count} -> {after}, tightened target {effective_target}."
            )

    def _whole_card_residency_has_holder(self, model: str, device_index: int | None) -> bool:
        """Whether a held whole-card model is staged or resident on a live process.

        Convergence must wait until the pre-staged head has a holder so the scale-down can spare that process.
        Once the holder reports ready it may sit in ``WAITING_FOR_JOB`` rather than a preload state, so the
        generic "forecast to load" predicate is too narrow here.
        """
        return residency_has_holder(self._process_map.values(), model, device_index)

    def _prestaged_whole_card_not_ready(
        self,
        job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> bool:
        """Whether ``job`` must wait for its in-progress whole-card residency to claim the card before sampling.

        Dispatching a pre-staged head before convergence would commit its weights beside sibling contexts and
        force the first step to stream. The residency's stored forecast is preferred for the readiness check,
        since it includes the target and fits-alone guarantee captured at establishment. Only the residency on the
        card of ``process_with_model`` holds the job, because the job samples there. A residency for the same
        model on another card tears down a card the job does not use.
        """
        device_index = self._routing_device_index(process_with_model)
        if (
            not self._whole_card_ledger.holds_model_on_card(job.model, device_index)
            or self._whole_card_ledger.state_for(device_index).rung is not DominanceRung.CANNOT_CO_RESIDE
        ):
            return False
        # Re-use the residency's stored forecast for the readiness check rather than re-deriving from the
        # current (possibly degraded) state: it includes the stable weight footprint, the budget-relative target,
        # and the fits_alone guarantee captured at establishment, which the live device reading and the bounded
        # drain backstop in _whole_card_teardown_exhausted then resolve against the real, post-teardown VRAM.
        stored = self._whole_card_ledger.state_for(device_index).forecast
        if stored is not None:
            # The stored forecast reflects the residency's actual budget-relative target and the
            # weight footprint at establishment time; only re-derive when it was never captured.
            return not self._whole_card_teardown_exhausted(stored, device_index=device_index)
        baseline = self._model_metadata.get_baseline(job.model) if job.model is not None else None
        forecast = self._forecast_streaming(job, baseline, device_index=device_index)
        return not self._whole_card_teardown_exhausted(forecast, device_index=device_index)

    def _resident_whole_card_head_ready(
        self,
        job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> bool:
        """Ensure an already-resident whole-card head has sole residency before it samples.

        The admission-time path misses a heavy head whose model is already resident on an idle slot while siblings
        hold their own models. That head is owed the same residency: establish it, evict sibling VRAM, and defer
        dispatch until the teardown is complete. The establish-rate limiter that defers an establishment at
        admission defers it here too, with the deferral record shared through the ledger.
        """
        if job.model is None:
            raise ValueError(f"job.model is None ({job})")
        if not self._budget_active() or not self._whole_card_residency_enabled():
            return True

        target_device_index = self._routing_device_index(process_with_model)
        baseline = self._model_metadata.get_baseline(job.model)
        forecast = self._forecast_streaming(job, baseline, device_index=target_device_index)
        live_inference_processes = self._process_map.num_loaded_inference_processes(
            device_index=target_device_index,
        )
        demand = self._dispatch_whole_card_demand(job, forecast, live_inference_processes)
        if demand is _DispatchWholeCardDemand.NOT_DEMANDED:
            if forecast.needs_process_count_reduction:
                self._log_whole_card_reduction_suppressed(
                    job,
                    forecast,
                    live_inference_processes=live_inference_processes,
                )
            return True
        # A disaggregation-class job never claims the device, the same contract the admission-time decision
        # holds (see :meth:`_decide_whole_card_demand`): its sampler runs UNet-only and co-resides with the
        # encode lane and other samplers by design. Establishing here is worse than doing so at admission,
        # because the job has already been dispatched disaggregated: the teardown would stop the very lanes
        # its own encode and decode run on. Decided on class-eligibility, not liveness, so the contract holds
        # while a lane is transiently paused.
        if demand is _DispatchWholeCardDemand.DISAGGREGATION_CLASS:
            self._log_stream_forecast(job, forecast)
            return True
        if demand is _DispatchWholeCardDemand.NOT_WARRANTED:
            self._log_whole_card_declined(job, forecast)
            return True
        if self._dispatch_hold_has_no_remedy(job):
            # The dispatch gate holds this head with no remedy, which released its residency. A new residency
            # cannot seat it either, so the gate prices the head again and recovery reads its hold.
            return True

        # The establish-rate limiter that defers a new establishment at preload admission defers it here. This
        # path otherwise claims the card for a head whose weights are already resident, cycling the siblings
        # faster than the limiter allows. The head is not dispatched co-resident instead, since the forecast
        # has already said its weights stream beside the siblings; it keeps asking until the window lets it
        # through. The deferral record is shared with the admission path through the ledger.
        held = self._whole_card_ledger.get(target_device_index)
        if (
            self._whole_card_governor_defers(
                job,
                device_index=target_device_index,
                establishing_anew=held is None or held.model is None or held.model != job.model,
            )
            is not None
        ):
            return False

        first_time = not self._job_tracker.is_admitted_exclusive(job)
        # Disclose the arithmetic behind a dispatch-time claim, which is otherwise established silently:
        # without it a residency that appears between a job's admission and its dispatch carries no forecast
        # anywhere in the log. The disclosure coalesces on its own decision key, so re-asking every tick does
        # not repeat it.
        self._log_stream_forecast(job, forecast)
        self._job_tracker.mark_admitted_exclusive(job, device_index=target_device_index)
        self._establish_whole_card_residency(
            job,
            forecast,
            announce=first_time,
            device_index=target_device_index,
            target_process=process_with_model,
        )
        self.unload_models_from_vram(
            process_with_model,
            under_pressure=True,
            for_head_of_queue=True,
            device_index=target_device_index,
        )
        return self._whole_card_teardown_exhausted(forecast, device_index=target_device_index)

    def _dispatch_whole_card_demand(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast,
        live_inference_processes: int,
    ) -> _DispatchWholeCardDemand:
        """Return whether a job dispatched as the head would be given the whole card, and why not otherwise.

        It is the one sequence of the dispatch-time demand's conditions. :meth:`_resident_whole_card_head_ready`
        establishes on it, and the placement reorder reads it through :meth:`_dispatch_would_take_the_card`.
        """
        if not self._whole_card_ledger.residency_demanded(
            forecast,
            enabled=self._whole_card_residency_enabled(),
            is_head_blocker=True,
            live_inference_process_count=live_inference_processes,
        ):
            return _DispatchWholeCardDemand.NOT_DEMANDED
        if self._is_disaggregation_class_eligible(job):
            return _DispatchWholeCardDemand.DISAGGREGATION_CLASS
        if not self._whole_card_warranted(forecast):
            return _DispatchWholeCardDemand.NOT_WARRANTED
        return _DispatchWholeCardDemand.DEMANDED

    def _dispatch_would_take_the_card(
        self,
        job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> bool:
        """Return whether dispatching ``job`` on its lane would establish a teardown that the card does not hold.

        Only the head may take the card, since a teardown stops the lanes that serve the head. A job seated ahead
        of the head by the placement order reaches the dispatch-time demand as if it were the head. The reorder
        reads this first, so such a job is promoted only while it can sample without a new teardown. A teardown
        already held for the job's model is not new, and the head could not load under it anyway.
        """
        if job.model is None or not self._budget_active() or not self._whole_card_residency_enabled():
            return False
        device_index = self._routing_device_index(process_with_model)
        if any(
            held_device_index == device_index and residency.model == job.model
            for held_device_index, residency in self._whole_card_ledger.teardown_held()
        ):
            return False
        forecast = self._forecast_streaming(
            job,
            self._model_metadata.get_baseline(job.model),
            device_index=device_index,
        )
        live_inference_processes = self._process_map.num_loaded_inference_processes(device_index=device_index)
        demand = self._dispatch_whole_card_demand(job, forecast, live_inference_processes)
        return demand is _DispatchWholeCardDemand.DEMANDED

    def _whole_card_teardown_exhausted(self, forecast: StreamForecast, *, device_index: int | None = None) -> bool:
        """Whether a whole-card residency has done all it can and the head can now load best-effort.

        The structural legs (live process count at or below the target, safety and the lanes off the card when
        this residency needs them) are decided on topology alone. Once they hold, the only remaining question is
        whether the asynchronously freed VRAM has materialised, which is resolved against the live device reading
        rather than the stale establishment forecast; a bounded settle backstop admits the head on the structural
        fits-alone guarantee if the measurement lags, net of the safety context this residency leaves in place.
        """
        state = self._whole_card_ledger.state_for(device_index)
        return self._whole_card_ledger.teardown_complete(
            forecast,
            loaded_process_count=self._process_map.num_loaded_inference_processes(device_index=device_index),
            safety_clear_of_card=self._safety_clear_of_residency_card(device_index),
            process_target=self._whole_card_ledger.effective_target(state),
            post_process_pause_required=(
                self._residency_should_pause_post_process(device_index)
                and not self._post_process_context_fits_with_residency(forecast, device_index=device_index)
            ),
            post_process_cleared=self._process_map.num_post_process_processes(device_index=device_index) == 0,
            component_lane_pause_required=self._residency_should_pause_component_lane(device_index),
            component_lane_cleared=self._process_map.num_component_processes(device_index=device_index) == 0,
            weights_fit_live=self._whole_card_weights_fit_live(
                forecast,
                device_index=device_index,
                model=state.model,
            ),
            drain_backstop_elapsed=self._whole_card_drain_settled(device_index),
            resident_context_charge_mb=self._resident_safety_charge_mb(device_index),
            device_index=device_index,
            now=self._clock(),
        )

    def _whole_card_weights_fit_live(
        self,
        forecast: StreamForecast,
        *,
        device_index: int | None = None,
        model: str | None = None,
    ) -> bool:
        """Whether the residency model's weights fit the live measured free VRAM, read only at sole residency.

        At sole residency the reading only rises as stopped contexts release, so it is safe to trust here. A
        model already resident is the answered case: a free reading taken while it is resident already excludes
        its weights, so comparing the full weight figure against it could never pass. Unknown figures read as
        not fitting so the bounded backstop, not a guess, drives the fallback.
        """
        if model is not None and self._whole_card_model_weights_resident(model, device_index=device_index):
            return True
        if forecast.weights_mb is None:
            return False
        free_now = self._measured_free_vram_mb(device_index=device_index)
        if free_now is None:
            return False
        return (free_now - forecast.weights_mb) >= forecast._effective_base_reserve  # noqa: SLF001

    def _whole_card_model_weights_resident(self, model: str, *, device_index: int | None) -> bool:
        """Whether ``model``'s weights already occupy VRAM on an inference process of this card.

        ``device_index`` scopes the question to one card on a multi-GPU host; None accepts any inference
        process (the single-GPU / worker-wide case).
        """
        return any(
            process_info.process_type is HordeProcessType.INFERENCE
            and (device_index is None or process_info.device_index == device_index)
            and self._candidate_weights_resident_on_process(model, process_info.process_id)
            for process_info in self._process_map.values()
        )

    def _whole_card_drain_settled(self, device_index: int | None) -> bool:
        """Whether the card's free reading has stopped rising since the teardown's structural legs first all held.

        The spacing is one child memory-report interval, so the two readings compared are never the same stale
        report, and a rise counts at the same threshold as a deferred GPU start's drain progress.
        """
        return self._whole_card_ledger.drain_settled(
            device_index,
            now=self._clock(),
            free_mb=self._measured_free_vram_mb(device_index=device_index),
            spacing_seconds=MEMORY_REPORT_INTERVAL_SECONDS,
            progress_epsilon_mb=PENDING_GPU_START_PROGRESS_EPSILON_MB,
            upper_bound_seconds=WHOLE_CARD_DRAIN_SETTLE_SECONDS,
        )

    def _residency_can_never_converge(
        self,
        device_index: int | None,
        state: WholeCardResidency,
        *,
        now: float,
    ) -> bool:
        """Whether a held residency has lost every route to running its model or draining.

        Retention is justified by the residency's own queued work being about to run on it. Past the establish
        grace, a model with no holder, nothing staging it, no exclusive job sampling, and a different model at the
        head can neither converge nor drain, so it is released through the normal restore path.
        """
        model = state.model
        if model is None:
            return False
        if state.established_at == 0.0 or (now - state.established_at) < WHOLE_CARD_ESTABLISH_GRACE_SECONDS:
            return False
        if self._whole_card_residency_has_holder(model, device_index):
            return False
        if self._horde_model_map.is_model_loading(model):
            return False
        if self._residency_prestage_in_flight(state):
            return False
        # Only a job actually sampling keeps the residency: a pending exclusive admit for this model is exactly
        # the work that has no route to a holder, and its own claim on the card is what bars every other head.
        if self._job_tracker.has_exclusive_job_running(device_index):
            return False
        head = self._job_tracker.undispatched_head()
        return not (head is not None and head.model == model)

    def _residency_prestage_in_flight(self, state: WholeCardResidency) -> bool:
        """Return whether the residency's pre-stage slot is alive and still loading the model.

        The residency keeps the pre-stage slot's id for its whole life, so the id alone does not show a load in
        progress. Only a slot that is still loading leads to a holder on the card.
        """
        prestage_process_id = state.prestage_process_id
        if prestage_process_id is None:
            return False
        prestage_process = self._process_map.get(prestage_process_id)
        return (
            prestage_process is not None
            and prestage_process.is_process_alive()
            and prestage_process.last_process_state
            in (HordeProcessState.PRELOADING_MODEL, HordeProcessState.DOWNLOADING_MODEL)
        )

    def _residency_model_placed_on_another_card(
        self,
        device_index: int | None,
        state: WholeCardResidency,
        *,
        now: float,
    ) -> bool:
        """Return whether the residency's model is loading or resident on another card and not held on this one.

        The teardown makes room only on the residency's card, and the model's queued jobs dispatch to the copy on
        the other card. Those jobs keep the model active, so the serving test alone would keep this card torn down
        while the model has work anywhere. Past the establish grace the residency is released through the normal
        restore path.
        """
        model = state.model
        if model is None or device_index is None:
            return False
        if state.established_at == 0.0 or (now - state.established_at) < WHOLE_CARD_ESTABLISH_GRACE_SECONDS:
            return False
        if self._whole_card_residency_has_holder(model, device_index):
            return False
        if self._residency_prestage_in_flight(state):
            return False
        if any(
            process_info.process_type is HordeProcessType.INFERENCE
            and process_info.loaded_horde_model_name == model
            and process_info.device_index != device_index
            for process_info in self._process_map.values()
        ):
            return True
        entry = self._horde_model_map.root.get(model)
        # An unload leaves the entry ON_DISK with the last process id, and that process does not hold the model.
        if entry is None or entry.horde_model_load_state == ModelLoadState.ON_DISK:
            return False
        entry_process = self._process_map.get(entry.process_id)
        return entry_process is not None and entry_process.device_index != device_index

    def _undispatched_head_for_card(self, device_index: int | None) -> ImageGenerateJobPopResponse | None:
        """Return the first queued job in pop order that is ready for a lane on the card, or None when there is none.

        A job that a process is running, or that still waits for its LoRA or textual-inversion files, cannot take
        a lane, so it is passed over. On a host with several cards a job that the card cannot serve is passed over
        too, because it waits for another card whatever this card holds. Code that decides about one card's lanes
        reads that card's head here. ``JobTracker.undispatched_head`` is the first job of the whole worker, and a
        job that cannot take the card's lane there hides the job behind it that can.
        """
        for job in self._job_tracker.jobs_pending_inference:
            if job in self._job_tracker.jobs_in_progress or self._job_tracker.job_requires_aux_preparation(job):
                continue
            if (
                self._multi_gpu_routing_active
                and device_index is not None
                and device_index not in self._card_eligibility(job).eligible_card_indices
            ):
                continue
            return job
        return None

    def _restore_siblings_after_whole_card(self) -> None:
        """Restore inference concurrency and the lanes after a whole-card residency has drained.

        Held while the residency model is pending or in progress and through the cooldown, so a burst of heavy
        jobs reuses one residency. The operator's maximum hold and the empty-pop release end that retention. A
        rung-1 run also ends, with its own work still pending or in progress, once the card's undispatched head
        (:meth:`_undispatched_head_for_card`) is for a different model and has waited past the anti-starvation
        bound. A drained rung-2 residency is released for a queued head of another model
        (:meth:`_head_ending_drained_residency`) once the minimum hold allows it. Where the released model's return
        is paced (:meth:`_released_model_return_is_paced`), that head need not have its model loaded, and the
        minimum hold keeps it out only while the residency has not run a job of the residency's model. A residency
        that can never converge is released without waiting for the cooldown or the minimum hold. Each pass also
        releases the pending exclusive admits whose card does not hold a residency for the admit's model.
        The restore's wedge-grace window is granted before the churn is ordered and withdrawn again when the
        release turns out to have changed nothing, so the supervisor is never told to ignore a wedge for free.
        """
        now = self._clock()
        # The cap applies on every host. A multi-card host skips only the pop claim, in _standing_pop_claim.
        max_hold_seconds = self._whole_card_max_hold_seconds()
        active_models = {j.model for j in self._job_tracker.jobs_in_progress}
        active_models.update(j.model for j in self._job_tracker.jobs_pending_inference)
        for device_index, state in self._whole_card_ledger.held():
            model = state.model
            # Past the maximum hold (or once the empty-pop evidence has ended the claim) the residency stops
            # being retained: it neither refreshes its cooldown nor honours a standing one, so it lets go as
            # soon as its own accepted work has drained and the full model pool returns. Retention is all it
            # ends; work in flight finishes and a granted grace window still runs its own duration.
            retention_ended = self._whole_card_ledger.pop_claim_retention_ended(
                device_index,
                now=now,
                max_hold_seconds=max_hold_seconds,
            )
            starved_head = self._undispatched_head_for_card(device_index)
            run_starves_head = (
                state.rung is DominanceRung.CANNOT_CO_SAMPLE
                and starved_head is not None
                and starved_head.model is not None
                and starved_head.model != model
                and self._head_aged_past_anti_starvation(starved_head)
            )
            if run_starves_head and starved_head is not None:
                # The horde deadline outranks run continuity. The dominant_run seat would otherwise keep seating
                # the run's queued jobs ahead of this head until the horde drops it. Every reader of a run goes
                # through the ledger, so ending it here withdraws the copy spare, the seat and the pop claim
                # together. Work in flight finishes; the run's queued jobs dispatch as ordinary jobs and may start
                # a new run at their first step.
                tracked = self._job_tracker.get_tracked_job(starved_head.id_) if starved_head.id_ is not None else None
                age_since_pop = now - tracked.time_popped if tracked is not None and tracked.time_popped else 0.0
                self._end_dominant_run(
                    device_index,
                    run_model=model,
                    cause=DominantRunEndCause.STARVED_HEAD,
                    reason="different-model head past the anti-starvation bound",
                    message=(
                        f"Dominant-model run for {model} ended because the head job for {starved_head.model} has "
                        f"waited {age_since_pop:.0f}s since pop, past the anti-starvation bound."
                    ),
                    job_id=str(starved_head.id_) if starved_head.id_ is not None else None,
                    extra_detail={
                        "head_model": starved_head.model,
                        "head_seconds_since_pop": round(age_since_pop, 1),
                    },
                )
                continue
            serving = model in active_models or self._job_tracker.has_exclusive_job_in_progress(device_index)
            # Checked separately from ``serving``, because the model's pending jobs keep it serving while they
            # dispatch to the copy on the other card. The same holds for a head that cannot be seated on the
            # card, which stays pending until recovery acts or another card seats it.
            never_converges = (
                self._whole_card_ledger.head_unseatable(device_index)
                or self._residency_model_placed_on_another_card(device_index, state, now=now)
                or (serving and self._residency_can_never_converge(device_index, state, now=now))
            )
            if serving and not never_converges:
                # Still serving the residency; keep it (refresh the cooldown so it survives the lull between
                # back-to-back heavy jobs).
                if not retention_ended:
                    state.cooldown_until = now + self._whole_card_cooldown_seconds()
                continue
            if state.rung is not DominanceRung.CANNOT_CO_RESIDE:
                # A run tore nothing down, so no minimum hold amortises it: any head for a different model ends it
                # once its own work has drained, and its end regrows nothing.
                head = self._job_tracker.undispatched_head()
                different_model_head = head is not None and head.model is not None and head.model != model
                run_cooldown_waived = different_model_head or retention_ended or never_converges
                if now < state.cooldown_until and not run_cooldown_waived:
                    continue
                self._end_dominant_run(
                    device_index,
                    run_model=model,
                    cause=DominantRunEndCause.DRAINED,
                    reason="run jobs drained",
                    message=f"Dominant-model run for {model} ended: its jobs drained.",
                    log_level="DEBUG",
                )
                if never_converges and model is not None:
                    self._job_tracker.release_pending_exclusive_admits(model, device_index=device_index)
                continue
            # The cooldown holds the card for the next job of the residency's model. A queued head of another
            # model is work available to the card now, so the head ends the cooldown. The minimum hold keeps the head
            # out of a fresh teardown, since a release would then pay for the teardown and the regrowth with
            # little or no work in between. Where the released model's return is paced, a residency that has
            # run a job is no longer held by it.
            # A residency that can never converge is released without waiting for the cooldown or the minimum
            # hold. Jobs of the residency's model cannot reach the card, so a longer hold only idles the card.
            head_of_another_model = (
                None
                if never_converges
                else self._head_ending_drained_residency(residency_model=model, device_index=device_index)
            )
            min_hold_disclosure = (
                self._whole_card_ledger.min_hold_disclosure(
                    device_index,
                    now=now,
                    served_work_ends_hold=self._released_model_return_is_paced(),
                )
                if head_of_another_model is not None
                else None
            )
            if min_hold_disclosure is not None:
                self._disclose_whole_card_min_hold(device_index, model, min_hold_disclosure)
            head_ends_cooldown = head_of_another_model is not None and min_hold_disclosure is None
            cooldown_waived = head_ends_cooldown or retention_ended or never_converges
            if self._clock() < state.cooldown_until and not cooldown_waived:
                # Drained, but hold the residency through the cooldown so an imminent heavy job reuses it.
                continue
            # The restore's own churn (respawning siblings, cycling safety back on-GPU) briefly makes the queue
            # unservable; mark its start so the wedge grace covers it (see WHOLE_CARD_RESTORE_GRACE_SECONDS).
            # The window is granted here, before the churn is ordered, so no reader can see the release without
            # its excuse; it is withdrawn below if the release turns out to have had no churn to cover.
            granted_at = self._clock()
            self._whole_card_ledger.record_restore(
                device_index,
                now=granted_at,
                restore_grace_seconds=WHOLE_CARD_RESTORE_GRACE_SECONDS,
            )
            if never_converges and model is not None:
                # The pending exclusive admits for this model claimed the card for this residency. Left marked
                # after its release, they would keep declining every other head's preload with nothing to protect.
                self._job_tracker.release_pending_exclusive_admits(model, device_index=device_index)
            self._min_hold_disclosed.pop(device_index, None)
            if self._reclaim_ladder is not None:
                self._reclaim_ladder.discharge_context_reduction(device_index)
            # The lane comes back whatever the fault breaker holds: that latch withholds the offer by itself and
            # clears on its own, so a lane left paused under it would stay off the card after it cleared.
            post_process_restored = (
                self._process_lifecycle.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD)
                if self._residency_should_pause_post_process(device_index)
                else False
            )
            vae_lane_restored = (
                self._process_lifecycle.restore_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD)
                if self._residency_should_pause_vae_lane(device_index)
                else False
            )
            component_lane_restored = (
                self._process_lifecycle.restore_component_off_gpu(owner=PauseOwner.WHOLE_CARD)
                if self._residency_should_pause_component_lane(device_index)
                else False
            )
            lanes_restarting = post_process_restored or vae_lane_restored or component_lane_restored
            ceiling = self._residency_restore_ceiling(device_index)
            current = self._process_map.num_loaded_inference_processes(device_index=device_index)
            if current >= ceiling and not lanes_restarting:
                # The pool is already at its ceiling and no lane was restarted: this release changed nothing.
                self._whole_card_ledger.close_restore_window(device_index, granted_at=granted_at)
                continue
            after = self._process_lifecycle.scale_inference_processes(ceiling, device_index=device_index)
            self._reconcile_worker_shed_to_pool()
            regrown_to_ceiling = isinstance(after, int) and after >= ceiling
            if not lanes_restarting and regrown_to_ceiling:
                # Every sibling was back before this call returned, so there is no respawn still in flight for
                # the window to cover. A pool that has not reached its ceiling keeps it: the spawns it is
                # waiting on are exactly the churn the wedge grace exists to excuse.
                self._whole_card_ledger.close_restore_window(device_index, granted_at=granted_at)
            post_process_note = " and restarting the post-processing lane" if post_process_restored else ""
            vae_lane_note = " and restarting the VAE lane" if vae_lane_restored else ""
            component_lane_note = " and restarting the component lane" if component_lane_restored else ""
            logger.opt(colors=True).info(
                "<fg #7b7d7d>Whole-card residency for {} complete; restoring inference processes "
                f"({current} -> {after} of {ceiling})"
                f"{post_process_note}{vae_lane_note}{component_lane_note}.</>",
                model,
            )
        self._release_exclusive_admits_without_residency()
        self._disclose_pop_claim_edge()

    def _release_exclusive_admits_without_residency(self) -> None:
        """Release the pending exclusive admits whose card does not hold a residency for the admit's model.

        While the mark stands, every other job's preload onto the card is refused as ``EXCLUSIVE_IN_PROGRESS``. A
        residency can end without clearing the mark, and a soft reset rebuilds the lanes without touching the marks
        or the ledger. A released job is marked again when a demand path grants it a residency.

        An over-budget admit is left marked, since that mark isolates the job for the job's whole life whether or
        not a residency is held.
        """
        for job in self._job_tracker.jobs_pending_inference:
            tracked = self._job_tracker.get_tracked_job(job.id_) if job.id_ is not None else None
            if tracked is None or not tracked.admitted_exclusive or tracked.admitted_over_budget or job.model is None:
                continue
            device_index = tracked.admitted_exclusive_device_index
            if self._whole_card_ledger.holds_model_on_card(job.model, device_index):
                continue
            if device_index is None and self._whole_card_ledger.holder_for_model(job.model)[0]:
                # An admit without a card is worker-wide, so a residency for the model on any card keeps it.
                continue
            self._job_tracker.release_pending_exclusive_admits(job.model, device_index=device_index)
            # Log contract: analysis/log_signatures.py (exclusive_admit_released_without_residency).
            logger.info(
                f"Released the pending exclusive admits for {job.model} on card {device_index}, since the card "
                "does not hold a residency for that model.",
            )

    def set_max_inference_processes(self, max_inference_processes: int) -> None:
        """Mutate the cached worker-wide inference ceiling after the per-card targets change at runtime.

        Fed by :meth:`ProcessLifecycleManager.refresh_max_inference_processes` through the process manager.
        """
        self._max_inference_processes = max_inference_processes

    def _residency_restore_ceiling(self, device_index: int | None) -> int:
        """The process count to grow back to when a card's whole-card residency is restored.

        That card's own ``target_process_count`` on a multi-GPU host; the worker-wide launched-process
        ceiling for the single-GPU / worker-wide (``None``) case. RAM shedding owns its restore until
        the RAM governor grants headroom; a healthy card cannot undo a host-memory reduction.
        """
        ram_state = self._ram_governor_state
        ram_shed = ram_state.worker_shed is not None or (
            bool(ram_state.shed_cards) if device_index is None else device_index in ram_state.shed_cards
        )
        if ram_shed:
            return self._process_map.num_loaded_inference_processes(device_index=device_index)
        if device_index is not None and device_index in self._card_runtimes:
            return self._card_runtimes[device_index].target_process_count
        return self._max_inference_processes

    def _disclose_whole_card_min_hold(
        self,
        device_index: int | None,
        model: str | None,
        disclosure: str,
    ) -> None:
        """State once per residency episode that the minimum hold is what kept a queued head off the card.

        The floor holds a head of another model without returning any admission verdict, so without this line the
        wait would be attributable only to the cooldown, which such a head otherwise ends. Keyed to the card and
        the residency's model, so one episode is reported once however many cycles the hold lasts, and a later
        residency is reported separately. The key is cleared when the residency restores.
        """
        if self._min_hold_disclosed.get(device_index) == model:
            return
        self._min_hold_disclosed[device_index] = model
        logger.info(f"A queued head of another model may not release this residency yet: {disclosure}.")

    def _whole_card_governor_defers(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        device_index: int | None,
        establishing_anew: bool,
    ) -> WholeCardGovernorHold | None:
        """Return the establish-rate hold deferring ``job``'s whole-card claim, recording it, or None.

        Preload admission and the dispatch-time claim both ask here, so a head the limiter lets through on
        either path clears the record the other may have left. A record that outlived its deferral would go on
        excusing the card for the limiter's whole window and time the next cleared line from a stale start.
        """
        governor_hold = (
            self._whole_card_ledger.governor_hold(device_index, now=self._clock()) if establishing_anew else None
        )
        if governor_hold is None:
            self._whole_card_ledger.clear_governor_defer(device_index, now=self._clock())
            return None
        elapsed = self._whole_card_ledger.note_governor_defer(device_index, model=job.model, now=self._clock())
        self._disclose_whole_card_governor_hold(job, governor_hold, device_index=device_index, elapsed=elapsed)
        return governor_hold

    def _disclose_whole_card_governor_hold(
        self,
        job: ImageGenerateJobPopResponse,
        hold: WholeCardGovernorHold,
        *,
        device_index: int | None,
        elapsed: float,
    ) -> None:
        """Disclose a governor holding this head off the card, with the wait so far and its bound.

        A hold that persists is re-stated periodically rather than announced once: the operator needs the
        current wait, not a single line from whenever the hold began. Repeats inside the diagnostic cadence are
        counted and left at TRACE so a tick-rate loop cannot flood the log.
        """
        suppressed = self._diagnostics.suppressed_count(
            "whole_card_governor_hold",
            (str(job.model), device_index, hold.governor),
        )
        stated = hold.reason if hold.detail is None else f"{hold.reason} ({hold.detail})"
        message = (
            f"Deferring a new whole-card residency for {job.model}: {stated}. Normal scheduling continues; the "
            f"head has waited {elapsed:.0f}s and takes the card once the window admits it."
        )
        if suppressed is None:
            logger.trace(message)
            return
        logger.warning(f"{message}{suppressed_suffix(suppressed)}")

    def _log_whole_card_declined(self, job: ImageGenerateJobPopResponse, forecast: StreamForecast) -> None:
        """Record (once per model) that a whole-card teardown demand was declined as untrustworthy.

        Names why a model that the budget/forecast wanted to give the whole card was instead served by
        ordinary eviction: its footprint does not dominate the device and the per-additional-context cost was
        not measured, so the demand rests on the fallback that charges the one-time runtime cost against every
        context. Surfaces the numbers behind that call (the model's weight share of the card and whether the
        marginal was measured) so a teardown that does *not* happen is as visible in the logs as one that does.
        """
        if self._whole_card_declined_notified.get(job.model or "", False):
            return
        self._whole_card_declined_notified[job.model or ""] = True
        weights = forecast.weights_mb
        total = forecast.total_vram_mb
        share = f"{(weights / total) * 100:.0f}%" if weights is not None and total else "unknown"
        logger.opt(colors=True).info(
            "<fg #7b7d7d>Declined a whole-card residency for {}: "
            f"its weights (~{weights or 0:.0f}MB, "
            f"{share} of the {total or 0:.0f}MB card) do not dominate the device and the per-context overhead is "
            f"unmeasured (using the conservative first-context fallback), so a teardown demand cannot be trusted. "
            f"Serving it co-resident via model eviction instead of reserving the card.</>",
            job.model,
        )

    def _log_whole_card_reduction_suppressed(
        self,
        job: ImageGenerateJobPopResponse,
        forecast: StreamForecast,
        *,
        live_inference_processes: int,
    ) -> None:
        """Record (once per model) that a process-count-reduction claim was refused for want of a remedy.

        The reduction branch asks for idle sibling *processes* to be stopped. Where the budget already sizes
        at least as many co-resident contexts as are running, and the shortfall is within the charges no
        inference teardown reclaims, stopping siblings buys the head nothing: the deficit is the safety
        footprint, the service lanes' contexts, and the disaggregated image lane's decode spike, which a
        teardown removes only by stopping the lanes the work runs on. Names the figures behind that refusal so
        a residency that does *not* happen is as visible as one that does. Latched per model, so a head
        re-asking every scheduling tick discloses once rather than at the tick rate.
        """
        if self._whole_card_reduction_suppressed_notified.get(job.model or "", False):
            return
        self._whole_card_reduction_suppressed_notified[job.model or ""] = True
        weights = forecast.weights_mb or 0.0
        floor = forecast.base_reserve_mb if forecast.base_reserve_mb is not None else forecast.reserve_mb
        after_evict = forecast.free_after_model_evict_mb or 0.0
        logger.opt(colors=True).info(
            "<fg #7b7d7d>Refused a whole-card process-count reduction for {}: "
            f"its weights (~{weights:.0f}MB) plus the {floor:.0f}MB floor exceed the {after_evict:.0f}MB "
            f"siblings-present figure by {max(0.0, weights + floor - after_evict):.0f}MB, but "
            f"{forecast.unreclaimable_charge_mb:.0f}MB of that figure is safety, service-lane and decode "
            f"charges no inference teardown reclaims, and the budget already holds "
            f"{forecast.max_resident_processes()} contexts against {live_inference_processes} live. "
            f"Serving it co-resident instead of reserving the card.</>",
            job.model,
        )

    def _exclusive_dispatch_suppression_active(self, device_index: int | None) -> bool:
        """Whether an exclusive over-budget admit currently withholds co-dispatch in ``device_index``'s scope.

        Suppression follows a live claim on the card, not the per-job ``admitted_exclusive`` flag: that flag is
        sticky for the life of the job because it also carries fault attribution and the over-budget step
        grace. Two claims qualify. An exclusive job actually sampling has its over-budget footprint on the card
        right now, so co-dispatch stays suppressed for its whole run (on a single-GPU host that is worker-wide,
        which is the intended conservatism). A staged exclusive job qualifies only while its whole-card
        residency is held or being established, since that is when the card has actually been given to it. A
        marked job with neither claim (its establishment deferred by the residency rate limiter, for instance)
        holds nothing and must not stop unrelated work from dispatching.
        """
        if self._job_tracker.has_exclusive_job_running(device_index):
            return True
        if not self._job_tracker.has_exclusive_job_in_progress(device_index):
            return False
        return self._exclusive_residency_live(device_index)

    def _exclusive_residency_live(self, device_index: int | None) -> bool:
        """Whether a whole-card residency is held or being established in ``device_index``'s scope.

        A residency record with a model set covers both phases: the model is recorded at the grant, which is
        when the teardown begins, and cleared only on restore. A card is asked about its own residency and
        about the card-agnostic worker-wide record, mirroring how an unattributed exclusive admit is treated as
        applying to every card.
        """
        if device_index is None:
            return self._whole_card_ledger.any_held()
        return any(
            (state := self._whole_card_ledger.get(key)) is not None and state.model is not None
            for key in (device_index, None)
        )

    def _head_takes_exclusive_claim(self, job: ImageGenerateJobPopResponse, device_index: int | None) -> bool:
        """Whether an unmarked dispatch head takes the pending exclusive claim on ``device_index`` for its model.

        Both demand paths step past a job waiting for auxiliary files, so the card can be granted to a job queued
        behind such a head. Once the files land the head is the dispatch head again, and the pending claim of the
        job behind it suppresses the head. The dispatch walk does not reach past an idle resident head to a job of
        the same model, so neither job runs. The claim was made for the card's residency, and a head of that
        model serves the same residency, so the head takes the claim and the job behind it is marked again when
        it next claims the card.

        The head does not take the claim while an exclusive job is sampling in scope, while the card holds no
        residency for the head's model, or while any pending claim in scope is for another model, is
        unattributed, or is an over-budget admit, whose mark isolates that one job for its whole life.

        Args:
            job: The dispatch head, before the suppression check.
            device_index: The dispatch's routing scope, the same scope the claims were marked with.
        """
        if job.model is None or self._job_tracker.is_admitted_exclusive(job):
            return False
        if self._job_tracker.has_exclusive_job_running(device_index):
            return False
        if not self._whole_card_ledger.holds_model_on_card(job.model, device_index):
            return False
        claim_found = False
        for pending in self._job_tracker.jobs_pending_inference:
            tracked = self._job_tracker.get_tracked_job(pending.id_) if pending.id_ is not None else None
            if tracked is None or not tracked.admitted_exclusive:
                continue
            claim_device_index = tracked.admitted_exclusive_device_index
            if device_index is not None and claim_device_index is not None and claim_device_index != device_index:
                # Another card's claim does not suppress this card.
                continue
            if claim_device_index != device_index or pending.model != job.model or tracked.admitted_over_budget:
                return False
            claim_found = True
        return claim_found

    def _transfer_exclusive_claim_to_head(self, job: ImageGenerateJobPopResponse, device_index: int | None) -> None:
        """Move the pending exclusive claim on ``device_index`` to the dispatch head.

        The job behind the head loses its mark, so one job holds the card's claim at a time. See
        :meth:`_head_takes_exclusive_claim` for when the head takes it.
        """
        if job.model is None:
            raise ValueError(f"job.model is None ({job})")
        self._job_tracker.release_pending_exclusive_admits(job.model, device_index=device_index)
        self._job_tracker.mark_admitted_exclusive(job, device_index=device_index)
        logger.info(
            f"Moved the pending exclusive claim for {job.model} on card {device_index} to the dispatch head "
            f"{str(job.id_)[:8]}, which serves the same residency.",
        )

    def _note_exclusive_dispatch_suppression(
        self,
        job: ImageGenerateJobPopResponse,
        device_index: int | None,
    ) -> None:
        """Disclose (throttled per card scope) that an exclusive admit is holding this job's dispatch back."""
        if self._diagnostics.suppressed_count(f"exclusive_dispatch_suppression:{device_index}", ()) is None:
            return
        scope = "worker-wide" if device_index is None else f"device {device_index}"
        logger.debug(
            f"Dispatch of job {str(job.id_)[:8]} ({job.model}) is held {scope}: an exclusively-admitted "
            "over-budget job holds the card.",
        )

    def _whole_card_convergence_blockers(
        self,
        head_process: HordeProcessInfo,
        device_index: int | None,
    ) -> list[tuple[int, str]]:
        """Return idle sibling processes still holding a queued model while a whole-card head is parked.

        Returns ``(process_id, model)`` for each inference process other than the head's own holder that is
        idle (not busy), pinned to ``device_index`` when scoped, and holds a model that is still queued. The
        whole-card convergence is meant to have torn these siblings down (sparing only the head's holder), so
        finding any while the head is still parked is the fingerprint of a teardown that did not collapse the
        pool. Read-only; used only to explain a stalled dispatch.
        """
        queued_models = {
            job.model
            for job in (*self._job_tracker.jobs_pending_inference, *self._job_tracker.jobs_in_progress)
            if job.model is not None
        }
        return convergence_blockers(
            self._process_map.values(),
            head_process_id=head_process.process_id,
            device_index=device_index,
            queued_models=queued_models,
        )

    def _whole_card_lane_blockers(self, device_index: int | None) -> list[str]:
        """Return the service lanes the teardown gate is still waiting on while a whole-card head is parked.

        Mirrors the lane legs of the ledger's ``teardown_complete``: a lane whose pause this residency requires
        and whose process is still on the card. The component lane always qualifies when the residency's card
        hosts it; the post-processing lane only when its bare context cannot share the card with the weights.
        Read-only; used only to explain a stalled dispatch.
        """
        lanes: list[str] = []
        if (
            self._residency_should_pause_component_lane(device_index)
            and self._process_map.num_component_processes(device_index=device_index) > 0
        ):
            lanes.append("the component lane")
        forecast = self._whole_card_ledger.state_for(device_index).forecast
        if (
            forecast is not None
            and self._residency_should_pause_post_process(device_index)
            and not self._post_process_context_fits_with_residency(forecast, device_index=device_index)
            and self._process_map.num_post_process_processes(device_index=device_index) > 0
        ):
            lanes.append("the post-processing lane")
        return lanes

    def is_whole_card_residency_active(self) -> bool:
        """Whether any card currently holds a whole-card residency lease (its cooldown still running).

        Counts a rung-1 run as well as a rung-2 residency, so the job popper's large-model re-entry cooldown
        opens between runs as it does between teardowns. It asks this every pop cycle: the lease is up exactly
        when this returns False (no card holds a grant).
        """
        return self._whole_card_ledger.any_held()

    def _released_model_return_is_paced(self) -> bool:
        """Return whether the large-model re-entry cooldown paces a released rung-2 model's return to its card.

        The cooldown and its idle escape are worker-wide, so the pacing acts only on a host with one card
        (:meth:`released_teardown_copies`). An early release of a drained residency is safe only where the pacing
        acts, because elsewhere the released model's next job can re-establish the teardown at once.
        """
        return not self._multi_gpu_routing_active

    def released_teardown_copies(self) -> ReleasedTeardownCopies:
        """Return the lanes holding a model left behind by a released rung-2 residency, and the release counts.

        The job popper's large-model re-entry cooldown reads this. A restore keeps the released model's weights on
        its lane, and a job for that model needs a new establishment, so the cooldown does not count such a copy
        as a very-large model in play. Each counted release also opens the cooldown.

        On a host with more than one card the returned lanes and counts are empty. The cooldown and its idle escape are
        worker-wide, so a card whose only offered work is the released model would wait for the whole cooldown while
        another card keeps the worker busy.
        """
        if not self._released_model_return_is_paced():
            return ReleasedTeardownCopies(process_ids=frozenset(), releases_by_model={})
        left_behind = frozenset(
            process_info.process_id
            for process_info in self._process_map.values()
            if process_info.loaded_horde_model_name is not None
            and process_info.loaded_horde_model_name
            == self._whole_card_ledger.released_teardown_model(self._routing_device_index(process_info))
        )
        return ReleasedTeardownCopies(
            process_ids=left_behind,
            releases_by_model=self._whole_card_ledger.teardown_release_counts(),
        )

    def whole_card_pop_claim(self) -> WholeCardPopClaim | None:
        """Return the standing whole-card claim over the pop offer, or None when the pool is unclaimed.

        The typed answer to the only question intake asks about a residency: is one claiming the offer, and
        for which model. While a claim stands the worker advertises exactly that model, so the horde stops
        sending work whose arrival would force the resident weights back to host RAM or off the card. The
        claim's end conditions live with the residency (``WholeCardResidencyLedger.pop_claim``); intake only
        reads it.

        Two conditions keep the claim off hosts it would harm. It is skipped entirely on a host with more than
        one card runtime, whatever each card serves, because a residency is per-card and holding the whole
        worker's intake to one card's model would starve the others. It is also skipped when the operator has
        set the maximum hold to zero, which disables the claim along with the cap that bounds it. A claim whose
        model earns below the rest of its card is withheld under the operator's policy (see
        :meth:`_standing_pop_claim`).
        """
        if self._multi_gpu_routing_active:
            self._pop_claim_tracker.disclose_skipped_on_multi_gpu(any_held=self._whole_card_ledger.any_held())
            return None
        return self._standing_pop_claim()

    def _standing_pop_claim(self) -> WholeCardPopClaim | None:
        """The claim :meth:`whole_card_pop_claim` reports, read without its multi-GPU disclosure.

        This is the one read point of the claim. The offer (through :meth:`whole_card_pop_claim`), the resident
        bypass in :meth:`get_next_job_and_process`, the admission snapshot's ``pop_claim_model`` (which
        ``pricing.copy_belongs_to_dominant_run`` reads for retention) and the card earning tally all read the
        claim here. A claim withheld by :func:`pop_claim_hold_decision` is therefore withheld from every one of
        them together.
        """
        hold = self._pop_claim_hold()
        if hold is None or hold.decision.withheld:
            return None
        return hold.claim

    def withheld_pop_claim_model(self) -> str | None:
        """Return the model whose pop claim a held grant would hold but is withheld, or None.

        The job popper's large-model governor reads it to keep that model out of the offer while it holds the
        card, so jobs for other models taken meanwhile are not left waiting behind a stream of its jobs.
        """
        hold = self._pop_claim_hold()
        # Only a model that earns below the rest is paced. A model left out of the offer returns under the
        # offer's own rule.
        if hold is None or hold.decision.reason is not PopClaimHoldReason.WITHHELD_BELOW_THE_REST:
            return None
        return hold.claim.model

    def pop_claim_pacing_exempt(self, model: str) -> bool:
        """Return whether the policy or an exemption holds the card for ``model`` whatever it earns.

        The job popper's large-model governor reads it for each paced model, so a change of
        ``whole_card_claim_policy`` or ``whole_card_claim_always_models`` returns a paced model at once.
        """
        if self._whole_card_claim_policy() is WholeCardClaimPolicy.ALWAYS:
            return True
        return self._pop_claim_exemption(model) is not None

    def _low_earning_return_seconds(self) -> float:
        """Return the operator's ``whole_card_low_earning_return_seconds``, for the withheld line."""
        return float(self._runtime_config.bridge_data.whole_card_low_earning_return_seconds)

    def _held_grant_pop_claim(self) -> WholeCardPopClaim | None:
        """Return the claim a held grant has over the pop offer before the earning policy is applied."""
        if self._multi_gpu_routing_active:
            return None
        max_hold_seconds = self._whole_card_max_hold_seconds()
        if max_hold_seconds <= 0.0:
            return None
        now = self._clock()
        for device_index, _state in self._whole_card_ledger.held():
            claim = self._whole_card_ledger.pop_claim(
                device_index,
                now=now,
                max_hold_seconds=max_hold_seconds,
            )
            if claim is not None:
                return claim
        return None

    def _pop_claim_hold(self) -> PopClaimHold | None:
        """Return a held grant's claim with its measured value and whether it is withheld, or None without one.

        A scheduler without a card earning accumulator reads every verdict as unmeasured, so its claims stand.
        """
        claim = self._held_grant_pop_claim()
        if claim is None:
            return None
        value = self._pop_claim_value(claim)
        return PopClaimHold(claim=claim, value=value, decision=self._pop_claim_decision(claim, value))

    def _pop_claim_decision(
        self, claim: WholeCardPopClaim, value: PopClaimValue | None = None
    ) -> PopClaimHoldDecision:
        """Return whether ``claim`` is withheld and why, reading its value when ``value`` is not given."""
        verdict = (value if value is not None else self._pop_claim_value(claim)).verdict
        return pop_claim_hold_decision(
            policy=self._whole_card_claim_policy(),
            verdict=verdict,
            exemption=lambda: self._pop_claim_exemption(claim.model),
            held_back_from_offer=self._claimed_model_held_back_from_offer(claim.model),
        )

    def _claimed_model_held_back_from_offer(self, model: str) -> bool:
        """Return whether the offer leaves ``model`` out because no card can serve its smallest legal job.

        It is the offer's own test (``held_back_from_offer`` over ``model_serviceability_verdicts``, with the
        providers the popper is given), read without a size cap as the offer's hold-back reads it.
        """
        if not self._card_runtimes:
            return False
        verdicts = model_serviceability_verdicts(
            model,
            card_runtimes=self._card_runtimes,
            model_metadata=self._model_metadata,
            admission_baseline_provider=self.serviceability_baseline_mb,
            max_pixels=None,
            whole_card_seat_provider=self.whole_card_seat,
            fixed_reserved_vram_mb_by_card=self.fixed_reserved_vram_mb_by_card(),
        )
        return held_back_from_offer(verdicts)

    def _disclose_pop_claim_edge(self) -> None:
        """Log the claim's engage, release or withheld line when the claim changed since the last call."""
        claim = self.whole_card_pop_claim()
        hold = self._pop_claim_hold() if claim is None else None
        self._pop_claim_tracker.disclose_edge(
            claim,
            now=self._clock(),
            value_of=self._pop_claim_value,
            decision_of=self._pop_claim_decision,
            withheld=hold if hold is not None and hold.decision.withheld else None,
            low_earning_return_seconds=self._low_earning_return_seconds(),
        )

    def _whole_card_claim_policy(self) -> WholeCardClaimPolicy:
        """Return the operator's ``whole_card_claim_policy``.

        A value that is not a policy member reads as the default.
        """
        configured = self._runtime_config.bridge_data.whole_card_claim_policy
        return configured if isinstance(configured, WholeCardClaimPolicy) else WholeCardClaimPolicy.WHEN_IT_PAYS

    def _pop_claim_exemption(self, model: str) -> PopClaimExemption | None:
        """Return the exemption that keeps ``model``'s claim whatever it earns, or None.

        The listed models come from ``whole_card_claim_always_models``. A pin counts while the model pool is
        enabled, since a pin seats a model only then. The constrained lane is the offer's own test
        (``constrained_max_power`` over ``model_serviceability_verdicts``, with the providers the popper is
        given), read at the card's configured ``max_power``.
        """
        bridge_data = self._runtime_config.bridge_data
        listed = bridge_data.whole_card_claim_always_models
        if isinstance(listed, list) and model in listed:
            return PopClaimExemption.LISTED
        pool = bridge_data.model_pool
        if pool.enabled is True and any(entry.name == model for entry in pool.pinned):
            return PopClaimExemption.POOL_PIN
        # Without a card runtime the offer's constrained-lane test does not mark any model constrained either.
        card_runtime = next(iter(self._card_runtimes.values()), None)
        if card_runtime is None:
            return None
        verdicts = model_serviceability_verdicts(
            model,
            card_runtimes=self._card_runtimes,
            model_metadata=self._model_metadata,
            admission_baseline_provider=self.serviceability_baseline_mb,
            max_pixels=max_power_to_pixels(card_runtime.config.max_power),
            whole_card_seat_provider=self.whole_card_seat,
            fixed_reserved_vram_mb_by_card=self.fixed_reserved_vram_mb_by_card(),
        )
        if constrained_max_power(verdicts) is not None:
            return PopClaimExemption.CONSTRAINED_LANE
        return None

    def _pop_claim_value(self, claim: WholeCardPopClaim) -> PopClaimValue:
        """Return the measured value of ``claim`` on its card, read from the card earning accumulator.

        The whole-card ledger keys a single-card host by ``None``, and the earning store keys every card by the
        lane's device index. A claim stands only on a host with at most one card runtime, so a ``None`` key is
        that runtime's card.
        """
        card_index = claim.device_index if claim.device_index is not None else next(iter(self._card_runtimes), 0)
        if self._card_earning is None:
            return PopClaimValue(card_index=card_index, rate=None, verdict=PopClaimValueVerdict.UNMEASURED)
        now = self._clock()
        last_restart = self._card_earning.last_restart
        key = (claim.model, card_index)
        reused = self._pop_claim_value_reuse.get(key)
        if (
            reused is not None
            and reused.restart is last_restart
            and 0.0 <= now - reused.read_at < CARD_EARNING_READ_REUSE_SECONDS
        ):
            return reused.value
        rate = self._card_earning.rate(model=claim.model, device_index=card_index)
        value = PopClaimValue(card_index=card_index, rate=rate, verdict=pop_claim_value_verdict(rate))
        self._pop_claim_value_reuse[key] = _ReusedPopClaimValue(value=value, read_at=now, restart=last_restart)
        return value

    def note_whole_card_pop_outcome(self, *, served: bool) -> None:
        """Record what a pop taken under the standing claim came back with (the empty-pop evidence).

        Called by the popper once per concluded attempt made under a claim, never for an attempt that failed
        to reach the horde: a request that errored says nothing about whether the resident model has demand.
        A run of empty answers releases the claim early, which is what stops a resident model nobody wants
        from holding the whole pool until the maximum hold expires.
        """
        claim = self.whole_card_pop_claim()
        if claim is None:
            return
        released = self._whole_card_ledger.note_pop_outcome(
            claim.device_index,
            served=served,
            now=self._clock(),
        )
        if released:
            self._pop_claim_tracker.note_empty_pop_release()

    def whole_card_residency_grace_active(self) -> bool:
        """Whether a residency is establishing or restoring, so a held queue is intentional rather than a wedge.

        Read by the recovery supervisor. Each granted window holds for its own bounded duration; how often a card
        may open one is governed at admission by the rolling grace budget.
        """
        return self._whole_card_ledger.grace_active(
            now=self._clock(),
            establish_grace_seconds=WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
            restore_grace_seconds=WHOLE_CARD_RESTORE_GRACE_SECONDS,
        )

    def whole_card_governor_defer_active(self) -> bool:
        """Whether a churn governor is deferring a head's establishment, so an idle card with work is chosen.

        Read by the recovery supervisor. The record counts for at most the establish-rate limiter's window, the
        longest the limiter can hold one head off, so a record nobody clears still leaves the wedge assessment
        reachable.
        """
        return self._whole_card_ledger.any_governor_defer_active(now=self._clock())

    def heavy_head_load_grace_active(self) -> bool:
        """Whether a heavy head admitted off the whole-card path is still inside its bounded load window.

        Read by the recovery supervisor: such a head bypasses the establish grace yet its load holds the queue.
        """
        return self._head_admission.heavy_head_load_grace_active(HEAVY_HEAD_LOAD_GRACE_SECONDS)

    def card_residency(self, device_index: int | None) -> tuple[str | None, str]:
        """Return ``(model, phase)`` for the whole-card residency held on ``device_index`` (per-card view).

        ``model`` is None when this card holds no residency; otherwise ``phase`` is ``establishing`` while the
        establish grace is still in effect, else ``holding``; this is the same phase split the worker-wide
        :meth:`whole_card_residency_state` reports. The single-GPU worker-wide residency lives under the
        ``None`` key, so a single-GPU caller reads it by passing ``device_index=None``. Reads without creating:
        a card with no residency is left absent from the map.
        """
        model, phase = self._whole_card_ledger.phase(
            device_index,
            now=self._clock(),
            establish_grace_seconds=WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
        )
        if model is None:
            return None, ""
        return model, str(phase)

    def whole_card_residency_state(self) -> WholeCardResidencyState:
        """Return a read-only view of the whole-card residency posture, for the status snapshot/TUI.

        ``possible`` is config + topology only (feature on, the VRAM budget on, and something is actually
        tear-down-able: more than one inference process, or a safety process that can be moved off-GPU);
        it powers the operator heads-up so a teardown is not a surprise. The remaining fields describe a
        residency that is currently held (its model, the establish/hold phase, the reduced process count,
        the safety-pause state, the establishing forecast's hard numbers for the detailed view, and the claim
        it holds over the pop offer or the reason its last claim ended).
        Tolerant of partially-mocked config (used in tests that build snapshots): config flags are read
        with boolean coercion so a non-bool never leaks a truthy Mock into ``possible``.
        """
        bridge_data = self._runtime_config.bridge_data
        enabled = self._whole_card_residency_enabled()
        budget_on = bridge_data.enable_vram_budget is True
        safety_off_enabled = bool(self._whole_card_safety_off_gpu_enabled())
        multi_process = self._max_inference_processes > 1
        possible = enabled and budget_on and (multi_process or safety_off_enabled)

        # Represent the posture with the first held rung-2 residency (single-GPU has at most one). A rung-1 run
        # tears nothing down, so it has no phase, target or safety move to show; its claim over the offer is
        # reported below like any other.
        held = self._whole_card_ledger.teardown_held()
        representative_index, representative = held[0] if held else (None, None)
        model = representative.model if representative is not None else None
        active = model is not None
        forecast = representative.forecast if representative is not None else None
        now = self._clock()

        phase = ""
        cooldown_remaining: float | None = None
        processes_target = 0
        weights_mb = reserve_mb = free_now_mb = free_if_alone_mb = None
        max_resident_processes: int | None = None
        if active and representative is not None:
            establishing = (
                representative.established_at != 0.0
                and (now - representative.established_at) < WHOLE_CARD_ESTABLISH_GRACE_SECONDS
            )
            phase = "establishing" if establishing else "holding"
            cooldown_remaining = max(0.0, representative.cooldown_until - now)
            if forecast is not None:
                weights_mb = forecast.weights_mb
                reserve_mb = forecast.reserve_mb
                free_now_mb = forecast.free_now_mb
                free_if_alone_mb = forecast.free_if_alone_mb
                max_resident_processes = self._whole_card_ledger.effective_target(representative)
            processes_target = max_resident_processes or 1

        total_vram_mb = (
            forecast.total_vram_mb
            if forecast is not None
            else self._process_map.get_reported_total_vram_mb(device_index=representative_index)
        )

        # The claim is a separate fact from the residency: a card can hold a model without narrowing the
        # offer to it, and the offer is what an operator watching models come and go actually sees change.
        pop_claim = self.whole_card_pop_claim()
        # The held grant's claim with its value and policy decision, whether it stands or is withheld.
        hold = self._pop_claim_hold()
        withheld = hold if hold is not None and hold.decision.withheld else None
        pop_claim_release = (
            self._pop_claim_tracker.recent_release(now) if pop_claim is None and withheld is None else None
        )
        pop_claim_value = hold.value if hold is not None else None

        return WholeCardResidencyState(
            possible=possible,
            enabled=enabled,
            safety_off_gpu_enabled=safety_off_enabled,
            cooldown_seconds=self._whole_card_cooldown_seconds(),
            per_process_overhead_mb=self._per_process_overhead_mb(representative_index),
            total_vram_mb=total_vram_mb,
            active=active,
            model=model,
            phase=phase,
            safety_paused=bool(self._process_lifecycle.is_safety_gpu_paused),
            processes_now=self._process_map.num_loaded_inference_processes(),
            processes_target=processes_target,
            processes_max=self._max_inference_processes,
            cooldown_remaining_seconds=cooldown_remaining,
            pop_claim_model=pop_claim.model if pop_claim is not None else None,
            pop_claim_remaining_seconds=max(0.0, pop_claim.expires_at - now) if pop_claim is not None else None,
            pop_claim_release=pop_claim_release.value if pop_claim_release is not None else None,
            pop_claim_card_index=pop_claim_value.card_index if pop_claim_value is not None else None,
            pop_claim_verdict=pop_claim_value.verdict.value if pop_claim_value is not None else None,
            pop_claim_withheld_model=withheld.claim.model if withheld is not None else None,
            pop_claim_hold_reason=hold.decision.reason.value if hold is not None else None,
            pop_claim_exemption=(
                hold.decision.exemption.value if hold is not None and hold.decision.exemption is not None else None
            ),
            weights_mb=weights_mb,
            reserve_mb=reserve_mb,
            free_now_mb=free_now_mb,
            free_if_alone_mb=free_if_alone_mb,
            max_resident_processes=max_resident_processes,
        )

    def _serving_under_whole_card(self, model: str | None, device_index: int | None) -> bool:
        """Whether a whole-card grant of either rung for ``model`` is held on the card a job is dispatched to.

        Recorded per job at dispatch so a cost analysis can separate work served under a grant from other work
        of the same shape. Only a rung-2 grant gives the job the card to itself. A grant held for a different
        model is not this job's, so it reads False.
        """
        if model is None:
            return False
        return self._whole_card_ledger.state_for(device_index).model == model

    # ---- end whole-card exclusive residency -------------------------------------------------------------

    def _scale_sparing(
        self,
        target: int,
        *,
        device_index: int | None,
        protected_model: str | None,
        spared_process_id: int | None,
    ) -> int:
        """Scale the inference pool, naming a spared slot only when this caller holds one.

        The spare is an optional extra on top of the model-name protection: a residency that has no slot of
        its own committed yet (its head is resident somewhere, or the caller is a convergence with nothing
        pre-staged) asks for exactly the shrink it always did.
        """
        if spared_process_id is None:
            return self._process_lifecycle.scale_inference_processes(
                target,
                device_index=device_index,
                protected_model=protected_model,
            )
        return self._process_lifecycle.scale_inference_processes(
            target,
            device_index=device_index,
            protected_model=protected_model,
            spared_process_id=spared_process_id,
        )

    def _resident_safety_charge_mb(self, device_index: int | None) -> float:
        """The device charge of a safety context this card's residency is leaving where it is.

        A whole-card residency only reaches sole residency where it actually moves safety off the card. Where
        the configuration keeps safety on-GPU (:meth:`_residency_should_pause_safety` is False) and safety is
        still holding its context, the residency's structural sole-residency figure over-states the room the
        head will find by :meth:`_safety_footprint_mb`, so that charge is what a caller leaning on the
        figure must price back out. Zero once safety is off-GPU, or where this residency is going to move it.
        """
        if not self._safety_on_gpu_permitted:
            return 0.0
        if self._residency_should_pause_safety(device_index):
            return 0.0
        if self._process_lifecycle.is_safety_gpu_paused:
            return 0.0
        return self._safety_footprint_mb()

    def dispatch_hold_liveness_active(self) -> bool:
        """Whether the head's residency hold has a live remedy and is inside its liveness bound.

        A residency-reconciliation hold is a deliberate scheduler state with its own escalation: the arbiter's
        reclaim rungs, the idle-context teardown after its grace, and the measured-load probe after the head
        starvation clock. An idle card with pending work is exactly the shape a structural wedge is read from,
        so without this the recovery supervisor answers a working hold with pool resets and, past its own
        budget, faults the head the gate was about to admit. While true the wedge assessment must not act.

        Two things end it. A hold with a live remedy is bounded by
        :data:`~horde_worker_regen.process_management.scheduling.ledgers.dispatch_holds.DISPATCH_HOLD_LIVENESS_SECONDS`,
        so a hold that never resolves still reaches the supervisor. A hold whose latest pass left no remedy live
        (:attr:`HoldRemedy.NONE`, recorded by the gate from that pass's verdict) ends it at once, since waiting
        cannot release it and the bound is longer than the 150 s deadline the horde sets on some jobs. Public: read
        by the recovery coordinator's wedge assessment.
        """
        liveness = self.dispatch_hold_liveness_seconds()
        return liveness is not None and liveness.active

    def dispatch_hold_liveness_seconds(self) -> HoldLiveness | None:
        """The head's hold age, its liveness bound and its live remedy, or None when the head is not held.

        Read by the recovery coordinator to say, once per edge, how long it is deferring to the hold and why that
        deferral ended.
        """
        head = self._job_tracker.undispatched_head()
        if head is None or head.id_ is None:
            return None
        return self._dispatch_holds.liveness(str(head.id_))

    def _dispatch_hold_has_no_remedy(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether the dispatch gate's latest pass held ``job`` with no remedy left.

        The whole-card demand paths read this so a residency released for this head is not granted again. Each
        gate pass records the remedy anew, so a later pass with a live remedy lets the head claim the card again.
        """
        if job.id_ is None:
            return False
        liveness = self._dispatch_holds.liveness(str(job.id_))
        return liveness is not None and not liveness.remedy.live

    def ram_reclaim_cycle_grace_active(self) -> bool:
        """Whether a deliberate RAM-reclaim process cycle is still inside its bounded respawn/preload window.

        When the RAM budget cannot fit the next head and cycles an idle slot to return allocator-retained
        RAM to the OS (:meth:`_replace_stale_ram_unload_process`), the slot respawns and the head must then
        preload onto it. The queue is unservable across that window, but by the worker's own deliberate,
        bounded action, not a wedge. While true the recovery supervisor must not treat the held queue as a
        structural wedge and fault the servable backlog. Bounded by ``RAM_RECLAIM_CYCLE_GRACE_SECONDS`` so a
        cycle that genuinely never recovers still trips the supervisor. Public: read by the process manager's
        wedge assessment.
        """
        return self._ram_reclaim.cycle_grace_active()

    def _head_ending_drained_residency(
        self,
        *,
        residency_model: str | None,
        device_index: int | None,
    ) -> ImageGenerateJobPopResponse | None:
        """Return the queued job of another model that a drained teardown residency on the card yields to, or None.

        Where the released model's return is paced (:meth:`_released_model_return_is_paced`), the job is the card's
        undispatched head (:meth:`_undispatched_head_for_card`), the first job in pop order that could take a lane
        on the card now. Whether its model is loaded does not matter. A model that is not loaded cannot load while
        the residency holds the card, so the head does not become ready by waiting. A job that waits for its
        auxiliary files is passed over, because it could not be dispatched after the release, and the residency's
        model can still be popped and served meanwhile.

        Elsewhere a job for the released model can re-establish the teardown as soon as it is popped, so the
        residency yields only to a head that can be served as soon as the card is released. That is the worker's
        undispatched head with its model on a lane of this card that can accept a job.
        """
        if self._released_model_return_is_paced():
            card_head = self._undispatched_head_for_card(device_index)
            if card_head is None or card_head.model is None or card_head.model == residency_model:
                return None
            return card_head
        head = self._job_tracker.undispatched_head()
        if head is None or head.model is None or head.model == residency_model:
            return None
        seat = self.resident_process_for_job(head)
        if seat is None or not seat.can_accept_job():
            return None
        return head if device_index is None or seat.device_index == device_index else None

    def _reconcile_worker_shed_to_pool(self) -> None:
        """Realign the RAM governor's worker-wide shed record with the live inference-process count.

        The RAM governor records a worker-wide shed so its own restore can grow the pool back once RAM
        proves headroom. When a different mechanism grows the pool instead (the whole-card residency
        restore), that record would otherwise persist as a stale claim that the pool is still short of
        plan, and while the host stays under its RAM floor the governor re-sheds the pool the residency
        just regrew. Recompute the record from the live count against the recorded plan: drop it once the
        pool is back at (or above) plan, otherwise set the shortfall to the true remaining gap. A no-op on a
        multi-GPU host, whose reduction tracks per-card shedding rather than a worker-wide record.
        """
        worker_shed = self._ram_governor_state.worker_shed
        if worker_shed is None:
            return
        loaded = self._process_map.num_loaded_inference_processes()
        if loaded >= worker_shed.planned_process_count:
            self._ram_governor_state.worker_shed = None
        else:
            worker_shed.shed_process_count = worker_shed.planned_process_count - loaded

    # ---- head-of-queue admission state -------------------------------------------------------------------
    # The starvation clock, the RAM-defer barrier, the safety-recovery hold, the missing-model latch and the
    # dispatch-stall diagnostic. The state and its step decisions live in
    # :mod:`horde_worker_regen.process_management.scheduling.ledgers.head_admission`; the log lines, ledger
    # events and actuations stay here.

    @property
    def head_admission(self) -> HeadAdmissionLedger:
        """Clocks, latches and records about the head of the queue's admission."""
        return self._head_admission

    def preload_admission_for_job(self, job: ImageGenerateJobPopResponse | None) -> LatestPreloadAdmission | None:
        """Return the latest preload pass's decision for ``job``, or None when that pass did not decide one."""
        if job is None or job.id_ is None:
            return None
        return self._head_admission.preload_admission_for(str(job.id_))

    def _update_head_starvation_timer(
        self,
        head_job: ImageGenerateJobPopResponse | None,
        snapshot: SchedulingSnapshot,
    ) -> None:
        """Track how long the current head-of-queue job has been stuck with a card that can seat it idle.

        On one card the clock runs only while no job is in progress, including one whose slot is unclassified.
        On a multi-GPU worker it runs while a card that can seat the head (``preload.cards_able_to_seat``, read
        from the cycle's ``snapshot``) is without a job in progress, since a job on another card does not free room
        on that one. It resets whenever the head changes, so it measures this head's wait, not the queue's age.
        """
        head_id = str(head_job.id_) if head_job is not None and head_job.id_ is not None else None
        head = snapshot.queue.jobs.get(head_id) if head_id is not None else None
        if head is None or not self._multi_gpu_routing_active:
            work_in_progress = len(self._job_tracker.jobs_in_progress) > 0
        else:
            head_cards = cards_able_to_seat(snapshot, head)
            cards_with_work = {card for card in head_cards if self._jobs_in_progress_on_card(card)}
            work_in_progress = head_waits_behind_work(head_cards, cards_with_work)
        self._head_admission.track_head_starvation(head_id, work_in_progress=work_in_progress)

    def _head_starved_seconds(self, job: ImageGenerateJobPopResponse) -> float:
        """Seconds this job has been the idle-device head, or 0.0 when it is not the tracked head."""
        return self._head_admission.starved_seconds(str(job.id_) if job.id_ is not None else None)

    def head_model_materializing(self) -> bool:
        """Return whether the head-of-queue inference job's model is actively loading onto an idle pool.

        True when nothing is in progress and the first not-yet-running queued job's model is in the model
        map's LOADING state (a preload is underway), or a missing-model recovery has just kicked a fresh
        preload for the head (the brief window between expiring the stale entry and the new LOADING state).
        A ready lane whose head model is still materialising is capacity in flight, not a wedge over a
        healthy pool: the recovery coordinator reads this to hold save-our-ship give-up off (bounded by the
        preload budget) so it does not fault a job the pool is in the middle of loading. Read-only.
        """
        pending = self._job_tracker.jobs_pending_inference
        if not pending:
            return False
        if self._process_map.has_inference_in_progress():
            return False
        head = self._job_tracker.undispatched_head()
        if head is None or head.model is None:
            return False
        return self._horde_model_map.is_model_loading(head.model) or self._missing_model_recovery_latched()

    def reconcile_head_starvation(self) -> None:
        """Stop the head-starvation clock once the job it times is no longer queued and waiting for dispatch.

        The clock times a job's wait for dispatch; a dispatched job's wait for clearance is clearance's own
        clock, and a job that finished or faulted waits for nothing. The process manager calls this every
        control-loop iteration: a scheduling cycle runs only while the queue holds work, so a clock whose job
        left an empty queue behind would otherwise keep the idle-fill breaker armed with no cycle to disarm it.
        """
        in_progress_ids = {str(job.id_) for job in self._job_tracker.jobs_in_progress}
        waiting_ids = {
            str(job.id_) for job in self._job_tracker.jobs_pending_inference if str(job.id_) not in in_progress_ids
        }
        if self._head_admission.reconcile_head_starvation(waiting_ids):
            self._disarm_idle_fill()

    def _clear_head_starvation_timer(self) -> None:
        """Reset the head-starvation clock and disarm idle fill after a preload that is progress for the head."""
        self._head_admission.clear_head_starvation()
        self._disarm_idle_fill()

    def _disarm_idle_fill(self) -> None:
        """Disarm the idle-fill breaker and restart its ladder so the next idle episode begins at rung 0."""
        if not self._state.wants_idle_fill_candidate:
            return
        self._state.wants_idle_fill_candidate = False
        self._state.idle_fill_rung = 0
        logger.info("Idle-fill disarmed: the head is no longer starved or no inference sibling is free")

    def _update_idle_fill_arm(self, bridge_data: reGenBridgeData) -> None:
        """Arm or disarm the idle-fill breaker from the head-starvation clock and free-sibling availability.

        Arms when a queue head has sat on an idle device past ``idle_fill_threshold_seconds`` while an inference
        sibling is free to run a fill job. The clock is zero while every card the head may use has a job in
        progress or the timed job has left the queue, so this is inert in steady state.
        """
        threshold = bridge_data.idle_fill_threshold_seconds
        starvation_since = self._head_admission.starvation_since
        waited_seconds = self._clock() - starvation_since
        starved_long_enough = threshold is not None and starvation_since > 0.0 and waited_seconds >= threshold
        has_free_sibling = self._process_map.get_first_available_inference_process() is not None
        if not (starved_long_enough and has_free_sibling):
            self._disarm_idle_fill()
            return
        if self._state.wants_idle_fill_candidate:
            return
        self._state.wants_idle_fill_candidate = True
        timed_job_id = self._head_admission.starvation_job_id
        head_model = next(
            (job.model for job in self._job_tracker.jobs_pending_inference if str(job.id_) == timed_job_id),
            None,
        )
        logger.info(f"Idle-fill armed: head job model {head_model} waited {waited_seconds:.0f}s for dispatch")

    def _govern_head_ram_defer(self, job: ImageGenerateJobPopResponse, *, made_reclaim_progress: bool) -> None:
        """Advance the head RAM-defer clock and latch, release or hard-cap the head-priority barrier.

        Reached only when the head-of-queue preload cannot fit system RAM and the RAM branch resolved to defer
        while a live job still holds memory (with no live consumer the caller best-effort admits instead, so
        the head never starves there). The step is decided by :meth:`HeadAdmissionLedger.govern_ram_defer`; a
        deliberate RAM-reclaim process cycle inside its grace suppresses the barrier so an actively resolving
        defer is never mistaken for starvation.
        """
        job_id = str(job.id_) if job.id_ is not None else None
        if job_id is None:
            return
        step = self._head_admission.govern_ram_defer(
            job_id,
            made_reclaim_progress=made_reclaim_progress,
            reclaim_grace_active=self.ram_reclaim_cycle_grace_active(),
        )
        if step is HeadRamDeferStep.RELEASE_BARRIER:
            self._release_head_priority_barrier(reason="reclaim progress")
        elif step is HeadRamDeferStep.DECLINE_HEAD:
            self._decline_head_priority_barrier(job)
        elif step is HeadRamDeferStep.ENGAGE_BARRIER:
            self._engage_head_priority_barrier(job)

    def _resolve_head_ram_defer(self, job: ImageGenerateJobPopResponse, *, reason: str) -> None:
        """Clear the RAM-defer clock and release the barrier once this head's preload is admitted."""
        job_id = str(job.id_) if job.id_ is not None else None
        if job_id is not None and self._head_admission.resolve_ram_defer(job_id):
            self._release_head_priority_barrier(reason=reason)

    def _engage_head_priority_barrier(self, job: ImageGenerateJobPopResponse) -> None:
        """Latch the head-priority dispatch barrier for a starved head (edge-triggered).

        While latched, :meth:`start_inference` withholds new dispatch to every slot but the head's own, so the
        running jobs drain to the no-live-consumer best-effort admit that finally seats the head.
        """
        job_id = str(job.id_) if job.id_ is not None else None
        if job_id is None or not self._head_admission.engage_barrier(job_id):
            return
        logger.opt(colors=True).warning(
            "<fg #f0beff>Head-of-queue model {} has been RAM-deferred behind live work for over "
            f"{HEAD_RAM_DEFER_BARRIER_SECONDS:.0f}s with reclaim freeing nothing; withholding new dispatch to "
            "other slots so the running jobs drain and the head can load.</>",
            job.model,
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.HEAD_PRIORITY_BARRIER_ENGAGED,
            job_id=job_id,
            reason="head RAM-deferred behind live work past the starvation bound",
            detail={"model": job.model},
        )

    def _release_head_priority_barrier(self, *, reason: str) -> None:
        """Release the head-priority dispatch barrier (edge-triggered) so normal dispatch resumes."""
        released_id = self._head_admission.release_barrier()
        if released_id is None:
            return
        logger.opt(ansi=True).info(
            f"<fg #f0beff>Head-priority dispatch barrier released ({reason}); resuming normal dispatch.</>",
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.HEAD_PRIORITY_BARRIER_RELEASED,
            job_id=released_id,
            reason=reason,
        )

    def _decline_head_priority_barrier(self, job: ImageGenerateJobPopResponse) -> None:
        """Fault a head the barrier could not unblock within the cap, then release the barrier.

        The fault is retryable and resource-classed through the existing job fault machinery so the horde
        reissues the job promptly, the least-destructive terminal path: no model quarantine and no ceiling
        hold, because the block is transient host-RAM pressure behind live work, not an unroutable model.
        """
        logger.opt(colors=True).warning(
            "<fg #f0beff>Head-of-queue model {} could not be admitted within "
            f"{HEAD_RAM_DEFER_BARRIER_CAP_SECONDS:.0f}s of holding the dispatch barrier; faulting it for "
            "reissue and releasing the barrier.</>",
            job.model,
        )
        self._job_tracker.handle_job_fault_now(
            job,
            is_resource_failure=True,
            retryable=True,
            fault_reason=(
                f"head-of-queue preload could not fit system RAM within "
                f"{HEAD_RAM_DEFER_BARRIER_CAP_SECONDS:.0f}s of holding new dispatch; reissuing"
            ),
            fault_origin=JobFaultOrigin.SCHEDULING_RECOVERY,
        )
        self._head_admission.clear_ram_defer(str(job.id_) if job.id_ is not None else None)
        self._release_head_priority_barrier(reason="hard-cap decline")

    def _reconcile_head_priority_barrier(self, head_job: ImageGenerateJobPopResponse | None) -> None:
        """Clear the RAM-defer clock and release the barrier when their head is no longer the queue front.

        A head that dispatched, faulted, or was cancelled by the horde is no longer at the front, so its
        barrier must not outlive it and hold dispatch for a job that has departed.
        """
        head_id = str(head_job.id_) if head_job is not None and head_job.id_ is not None else None
        if self._head_admission.reconcile_to_head(head_id):
            self._release_head_priority_barrier(reason="head departed")

    def _safety_recovery_hold_active(self, target_device_index: int | None) -> bool:
        """Whether a crash-looping safety pool on a saturated card is holding new preload admissions here.

        The hold engages when the safety pool is crash-looping and a safety GPU start is deferred for want of
        device headroom, for a preload that would land on the same card as that deferred start (a single-GPU
        worker holds worker-wide). While held it nudges idle reclaim toward the card so it can drain and the
        safety pool can start. It releases when the pool starts or its crash-loop signal clears, and expires at
        :data:`SAFETY_RECOVERY_HOLD_TTL_SECONDS` (logged CRITICAL so a stuck safety pool is loud), latching the
        episode so a permanently stuck pool does not re-hold one preload per TTL window. The lifecycle reads are
        ``is True``-guarded so a mocked lifecycle never trips the hold.
        """
        crash_looping = (
            self._process_lifecycle.safety_pool_failing is True
            and self._process_lifecycle.has_pending_safety_starts() is True
        )
        targets_card = crash_looping and (
            target_device_index is None
            or target_device_index in self._process_lifecycle.pending_safety_start_device_indices()
        )
        step = self._head_admission.recovery_hold_step(crash_looping=crash_looping, targets_card=targets_card)
        if step is SafetyRecoveryHoldStep.RELEASED:
            self._release_safety_recovery_hold(reason="safety pool started or recovered")
            return False
        if step is SafetyRecoveryHoldStep.ENGAGED:
            self._engage_safety_recovery_hold(target_device_index)
            return True
        if step is SafetyRecoveryHoldStep.EXPIRED:
            self._expire_safety_recovery_hold(target_device_index)
            return False
        return step is SafetyRecoveryHoldStep.HOLDING

    def _engage_safety_recovery_hold(self, target_device_index: int | None) -> None:
        """Announce the safety-recovery admission hold once and nudge idle reclaim so the card can drain."""
        logger.opt(ansi=True).warning(
            "<fg #f0beff>Safety pool is crash-looping while its GPU start is deferred on a saturated card; "
            "holding new inference preloads and reclaiming idle VRAM so the card can drain for safety.</>",
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.SAFETY_RECOVERY_HOLD_ENGAGED,
            reason="safety pool crash-looping with a deferred GPU start on a saturated card",
            detail={"device_index": target_device_index},
        )
        self.unload_models(under_pressure=True)

    def _release_safety_recovery_hold(self, *, reason: str) -> None:
        """Announce the release of an engaged safety-recovery admission hold (edge-triggered)."""
        logger.opt(ansi=True).info(
            f"<fg #f0beff>Safety-recovery admission hold released ({reason}); resuming inference preloads.</>",
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.SAFETY_RECOVERY_HOLD_RELEASED,
            reason=reason,
        )

    def _expire_safety_recovery_hold(self, target_device_index: int | None) -> None:
        """Announce, CRITICAL and once, that the hold gave up at its TTL with the safety pool still not started."""
        logger.opt(ansi=True).critical(
            "<fg #ff5f5f>Safety pool still cannot start "
            f"{SAFETY_RECOVERY_HOLD_TTL_SECONDS:.0f}s after the safety-recovery admission hold engaged; "
            "releasing the hold so inference is not starved. The safety pool needs operator attention.</>",
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.SAFETY_RECOVERY_HOLD_RELEASED,
            reason="ttl expired: safety pool still not started",
            detail={"device_index": target_device_index},
        )

    def _diagnose_dispatch_stall(
        self,
        head: ImageGenerateJobPopResponse,
        stable_diffusion_reference: dict[str, ImageGenerationModelRecord],
    ) -> str:
        """Return why the head-of-queue job is not being dispatched (read-only; never raises into the loop)."""
        return self._classify_dispatch_stall(head, stable_diffusion_reference)[1]

    def _classify_dispatch_stall(
        self,
        head: ImageGenerateJobPopResponse,
        stable_diffusion_reference: dict[str, ImageGenerationModelRecord],
    ) -> tuple[SlotDutyBucket, str]:
        """Name the gate parking the head-of-queue job, as a duty bucket plus the operator-facing text.

        The scheduler returns ``None`` from :meth:`get_next_job_and_process` at several points without saying
        why, so a stuck queue with idle processes leaves no record of which gate parked the head. This
        re-derives that reason, with the most detail for the genuinely suspicious case -- the head's model is
        resident on an *idle* process yet nothing dispatches, since that is the scheduler-bug-shaped stall
        that is otherwise invisible. The bucket half feeds the slot-duty accounting every tick
        (:meth:`record_slot_duty`), so the same derivation prices the empty slot's wall clock; the text half
        feeds the throttled parked-head log line. Read-only; never raises into the loop.

        The text names the block and nothing that merely ticks with the clock. Callers compare it across
        cycles: the log line throttles on it being unchanged, and recovery judges whether a rung moved the
        head's blocker by whether it changed. A quantity that advances every cycle (elapsed seconds, a
        running total) would make every comparison read as a different block, so the line would repeat every
        cycle and every rung would look effective. Such figures belong to the formatted line instead
        (:meth:`_log_dispatch_stall_if_needed`), which prints them alongside the parked-seconds count.
        """
        if self.job_awaits_utilities_lane(head):
            # Whatever its residency, the head cannot sample before the lane serves its control type.
            return SlotDutyBucket.UTILITIES_LANE_BRING_UP, (
                "it is an extended-ControlNet job whose control type the image-utilities lane cannot serve yet, "
                "and the lane is coming up to serve it"
            )
        process = self.resident_process_for_job(head)
        # Mirror dispatch's retention affinity: where a busy slot holds the head's model on the device and a
        # second copy does not fit beside it, that slot is the head's destination, so the wait is named as the
        # resident slot being busy rather than as a preload defer.
        retention_retainer = self._retention_affinity_retainer(head, process)
        if retention_retainer is not None:
            process = retention_retainer
        if process is None:
            if head.model is not None and self._horde_model_map.is_model_loading(head.model):
                return (
                    SlotDutyBucket.MODEL_LOADING,
                    "its model is loading (a preload is in progress)",
                )
            # The head's model can be resident only on a disaggregation-pinned sampler lane, which the dispatch
            # query excludes. That is not a budget defer: the head is deliberately held for the pin to release
            # (rather than funding a second copy), so name the pin, the job holding it, and the in-flight
            # sampling that keeps the card busy, instead of reporting a generic not-resident preload defer.
            pinned_lane = self._pinned_lane_resident_for_job(head)
            if pinned_lane is not None:
                owner = self._disaggregation_pin_owner(pinned_lane.process_id)
                owner_text = f" holding disaggregated job {owner[:8]}" if owner else ""
                peaks = self._disaggregation_sampling_peaks()
                # The count distinguishes a card busy with sampling from an idle one; the megabytes behind it
                # drift every cycle, so they are left to the arbiter's own diagnostics.
                peaks_text = f"; {len(peaks)} sampling(s) in flight" if peaks else "; no sampling currently in flight"
                return SlotDutyBucket.DISAGG_PIN_WAIT, (
                    f"its model is resident only on process {pinned_lane.process_id}, pinned as a disaggregation "
                    f"sampler{owner_text}; the head waits for that pin to release and dispatch onto the resident "
                    f"lane rather than fund a second copy that cannot fit beside the pinned residents{peaks_text}"
                )
            # A whole-card residency held for a *different* model reserves the card and tore its siblings down,
            # so a head of another model cannot load until that residency restores. Name it: otherwise this
            # reads as a generic VRAM-budget defer (the card looks idle with ample free VRAM) when the real
            # cause is a residency granted to a non-head model.
            nonhead_residency_model = next(
                (
                    state.model
                    for _, state in self._whole_card_ledger.teardown_held()
                    if state.model is not None and state.model != head.model
                ),
                None,
            )
            if nonhead_residency_model is not None:
                return SlotDutyBucket.WHOLE_CARD_RESERVED, (
                    f"its model is not resident because a whole-card residency is held for non-head model "
                    f"{nonhead_residency_model!r}: the card is reserved for that model and its siblings were "
                    f"torn down, so this head cannot load until that residency restores"
                )
            # Quote the admission gate's own verdict rather than pointing at budget lines that may not exist:
            # the defer notice is coalesced on an unchanged reason, so a head that has been declined for the
            # same arithmetic all along has no live line to read. The record is the head's decision in the latest
            # pass, since a multi-card pass goes on to decide other cards' jobs after the head's card stops.
            admission = self.preload_admission_for_job(head)
            if admission is not None and admission.reason:
                return SlotDutyBucket.PRELOAD_DEFERRED, (
                    f"its model is not resident and its preload was declined ({admission.decision.value}): "
                    f"{admission.reason}"
                )
            return SlotDutyBucket.PRELOAD_DEFERRED, (
                "its model is not resident and no preload has been attempted for it this cycle"
            )
        if not process.can_accept_job():
            retained_detail = (
                " and holds the model's weights on the device, which a second copy cannot fit beside"
                if process.retained_resident_model == head.model
                else ""
            )
            return SlotDutyBucket.RESIDENT_SLOT_BUSY, (
                f"its model is resident on process {process.process_id}, but that process is busy "
                f"({process.last_process_state.name}){retained_detail}"
            )

        # Resident on an idle process: the interesting case. Name the gate that is holding dispatch.
        # The cap is read in the scope the dispatch uses (:meth:`_dispatch_cap_card`). On a multi-card host that
        # is the head's own card, and every other card keeps dispatching, so the text says which card. A worker-wide
        # figure there would describe a cap that did not hold the head and send an operator after max_threads.
        cap_card = self._dispatch_cap_card(head, process)
        in_scope = self._jobs_in_progress_in_cap_scope(cap_card)
        cap = self._max_jobs_in_progress_allowed(card=cap_card, job=head)
        held_card = f"card {process.device_index}" if self._multi_gpu_routing_active else "the card"
        if in_scope >= cap:
            # The exclusive-admit hold collapses the cap to the running jobs. It is named distinctly so the
            # serialization is attributed to the admit, not to a generic cap the operator would chase through
            # max_threads.
            exclusive_scope = cap_card.device_index if cap_card is not None else None
            if self._job_tracker.has_exclusive_job_in_progress(exclusive_scope) and not (
                self._job_tracker.is_admitted_exclusive(head)
            ):
                if self._multi_gpu_routing_active:
                    return SlotDutyBucket.EXCLUSIVE_ISOLATION, (
                        f"its model is resident and idle on process {process.process_id}, but an exclusively-"
                        f"admitted over-budget job holds {held_card}, so the head's dispatch is capped at the jobs "
                        f"already in progress across the worker (in_progress={in_scope}, cap={cap})"
                    )
                return SlotDutyBucket.EXCLUSIVE_ISOLATION, (
                    f"its model is resident and idle on process {process.process_id}, but an exclusively-"
                    f"admitted over-budget job has the device to itself (in_progress={in_scope})"
                )
            if cap_card is not None:
                return SlotDutyBucket.CONCURRENCY_CAP, (
                    f"its model is resident and idle on process {process.process_id}, but card "
                    f"{cap_card.device_index} is at its own concurrency cap (on_card={in_scope}, cap={cap}); the "
                    "worker's other cards are free to dispatch"
                )
            return SlotDutyBucket.CONCURRENCY_CAP, (
                f"its model is resident and idle on process {process.process_id}, but the concurrency cap is "
                f"reached (in_progress={in_scope}, cap={cap})"
            )
        # Below the cap the same admit still holds dispatch whenever it holds a live claim on the card (a
        # running over-budget job, or a staged one whose whole-card residency is up). Attribute that slot to the
        # admit here too, so the wait is named rather than falling through to the gate-less stall report. A head
        # that dispatch lets take the claim is not held by it.
        if (
            not self._job_tracker.is_admitted_exclusive(head)
            and self._exclusive_dispatch_suppression_active(process.device_index)
            and not self._head_takes_exclusive_claim(head, self._routing_device_index(process))
        ):
            return SlotDutyBucket.EXCLUSIVE_ISOLATION, (
                f"its model is resident and idle on process {process.process_id}, but an exclusively-admitted "
                f"over-budget job holds {held_card} (in_progress={in_scope}, cap={cap})"
            )
        if not self._concurrent_overlap_allowed(head, target_device_index=process.device_index):
            return SlotDutyBucket.OVERLAP_HEADWAY, (
                f"its model is resident and idle on process {process.process_id}, but the overlap-headway gate "
                "is holding it (the in-flight job has not made enough progress to share the card)"
            )

        # Read before the whole-card convergence branch: a residency head parked behind a post-processing chain
        # is held by that chain, and the hold ledger includes the dispatch pass's own verdict for it.
        # The post-processing co-residency defer gate holds an already-resident head while an in-flight (or
        # imminent) post-processing chain's committed VRAM would collide with this job's sampling peak on the
        # card. The dispatch path records that verdict in the hold ledger on the pass it
        # computes it, so this reads the gate's own truthful state rather than re-deriving the PP fit (the two
        # must never disagree). The head dispatches once the chain finishes, so this is a real named head-park,
        # not the gate-less scheduler stall the fall-through reports.
        if head.id_ is not None and str(head.id_) in self._dispatch_holds.pp_defer_holds:
            return SlotDutyBucket.POST_PROCESSING_DEFER, (
                f"its model is resident and idle on process {process.process_id}, but dispatch is held while an "
                "in-flight post-processing chain finishes: the chain's committed VRAM and this job's sampling "
                "peak cannot share the card, and it dispatches once the chain releases the device"
            )

        # A held whole-card residency parks its own pre-staged head until the live inference-process count
        # collapses to the forecast's target (sole residency). The convergence teardown is meant to stop the
        # idle siblings, including ones holding a model queued behind the head, sparing only the head's
        # holder. If the head is still parked with such a sibling un-torn-down, the convergence shrink has not
        # collapsed the pool, and the head will be deferred until the recovery supervisor soft-resets. Name
        # that specific state rather than reporting a gate-less "scheduler stall", so the post-mortem points at
        # the residency teardown rather than the dispatch path.
        residency_device = self._routing_device_index(process)
        if self._prestaged_whole_card_not_ready(head, process):
            blockers = self._whole_card_convergence_blockers(process, residency_device)
            lanes = self._whole_card_lane_blockers(residency_device)
            if blockers or lanes:
                pinned = ", ".join(
                    [f"process {pid} holds queued model {model!r}" for pid, model in blockers]
                    + [f"{lane} still holds its context on the card" for lane in lanes],
                )
                return SlotDutyBucket.WHOLE_CARD_CONVERGENCE, (
                    f"its model is resident and idle on process {process.process_id}, but the whole-card "
                    f"residency stuck: cannot reach sole residency because {pinned}; the convergence teardown "
                    f"should have stopped that idle sibling or ordered that lane off-GPU (only the head's "
                    f"holder is spared), so the gate's structural legs never pass and the head never dispatches"
                )
            return SlotDutyBucket.WHOLE_CARD_CONVERGENCE, (
                f"its model is resident and idle on process {process.process_id}, but its whole-card residency "
                f"has not yet converged to sole residency (siblings still tearing down or the device draining)"
            )

        # A head whose next dispatch must run degraded (isolated) waits for the card to clear of other work
        # rather than share it. Named here so the isolation wait does not read as an unexplained scheduler
        # stall once the concurrency gates above have not claimed it.
        if self._job_tracker.is_degraded_dispatch_pending(head):
            return SlotDutyBucket.DEGRADED_ISOLATION_PENDING, (
                f"its model is resident and idle on process {process.process_id}, but its next dispatch must run "
                f"degraded/isolated and is waiting for the card to clear of other work"
            )

        # The dispatch-time residency-reconciliation gate holds an already-resident head whose on-device
        # materialisation would over-commit the card. The gate stamps the held job in the hold ledger with the
        # remedy its latest pass left live (:class:`HoldRemedy`). The text reads that remedy from the ledger
        # rather than re-deriving it, so the summary and the hold line agree on whether anything is reclaimed.
        if head.id_ is not None and str(head.id_) in self._dispatch_holds.hold_since:
            return SlotDutyBucket.RESIDENCY_RECONCILIATION, (
                f"its model is resident and idle on process {process.process_id}, but dispatch is held to "
                f"reconcile residency: {residency_hold_detail(self._dispatch_holds.remedies.get(str(head.id_)))}"
            )

        # The same reconciliation in the retention direction: weights a sibling slot holds across jobs occupy
        # the card this head would load into, so the head waits for them to be returned. Read through the
        # gate's own read-only predicate (naming a wait must never evict anything), and bounded by the
        # confirmation window, so this too is a self-clearing wait rather than the gate-less stall below.
        if self._retained_resident_hold_applies(head, process):
            return SlotDutyBucket.RESIDENCY_RECONCILIATION, (
                f"its model is resident and idle on process {process.process_id}, but dispatch is held to "
                "reconcile residency (returning retained weights): a sibling slot holds model weights across "
                "jobs that this job's materialisation cannot fit beside, and it dispatches once the card gives "
                "them back"
            )

        # Before reporting a gate-less stall, read what the dispatch pass itself recorded. Every gate that
        # withholds a selected job stamps its decline for the cycle, so a head this cycle declined is named by
        # the gate that did it rather than reported as unexplained. The record is the pass's own, so the two
        # can never disagree, and it carries no ticking quantity, so the reason stays comparable across cycles.
        declined = self._dispatch_holds.cycle_declines.get(str(head.id_)) if head.id_ is not None else None
        if declined is not None:
            return declined.bucket, (
                f"its model is resident and idle on process {process.process_id}, but this cycle's dispatch "
                f"pass withheld it: {declined.detail}"
            )

        # Selection and preload admission skip a head whose LoRAs or textual inversions are still being placed
        # on disk, so no dispatch gate is reached and no decline is stamped for it. The hold is the registered
        # aux-preparation gate, and the head becomes dispatchable once the prefetch pipeline marks it prepared.
        if self._job_tracker.job_requires_aux_preparation(head):
            return SlotDutyBucket.AUX_PREPARATION, (
                f"its model is resident and idle on process {process.process_id}, but its auxiliary models are "
                "still being placed on disk, so it holds no lane and cannot sample"
            )

        return SlotDutyBucket.UNEXPLAINED, (
            f"its model is resident and idle on process {process.process_id} but dispatch was withheld with no "
            "matching gate; this is a scheduler stall worth reporting"
        )

    def _affinity_bypass_note(self, head: ImageGenerateJobPopResponse) -> str:
        """Return how often, and over how long, this head has been passed by resident-model line-skips.

        Empty unless the skip window is tracking this head and has actually skipped it. Purely observed
        quantities, so it belongs to a formatted line rather than to the compared stall reason: the counters
        advance while the block that caused them stays the same. It reports what happened and not an
        allowance, since nothing enforces the window once a head is being fed past.
        """
        if (
            head.id_ is None
            or str(head.id_) != self._affinity_skip_state.head_job_id
            or self._affinity_skip_state.skip_count <= 0
        ):
            return ""
        return (
            f"; bypassed by {self._affinity_skip_state.skip_count} affinity line-skips over "
            f"{self.latest_affinity_skip_seconds():.0f}s"
        )

    @property
    def head_dispatch_block_reason(self) -> str | None:
        """The constraint last recorded as holding the head of queue back, or None while dispatch flows.

        The stable stall attribution (no ticking figures), cleared when a job dispatches. Read by the
        recovery coordinator to judge remedy relevance and by the work ledger for operator disclosure.
        """
        return self._head_admission.stall_reason

    def head_reclaim_shortfall_mb(self) -> float | None:
        """Return the room (MB) the head's current block lacks, or None when the block has no such figure.

        Only a head held for a pending post-processing chain's drain window has one. That head starts once the
        chain runs, so the room it waits on is the chain's estimated peak less the lane card's admission headroom.
        None also when the chain already fits.
        """
        if not self._head_held_for_post_processing_drain():
            return None
        lane = self._process_map.get_first_available_post_process_process()
        if lane is None:
            return None
        pending_chain_mb = self._pending_post_processing_reserve_mb(device_index=lane.device_index)
        headroom_mb = self._head_admission.admission_headroom_mb(lane.device_index)
        if pending_chain_mb <= 0 or headroom_mb is None:
            return None
        shortfall_mb = pending_chain_mb - headroom_mb
        return shortfall_mb if shortfall_mb > 0 else None

    def _log_dispatch_stall_if_needed(
        self,
        stable_diffusion_reference: dict[str, ImageGenerationModelRecord],
    ) -> None:
        """Emit a throttled explanation when a parked head is not dispatching despite pending work.

        Only fires once the head has been undispatched past :data:`DISPATCH_STALL_MIN_SECONDS` (so a normal
        between-jobs gap is silent), then at most once per :data:`DISPATCH_STALL_LOG_INTERVAL_SECONDS` for an
        unchanged reason. The line includes the quantities that advance every cycle (how long the head has been
        parked, how often it has been passed) so the compared reason can stay stable across a sustained block.
        Read-only: it explains the stall, it does not change scheduling.
        """
        head = self._job_tracker.undispatched_head()
        if head is None or self._head_starved_seconds(head) < DISPATCH_STALL_MIN_SECONDS:
            return
        try:
            reason = self._diagnose_dispatch_stall(head, stable_diffusion_reference)
        except Exception as e:  # noqa: BLE001 - a diagnostic must never crash the scheduling cycle
            reason = f"undiagnosed ({type(e).__name__}: {e})"

        if not self._head_admission.note_stall(reason):
            return
        logger.opt(colors=True).warning(
            "<fg #ff8c69>Inference dispatch stalled: head {} ({}) has been parked "
            f"{self._head_starved_seconds(head):.0f}s: {reason}{self._affinity_bypass_note(head)}.</>",
            str(head.id_)[:8],
            head.model,
        )

    # ---- end head-of-queue admission state ---------------------------------------------------------------

    def record_slot_duty(self, stable_diffusion_reference: dict[str, ImageGenerationModelRecord]) -> None:
        """Attribute the wall clock since the last observation across the configured inference slots.

        Called once per control-loop tick, after the scheduling cycle's dispatch pass when a cycle runs. The
        cycle is skipped while every lane is busy, and the observation must still price those ticks. After the
        pass, a head the pass dispatched counts as in progress and the declines it recorded name the gate.

        Busy slots accrue ``SAMPLING``; when capacity is spare and a
        queued job is waiting, the empty slots accrue the bucket the stall classifier names (the same
        derivation that explains a parked head, but priced every tick instead of only after a multi-second
        park); with no waiting work they accrue ``NO_LOCAL_WORK``. The classification is a read-only
        diagnostic: any failure inside it degrades to ``UNEXPLAINED`` rather than touching scheduling.

        Under the clearance lease a slot is productive only while its child is *actively sampling*, so busy is
        counted from processes in their denoise loop. A primed lane's empty slot goes to ``CLEARANCE_HOLD`` while
        the clearance gate holds its job (:meth:`_clearance_gate_holds_lane`) and to ``CHILD_PREPARING`` while the
        child loads, encodes or uploads before its first step. When one of several primed lanes is held the tick
        books ``CLEARANCE_HOLD``, since the accumulator takes one bucket for all empty slots. Without the lease
        dispatch is the sampling moment, so busy is the in-progress count.

        The same tick also gives the card earning accumulator each card's lanes and whole-card grant
        (:meth:`_observe_card_earning`).
        """
        self._observe_card_earning()
        # The slots priced here are every sampling slot the worker owns, and the in-progress count compared
        # against them is worker-wide, so the capacity is the sum over driven cards (one card's figure on a
        # single-GPU host).
        capacity = max(int(self.worker_wide_concurrency_ceiling() or 0), 0)
        in_progress = self._job_tracker.jobs_in_progress

        if self._clearance_lease_active():
            sampling_count = 0
            primed_lanes: list[HordeProcessInfo] = []
            for process_info in self._process_map.values():
                if process_info.process_type != HordeProcessType.INFERENCE:
                    continue
                if process_info.last_process_state == HordeProcessState.INFERENCE_STARTING:
                    sampling_count += 1
                elif process_info.last_process_state == HordeProcessState.INFERENCE_PRIMED:
                    primed_lanes.append(process_info)
            # Prune clearance-hold records for jobs that have left the in-progress set (self-healing).
            self._dispatch_holds.forget_clearance(str(job.id_) for job in in_progress if job.id_ is not None)

            busy = min(sampling_count, capacity)
            hold: SlotDutyBucket | None = None
            if busy < capacity and primed_lanes:
                hold = (
                    SlotDutyBucket.CLEARANCE_HOLD
                    if any(self._clearance_gate_holds_lane(process_info) for process_info in primed_lanes)
                    else SlotDutyBucket.CHILD_PREPARING
                )
                waiting = len(primed_lanes)
            else:
                head = self._job_tracker.undispatched_head()
                waiting = len(self._job_tracker.jobs_pending_inference) - len(in_progress)
                if head is not None and busy < capacity:
                    try:
                        hold = self._classify_dispatch_stall(head, stable_diffusion_reference)[0]
                    except Exception:  # noqa: BLE001 - a diagnostic must never crash the scheduling cycle
                        hold = SlotDutyBucket.UNEXPLAINED
            self._slot_duty_current_hold = hold
            self._slot_duty.observe(
                self._clock(),
                capacity=capacity,
                busy_slots=busy,
                waiting_jobs=max(waiting, 0),
                hold=hold,
            )
            return

        busy = len(in_progress)
        head = self._job_tracker.undispatched_head()
        waiting = len(self._job_tracker.jobs_pending_inference) - busy

        hold = None
        if head is not None and busy < capacity:
            try:
                hold = self._classify_dispatch_stall(head, stable_diffusion_reference)[0]
            except Exception:  # noqa: BLE001 - a diagnostic must never crash the scheduling cycle
                hold = SlotDutyBucket.UNEXPLAINED
        self._slot_duty_current_hold = hold

        self._slot_duty.observe(
            self._clock(),
            capacity=capacity,
            busy_slots=busy,
            waiting_jobs=max(waiting, 0),
            hold=hold,
        )

    def _observe_card_earning(self) -> None:
        """Give the card earning accumulator each card's in-flight models, grant and standing claim for this tick.

        A lane counts while it owns a dispatched job, from dispatch to the job's result, whatever state it
        reports, so a job's load, encode and decode are charged to its model. The accumulator keys cards by the
        lane's device index, while the whole-card ledger keys a single-card host by ``None``. The ledger reads use
        the scheduler's card-to-key mapping (``device_index if self._multi_gpu_routing_active else None``). The
        claim is read through :meth:`_standing_pop_claim`. It returns the same claim as
        :meth:`whole_card_pop_claim` without the multi-GPU disclosure, so a tick does not repeat that disclosure.
        """
        if self._card_earning is None:
            return
        in_flight_by_card: dict[int, list[str]] = {device_index: [] for device_index in self._card_runtimes}
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            lane_models = in_flight_by_card.setdefault(process_info.device_index, [])
            job = process_info.current_inference_job()
            if job is not None and job.model is not None:
                lane_models.append(str(job.model))
        claim = self._standing_pop_claim()
        cards: dict[int, CardTick] = {}
        for device_index, models in in_flight_by_card.items():
            ledger_key = device_index if self._multi_gpu_routing_active else None
            held = self._whole_card_ledger.get(ledger_key)
            cards[device_index] = CardTick(
                in_flight_models=tuple(models),
                held_model=held.model if held is not None else None,
                claimed_model=claim.model if claim is not None and claim.device_index == ledger_key else None,
            )
        self._card_earning.observe(self._clock(), cards)

    def _clearance_gate_holds_lane(self, process_info: HordeProcessInfo) -> bool:
        """Whether the clearance gate is holding the job of a lane whose child has entered its clearance wait.

        The child reports ``INFERENCE_PRIMED`` at dispatch, before its checkpoint load and prompt encode, and its
        wait entry is the first point at which the parent can tell that the child stopped working and waits. From
        there the gate holds the job until it grants the sample permit. A stage grant lets the child upload its
        weights, so a staged job counts as held again only once the sample admission has withheld it.
        """
        job = process_info.current_inference_job()
        if job is None or job.id_ is None or not process_info.is_waiting_on_clearance():
            return False
        job_id = str(job.id_)
        granted = job_id in self._dispatch_holds.clearance_granted_ids
        return not granted or job_id in self._dispatch_holds.clearance_hold_ids

    def slot_duty_snapshot(self) -> tuple[dict[str, float], int, str | None]:
        """The cumulative slot-second totals, the current capacity, and the currently-named hold bucket.

        Consumers difference successive totals for a window's breakdown (the stats stream carries the
        cumulative figures; the periodic duty log line differences its own anchor).
        """
        hold = self._slot_duty_current_hold
        return self._slot_duty.totals(), self._slot_duty.capacity, str(hold) if hold is not None else None

    def _process_ids_on_card(self, device_index: int | None) -> frozenset[int] | None:
        """The ids of the processes on ``device_index``, or None for the worker-wide single-card answer."""
        if device_index is None:
            return None
        return frozenset(
            process_info.process_id
            for process_info in self._process_map.values()
            if process_info.device_index == device_index
        )

    def _measured_free_vram_mb(self, *, device_index: int | None = None) -> float | None:
        """Return the most conservative measured free VRAM (MB), or None when not yet reported.

        Sourced from GPU-bearing child VRAM reports via :meth:`ProcessMap.get_free_vram_mb`, which the
        children compute through hordelib's backend-agnostic accelerator layer (comfy /
        ``torch.cuda.mem_get_info``, accurate and not NVIDIA-specific). The parent stays free of any direct
        GPU query, so this works on every backend the execution layer supports.

        A child's view of the card is process-local, and under WDDM it runs ahead of the device: memory the
        driver has not yet returned still reads as free, so admission priced on the child figure alone buys
        headroom the card does not have. The parent's device memory reading (see
        :meth:`set_device_reading_provider`) is therefore taken as a ceiling on the answer whenever one exists
        for the card, leaving the more conservative of the two. Where the reading source is itself the child
        reports (a harness that injects the provider) the ceiling is a no-op, so nothing that prices against an
        injected device inventory changes.

        Args:
            device_index: When given, the free VRAM of that one card (the per-card budget on a multi-GPU
                host); when None, the most conservative figure across every card (the single-GPU reading).
        """
        reported_mb = self._process_map.get_free_vram_mb(device_index=device_index)
        if reported_mb is None:
            return None
        device_truth_mb = self._measured_device_free_mb(device_index)
        if device_truth_mb is None:
            return reported_mb
        return min(reported_mb, device_truth_mb)

    def _measured_available_ram_mb(self) -> float:
        """The measured system-wide available RAM (MB): the injected provider, else a live parent read."""
        if self._available_ram_mb_provider is not None:
            return self._available_ram_mb_provider()
        return psutil.virtual_memory().available / (1024 * 1024)

    def _measured_available_commit_mb(self) -> float | None:
        """The host's available commit (MB): the injected provider, else a live read; None where not charged."""
        if self._available_commit_mb_provider is not None:
            return self._available_commit_mb_provider()
        return measure_available_commit_mb()

    def _measured_admissible_ram_mb(self) -> float:
        """Physical available RAM (MB), lowered to the host's available commit where the host reports one."""
        physical_mb = self._measured_available_ram_mb()
        commit_mb = self._measured_available_commit_mb()
        return physical_mb if commit_mb is None else min(physical_mb, commit_mb)

    def _measured_total_ram_mb(self) -> float:
        """The measured system-wide total RAM (MB), read live in the parent process."""
        return psutil.virtual_memory().total / (1024 * 1024)

    def _ram_pressure_floor_config(self) -> tuple[float, float]:
        """The configured (pause_percent, min_free_mb) for the absolute RAM danger floor, read defensively.

        Tolerant of a partially-mocked config (the scheduler unit tests): a non-numeric value falls back to
        the module default so the pressure check never crashes the scheduling cycle on a bad attribute.
        """
        bridge_data = self._runtime_config.bridge_data
        pause = config_number(bridge_data.ram_pressure_pause_percent)
        min_free = config_number(bridge_data.ram_pressure_min_free_mb)
        # Fallbacks match reGenBridgeData's defaults for these fields (85% used / 1 GB) so a partially-mocked
        # config sees the same danger floor a real worker does.
        pause_pct = pause if pause is not None else 85.0
        min_free_mb = min_free if min_free is not None else 1024.0
        return pause_pct, min_free_mb

    def _ram_pressure_verdict(self) -> RamPressureVerdict:
        """Assess whether the host is below its absolute system-RAM danger floor right now."""
        pause_pct, min_free_mb = self._ram_pressure_floor_config()
        return assess_ram_pressure(
            self._measured_available_ram_mb(),
            self._measured_total_ram_mb(),
            pause_percent=pause_pct,
            min_free_mb=min_free_mb,
            available_commit_mb=self._measured_available_commit_mb(),
        )

    @property
    def _ram_governor_state(self) -> RamGovernorState:
        """The RAM governor's multi-tick bookkeeping (owned by the resource governor)."""
        return self._governor.ram_state

    @property
    def _ram_pressure_shed_cards(self) -> set[int]:
        """Device indices the RAM-pressure reduction shed below plan (see ``RamGovernorState.shed_cards``)."""
        return self._ram_governor_state.shed_cards

    @_ram_pressure_shed_cards.setter
    def _ram_pressure_shed_cards(self, value: set[int]) -> None:
        self._ram_governor_state.shed_cards = set(value)

    @property
    def _processes_draining_for_ram(self) -> set[int]:
        """Inference process ids draining for RAM reclaim (see ``RamGovernorState.draining_process_ids``)."""
        return self._ram_governor_state.draining_process_ids

    @_processes_draining_for_ram.setter
    def _processes_draining_for_ram(self, value: set[int]) -> None:
        self._ram_governor_state.draining_process_ids = set(value)

    def _build_host_memory_snapshot(self, verdict: RamPressureVerdict) -> HostMemorySnapshot:
        """Capture the host-RAM state and governor bookkeeping one governance decision runs over.

        The single measurement site for RAM governance: every reading the pure decision functions in
        [`ram_governor`][horde_worker_regen.process_management.scheduling.governance.ram_governor] consume
        is taken here, once, so a decision never re-measures mid-flight. Config values are read
        defensively (a partially-mocked config falls back to the field default) so snapshotting never
        crashes the scheduling cycle.
        """
        self._last_ram_verdict = verdict
        thresholds = ram_headroom(
            None,
            min_free_mb=verdict.floor_mb,
            reserve_mb=self._ram_budget.reserve_mb,
            outstanding_mb=self._reserve_ledger.total_ram_mb() + self._outstanding_planned_ram_mb(),
            staging_charge_mb=max(
                (self._whole_job_ram_charge_mb(job) or 0.0 for job in self._job_tracker.jobs_pending_inference),
                default=0.0,
            ),
            context_cost_mb=self._estimated_resident_context_ram_mb(),
            per_process_max_mb=self._ram_per_process_ceiling_mb(),
        )
        self._last_ram_headroom = thresholds
        inference_slots = tuple(
            InferenceSlotSnapshot(
                process_id=process_info.process_id,
                device_index=process_info.device_index,
                resident_ram_mb=process_info.ram_working_set_bytes / (1024 * 1024),
                is_busy=process_info.is_process_busy(),
            )
            for process_info in self._process_map.values()
            if process_info.process_type == HordeProcessType.INFERENCE
        )
        residency_held_cards = {index for index, _residency in self._whole_card_ledger.teardown_held()}
        cards = tuple(
            CardProcessSnapshot(
                device_index=device_index,
                loaded_process_count=self._process_map.num_loaded_inference_processes(device_index=device_index),
                busy_process_count=self._process_map.card_inference_load(device_index),
                planned_process_count=card_runtime.target_process_count,
                held_by_whole_card_residency=device_index in residency_held_cards,
            )
            for device_index, card_runtime in sorted(self._card_runtimes.items())
        )
        return HostMemorySnapshot(
            verdict=verdict,
            now=time.time(),
            pop_pause_active=self._state.self_throttle_paused,
            pop_pause_until=self._state.self_throttle_paused_until,
            thresholds=thresholds,
            per_process_ceiling_mb=self._ram_per_process_ceiling_mb(),
            multi_gpu_routing_active=self._multi_gpu_routing_active,
            in_flight_job_count=len(self._job_tracker.jobs_in_progress),
            loaded_worker_process_count=self._process_map.num_loaded_inference_processes(),
            planned_worker_process_count=self._max_inference_processes,
            inference_slots=inference_slots,
            cards=cards,
            draining_process_ids=frozenset(self._ram_governor_state.draining_process_ids),
            shed_card_indices=frozenset(self._ram_governor_state.shed_cards),
            restore_headroom_mb=(
                (verdict.available_mb or 0.0)
                - thresholds.restore_requirement_mb
                + self._estimated_resident_context_ram_mb()
            ),
            per_context_ram_estimate_mb=self._estimated_resident_context_ram_mb(),
            worker_shed_planned_process_count=(
                self._ram_governor_state.worker_shed.planned_process_count
                if self._ram_governor_state.worker_shed is not None
                else None
            ),
            worker_shed_process_count=(
                self._ram_governor_state.worker_shed.shed_process_count
                if self._ram_governor_state.worker_shed is not None
                else 0
            ),
        )

    def _reclaim_idle_alchemy_lanes_under_pressure(self) -> None:
        """Unload idle safety and post-processing residents from RAM during a host-RAM pressure episode.

        Part of the governor's degrade response (the ``EvictIdleModels`` action): these lanes hold multi-GB
        residents that no inference job needs while the host is under its floor, and a busy lane keeps its
        models until it returns to idle. A lane already asked to unload is not asked again.
        """
        for process_info in self._process_map.values():
            if process_info.process_type not in (HordeProcessType.SAFETY, HordeProcessType.POST_PROCESS):
                continue
            if not process_info.is_process_alive() or not process_info.can_accept_job():
                continue
            if process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
                continue
            logger.opt(colors=True).info(
                f"<fg #ff8c69>Host RAM pressure: unloading idle {process_info.process_type.name} lane "
                f"{process_info.process_id} from RAM.</>",
            )
            self.unload_from_ram(process_info.process_id)

    def _govern_ram_pressure_if_pressured(self) -> bool:
        """Evaluate the absolute RAM danger floor and degrade the worker if it is breached.

        The per-tick entry point, delegated to the resource governor. The per-job preload gate
        (`DEFER_RAM_PRESSURE` in
        [`decide_preload_gates`][horde_worker_regen.process_management.scheduling.admission.preload.decide_preload_gates])
        reads the verdict this tick records and does not govern. The tick updates the soft pop hold, runs the
        whole-host degrade response whenever the host is under its floor, and restores past shedding once the
        host recovers, so a worker that never attempts a new preload still throttles and reclaims instead of
        growing into an OS OOM kill. Returns whether the host was under pressure. Clears the one-shot notice
        when the host is healthy.
        """
        under_pressure = self._governor.tick()
        if not under_pressure:
            self._ram_pressure_notified = False
        return under_pressure

    def run_governance_tick(self) -> None:
        """Drive one resource-governance tick per control-loop iteration, independent of queue depth.

        The process manager calls this every iteration so the governor's degrade/restore response, the soft
        pop hold, and idle service-lane RAM containment (:meth:`_contain_idle_lane_ram`) are re-evaluated even
        when the inference queue is empty. Gated on the same budget switch as the rest of the memory
        machinery, which also no-ops against partial/mocked or early-startup config.
        """
        self._retention.stamp_hold_ages(self._process_map.values())
        if self._budget_active():
            self._govern_ram_pressure_if_pressured()
            self._reprice_held_whole_card_residencies()
            self._contain_idle_lane_ram()

    def reset_governance_to_baseline(self, reason: str) -> None:
        """Return RAM-governance state to a clean baseline, re-derived from live measurement next tick.

        Clears the soft pop hold and the governor's shed/draining episode bookkeeping, and drops the
        RAM-pressure entry from the pop-skip reasons so a stale count stops surfacing (other reasons are
        left intact). Deliberately leaves alone flags owned by other subsystems or latched for the session:
        the shared self-throttle pause (safety/self-maintenance, which self-expires), the operator
        supervisor pause, the downloads-only hold, and the post-processing / torch-compat breakers. Safe to
        call under genuine pressure: the next governance tick re-arms whatever the live host warrants.
        """
        logger.warning(f"Resetting RAM governance to baseline: {reason}")
        self._state.ram_pressure_pop_hold = False
        self._state.last_pop_skipped_reasons.pop("ram_pressure", None)
        self._ram_reclaim.cycle_at = 0.0
        self._ram_pressure_notified = False
        self._governor.reset_bookkeeping()

    def governance_healthy_but_held(self) -> bool:
        """Whether the soft RAM pop hold is engaged while the host is measurably healthy.

        The signature of a governance latch: pops are held for RAM pressure, yet the most recent
        danger-floor verdict is healthy, outstanding transients fit above it, and nothing is draining,
        so the hold should already have cleared.
        Distinct from a merely idle worker (which never sets the hold) and from the deliberate held-queue
        windows (whole-card establishment, heavy-head load, RAM-reclaim cycle), which own their own
        resolution. Returns False before the first tick has measured a verdict (treated as not-yet-healthy).
        Read by the recovery coordinator's healthy-hold watchdog.
        """
        if not self._state.ram_pressure_pop_hold:
            return False
        verdict = self._governor.last_ram_verdict
        if verdict is None or verdict.under_pressure:
            return False
        if self._ram_governor_state.draining_process_ids:
            return False
        thresholds = self._last_ram_headroom
        if (
            thresholds is not None
            and verdict.available_mb is not None
            and verdict.available_mb < thresholds.soft_hold_mb
            and self._job_tracker.jobs_in_progress
        ):
            return False
        return not (
            self.whole_card_residency_grace_active()
            or self.heavy_head_load_grace_active()
            or self.ram_reclaim_cycle_grace_active()
        )

    def _configured_image_models(self) -> list[str]:
        """Read shared inventory from the current plan, falling back to globals before card setup."""
        if not self._card_runtimes:
            return self._runtime_config.bridge_data.image_models_to_load
        return fleet_image_models(card.config for card in self._card_runtimes.values())

    def _largest_configured_context_mb(self, *, default: float) -> float:
        """Price the largest possible context on this host, including override-only models."""
        seeds = (
            predict_context_ram_mb(self._model_metadata.get_baseline(model), model)
            for model in self._configured_image_models()
        )
        return max((seed for seed in seeds if seed is not None), default=default)

    def _ram_per_process_ceiling_mb(self) -> float | None:
        """The configured per-process resident-RAM ceiling (MB), or None when disabled/unset.

        Read defensively (a partially-mocked config yields None) so the pressure path never crashes on a bad
        attribute; a non-positive value disables the ceiling.
        """
        ceiling = config_number(self._runtime_config.bridge_data.ram_per_process_max_mb)
        if ceiling is None or ceiling <= 0:
            return None
        largest_seed = self._largest_configured_context_mb(default=0.0)
        return ram_headroom(None, context_cost_mb=largest_seed, per_process_max_mb=ceiling).per_process_ceiling_mb

    def _outstanding_planned_ram_mb(self) -> float:
        """Return admitted RAM the available reading does not yet reflect, net of each entry's measured growth.

        A checkpoint stage lives while its process is loading and a job's feature RAM while the job is in
        inference; anything else is dropped by omission, so a lost result cannot pin a stale charge.
        """
        self._reserve_ledger.reconcile_planned_ram(PRELOAD_ADMISSION_FLOW, self._in_flight_admitted_planned_units())
        self._reserve_ledger.reconcile_planned_ram(
            DISPATCH_ADMISSION_FLOW,
            {str(job.id_) for job in self._job_tracker.jobs_in_progress if job.id_ is not None},
        )
        return self._reserve_ledger.effective_planned_ram_mb(
            {
                process_id: process_info.ram_working_set_bytes / (1024 * 1024)
                for process_id, process_info in self._process_map.items()
            },
        )

    def _job_feature_ram(self, job: ImageGenerateJobPopResponse) -> JobFeatureRam:
        """Return the job's feature RAM by landing process; without the lane, post-processing runs in inference."""
        baseline = self._model_metadata.get_baseline(job.model) if job.model is not None else None
        features = predict_job_feature_ram_mb(job, baseline)
        if self._process_lifecycle.post_process_lane_enabled():
            return features
        return JobFeatureRam(sampling_mb=features.total_mb, post_processing_mb=0.0)

    def _whole_job_ram_charge_mb(self, job: ImageGenerateJobPopResponse) -> float | None:
        """Return the job's whole RAM demand on a cold load: its checkpoint charge plus every feature."""
        checkpoint = self._checkpoint_staging_charge_mb(job)
        return None if checkpoint is None else checkpoint + self._job_feature_ram(job).total_mb

    def _estimated_resident_context_ram_mb(self) -> float:
        """Return private context bytes when measured, otherwise the largest offered context seed."""
        measured = [
            info.ram_private_bytes / (1024 * 1024)
            for info in self._process_map.values()
            if info.process_type == HordeProcessType.INFERENCE and info.ram_private_bytes is not None
        ]
        if measured:
            return max(measured)
        return self._largest_configured_context_mb(default=FRESH_INFERENCE_CHILD_BASELINE_MB)

    def _committed_vram_reserve_mb(self, *, device_index: int | None = None) -> float:
        """Return the combined committed VRAM (MB) across every flow in the shared ledger.

        The dedicated post-processing lane has a fixed resident context charged by the process residency
        forecast, but each active post-processing job still registers its estimated upscaler/face-fixer peak
        here until the lane result arrives. Alchemy forms use the same ledger. Admission and
        residency-forecast gates subtract the combined figure so a freshly released slot is not handed VRAM
        concurrent work is about to claim.

        Args:
            device_index: Accepted for call-site symmetry; ledger flows are not card-attributed, so the
                worker-wide total is charged conservatively against any card.
        """
        del device_index
        return self._reserve_ledger.total_vram_mb()

    def _admission_baseline_mb(self, device_index: int | None) -> float:
        """Return the measured shared-device baseline (MB) for a card, or 0.0 when none is available.

        Falls back to 0.0 (raw-total capacity) whenever no provider is wired or none has been captured yet,
        so a cold start or a standalone unit test degrades to a capacity of the whole device total and the
        measured overlay never denies what the predictive gate admits.
        """
        if self._admission_baseline_provider is None:
            return 0.0
        baseline = self._admission_baseline_provider(device_index)
        return baseline if baseline is not None else 0.0

    def _in_flight_admitted_planned_units(self) -> set[str]:
        """Return the loading-process ids (as ledger units) whose admitted VRAM has not yet materialised.

        The authoritative in-flight-admitted set, derived from the model map rather than any parallel registry
        so it cannot leak: a model is counted while its load state is ``LOADING`` or ``LOADED_IN_RAM``, since a
        just-admitted preload sits in ``LOADED_IN_RAM`` before its allocator reservation grows, and two loads
        admitted the same cycle must both keep their planned charge until then (the double-admit guard). Once
        the model is ``IN_USE`` or its process finishes, faults, or dies, that unit stops appearing here and the
        next :meth:`CommittedReserveLedger.reconcile_planned` drops its planned charge by omission.

        ``LOADED_IN_RAM`` is overloaded: it is both the pre-materialisation state of a fresh preload and the
        state a resident model returns to when it is evicted from VRAM back to system RAM, so this set alone
        cannot tell a materialised-then-evicted anchor apart from one still in flight. The ledger closes that
        gap directly: :meth:`CommittedReserveLedger.effective_planned_vram_mb` consumes each anchor
        monotonically, so an anchor whose reservation has already grown stays consumed regardless of the load
        state it later revisits. Keyed by process id to match the unit :meth:`_send_preload` registers each
        grant under.

        A planned charge only survives while its target process could still materialise it. A model-map entry
        that still reads ``LOADING`` on a process that has since died or entered its terminal shutdown states can
        outlive the (throttled, once-per-cooldown) missing-process recovery that expires it, and a dead target's
        reservation never grows, so its charge would otherwise decay by neither materialisation nor omission and
        pin the overlay at full weight indefinitely; a head re-asking that same load then finds its own stale
        planned charge holding the card against it, a self-deadlock the identity cannot escape. Excluding process
        ids that are absent from the process map or in a terminal state drops such a charge here, through the
        same reconcile-by-omission that
        releases a finished load, with no separate death-path delete to keep in sync. Mirrors the committed
        ledger's own exclusion of ending/ended tenants, so the two overlays agree on which processes are live.
        """
        units: set[str] = set()
        for model_info in self._horde_model_map.root.values():
            if model_info.process_id is None:
                continue
            if model_info.horde_model_load_state not in (ModelLoadState.LOADING, ModelLoadState.LOADED_IN_RAM):
                continue
            process_info = self._process_map.get(model_info.process_id)
            if process_info is None:
                continue
            if process_info.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED):
                continue
            units.add(str(model_info.process_id))
        return units

    def _in_flight_dispatch_units(self) -> set[str]:
        """Return the in-progress job ids (as reservation units) whose dispatch reservation is still live.

        A dispatch reservation protects an admitted job's activation-inclusive peak until it materialises over
        the sampling window the device-free reading does not yet reflect. The authoritative live set is the
        job tracker's in-progress jobs (``INFERENCE_IN_PROGRESS``): a job that finalises, faults, or whose
        process dies leaves that set, and the next :meth:`CommittedReserveLedger.reconcile_planned` drops its
        reservation by omission with no death-path delete to keep in sync. Worker-wide, because the reconcile
        prunes the whole flow. A set limited to one card's jobs would drop the bookings of every other card.
        Each card's overlay keeps only the entries that target its own processes.
        """
        return {str(job.id_) for job in self._job_tracker.jobs_in_progress if job.id_ is not None}

    def _gpu_start_units(self) -> set[str]:
        """Return the process ids (as reservation units) whose admitted GPU start has not yet reported.

        Derived from the process map like :meth:`_in_flight_admitted_planned_units`: a child is counted while its
        last state is ``PROCESS_STARTING``, and one that reports, ends or leaves the map drops its booking at the
        next :meth:`CommittedReserveLedger.reconcile_planned`. Worker-wide, because the reconcile prunes the whole
        flow; each card's overlay keeps only the entries that target its own processes.
        """
        return {
            str(process_id)
            for process_id, process_info in self._process_map.items()
            if process_info.last_process_state is HordeProcessState.PROCESS_STARTING
        }

    def _outstanding_planned_vram_mb(self, device_index: int | None) -> float:
        """Return the admitted VRAM (MB) on a card its free reading does not yet show, each flow reconciled first.

        The overlay the arbiter's measured terms carry as ``planned_unmaterialized_mb``. ``device_index`` is
        None for the worker-wide single-card answer.
        """
        self._reserve_ledger.reconcile_planned(PRELOAD_ADMISSION_FLOW, self._in_flight_admitted_planned_units())
        self._reserve_ledger.reconcile_planned(DISPATCH_ADMISSION_FLOW, self._in_flight_dispatch_units())
        self._reserve_ledger.reconcile_planned(GPU_START_FLOW, self._gpu_start_units())
        self._reserve_ledger.reconcile_planned(SAFETY_CHECK_FLOW, self._safety_check_units())
        return self._reserve_ledger.effective_planned_vram_mb(
            self._process_map.reserved_by_pid(device_index),
            target_process_ids=self._process_ids_on_card(device_index),
        )

    def book_gpu_start(self, process_id: int, context_mb: float) -> None:
        """Book an admitted GPU start's context (MB) as a reservation on the starting process.

        Booked against no reservation at admission, so the charge decays one-for-one as the child's own reported
        reservation grows, and it is pruned once the child leaves ``PROCESS_STARTING`` (:meth:`_gpu_start_units`).
        """
        self._reserve_ledger.set_planned(
            GPU_START_FLOW,
            str(process_id),
            vram_mb=context_mb,
            target_process_id=process_id,
            reserved_at_admit_mb=0.0,
        )

    def gpu_start_outstanding_reservations_mb(self, device_index: int) -> float:
        """Return the outstanding reservations (MB) a GPU start on the card is priced against.

        The arbiter's net reservations for a request with no planned charge of its own, which is the card's whole
        overlay (:meth:`_outstanding_planned_vram_mb`), keyed as the arbiter's device state keys the card.
        """
        return self._outstanding_planned_vram_mb(device_index if self._multi_gpu_routing_active else None)

    def _measured_admission_candidate_delta_mb(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: str | None,
        *,
        process_id: int | None,
        disaggregated: bool,
    ) -> float | None:
        """Return the candidate job's marginal predicted VRAM (MB) for the measured overlay, net of resident credit.

        The gross charge is the sampler-only figure for a disaggregation-class job, else the whole-job sampling
        peak, matching how the predictive gate prices the same job, then raised by any learned watermark for the
        job's (baseline, resolution, platform) footprint at the matching stage (SAMPLE_ISOLATED for the
        disaggregated sampler-only figure, SAMPLE for the whole-job peak) so the measured floor is never priced
        below a peak the hardware has already demonstrated. When the job's model is already resident in
        its target process its weights are already in the measured committed floor, so they are credited out
        (the same resident-credit reasoning the retention gate applies) to avoid re-charging them. None (no
        estimate) propagates so the overlay treats the candidate as a zero marginal, never denying on an
        unpriceable cost.

        A job sharing its card with an extra-large co-tenant is priced sampler-only too
        (:meth:`_prices_sampler_only_on_card`), at the SAMPLE_ISOLATED stage: a whole-job watermark learned
        while the job had the card to itself measures components ComfyUI kept only because there was room.
        """
        sampler_only = disaggregated or self._prices_sampler_only_on_card(job, process_id)
        static_gross_mb = (
            predict_job_sampler_only_vram_mb(job, baseline)
            if sampler_only
            else predict_job_sampling_vram_mb(job, baseline)
        )
        if static_gross_mb is None:
            return None
        target = self._process_map.get(process_id) if process_id is not None else None
        gross_mb = self._learned_sampling_peak_mb(
            job,
            baseline,
            static_seed_mb=static_gross_mb,
            stage=FootprintStage.SAMPLE_ISOLATED if sampler_only else FootprintStage.SAMPLE,
            device_index=target.device_index if target is not None else None,
        )
        resident_credit_mb = 0.0
        # Price dispatch as a fresh upload while the target's unload is pending.
        copy_departing = target is not None and target.device_copy_departing
        if not copy_departing and self._candidate_weights_resident_on_process(job.model, process_id):
            resident_credit_mb = predict_job_weight_mb(job, baseline) or 0.0
        return max(0.0, gross_mb - resident_credit_mb)

    def _prices_sampler_only_on_card(self, job: ImageGenerateJobPopResponse, process_id: int | None) -> bool:
        """Whether ``job`` shares its card with a co-tenant that makes one side of the pairing extra-large.

        The scheduler form of
        :func:`~horde_worker_regen.process_management.scheduling.admission.pricing.prices_sampler_only_on_card`.
        On a multi-card worker with no target process there is no card to judge, so the whole-job price stands.
        """
        if self._multi_gpu_routing_active:
            process_info = self._process_map.get(process_id) if process_id is not None else None
            if process_info is None:
                return False
            running = self._jobs_in_progress_on_card(process_info.device_index)
        else:
            running = list(self._job_tracker.jobs_in_progress)
        co_tenant_tiers = [self._model_size_tier(other.model) for other in running if other.id_ != job.id_]
        return prices_sampler_only_beside(self._model_size_tier(job.model), co_tenant_tiers)

    def _candidate_weights_resident_on_process(self, model_name: str | None, process_id: int | None) -> bool:
        """Whether ``model_name``'s weights already occupy VRAM on ``process_id`` (dispatch materialises nothing).

        Two admission concerns ask this: the resident-weight credit that stops a candidate delta re-charging
        weights the committed floor already counts, and the arbiter's ``candidate_already_resident`` no-op
        admit. Both read
        :meth:`~horde_worker_regen.process_management.models.horde_model_map.HordeModelMap.weights_resident_on_process`,
        which the resident-footprint observer also uses, so admission and the learned store agree on what is
        on the card. Without the credit, a job landing on a retained resident would be charged its weights
        twice (the committed floor already holds them) and held at full price although its model is loaded.
        The credit is the core weight figure, which is what a component-only (UNet-alone) retention holds.
        """
        if process_id is None:
            return False
        return self._horde_model_map.weights_resident_on_process(model_name, self._process_map.get(process_id))

    def set_vram_arbiter(self, arbiter: VramArbiter) -> None:
        """Inject the single VRAM arbiter: the preload-admission authority and the observational overlay elsewhere."""
        self._vram_arbiter = arbiter
        self._owns_private_vram_arbiter = False

    def set_reclaim_ladder(self, reclaim_ladder: VerifiedReclaimLadder) -> None:
        """Inject the worker's single verified reclaim ladder, the owner of every reclaim restore obligation.

        A live-context reduction the admission path takes is booked with the engine here, so it is unwound
        (the pool regrown) on the same debounced-HEALTHY signal, in the same LIFO order, as the lane pauses the
        engine issues itself. Without the injection a reduction is not booked and nothing grows the pool back.
        """
        self._reclaim_ladder = reclaim_ladder

    def set_device_reading_provider(self, provider: Callable[[int], DeviceMemoryReading | None]) -> None:
        """Inject the per-card device memory reading source (the parent's reading, with its provenance).

        The manager-driven cycle passes its explicit reading map into :meth:`build_vram_arbiter_snapshot`;
        this provider covers the self-primed path (a scheduler consult before or outside a manager tick), so
        the measured-truth admission identity keeps its primary input on every snapshot the scheduler builds.
        """
        self._device_reading_provider = provider

    def set_available_ram_mb_provider(self, provider: Callable[[], float]) -> None:
        """Inject the available-system-RAM reading source, replacing the live psutil read.

        The RAM admission gates price a preload against the host the worker actually runs on, so production
        never overrides this. A harness constructing scheduling scenarios must, because otherwise every RAM
        gate silently prices against whatever machine happens to run the suite, and a scenario that admits a
        heavy model passes or fails with the runner's free RAM instead of the scenario's own state.
        """
        self._available_ram_mb_provider = provider

    def set_available_commit_mb_provider(self, provider: Callable[[], float | None]) -> None:
        """Inject the available-commit reading source, replacing the live read.

        Production never overrides this. A harness pins it for the reason it pins available RAM: an unpinned
        read prices every load that maps a checkpoint against the commit of whatever Windows machine runs the
        suite. A provider returning None prices physical RAM alone, as a POSIX host does.
        """
        self._available_commit_mb_provider = provider

    def set_footprint_store(self, store: LearnedFootprintStore) -> None:
        """Inject the shared learned-footprint store the message dispatcher also observes into.

        Admission pricing of a job's sampling peak consults it so a measured activation high-water raises the
        static per-model seed; one instance is shared across the parent so every observed peak and every priced
        estimate reference the same watermarks.

        Stored sampling statistics above their key's plausible bound are clamped on receipt: they predate the
        feeders' bound and would otherwise price their key for as long as the file persists.
        """
        self._footprint_store = store
        max_batch = config_number(self._runtime_config.bridge_data.max_batch)
        batch = int(max_batch) if max_batch is not None and max_batch >= 1 else 1
        clamped = store.sanitize_sampling_observations(
            lambda key: plausible_sampling_peak_mb(key, key.card_total_gb * 1024.0, batch=batch),
        )
        if clamped:
            logger.info(
                f"Learned VRAM footprints: clamped {len(clamped)} sampling key(s) above their plausible bound "
                f"({', '.join(f'{key.model_baseline}/{key.resolution_bucket}' for key in clamped[:6])}).",
            )

    def _learned_resident_footprint_mb(
        self,
        model_name: str | None,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        device_index: int | None,
    ) -> float | None:
        """The measured at-rest device footprint (MB) of this checkpoint, or None when nothing was measured.

        Reads the per-checkpoint :attr:`FootprintStage.RESIDENT` watermark: what a slot holding this specific
        file actually costs the card with no activation on it. Keyed on the checkpoint rather than the
        baseline because resident weights are a property of the file (two checkpoints of one baseline differ
        by gigabytes), which is what lets the streaming forecast price a heavy checkpoint by its own
        measurement instead of its architecture's seed.

        The store records the whole *device* charge, the process's CUDA context included, whereas the
        forecast charges contexts separately from model bytes (the loading process's first-context overhead
        plus a marginal per sibling). The context constant is therefore netted back out here so the returned
        figure is in the same context-exclusive terms as the static weight seeds it will raise, and the
        context is not paid for twice.

        Returns None for a cold key, an unkeyable model, or a store-less scheduler, which leaves the
        forecast's arithmetic exactly as the static seeds compute it.
        """
        store = self._footprint_store
        card_gb = self._footprint_card_gb(device_index)
        if store is None or model_name is None or baseline is None or card_gb is None:
            return None
        watermark_mb = store.estimate_mb(
            FootprintKey(
                model_baseline=str(baseline),
                resolution_bucket=None,
                platform=sys.platform,
                card_total_gb=card_gb,
                stage=FootprintStage.RESIDENT,
                checkpoint=model_name,
            ),
            static_seed_mb=0.0,
        )
        if watermark_mb <= 0.0:
            return None
        return max(0.0, watermark_mb - self.resolved_context_constant_mb())

    def _measured_resident_footprint_mb(
        self,
        model_name: str | None,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
        *,
        device_index: int | None,
    ) -> tuple[float | None, int]:
        """The margined *measured* at-rest charge (MB) of this checkpoint and how many runs back it.

        The bidirectional counterpart to :meth:`_learned_resident_footprint_mb`: where that one can only
        raise the static seed, this one reports what the hardware actually did, which may be well below the
        seed. It is returned separately rather than folded into the seed overlay because the fit arithmetic
        must keep planning on the conservative figure. The measurement decides nothing and is carried to the
        dispatch hold's record. The whole-card verdict reads the sampling peak instead (:meth:`card_dominance`).

        The context constant is netted out for the same reason it is in the raise-only accessor: the store
        keeps whole-device charges while the forecast charges contexts separately.

        The measurement is only offered once the model has produced a result on this worker. At-rest
        observations come from idle slots and say nothing about whether the model runs; a model that has
        never finished a job here keeps its seed, so a heavy model cannot be declared small before it has
        demonstrated anything.

        Returns ``(None, 0)`` for an under-observed key, an unkeyable model, a model with no completed job,
        or a store-less scheduler.
        """
        store = self._footprint_store
        if store is None or model_name is None or baseline is None:
            return (None, 0)
        if not self._job_tracker.has_model_produced_result(model_name):
            return (None, 0)
        card_gb = self._footprint_card_gb(device_index)
        if card_gb is None:
            return (None, 0)
        key = FootprintKey(
            model_baseline=str(baseline),
            resolution_bucket=None,
            platform=sys.platform,
            card_total_gb=card_gb,
            stage=FootprintStage.RESIDENT,
            checkpoint=model_name,
        )
        measured_mb = store.measured_estimate_net_of_context_mb(key)
        if measured_mb is None:
            return (None, 0)
        return (measured_mb, store.observation_count(key))

    def _learned_sampling_peak_mb(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: str | None,
        *,
        static_seed_mb: float,
        stage: FootprintStage,
        device_index: int | None,
    ) -> float:
        """Price a static sampling-peak seed against the card's learned footprint population for ``stage``.

        The static predictor stays the seed and the learned watermark can RAISE it (a cold key, a None
        baseline, or an unkeyable job returns the seed unchanged). This is the single seam admission pricing of
        sampling work routes through so a measured activation peak is never undershot. Callers pricing whole-job
        sampling pass :attr:`FootprintStage.SAMPLE`; callers pricing a disaggregated UNet-only sampler pass
        :attr:`FootprintStage.SAMPLE_ISOLATED` so a monolithic whole-job watermark never over-prices it.

        The measured population can also LOWER a seed the hardware has disproved. A whole-job static seed
        prices every component of a combined checkpoint as simultaneously resident, but a backend that swaps
        support weights out before the diffusion weights land never co-hosts them, so the seed can sit
        several GB above any peak the card has seen, hold the job at clearance for a deficit that does not
        exist, and (past the achievable ceiling) price the model off a card that provably serves it. The
        margined recent-window measurement (:meth:`LearnedFootprintStore.measured_estimate_mb`) governs when
        it sits below the raise-only figure, never below the checkpoint's core weight figure: the population is
        fed from reserved-peak reports that over-read (allocator cache), so a low reading is trustworthy
        evidence while the floor guards the one direction it cannot be.
        """
        store = self._footprint_store
        if store is None:
            return static_seed_mb
        key = sampling_footprint_key(job, baseline, stage=stage, card_total_gb=self._footprint_card_gb(device_index))
        if key is None:
            return static_seed_mb
        raised_mb = store.estimate_mb(key, static_seed_mb=static_seed_mb)
        measured_mb = self._measured_sampling_peak_mb(job, key)
        if measured_mb is None:
            return raised_mb
        # The footprint key has no LoRA axis, so a measurement cannot see the patch transient of a LoRA job
        # that faulted; the seed's LoRA delta rides on the measured price, as pricing.learned_sampling_peak_mb
        # does.
        measured_mb += pricing.lora_feature_delta_mb(job, baseline)
        if measured_mb >= raised_mb:
            return raised_mb
        floor_mb = predict_job_weight_mb(job, baseline) or 0.0
        return min(raised_mb, max(measured_mb, floor_mb))

    def _measured_sampling_peak_mb(self, job: ImageGenerateJobPopResponse, key: FootprintKey) -> float | None:
        """The margined measured sampling peak (MB) for ``key``, or None while it lacks downward authority.

        Authority is the key's own: once its baseline-and-resolution population is sufficiently observed it
        prices every model in the band, so a model's first job after a start is not held to an all-time
        watermark. The job's class (batch size, hires fix) prices from its own window once that is observed,
        else from the band's pooled one. A light sibling's measurements cannot underprice a heavy checkpoint's
        weights, because the caller floors the price at the job's own core weights. The platform context constant
        is netted out because the store keeps whole-device charges while sampling prices are job-level (contexts
        are charged separately).
        """
        store = self._footprint_store
        if store is None or job.model is None:
            return None
        return store.measured_job_estimate_net_of_context_mb(key, job_class_key(key, job))

    def _footprint_card_gb(self, device_index: int | None) -> int | None:
        """Return the card-size class learned figures are read under for the card (:func:`view_card_total_gb`)."""
        return view_card_total_gb(
            self._process_map.get_reported_total_vram_mb(
                device_index=device_index if self._multi_gpu_routing_active else None,
            ),
            multi_gpu_routing_active=self._multi_gpu_routing_active,
            device_index=device_index,
        )

    def _job_card_index(self, job: ImageGenerateJobPopResponse, device_index: int | None) -> int | None:
        """Return the card a job's figures are read for: its lane's card while it runs, else ``device_index``."""
        lane = self._process_map.process_running_job(job)
        return lane.device_index if lane is not None else device_index

    def observe_disaggregated_sampling_peak(
        self, job_info: HordeJobInfo, peak_reserved_mb: float, device_index: int | None
    ) -> None:
        """Fold a disaggregated sampler's measured peak into the store under this job's SAMPLE_ISOLATED key.

        The message dispatcher observes the monolithic case under :attr:`FootprintStage.SAMPLE`, but a
        disaggregated UNet-only sampler's peak arrives through the orchestrator (which alone binds the pinned
        sampler process to the job's stage), so this is the seam that closes that gap. It records under
        :attr:`FootprintStage.SAMPLE_ISOLATED`, a distinct key from the monolithic whole-job peak: mixed
        operation is designed (a stage fault re-routes a disaggregated job monolithic), so a single monolithic
        peak must not raise the isolated-sampler estimate and forfeit the second concurrent sampler. The peak
        figure is the pinned sampler process's latest reported ``process_peak_reserved_mb`` at sample completion:
        it is the allocator high-water since the process's previous memory report, so it can lag the true
        sampling peak by up to one report interval, but it is the best-attributable reading at this seam.
        Raise-only semantics apply (a non-positive reading, or one above what the card can hand a process, is
        ignored by the store); a store-less, unkeyable, or model-less job is a no-op.
        """
        store = self._footprint_store
        if store is None:
            return
        job = job_info.sdk_api_job_info
        if job.model is None:
            return
        key = sampling_footprint_key(
            job,
            self._model_metadata.get_baseline(job.model),
            stage=FootprintStage.SAMPLE_ISOLATED,
            card_total_gb=self._footprint_card_gb(device_index),
        )
        if key is None:
            return
        store.observe_job_peak(
            key,
            job_class_key(key, job),
            peak_reserved_mb,
            plausible_max_mb=plausible_sampling_peak_mb(
                key,
                self._process_map.get_reported_total_vram_mb(),
                batch=job.payload.n_iter or 1,
            ),
        )

    def _tenant_lane_by_process_id(self, device_index: int | None) -> dict[int, TenantLane]:
        """Class every live GPU process on the card for the room breakdown a refusal is explained with.

        Inference processes are idle or busy by whether they are serving a job; the requester's own target
        slot is reclassed at pricing time, since the same snapshot serves every request in a cycle. The
        download process never holds a CUDA context and is left out.
        """
        lane_by_type = {
            HordeProcessType.SAFETY: TenantLane.SAFETY,
            HordeProcessType.POST_PROCESS: TenantLane.POST_PROCESS,
            HordeProcessType.UTILITIES: TenantLane.UTILITIES,
            HordeProcessType.VAE_LANE: TenantLane.VAE_LANE,
            HordeProcessType.COMPONENT: TenantLane.COMPONENT,
        }
        safety_on_card = self._safety_on_gpu_permitted and not self._process_lifecycle.is_safety_gpu_paused
        lanes: dict[int, TenantLane] = {}
        for process_info in self._process_map.values():
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_type == HordeProcessType.SAFETY and not safety_on_card:
                continue
            if process_info.process_type == HordeProcessType.INFERENCE:
                lanes[process_info.process_id] = (
                    TenantLane.INFERENCE_BUSY if process_info.is_process_busy() else TenantLane.INFERENCE_IDLE
                )
                continue
            lane = lane_by_type.get(process_info.process_type)
            if lane is not None:
                lanes[process_info.process_id] = lane
        return lanes

    def _gpu_process_activity_ids(self, device_index: int | None) -> tuple[frozenset[int], frozenset[int]]:
        """Return the idle and busy GPU-process ids on a card, for the arbiter's release-cache targeting.

        A RELEASE_CACHE target is an idle GPU process that plausibly still holds *reclaimable* allocator
        cache: its measured reservation exceeds its in-use allocation by at least
        ``_RELEASE_CACHE_MIN_RECLAIMABLE_MB``, so an ``empty_cache`` could return that reserved-but-unallocated
        margin to the card. A process whose reservation is its resident footprint (a component/VAE/post-process
        lane holding encoders or a still-loaded model, where allocated tracks reserved) has no such margin and
        is not a target: asking it to release frees nothing, and emitting a rung that can never yield would keep
        the escalation ladder non-empty forever. An idle process that still holds a horde model is an eviction
        candidate (a distinct ladder rung), not a cache-release target, so it is left out here to keep the two
        remedies separate, unless its model is in host RAM (:meth:`_releases_component_device_weights`). A busy
        process is never a target. When the in-use allocation has not yet been reported the reclaimable margin
        cannot be measured, so the process is not targeted rather than assumed to hold cache. A process with a
        release outstanding is not targeted again, and one whose release returned nothing is not a target until it
        loads or unloads a model (:meth:`_release_cache_grade`). A lane that owns a dispatched job is counted busy
        whatever it last reported. It is committed to that job until its first step, and a release queued ahead
        of the job's start moves off the device the split components the job is about to load.
        """
        cache_bearing = (
            HordeProcessType.INFERENCE,
            HordeProcessType.POST_PROCESS,
            HordeProcessType.VAE_LANE,
            HordeProcessType.COMPONENT,
        )
        idle: set[int] = set()
        busy: set[int] = set()
        for process_info in self._process_map.values():
            if process_info.process_type not in cache_bearing:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.is_process_busy() or process_info.current_inference_job() is not None:
                busy.add(process_info.process_id)
                continue
            if process_info.loaded_horde_model_name is not None:
                if self._releases_component_device_weights(process_info) and not self._release_cache_withheld(
                    process_info,
                ):
                    idle.add(process_info.process_id)
                continue
            reserved_mb = process_info.process_reserved_mb
            allocated_mb = process_info.process_allocated_mb
            if reserved_mb is None or allocated_mb is None:
                continue
            if reserved_mb - allocated_mb >= _RELEASE_CACHE_MIN_RECLAIMABLE_MB and not self._release_cache_withheld(
                process_info,
            ):
                idle.add(process_info.process_id)
        return frozenset(idle), frozenset(busy)

    def _release_cache_withheld(self, process_info: HordeProcessInfo) -> bool:
        """Whether the lane is passed over as a release target: its release is outstanding or returned nothing."""
        return self._release_cache_grade(process_info) in (
            ReleaseCacheGrade.AWAITING_GRADE,
            ReleaseCacheGrade.RETURNED_NOTHING,
        )

    def _release_cache_grade(self, process_info: HordeProcessInfo) -> ReleaseCacheGrade:
        """Grade the lane's outstanding allocator-cache release, as the ladder grades a lane rung after a settle.

        Every reclaim step is graded on what it freed. A release the child could not honour (live references
        still pin the blocks) leaves the reservation within ``_RELEASE_CACHE_MIN_RECLAIMABLE_MB`` of the figure it
        was sent at, and sending it again every cycle would keep an acting rung on the ladder that resets the
        starved head's clock without returning anything. The release gets the teardown verification settle
        before an unmoved reservation is graded, so a report still in flight is never read as a refusal; until
        then the lane is not asked again. A graded refusal stands until a load or an unload clears the record
        (:meth:`HordeProcessInfo.forget_release_cache_request`); a moved reservation clears it at once.
        """
        grade = process_info.release_cache_grade(
            now=self._clock(),
            settle_seconds=teardown_verification_settle_seconds(),
            min_return_mb=_RELEASE_CACHE_MIN_RECLAIMABLE_MB,
        )
        if grade is ReleaseCacheGrade.RETURNED:
            process_info.forget_release_cache_request()
            return ReleaseCacheGrade.NO_REQUEST
        if grade is ReleaseCacheGrade.RETURNED_NOTHING and not process_info.release_cache_refusal_logged:
            process_info.release_cache_refusal_logged = True
            logger.info(
                f"Process {process_info.process_id} still reserves {process_info.process_reserved_mb} MB "
                f"{teardown_verification_settle_seconds():.0f}s after an allocator-cache release sent at "
                f"{process_info.release_cache_requested_at_reserved_mb} MB; it is no longer a release target until "
                "it loads or unloads a model.",
            )
        return grade

    def _releases_component_device_weights(self, process_info: HordeProcessInfo) -> bool:
        """Whether a cache release would return an idle inference lane's reservation though it holds a model.

        A lane waiting for a job with its model in host RAM can still hold device weights of its cached split text
        encoder and VAE, as live allocation an ``empty_cache`` alone cannot return. The child moves those weights
        to host RAM on the same release while it idles with its model off the device, keeping the cache entries,
        so such a lane is a target once its reservation reaches the release threshold. A lane whose weights are on
        the device is the eviction rung's.
        """
        reserved_mb = process_info.process_reserved_mb
        return (
            process_info.process_type == HordeProcessType.INFERENCE
            and process_info.last_process_state == HordeProcessState.WAITING_FOR_JOB
            and reserved_mb is not None
            and reserved_mb >= _RELEASE_CACHE_MIN_RECLAIMABLE_MB
            and not self._candidate_weights_resident_on_process(
                process_info.loaded_horde_model_name,
                process_info.process_id,
            )
        )

    def _held_idle_returns_mb(self, device_index: int | None, release_targets: frozenset[int]) -> dict[int, float]:
        """What a rung returns from each idle inference lane on the card that holds a model or components (MB).

        The admission room permits only this much of such a lane, since the context teardown never takes it. An
        eviction or a cache release returns its reservation; a lane whose model is in host RAM and which is not
        a release target holds nothing a rung returns, unless its release is still inside the settle. A lane
        whose unload the device refused returns nothing either. The ladder passes it over until it next
        materialises weights (:attr:`HordeProcessInfo.vram_unload_refused`). A lane that owns a dispatched job
        returns nothing, bare or not. It is committed to that job until its first step, so every reclaim
        actuator declines it and the room lists its tenancy as a rung that is not permitted. Other bare
        contexts are left out, since their whole tenancy is the teardown's.
        """
        returns: dict[int, float] = {}
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE or process_info.is_process_busy():
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.current_inference_job() is not None:
                returns[process_info.process_id] = 0.0
                continue
            if pricing.is_bare_context(
                model=process_info.loaded_horde_model_name,
                held_component_count=len(process_info.held_components or ()),
            ):
                continue
            if process_info.vram_unload_refused:
                returns[process_info.process_id] = 0.0
                continue
            model_in_host_ram = process_info.loaded_horde_model_name is not None and not (
                self._candidate_weights_resident_on_process(
                    process_info.loaded_horde_model_name,
                    process_info.process_id,
                )
            )
            release_outstanding = self._release_cache_grade(process_info) is ReleaseCacheGrade.AWAITING_GRADE
            if model_in_host_ram and process_info.process_id not in release_targets and not release_outstanding:
                returns[process_info.process_id] = 0.0
                continue
            returns[process_info.process_id] = max(0.0, float(process_info.process_reserved_mb or 0))
        return returns

    def build_vram_arbiter_device_state(
        self,
        device_index: int | None,
        *,
        active_sampling_peaks_total_mb: float = 0.0,
        governor_state: GovernorState | None = None,
        device_reading: DeviceMemoryReading | None = None,
        reclaim_unresolved: bool = False,
        device_free_unavailable: bool = False,
    ) -> DeviceVramState:
        """Assemble the frozen per-device VRAM measurement the arbiter prices this cycle's requests against.

        Sourced entirely from figures the scheduler already holds: the measured-truth admission identity's
        primary input (the frozen device-free reading, passed in) plus the outstanding reservations and the
        noise buffer, and the concurrent-sampling headroom's terms (baseline, fixed and marginal context
        overhead, the live context counts, the operator reserve, the lane decode spike). The committed floor
        and staleness are still assembled for diagnostics and telemetry but the admission path no longer reads
        them. No NVML read and no torch import; the measurement is the parent's already-reconciled state.

        The admission-reservation flows are reconciled by omission before the outstanding total is read
        (:meth:`_outstanding_planned_vram_mb`): a preload whose process finished, faulted, or died, an in-progress
        job that finalised or died, or a child that left ``PROCESS_STARTING`` drops its reservation here so a
        re-ask is never blocked by a dead unit's stale reservation. The preload
        flow's share is also carried separately, so the arbiter can price drain-side requests (post-processing)
        net of RAM-staged loads whose VRAM claim waits on that very drain completing.
        """
        device_free_mb = None if device_reading is None else device_reading.free_mb
        raw_total_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        baseline_mb = self._admission_baseline_mb(device_index)
        committed_mb = self._process_map.committed_vram_mb(
            context_constant_mb=self.resolved_context_constant_mb(),
            device_index=device_index,
        )
        # The foreign floor is what other programs hold, read as total less free less the worker's share.
        # Only a device-wide figure has other programs inside it, so no other reading feeds a sample.
        device_wide_free_mb = device_free_mb if device_reading is not None and device_reading.is_device_wide else None
        worker_footprint = self._foreign_reading_worker_footprint(
            device_index,
            device_reading=device_reading,
            ledger_footprint_mb=committed_mb,
        )
        sustained_floor_mb = self._sustained_foreign_floor_mb(
            device_index,
            total_vram_mb=raw_total_mb,
            device_free_mb=device_wide_free_mb,
            worker_footprint_mb=worker_footprint.footprint_mb,
        )
        self._log_foreign_floor_move(
            device_index,
            sustained_floor_mb,
            total_vram_mb=raw_total_mb,
            device_free_mb=device_wide_free_mb,
            footprint=worker_footprint,
            ledger_footprint_mb=committed_mb,
        )
        foreign_floor_mb = floor_with_known_tenant_mb(
            sustained_floor_mb,
            self._managed_tenant_footprint_mb(device_index),
        )
        oldest_report_age = self._process_map.oldest_committed_report_age_seconds(
            now=time.time(),
            device_index=device_index,
        )
        committed_is_stale = oldest_report_age is not None and oldest_report_age > _REPORT_STALENESS_SECONDS
        planned_mb = self._outstanding_planned_vram_mb(device_index)
        per_process_reserved = self._process_map.reserved_by_pid(device_index)
        card_process_ids = self._process_ids_on_card(device_index)
        preload_planned_mb = self._reserve_ledger.effective_planned_vram_mb_for_flow(
            PRELOAD_ADMISSION_FLOW,
            per_process_reserved,
            target_process_ids=card_process_ids,
        )
        noise_buffer_mb = self.card_admission_margin_mb(device_index, raw_total_mb)
        self._head_admission.note_admission_headroom(
            device_index,
            None if device_free_mb is None else device_free_mb - planned_mb - noise_buffer_mb,
        )

        override_mb = self._config_overhead_override_mb()
        per_process_mb = self._overhead.per_process_mb(config_override_mb=override_mb, device_index=device_index)
        marginal_mb = self._overhead.marginal_mb(config_override_mb=override_mb, device_index=device_index)
        if marginal_mb is None or marginal_mb <= 0:
            marginal_mb = _SEEDED_MARGINAL_CONTEXT_OVERHEAD_MB
        safety_contexts = (
            1 if self._safety_on_gpu_permitted and not self._process_lifecycle.is_safety_gpu_paused else 0
        )
        post_process_contexts = (
            0
            if self._process_lifecycle.is_post_process_gpu_paused
            else self._process_map.num_post_process_processes(device_index=device_index)
        )
        vae_lane_contexts = (
            0
            if self._process_lifecycle.is_vae_lane_gpu_paused
            else self._process_map.num_vae_lane_processes(device_index=device_index)
        )
        component_lane_contexts = (
            0
            if self._process_lifecycle.is_component_gpu_paused
            else self._process_map.num_component_processes(device_index=device_index)
        )
        idle_process_ids, busy_process_ids = self._gpu_process_activity_ids(device_index)
        utilities_contexts = self._process_map.num_utilities_processes(device_index=device_index)
        return DeviceVramState(
            total_vram_mb=raw_total_mb,
            baseline_mb=baseline_mb,
            committed_vram_mb=committed_mb,
            planned_unmaterialized_mb=planned_mb,
            preload_planned_unmaterialized_mb=preload_planned_mb,
            committed_is_stale=committed_is_stale,
            noise_buffer_mb=noise_buffer_mb,
            per_process_reserved_mb=per_process_reserved,
            idle_process_ids=idle_process_ids,
            busy_process_ids=busy_process_ids,
            num_loaded_inference_processes=self._process_map.num_loaded_inference_processes(
                device_index=device_index,
            ),
            safety_context_count=safety_contexts,
            safety_reclaim_allowed=(
                self._residency_should_pause_safety(device_index) and self._job_tracker.safety_backlog_depth == 0
            ),
            safety_weights_demotable=self._safety_weights_reclaimable(device_index),
            safety_residency_fixed=self._safety_residency_fixed_on(device_index) and safety_contexts > 0,
            safety_footprint_mb=self._safety_footprint_mb() if safety_contexts > 0 else 0.0,
            lane_by_process_id=self._tenant_lane_by_process_id(device_index),
            held_idle_returns_mb=self._held_idle_returns_mb(device_index, idle_process_ids),
            utilities_context_count=utilities_contexts,
            post_process_reclaim_allowed=(
                post_process_contexts > 0
                and self._starved_head_lane_reclaim_permitted(device_index)
                and self._has_idle_service_lane_for_reclaim(HordeProcessType.POST_PROCESS, device_index)
            ),
            utilities_reclaim_allowed=(
                utilities_contexts > 0
                and self._starved_head_lane_reclaim_permitted(device_index)
                and self._starved_head_utilities_pause_permitted(device_index)
                and not self._process_lifecycle.is_utilities_gpu_paused
                and self._has_idle_service_lane_for_reclaim(HordeProcessType.UTILITIES, device_index)
            ),
            post_process_context_count=post_process_contexts,
            vae_lane_context_count=vae_lane_contexts,
            vae_lane_reclaim_allowed=(
                vae_lane_contexts > 0
                and self._has_idle_service_lane_for_reclaim(HordeProcessType.VAE_LANE, device_index)
            ),
            component_lane_context_count=component_lane_contexts,
            component_lane_reclaim_allowed=(
                component_lane_contexts > 0
                and self._has_idle_service_lane_for_reclaim(HordeProcessType.COMPONENT, device_index)
            ),
            per_process_overhead_mb=per_process_mb,
            marginal_mb=marginal_mb,
            vram_reserve_mb=self._vram_budget.reserve_mb,
            vae_lane_decode_spike_mb=self._vae_lane_decode_spike_charge_mb(device_index=device_index),
            active_sampling_peaks_total_mb=active_sampling_peaks_total_mb,
            governor_state=governor_state,
            device_free_mb=device_free_mb,
            device_free_provenance=None if device_reading is None else device_reading.provenance,
            device_free_unavailable=device_free_unavailable,
            foreign_floor_mb=foreign_floor_mb,
            reclaim_unresolved=reclaim_unresolved,
        )

    def _sustained_foreign_floor_mb(
        self,
        device_index: int | None,
        *,
        total_vram_mb: float | None,
        device_free_mb: float | None,
        worker_footprint_mb: float,
    ) -> float | None:
        """Return this card's sustained foreign-VRAM floor (MB), advancing the trailing-window tracker.

        The instantaneous foreign reading is ``total - device_free - worker_footprint``: the device VRAM the
        NVML reading shows used, less the worker's own footprint (see
        :meth:`_foreign_reading_worker_footprint_mb`), so what remains is the VRAM the OS/desktop/other
        processes hold. It is handed to the tracker only when the card is fully measured and at least one
        worker process has reported its VRAM footprint. Otherwise (cold start, children not yet reporting) no
        reading is offered and the floor stays None, preserving the arbiter's pre-foreign behaviour. The
        tracker keeps only positive readings and returns their minimum over its trailing window, or None until
        a full window has been observed.
        """
        device_key = device_index if device_index is not None else 0
        if (
            total_vram_mb is not None
            and device_free_mb is not None
            and self._process_map.committed_ledger_processes(device_index)
        ):
            foreign_now_mb: float | None = total_vram_mb - device_free_mb - worker_footprint_mb
        else:
            foreign_now_mb = None
        return self._foreign_vram_floor.update(device_key, foreign_now_mb, now=self._foreign_floor_clock())

    def _foreign_reading_worker_footprint_mb(
        self,
        device_index: int | None,
        *,
        device_reading: DeviceMemoryReading | None,
        ledger_footprint_mb: float,
    ) -> float:
        """Return the worker's own device memory (MB) the foreign reading subtracts from the card's use.

        Where the reading includes the driver's per-process usage and lists at least one of the worker's
        processes, the footprint is the sum of that usage over the worker's pids on the card. That figure is a
        measurement taken with the free figure, so it neither lags a release nor misses a load in flight, as the
        ledger built from the children's reports can. A worker process the driver does not list holds no
        context on the card and counts nothing. Otherwise (WDDM gives no per-process figure, or no worker pid is
        listed, as in a separate pid namespace) the ledger estimate stands. Admission prices the ledger either way.
        """
        return self._foreign_reading_worker_footprint(
            device_index,
            device_reading=device_reading,
            ledger_footprint_mb=ledger_footprint_mb,
        ).footprint_mb

    def _foreign_reading_worker_footprint(
        self,
        device_index: int | None,
        *,
        device_reading: DeviceMemoryReading | None,
        ledger_footprint_mb: float,
    ) -> _WorkerFootprintReading:
        """Return the worker footprint the foreign reading subtracts, with the branch that produced it.

        See :meth:`_foreign_reading_worker_footprint_mb` for the figure. The source is kept for the floor-move log
        line, since the ledger branch can under-count memory the worker's processes hold between jobs, and the
        floor then learns that memory as foreign.
        """
        process_used_mb = None if device_reading is None else device_reading.process_used_mb
        if process_used_mb is None:
            return _WorkerFootprintReading(
                footprint_mb=ledger_footprint_mb,
                source="the ledger, since the driver reports no per-process usage",
                listed_pids=0,
            )
        worker_pids = {
            process_info.os_pid
            for process_info in self._process_map.values()
            if process_info.os_pid is not None and (device_index is None or process_info.device_index == device_index)
        }
        listed_worker_pids = worker_pids.intersection(process_used_mb)
        if not listed_worker_pids:
            return _WorkerFootprintReading(
                footprint_mb=ledger_footprint_mb,
                source="the ledger, since the driver lists no worker pid",
                listed_pids=0,
            )
        return _WorkerFootprintReading(
            footprint_mb=sum(process_used_mb[pid] for pid in listed_worker_pids),
            source="the driver's per-process usage",
            listed_pids=len(listed_worker_pids),
        )

    def _log_foreign_floor_move(
        self,
        device_index: int | None,
        floor_mb: float | None,
        *,
        total_vram_mb: float | None,
        device_free_mb: float | None,
        footprint: _WorkerFootprintReading,
        ledger_footprint_mb: float,
    ) -> None:
        """Log a card's sustained foreign floor once each time it moves, with the reading that moved it.

        The floor is the minimum over a trailing window, so it rises only when the lowest samples age out and falls
        only on a new low. Logging the move with the worker footprint, the footprint's source and the ledger
        figure shows whether a rise is a new foreign tenant or memory held by the worker's processes that the
        subtracted footprint missed.
        """
        device_key = device_index if device_index is not None else 0
        previous = self._logged_foreign_floor_mb.get(device_key)
        if device_key in self._logged_foreign_floor_mb and (
            previous == floor_mb or (previous is not None and floor_mb is not None and abs(previous - floor_mb) < 1.0)
        ):
            return
        self._logged_foreign_floor_mb[device_key] = floor_mb
        reading_mb = (
            total_vram_mb - device_free_mb - footprint.footprint_mb
            if total_vram_mb is not None and device_free_mb is not None
            else None
        )
        # Log contract: analysis/log_signatures.py (foreign_floor_moved).
        logger.debug(
            f"Foreign floor on device {device_key} moved from {_mb_or_none(previous)} to {_mb_or_none(floor_mb)}: "
            f"total {_mb_or_none(total_vram_mb)}, device free {_mb_or_none(device_free_mb)}, worker footprint "
            f"{footprint.footprint_mb:.0f}MB from {footprint.source} ({footprint.listed_pids} pids listed), ledger "
            f"{ledger_footprint_mb:.0f}MB, reading {_mb_or_none(reading_mb)}.",
        )

    def achievable_ceiling_mb(
        self,
        device_index: int | None,
        *,
        include_foreign_floor: bool = True,
    ) -> float | None:
        """Return a card's current achievable VRAM ceiling (MB): total net of noise and the standing foreign floor.

        The most VRAM this card could offer one load right now, read live so a conditional ceiling hold can lift
        the moment the foreign floor recedes. None when the card's total is unknown (no GPU child has reported
        yet). Reads the foreign floor through :meth:`current_foreign_floor_mb`, without recording a fresh
        sample, so a ceiling read never perturbs the observation window. With ``include_foreign_floor`` False the
        ceiling is the total net of the admission margin only, the room a load has when the foreign tenancy is
        at its least.
        """
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        if total_vram_mb is None:
            return None
        ceiling_mb = total_vram_mb - self.card_admission_margin_mb(device_index, total_vram_mb)
        if not include_foreign_floor:
            return ceiling_mb
        return ceiling_mb - (self.current_foreign_floor_mb(device_index) or 0.0)

    def current_foreign_floor_mb(self, device_index: int | None) -> float | None:
        """Return a card's standing foreign floor (MB) without recording a sample, or None when nothing is known.

        The larger of the learned sustained floor and the managed text backend's measured footprint when it
        serves on this card. The ceiling, the scheduling snapshot, the unpausable tenancy and the safety card
        choice read it here; the per-cycle arbiter state combines the same two figures.
        """
        device_key = device_index if device_index is not None else 0
        learned_floor_mb = self._foreign_vram_floor.current_floor_mb(device_key, now=self._foreign_floor_clock())
        return floor_with_known_tenant_mb(learned_floor_mb, self._managed_tenant_footprint_mb(device_index))

    def card_dominance(self, device_index: int | None) -> pricing.CardDominance | None:
        """Return the card's dominance verdict, recomputed only when one of its inputs has changed.

        The inputs are the card's offered set and whole-card pins, its total, both context constants, the
        admission margin, the foreign floor bucketed as the forecast log buckets it, and the observation counts
        of the offered baselines' pooled sampling keys. Each read compares them with the cached verdict's, so a
        verdict is computed once per change of the card's configuration, footprints or floor, never per cycle.
        None until a child has reported the card's total.
        """
        inputs = self._dominance_inputs(device_index)
        if inputs is None:
            return None
        cached = self._card_dominance.get(device_index)
        if cached is not None and cached.inputs == inputs:
            return cached
        dominance = self._compute_card_dominance(device_index, inputs)
        self._card_dominance[device_index] = dominance
        rungs_changed = cached is None or {model: verdict.rung for model, verdict in cached.verdicts.items()} != {
            model: verdict.rung for model, verdict in dominance.verdicts.items()
        }
        device_key = device_index if device_index is not None else 0
        log = logger.info if rungs_changed else logger.debug
        log(f"Dominance verdict for device {device_key}: {dominance.describe()}")
        return dominance

    def whole_card_seat(
        self,
        model: str,
        device_index: int | None,
        *,
        include_foreign_floor: bool = True,
    ) -> WholeCardSeat | None:
        """Return the partial-load seat a rung-2 or pinned model needs on a card and the card's achievable ceiling.

        None when the model is not rung-2 and not pinned, when it does not have a seat (a model outside the
        extra-large tier, or one whose seat cannot be priced from the store's figures yet) or when the card is not
        yet sized. The serviceability verdict then keeps its other rules. The seat is priced without the WDDM
        paging state. Paging describes the card at this instant, and a whole-card model's dispatch takes the card
        before its load, so paging is a dispatch-time input only (:func:`pricing.partial_seat_mb`).
        The offer reads this with the foreign floor in the ceiling. The preload gate reads it without the floor
        (:meth:`_preload_gate_whole_card_seat`), so a job accepted before the floor rose is never faulted by it.
        """
        dominance = self.card_dominance(device_index)
        if dominance is None:
            return None
        seat_mb = dominance.seats_mb.get(model)
        if seat_mb is None:
            return None
        ceiling_mb = self.achievable_ceiling_mb(device_index, include_foreign_floor=include_foreign_floor)
        if ceiling_mb is None:
            return None
        return WholeCardSeat(seat_mb=seat_mb, ceiling_mb=ceiling_mb)

    def _preload_gate_whole_card_seat(self, model: str, device_index: int | None) -> WholeCardSeat | None:
        """Return a rung-2 or pinned model's seat for the preload gate, with a ceiling that leaves out the floor."""
        return self.whole_card_seat(model, device_index, include_foreign_floor=False)

    def _dominance_inputs(self, device_index: int | None) -> pricing.DominanceInputs | None:
        """Return the figures the card's dominance verdict depends on, or None while the card is unsized."""
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        if total_vram_mb is None or total_vram_mb <= 0:
            return None
        config = self._card_bridge_data(device_index)
        offered = self._configured_image_models() if device_index is None else config.image_models_to_load
        offered_models = (
            frozenset(str(model) for model in offered)
            if isinstance(offered, (list, tuple, set, frozenset))
            else frozenset()
        )
        store = self._footprint_store
        card_gb = card_total_gb(total_vram_mb)
        counts = tuple(
            (baseline_id, tuple(store.observation_count(key) for key in keys) if store is not None else ())
            for baseline_id, keys in (
                self._offered_sample_keys(offered_models, card_gb) if card_gb is not None else ()
            )
        )
        return pricing.DominanceInputs(
            offered_models=offered_models,
            whole_card_pins=pricing.whole_card_pins(config),
            total_vram_mb=float(total_vram_mb),
            first_context_mb=self._per_process_overhead_mb(device_index),
            marginal_context_mb=self._marginal_or_seed_mb(device_index),
            admission_noise_mb=self.card_admission_margin_mb(device_index, total_vram_mb),
            foreign_floor_bucket=diagnostic_mb_bucket(self.current_foreign_floor_mb(device_index)),
            sample_observation_counts=counts,
        )

    def _offered_sample_keys(
        self,
        offered_models: frozenset[str],
        card_gb: int,
    ) -> tuple[tuple[str, tuple[FootprintKey, ...]], ...]:
        """Return each offered baseline's pooled sampling keys on the card, one per band, cached per card size."""
        cached = self._dominance_sample_keys.get(card_gb)
        if cached is not None and cached[0] == offered_models:
            return cached[1]
        baseline_ids = sorted(
            {
                str(baseline)
                for baseline in (self._model_metadata.get_baseline(model) for model in offered_models)
                if baseline is not None
            },
        )
        keys = tuple(
            (
                baseline_id,
                tuple(
                    pricing.pooled_sample_key(baseline_id, band, card_total_gb=card_gb) for band in ResolutionBucket
                ),
            )
            for baseline_id in baseline_ids
        )
        self._dominance_sample_keys[card_gb] = (offered_models, keys)
        return keys

    def _marginal_or_seed_mb(self, device_index: int | None) -> float:
        """Return the marginal context cost (MB), or the seeded figure when it is unmeasured or non-positive."""
        marginal_mb = self._marginal_process_overhead_mb(device_index)
        if marginal_mb is None or marginal_mb <= 0.0:
            return _SEEDED_MARGINAL_CONTEXT_OVERHEAD_MB
        return marginal_mb

    def _compute_card_dominance(
        self,
        device_index: int | None,
        inputs: pricing.DominanceInputs,
    ) -> pricing.CardDominance:
        """Compute the card's dominance verdict and the partial-load seat of every rung-2 or pinned model."""
        store = self._footprint_store
        baselines = {model: self._model_metadata.get_baseline(model) for model in sorted(inputs.offered_models)}
        card_gb = card_total_gb(inputs.total_vram_mb)
        peaks = [
            pricing.model_sampling_peak(store, model, baseline, card_total_gb=card_gb)
            for model, baseline in baselines.items()
        ]
        dominance = pricing.decide_card_dominance(
            inputs,
            foreign_floor_mb=self.current_foreign_floor_mb(device_index) or 0.0,
            peaks=peaks,
            previous=self._card_dominance.get(device_index),
        )
        seats_mb = {
            model: self._representative_seat_mb(model, verdict.peak, device_index, total_vram_mb=inputs.total_vram_mb)
            for model, verdict in dominance.verdicts.items()
            if verdict.cannot_co_reside or pricing.pinned_by(inputs.whole_card_pins, model, baselines[model])
        }
        return replace(dominance, seats_mb=seats_mb)

    def _representative_seat_mb(
        self,
        model: str,
        peak: pricing.ModelSamplingPeak,
        device_index: int | None,
        *,
        total_vram_mb: float,
    ) -> float | None:
        """Return the partial-load seat (MB) of a plain job of ``model`` at the band its peak was priced at.

        It is the seat :func:`pricing.partial_seat_mb` prices a real job at, with the share of weights the card's
        learned step time and upload rate give and the fallback share where either is unknown.
        """
        baseline = self._model_metadata.get_baseline(model)
        baseline_id = str(baseline) if baseline is not None else None
        job = pricing.representative_job(model, side_px=pricing.seed_side_px(peak.band))
        weight_fraction = pricing.partial_seat_weight_fraction(
            weights_mb=predict_job_weight_mb(job, baseline_id),
            seconds_per_step=self._expected_seconds_per_step(job),
            upload_mb_per_second=self._card_upload_mb_per_second(device_index if device_index is not None else 0),
        )
        return pricing.partial_seat_on_card_mb(
            job,
            baseline_id,
            store=self._footprint_store,
            total_vram_mb=total_vram_mb,
            model_tier=self._model_size_tier(model),
            weight_fraction=weight_fraction,
            platform=self._platform,
        )

    def _managed_tenant_footprint_mb(self, device_index: int | None) -> float | None:
        """Return the managed text backend's measured footprint (MB) when it serves on this card, else None."""
        device_key = device_index if device_index is not None else 0
        tenant = self._managed_tenant_provider()
        footprint_mb = tenant.footprint_mb if tenant is not None and tenant.device_index == device_key else None
        self._note_managed_tenant_charge(device_index, footprint_mb)
        return footprint_mb

    def _note_managed_tenant_charge(self, device_index: int | None, footprint_mb: float | None) -> None:
        """Log a card's managed-tenant charge when it starts, changes with a relaunch, or ends.

        Every floor read passes through here, several times a cycle, so only an edge logs.
        """
        device_key = device_index if device_index is not None else 0
        previous_mb = self._charged_tenant_mb_by_device.get(device_key)
        if footprint_mb == previous_mb:
            return
        if footprint_mb is None:
            self._charged_tenant_mb_by_device.pop(device_key, None)
            logger.info(
                f"VRAM: the managed text backend no longer serves on device {device_key}; its "
                f"{previous_mb or 0.0:.0f} MB standing floor there is released.",
            )
            return
        self._charged_tenant_mb_by_device[device_key] = footprint_mb
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        if total_vram_mb is None:
            ceiling_text = "the card's total is not reported yet"
        else:
            learned_floor_mb = self._foreign_vram_floor.current_floor_mb(
                device_key,
                now=self._foreign_floor_clock(),
            )
            ceiling_mb = (
                total_vram_mb
                - self.card_admission_margin_mb(device_index, total_vram_mb)
                - max(learned_floor_mb or 0.0, footprint_mb)
            )
            ceiling_text = f"the most one load on device {device_key} can now be offered is {ceiling_mb:.0f} MB"
        logger.info(
            f"VRAM: the managed text backend holds {footprint_mb:.0f} MB on device {device_key}; it is charged "
            f"as a standing floor there and {ceiling_text}.",
        )

    def snapshot(self) -> SchedulingSnapshot:
        """Freeze the worker as this cycle's pipelines see it.

        Built from the same accessors the pipelines read today, so a decision over the snapshot and the
        current inline reads agree within a cycle. The arbiter's per-card state is included only once the
        arbiter has a cycle, matching the every-gate-admits-on-missing-measurement contract.
        """
        arbiter = self._vram_arbiter
        now = self._clock()
        ram_verdict = self._governor.last_ram_verdict

        def arbiter_state(device_index: int | None) -> DeviceVramState | None:
            if arbiter is None or not arbiter.has_cycle:
                return None
            return arbiter.device_state(device_index)

        return build_scheduling_snapshot(
            now=now,
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            pending_in_placement_order=self.pending_inference_in_placement_order(),
            horde_model_map=self._horde_model_map,
            process_lifecycle=self._process_lifecycle,
            card_runtimes=self._card_runtimes,
            bridge_data=self._runtime_config.bridge_data,
            model_metadata=self._model_metadata,
            footprint_store=self._footprint_store,
            overhead=self._overhead,
            reserve_ledger=self._reserve_ledger,
            vram_budget=self._vram_budget,
            ram_budget=self._ram_budget,
            whole_card_ledger=self._whole_card_ledger,
            whole_card_phase=lambda device_index: self._whole_card_ledger.phase(
                device_index,
                now=now,
                establish_grace_seconds=WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
            ),
            measured_free_mb=lambda device_index: self._measured_free_vram_mb(device_index=device_index),
            reported_total_mb=lambda device_index: self._process_map.get_reported_total_vram_mb(
                device_index=device_index,
            ),
            governor_state=self.governor_state,
            platform=self._platform,
            growth_held=self.is_vram_growth_held,
            arbiter_state=arbiter_state,
            foreign_floor_mb=self.current_foreign_floor_mb,
            dominance=self.card_dominance,
            pop_claim_model=claim.model if (claim := self._standing_pop_claim()) is not None else None,
            eligible_cards=self._eligible_card_indices,
            disaggregation_class_eligible=self._is_disaggregation_class_eligible,
            unserviceable_reason=self._unserviceable_job_reason,
            component_charge_mb=self._unet_component_charge_mb,
            staging_charge_mb=self._checkpoint_staging_charge_mb,
            checkpoint_file_mb=lambda job: None if job.model is None else self._checkpoint_file_mb(job.model),
            feature_ram_mb=lambda job: self._job_feature_ram(job).total_mb,
            swap_charge_mb=self._learned_swap_charge_mb,
            checkpoint_models_held=self._checkpoint_models_held_on,
            host_ram=HostRamSnapshot(
                available_mb=self._measured_available_ram_mb(),
                total_mb=self._measured_total_ram_mb(),
                reserve_mb=self._ram_budget.reserve_mb,
                outstanding_planned_mb=self._outstanding_planned_ram_mb(),
                danger_floor_mb=self._ram_danger_floor_mb(),
                pressure=ram_verdict if ram_verdict is not None else self._ram_pressure_verdict(),
                available_commit_mb=self._measured_available_commit_mb(),
            ),
            budget_active=self._budget_active(),
            vram_reserve_mb=self._vram_budget.reserve_mb,
            safety_footprint_mb=self._safety_footprint_mb(),
            safety_on_gpu_permitted=self._safety_on_gpu_permitted,
            context_constant_mb=self.resolved_context_constant_mb(),
            max_inference_processes=self._max_inference_processes,
            max_concurrent_inference_processes=self._max_concurrent_inference_processes,
            draining_process_ids=frozenset(self._processes_draining_for_ram),
            shutting_down=self._state.shutting_down,
            recent_job_ttl=self._state.recent_job_ttl,
            post_processing_lane_card_index=self._post_processing_lane_card_index(),
            pending_post_processing_reserve_mb=self._pending_post_processing_reserve_mb(device_index=None),
            models_with_results=frozenset(
                model
                for model in {
                    *(info.loaded_horde_model_name for info in self._process_map.values()),
                    *(job.model for job in self._job_tracker.jobs_pending_inference),
                    *(job.model for job in self._job_tracker.jobs_in_progress),
                }
                if model is not None and self._job_tracker.has_model_produced_result(model)
            ),
            ledgers=snapshot_ledgers(
                head_admission=self._head_admission,
                dispatch_holds=self._dispatch_holds,
                retention=self._retention,
                safety_placement=self._safety_placement,
                ram_reclaim=self._ram_reclaim,
            ),
            remaining_sampling_seconds=self._sampling_slot_remaining_seconds,
            dispatch_overhead_seconds=self._expected_dispatch_overhead_seconds,
            preload_slot_can_seat=preload_slot_can_seat,
        )

    def _sampling_slot_remaining_seconds(self, process_info: HordeProcessInfo) -> float | None:
        """Return the seconds left in a sampling slot's denoise loop, or None for a slot that is not inside one.

        The step fields outlive the job that wrote them, so a slot's figure is read only while it samples.
        """
        if process_info.last_process_state is not HordeProcessState.INFERENCE_STARTING:
            return None
        return self._remaining_sampling_seconds(process_info)

    def build_vram_arbiter_snapshot(
        self,
        *,
        active_sampling_peaks_total_mb: float = 0.0,
        governor_states: Mapping[int, GovernorState] | None = None,
        device_readings: Mapping[int, DeviceMemoryReading] | None = None,
        reclaim_unresolved_by_device: Mapping[int, bool] | None = None,
    ) -> MeasuredVramSnapshot:
        """Build the whole-worker frozen snapshot for one cycle, one entry per driven card.

        The single-GPU/worker-wide reading (device index None) is stored under card 0, matching how the
        scheduler keys its per-card admission counters, so a None-keyed request resolves to it. The parent
        supplies ``governor_states`` (the device-free governor's committed state per card), the
        ``device_readings`` map, and ``reclaim_unresolved_by_device`` (whether the verified
        reclaim ladder has exhausted itself while SATURATED per card) so each device state carries the
        admission inputs. A missing readings map falls back to the injected reading provider (see
        :meth:`set_device_reading_provider`) so a self-primed snapshot keeps the identity's primary input.
        With neither source the reading is absent and admission defers on it.
        """
        device_indices = {process_info.device_index for process_info in self._process_map.values()}
        if not device_indices:
            device_indices = {0}
        devices: dict[int, DeviceVramState] = {}
        for device_index in sorted(device_indices):
            governor_state = governor_states.get(device_index) if governor_states is not None else None
            if device_readings is not None:
                reading = device_readings.get(device_index)
            elif self._device_reading_provider is not None:
                reading = self._device_reading_provider(device_index)
            else:
                reading = None
            reclaim_unresolved = (
                reclaim_unresolved_by_device.get(device_index, False)
                if reclaim_unresolved_by_device is not None
                else False
            )
            devices[device_index] = self.build_vram_arbiter_device_state(
                device_index if self._multi_gpu_routing_active else None,
                active_sampling_peaks_total_mb=active_sampling_peaks_total_mb,
                governor_state=governor_state,
                device_reading=reading,
                reclaim_unresolved=reclaim_unresolved,
                device_free_unavailable=self._device_free_reading_unavailable(
                    device_index,
                    None if reading is None else reading.free_mb,
                ),
            )
        return MeasuredVramSnapshot(devices=devices)

    def refresh_vram_arbiter_reservations(self) -> None:
        """Bring the frozen cycle's outstanding reservations up to date with the bookings made since the freeze.

        The clearance controllers run after the cycle is frozen and book each grant they make, so a dispatch
        priced later in the same control-loop iteration reads the reservation total from before those grants.
        The dispatch gate calls this before it prices a resident dispatch of a family with a large text encoder,
        whose upload could overfill the card beside the new grant. Only the reservation terms are replaced, so
        the cycle keeps its single device measurement.
        """
        arbiter = self._vram_arbiter
        if arbiter is None or self._owns_private_vram_arbiter:
            return
        reservations: dict[int, tuple[float, float]] = {}
        for card in arbiter.cycle_device_indices:
            device_index = card if self._multi_gpu_routing_active else None
            planned_mb = self._outstanding_planned_vram_mb(device_index)
            preload_planned_mb = self._reserve_ledger.effective_planned_vram_mb_for_flow(
                PRELOAD_ADMISSION_FLOW,
                self._process_map.reserved_by_pid(device_index),
                target_process_ids=self._process_ids_on_card(device_index),
            )
            reservations[card] = (planned_mb, preload_planned_mb)
        arbiter.refresh_cycle_reservations(reservations)

    def _device_free_reading_unavailable(self, device_index: int, device_free_mb: float | None) -> bool:
        """Return whether a card has gone the reading bound with no device-free reading.

        A reading is late at a cold start by up to one report interval, and admission defers on it. A card
        still unread after :data:`_DEVICE_FREE_READING_BOUND_SECONDS` has no source that will answer, and
        deferring on it would hold every load for as long as the worker runs. The first reading to arrive
        clears the state. The bound runs only while a process on the card is up, since no source can answer
        before one is.
        """
        if device_free_mb is not None or not self._card_has_a_running_process(device_index):
            if self._device_free_missing_since.pop(device_index, None) is not None:
                self._device_free_unavailable_announced.discard(device_index)
            return False
        now = self._clock()
        missing_since = self._device_free_missing_since.setdefault(device_index, now)
        if now - missing_since < _DEVICE_FREE_READING_BOUND_SECONDS:
            return False
        if device_index not in self._device_free_unavailable_announced:
            self._device_free_unavailable_announced.add(device_index)
            logger.warning(
                f"Device {device_index} has had no device memory reading for "
                f"{_DEVICE_FREE_READING_BOUND_SECONDS:.0f}s. VRAM admission for it is taking the predictive "
                "path until a reading arrives.",
            )
        return True

    def _card_has_a_running_process(self, device_index: int) -> bool:
        """Whether an inference process on the card has finished starting, so a reading of the card is due.

        Every source of the reading needs a process on the card: the parent samples only cards its processes
        are on, and a child reports its memory once it is up. While the pool is still downloading, scanning or
        starting there is nothing to read and nothing to admit, so the wait for a reading has not begun. An
        inference process reports its device memory as it becomes ready. A service lane that is up earlier
        withholds the figure until it has a device context, so it does not start the wait.
        """
        return any(
            process_info.device_index == device_index
            and process_info.process_type == HordeProcessType.INFERENCE
            and process_info.last_process_state
            not in (
                HordeProcessState.PROCESS_STARTING,
                HordeProcessState.PROCESS_ENDING,
                HordeProcessState.PROCESS_ENDED,
            )
            for process_info in self._process_map.values()
        )

    def _overlap_memory_verdict(
        self,
        candidate_job: ImageGenerateJobPopResponse,
        *,
        target_device_index: int | None,
    ) -> bool | None:
        """The arbiter's answer to ``candidate_job``'s overlap memory demand: admits, withholds, or unpriced.

        Prices the candidate's marginal device cost against the cycle-frozen admission floor as a
        :attr:`VramRequestKind.MONOLITHIC_DISPATCH`: True when a FITS verdict admits, False when a DEFER or
        DENY withholds. Returns None when the demand cannot be priced at all (the arbiter is unwired,
        no cycle snapshot is frozen, or the candidate is model-less): the caller then relaxes the memory answer
        to admit, matching the predictive gate's admit-on-missing-telemetry contract, without treating the
        absence of telemetry as positive confirmation of room. A disaggregation-class candidate is priced with
        its sampler-only delta (``disaggregated``), so the concurrent decode spike the sampling gate already
        reserves is never double-counted here. No actuations run: the arbiter verdict's actuations are ignored
        because reclaim stays single-owner (the preload path drives it).

        The candidate's own staging charge is netted out, as the materialisation request nets it. A staged
        candidate's preload keeps its planned charge until its dispatch lands, and the candidate delta already
        is that load, so charging both prices the job twice and vetoes every overlap a staged job asks for.

        Under the clearance lease the dispatch only stages the job, so it is priced at the staging charge while
        clearance is expected inside the lease-acquire timeout (:func:`pricing.overlap_staging_charge_mb`).
        Past that bound the staged child would sample unpriced, so the full price stands. The duration term
        assumes clearance comes once the running samplers retire; a candidate whose peak fails the static
        retention fit (:meth:`_fits_beside_retained_residents`) gets no clearance then either, since the card
        cannot hold it beside the sibling contexts and retained weights, and the timeout would release it to
        sample unpriced on a card it cannot fit. Such a candidate is priced at its full delta, which the
        arbiter withholds, and the idle lane waits for a job that fits.
        """
        if not self._budget_active():
            return None
        arbiter = self._vram_arbiter
        if arbiter is None or not arbiter.has_cycle or candidate_job.model is None:
            return None
        lease_active = self._clearance_lease_active()
        baseline = self._model_metadata.get_baseline(candidate_job.model)
        staging_charge_mb = pricing.overlap_staging_charge_mb(
            clearance_lease_active=lease_active,
            baseline=baseline,
            running_remaining_sampling_seconds=(
                self._running_remaining_sampling_seconds(target_device_index) if lease_active else ()
            ),
            incoming_load_seconds=(
                self._process_map.recent_vram_load_seconds(target_device_index)
                if lease_active and target_device_index is not None
                else None
            ),
        )
        resident_model_info = self._horde_model_map.root.get(candidate_job.model)
        resident_pid = resident_model_info.process_id if resident_model_info is not None else None
        if staging_charge_mb is not None and resident_pid is not None:
            target = self._process_map.get(resident_pid)
            if target is not None and (
                self._fits_beside_retained_residents(
                    candidate_job,
                    target=target,
                    device_index=target_device_index,
                    include_target_retained=False,
                )
                is False
            ):
                staging_charge_mb = None
        own_planned_mb = (
            0.0
            if resident_pid is None
            else self._reserve_ledger.planned_charge_for_unit(
                PRELOAD_ADMISSION_FLOW,
                str(resident_pid),
                self._process_map.reserved_by_pid(target_device_index),
            )
        )
        request = VramRequest(
            kind=VramRequestKind.MONOLITHIC_DISPATCH,
            job_label=str(candidate_job.model),
            baseline=baseline,
            device_index=target_device_index,
            target_process_id=resident_pid,
            candidate_delta_mb=(
                staging_charge_mb
                if staging_charge_mb is not None
                else self._measured_admission_candidate_delta_mb(
                    candidate_job,
                    baseline,
                    process_id=resident_pid,
                    disaggregated=self._is_disaggregation_class_eligible(candidate_job),
                )
            ),
            own_planned_unmaterialized_mb=own_planned_mb,
        )
        return arbiter.evaluate(request).admits

    def _overlap_scope_jobs(
        self,
        target_device_index: int | None,
    ) -> tuple[ImageGenerateJobPopResponse, ...] | list[ImageGenerateJobPopResponse]:
        """The in-flight jobs an overlap onto ``target_device_index`` shares the card with (one card: all of them)."""
        if self._multi_gpu_routing_active and target_device_index is not None:
            return self._jobs_in_progress_on_card(target_device_index)
        return self._job_tracker.jobs_in_progress

    def _running_sampler_jobs(self, target_device_index: int | None) -> tuple[ImageGenerateJobPopResponse, ...]:
        """Return the running samplers an overlap onto ``target_device_index`` shares the card with.

        Under the clearance lease a dispatched job still waiting for its grant is not a running sampler
        (:meth:`_lane_waits_for_its_grant`). It has not opened its load-and-sample window, so it has no progress to
        read and may be waiting for room a later job's lane holds. Holding that later job behind it would leave
        both waiting until the lease-acquire timeout. Under two-phase clearance a job at full progress is also
        excluded, since it has released its slot and is decoding, and the clearance and the lease price both. A job
        no lane owns is kept, since its slot cannot be asked. Without the lease every in-flight job is one, because
        the dispatch opens the load-and-sample window and the overlap headway reads each in-flight job's progress.
        """
        in_progress_jobs = tuple(self._overlap_scope_jobs(target_device_index))
        if not self._clearance_lease_active():
            return in_progress_jobs
        decoding_lanes_released = self._two_phase_clearance_active()
        running_samplers: list[ImageGenerateJobPopResponse] = []
        for job in in_progress_jobs:
            process_info = self._process_map.process_running_job(job)
            if process_info is not None and self._lane_waits_for_its_grant(process_info, job):
                continue
            if decoding_lanes_released and self._in_flight_progress_fraction(job) >= 1.0:
                continue
            running_samplers.append(job)
        return tuple(running_samplers)

    def _lane_waits_for_its_grant(self, process_info: HordeProcessInfo, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``process_info`` is blocked in its clearance acquire for ``job``, with nothing on the card yet.

        A lane holding a sampling slot has its grant. Without one, the lane is waiting only while the clearance
        admission has held the job (:attr:`_clearance_held_since`) for less than the child's lease-acquire
        timeout and the job reports no progress. A lane held past that timeout has sampled through it and is
        loading or sampling unpriced, and one reporting progress is inside its denoise loop, so both are running
        samplers whatever the grant record says. A dispatched lane the admission has not yet been asked about is
        not waiting either, since nothing has withheld its grant.
        """
        if self._lane_holds_sampling_slot(process_info):
            return False
        held_since = self._clearance_held_since.get(str(job.id_)) if job.id_ is not None else None
        if held_since is None:
            return False
        if self._clock() - held_since >= CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS:
            return False
        return self._in_flight_progress_fraction(job) <= 0.0

    def soonest_lane_free_seconds(self, device_index: int | None) -> float | None:
        """Return the fewest sampling seconds left among the jobs running on a card, or None without an estimate.

        ``device_index`` is None for a worker that does not route by card. The popper reads this to time a
        standby pop. A job that has not reported enough steps for a trusted rate does not count, so a job
        that has just started cannot make the estimate read as nearly finished.
        """
        remaining = [
            seconds for seconds in self._running_remaining_sampling_seconds(device_index) if seconds is not None
        ]
        return min(remaining) if remaining else None

    def _running_remaining_sampling_seconds(self, target_device_index: int | None) -> tuple[float | None, ...]:
        """Each running sampler's remaining sampling seconds, None for one that is not inside its denoise loop.

        The samplers are :meth:`_running_sampler_jobs`. A job whose lane is staged, loading or not yet past the
        estimate's progress floor reads None, so the caller cannot treat a sampler with no trusted rate as about
        to finish.
        """
        remaining: list[float | None] = []
        for job in self._running_sampler_jobs(target_device_index):
            process_info = self._process_map.process_running_job(job)
            if process_info is None or process_info.last_process_state != HordeProcessState.INFERENCE_STARTING:
                remaining.append(None)
                continue
            remaining.append(self._remaining_sampling_seconds(process_info))
        return tuple(remaining)

    def _concurrent_overlap_allowed(
        self,
        candidate_job: ImageGenerateJobPopResponse,
        *,
        target_device_index: int | None = None,
    ) -> bool:
        """Whether ``candidate_job`` may start while other jobs are already sampling.

        Gathers the running samplers (those on ``target_device_index`` when multi-GPU routing is active, else
        worker-wide; under the clearance lease not the lanes still waiting for their grant, see
        :meth:`_running_sampler_jobs`)
        and defers to :func:`concurrent_overlap_permitted`, with the VRAM arbiter's dispatch verdict as the memory
        answer and the card's dominance arithmetic (:func:`pricing.pair_co_samples`) deciding which pairings may
        sample together at all. No actuations run on a DEFER; reclaim is driven only by the preload path. A blocked
        job keeps its queue position and is re-asked on the next scheduling pass.
        """
        in_progress_jobs = self._running_sampler_jobs(target_device_index)
        dominance = self.card_dominance(target_device_index)

        def baseline_of(model: str | None) -> KNOWN_IMAGE_GENERATION_BASELINE | str | None:
            return self._model_metadata.get_baseline(model) if model is not None else None

        candidate_side = (candidate_job.model, baseline_of(candidate_job.model))

        running = tuple(
            RunningSampler(
                tier=self._model_size_tier(job.model),
                batched=job_batch_amount(job) > 1,
                progress_fraction=self._in_flight_progress_fraction(job),
                pair_fits=pricing.pair_co_samples(
                    dominance,
                    self._footprint_store,
                    candidate=candidate_side,
                    running=(job.model, baseline_of(job.model)),
                ),
            )
            for job in in_progress_jobs
        )
        headway_priced_by_clearance = self._two_phase_clearance_active()
        if running and headway_priced_by_clearance:
            self._note_headway_priced_by_clearance(target_device_index)
        return concurrent_overlap_permitted(
            candidate_tier=self._model_size_tier(candidate_job.model),
            candidate_batched=job_batch_amount(candidate_job) > 1,
            running=running,
            headway_scale=performance_mode_headway_scale(self._runtime_config.bridge_data),
            memory_verdict=lambda: self._overlap_memory_verdict(
                candidate_job, target_device_index=target_device_index
            ),
            headway_priced_by_clearance=headway_priced_by_clearance,
        )

    def _note_headway_priced_by_clearance(self, device_index: int | None) -> None:
        """Log once per session on a card scope that two-phase clearance replaces the overlap headway.

        Under two-phase clearance the ``overlap_headway`` duty bucket reads zero because the gate no longer
        holds on progress; the line states that, so a reader does not take the empty bucket for a gate that
        stopped binding on its own. Once per session, not per overlap episode: on short jobs the card is
        momentarily idle between most samples, and a per-episode line repeats every few seconds.
        """
        if device_index in self._headway_priced_by_clearance_noted:
            return
        self._headway_priced_by_clearance_noted.add(device_index)
        scope = "worker-wide" if device_index is None else f"device {device_index}"
        logger.debug(
            f"Overlap headway is not applied {scope}: two-phase clearance prices a dispatched job's weight "
            "load at its stage grant and its denoise onset at its sample grant, so the arbiter's memory verdict "
            "alone decides the overlap.",
        )

    def set_vram_growth_hold(self, device_index: int, active: bool) -> None:
        """Set or clear the device-free governor's growth hold for a card (parent control loop only).

        While ``active`` the scheduler withholds every action that would grow the card's VRAM footprint: a new
        model preload onto a process that does not already hold it, a safety GPU restore, and a paused-lane
        restart. In-flight sampling is untouched. Called each governor tick, so the hold tracks the card's
        live proximity-to-cliff state.
        """
        self._vram_growth_hold_by_device[device_index] = active

    def is_vram_growth_held(self, device_index: int | None) -> bool:
        """Whether the device-free governor is holding new VRAM growth on a card (default card 0 for None).

        The single-GPU/worker-wide key (None) maps to card 0, matching the arbiter snapshot and admission
        counters. False for any card the governor has not yet sampled (no hold), so a host without NVML never
        holds growth.
        """
        return self._vram_growth_hold_by_device.get(device_index if device_index is not None else 0, False)

    def set_governor_state(self, device_index: int, state: GovernorState) -> None:
        """Record the device-free governor's committed state for a card (parent control loop only).

        Pushed each governor tick alongside :meth:`set_vram_growth_hold`. Retention reads this state (not the
        derived hold) so a resident is only kept while the card is HEALTHY.

        This is also where a card's continuous time off HEALTHY is measured, since it is the one place the
        committed state arrives on the worker's own cadence. Once the retention ledger reports the pressure has
        held for its revoke debounce, retained copies no job has come back for are given back
        (:meth:`_revoke_stale_retentions_under_pressure`). Debouncing here rather than inventing a second
        governor keeps one committed state behind every decision that reads it.
        """
        self._governor_states_by_device[device_index] = state
        if self._retention.pressure_sustained(device_index, healthy=state is GovernorState.HEALTHY):
            self._revoke_stale_retentions_under_pressure(device_index)

    def governor_state(self, device_index: int | None) -> GovernorState:
        """Return the device-free governor's committed state for a card (default card 0 for None).

        The single-GPU/worker-wide key (None) maps to card 0, matching the growth hold and the arbiter snapshot.
        HEALTHY for any card the governor has not yet sampled, so a host without NVML never denies retention on
        governor grounds.
        """
        return self._governor_states_by_device.get(
            device_index if device_index is not None else 0, GovernorState.HEALTHY
        )

    def reclaim_one_idle_model_under_pressure(self, *, device_index: int | None = None) -> bool:
        """Reclaim idle resident VRAM under a physical-overcommit pressure signal (no specific loading candidate).

        The no-candidate counterpart of the WDDM-paging rising-edge reclaim: one under-pressure sweep of idle
        resident models on the card, reusing :meth:`unload_models_from_vram`'s target selection and its existing
        protections (busy, in-progress, queued-lookahead, lane, and pinned processes are all skipped). The
        anchor passed is a process to protect (a busy inference process if one exists, else any inference
        process on the card); the sweep evicts the coldest eligible idle resident, never a live model. Returns
        True when an unload was issued.
        """
        anchor = self._pressure_reclaim_anchor(device_index=device_index)
        if anchor is None:
            return False
        return self.unload_models_from_vram(anchor, under_pressure=True, device_index=device_index)

    def recalibrate_committed_ledger(self, *, device_index: int | None = None) -> int:
        """Recalibrate the committed-VRAM ledger to device truth by releasing every idle lane's allocator cache.

        The committed ledger sums each lane's ``memory_reserved()``. That per-process figure can detach upward
        from device reality: an unloaded model's blocks the torch caching allocator has not returned, or a
        reservation the WDDM driver already spilled to host RAM, both keep counting against committed while the
        physical pages are free. Such a phantom over-count cannot be cured by evicting a model (there is nothing
        resident to evict) and would otherwise defer every admission forever on a figure the card does not hold.

        Emptying an idle lane's allocator cache returns those blocks and prompts a fresh memory report, so the
        parent's ``process_reserved_mb`` (hence committed) converges back to device truth. A busy (actively
        sampling) lane is skipped: its reservation is live, and its cache returns through the ordinary post-stage
        path. Terminal (ending/ended) lanes and lanes that have never reported a reservation are skipped too, as
        is any process whose dispatch contract does not include ``RELEASE_ALLOCATOR_CACHE`` (the fan-out targets
        only :data:`ALLOCATOR_CACHE_CAPABLE_PROCESS_TYPES`, so a routing-incapable process is never asked).
        Returns how many lanes were asked to release.

        Args:
            device_index: When given, recalibrate only lanes pinned to that card; when None, every card.
        """
        lanes_asked = 0
        for process_info in self._process_map.values():
            if process_info.process_type not in ALLOCATOR_CACHE_CAPABLE_PROCESS_TYPES:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_reserved_mb is None:
                continue
            if process_info.last_process_state in (
                HordeProcessState.PROCESS_ENDING,
                HordeProcessState.PROCESS_ENDED,
            ):
                continue
            if process_info.is_process_busy():
                continue
            if self.release_allocator_cache(process_info.process_id):
                lanes_asked += 1
        return lanes_asked

    def _pressure_reclaim_anchor(self, *, device_index: int | None) -> HordeProcessInfo | None:
        """Pick the process to protect for a no-candidate pressure reclaim: a busy inference process, else any.

        The reclaim sweep excludes its anchor, so anchoring on a busy inference process keeps a live job's
        model safe while the sweep evicts the coldest idle resident. Falls back to any inference process on the
        card (its own model is still protected by the in-progress guard) and to None when the card has none.
        """
        fallback: HordeProcessInfo | None = None
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if fallback is None:
                fallback = process_info
            if process_info.is_process_busy():
                return process_info
        return fallback

    def _clearance_lease_active(self) -> bool:
        """Whether the per-process GPU denoise clearance lease governs this worker's sampling.

        When true, dispatch stages a job (its diffusion weights load at clearance, inside the leased sample
        call) and the parent's clearance controller admits each child into its load-and-sample window; when
        false the whole-job inference semaphore is the sole denoise gate and dispatch is the VRAM moment.
        """
        return bool(self._runtime_config.bridge_data.gpu_sampling_lease_enabled)

    def _two_phase_clearance_active(self) -> bool:
        """Whether the clearance lease grants each job a stage permit for its weights ahead of its sample permit.

        When true, dispatch only stages a job and both its weight load and its denoise onset are priced at
        clearance, so the dispatch-time overlap headway is not applied.
        """
        return self._clearance_lease_active() and self._runtime_config.bridge_data.gpu_sampling_lease_two_phase is True

    def _max_jobs_in_progress_allowed(
        self,
        *,
        card: CardRuntime | None = None,
        job: ImageGenerateJobPopResponse | None = None,
    ) -> int:
        """The cap on concurrently in-progress jobs for this scheduling decision.

        Without the GPU sampling lease, the inference semaphore is the sole denoise gate, so this
        is the concurrent-sampling count; dispatching more would over-subscribe the GPU. With the
        lease enabled, the lease (not this cap) limits actual concurrent sampling, so spare
        inference processes are allowed to receive jobs and stage their pipeline (model load,
        prompt encode) *ahead* while others sample, filling the inter-job gaps where the GPU
        would otherwise go dark. That pre-staging is permitted up to the full inference-process
        count, but only while there is enough free VRAM to hold another staged model; otherwise it
        falls back to the sampling-slot cap so speculation never over-commits the device.

        Args:
            card: When the worker drives more than one card, the card this decision is scoped to: its
                own sampling-slot and process ceilings are used so the big card's spare threads never
                inflate a small card's allowance. ``None`` asks for the whole worker's ceiling, which on
                one card is the global figure exactly as before and on several is the per-card sum
                (:meth:`worker_wide_concurrency_ceiling`); a single card's figure would otherwise stand in
                for the whole fleet and hold every idle card at one card's worth of work. The free-VRAM
                staging headroom is that card's own measured free; ``None`` reads the worker-wide
                (tightest-card) figure.
            job: The job this decision would dispatch. The free-VRAM headroom is compared against its
                family's staging charge (:func:`pricing.staging_charge_mb`); ``None`` compares against the
                floor figure.
        """
        # An exclusive admit suppresses only its planned card once routing has attributed it. Before attribution
        # (and on the worker-wide single-GPU path), the conservative worker-wide answer still blocks every card.
        exclusive_device = card.device_index if card is not None else None
        if self._job_tracker.has_exclusive_job_in_progress(exclusive_device):
            in_scope = (
                len(self._jobs_in_progress_on_card(card.device_index))
                if card is not None
                else len(self._job_tracker.jobs_in_progress)
            )
            return max(1, in_scope)

        if card is not None:
            concurrent_ceiling = self.card_thread_limit(card)
            process_ceiling = card.target_process_count
        else:
            concurrent_ceiling = self.worker_wide_concurrency_ceiling()
            process_ceiling = self._max_inference_processes

        base = concurrent_ceiling
        if not self._runtime_config.bridge_data.gpu_sampling_lease_enabled:
            return base

        # Under the clearance lease a staged job only charges its encode working set to the device until it
        # is cleared (the diffusion weights load inside the leased sample call, at clearance). Admit staging
        # while measured device free net of the reserve covers that encode charge, rather than gating on a
        # flat multi-GB device-free floor that mid-sampling almost never clears (which is what stranded spare
        # processes idle while jobs queued). The full materialisation is priced at clearance, so speculation
        # here never over-commits the device: it only funds the encode footprint the staging actually incurs.
        reserve_mb = self._vram_budget.reserve_mb if self._budget_active() else 0.0
        staging_baseline = (
            self._model_metadata.get_baseline(job.model) if job is not None and job.model is not None else None
        )
        staging_charge_mb = pricing.staging_charge_mb(staging_baseline)
        free_vram_mb = self._measured_free_vram_mb(device_index=card.device_index if card is not None else None)
        if free_vram_mb is None:
            self._note_staging_defer(
                StagingDeferReason.MEASUREMENT_UNREAD,
                headroom_mb=None,
                staging_charge_mb=staging_charge_mb,
                slot_cap=base,
                process_ceiling=process_ceiling,
            )
            return base
        headroom_mb = free_vram_mb - reserve_mb
        if headroom_mb < staging_charge_mb:
            self._note_staging_defer(
                StagingDeferReason.ENCODE_HEADROOM_SHORT,
                headroom_mb=headroom_mb,
                staging_charge_mb=staging_charge_mb,
                slot_cap=base,
                process_ceiling=process_ceiling,
            )
            return base

        return process_ceiling

    def _note_staging_defer(
        self,
        reason: StagingDeferReason,
        *,
        headroom_mb: float | None,
        staging_charge_mb: float,
        slot_cap: int,
        process_ceiling: int,
    ) -> None:
        """Tally a staging deferral and log it when the reason changes (or after a long unchanged run).

        The cap is consulted several times per scheduling pass, so the reason edge is what carries
        information; an unchanged run is restated only every :data:`STAGING_DEFER_REPEAT_SECONDS` with the
        count it stood for. Emitted at debug, since holding staging back is ordinary backpressure.
        """
        suppressed = self._head_admission.note_staging_defer(reason)
        if suppressed is None:
            return

        measured = "no device reading yet" if headroom_mb is None else f"{headroom_mb:.0f}MB free net of reserve"
        suffix = f" (suppressed {suppressed} unchanged repeats)" if suppressed > 0 else ""
        logger.debug(
            f"Holding the in-progress cap at {slot_cap} sampling slot(s) rather than pre-staging onto "
            f"{process_ceiling}: {reason.value}, {measured} against the {staging_charge_mb:.0f}MB a "
            f"staged job's encode working set charges.{suffix}",
        )

    def _model_size_tier(self, model_name: str | None) -> ModelSizeTier:
        """Classify a model by how much of the device its inference is expected to want.

        Resolves the model's baseline from the loaded reference and delegates to the shared, torch-free
        :func:`~horde_worker_regen.process_management.models.model_sizing.model_size_tier`, so this and the
        popper's large-model pop limiters classify "very large" from the same single source of truth.
        """
        baseline = self._model_metadata.get_baseline(model_name) if model_name is not None else None
        baseline_value = baseline.value if isinstance(baseline, KNOWN_IMAGE_GENERATION_BASELINE) else baseline
        return model_size_tier(model_name, baseline_value)

    def _remaining_sampling_seconds(self, process_info: HordeProcessInfo) -> float | None:
        """Estimated wall seconds left in a process's denoise loop, or None while no rate can be trusted.

        The rate is taken from data the child already reports: its step position and the timestamp of its
        first step, so the estimate is the job's own average step time extrapolated over the steps it has
        left. Withheld until the job is at least :data:`TAIL_OVERLAP_MIN_PROGRESS_FOR_ESTIMATE` through and
        has advanced past its first step, because a rate measured across one step is dominated by the one-off
        cost of entering the loop and would read far slower than the job really is.
        """
        total_steps = process_info.last_total_steps
        current_step = process_info.last_current_step
        first_step_at = process_info.current_first_step_at
        if total_steps is None or current_step is None or first_step_at is None or total_steps <= 0:
            return None
        if current_step >= total_steps:
            return 0.0
        if current_step < 2 or (current_step / total_steps) < TAIL_OVERLAP_MIN_PROGRESS_FOR_ESTIMATE:
            return None
        elapsed = self._clock() - first_step_at
        if elapsed <= 0.0:
            return None
        return (total_steps - current_step) * (elapsed / current_step)

    def _in_flight_progress_fraction(self, job: ImageGenerateJobPopResponse) -> float:
        """How far along the in-flight job's sampling is, in ``[0.0, 1.0]``.

        A freshly dispatched job that has not yet reported a step reads as ``0.0`` (the slot's progress
        fields are unset), which is exactly when a heavy overlap is most dangerous.
        """
        process_info = self._process_map.process_running_job(job)
        if process_info is None:
            return 0.0
        return process_info.progress_fraction()

    def build_clearance_inputs(self, *, device_index: int) -> ClearanceInputs:
        """Snapshot the per-tick truth the clearance controller reads for ``device_index``.

        A child that owns a dispatched job it has not started sampling
        (:meth:`HordeProcessInfo.is_staged_short_of_sampling`) is a clearance waiter, whatever preload, idle or
        primed state it reports: it holds the job and its encode-staging reservation and is waiting for the parent
        to clear it into its load-and-sample window. A child inside its denoise loop
        (:attr:`HordeProcessState.INFERENCE_STARTING`) is an active sampler. The controller owns each child's
        grant state and derives the held-slot count and tail-overlap sampler from these populations plus the
        measured free/reserve/paging truth. Each sampler also has an estimated remaining sampling time in
        seconds and the card has a measured median weight-upload cost. These two quantities determine the handoff
        window is sized from. Waiter priority is dispatch order (earlier-dispatched first), so queue position
        decides who samples next; the process id breaks ties deterministically.

        It also stops the clearance clock of every waiter on the card that waiting can now help, every tick,
        because a waiter behind another grant is not offered to :meth:`clearance_admit_process` at all. It also
        re-books every job on the card that was granted while the child encoded and whose encode boundary report
        has since arrived (:meth:`_rebook_granted_jobs_at_encode_boundary`).

        Each waiter includes its job's priced non-weight term (:func:`pricing.sampling_reserve_mb`), which the
        controller writes with the child's grants, and the weights its grant puts on the card, from which the
        controller nets one child's take out of the free figure it hands the next child cleared in the same step.
        """
        self._settle_staged_waiter_clocks(device_index)
        self._rebook_granted_jobs_at_encode_boundary(device_index)
        snapshot: SchedulingSnapshot | None = None
        waiters: list[ClearanceWaiter] = []
        samplers: list[ActiveSampler] = []
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if process_info.device_index != device_index:
                continue
            referenced = process_info.current_inference_job()
            if referenced is None:
                continue
            if process_info.is_staged_short_of_sampling():
                # A grant issued to a staged child has to outlive the preload and idle states the child reports
                # before it primes, or the controller retires it and the child's onset reads as unpriced. A slot
                # re-bound inside its previous job's result tick is staged too: the active state it still reports
                # belongs to that job, and read as the new job sampling it would leave the new job ungranted.
                # Earlier dispatch time sorts closer to the head; a process with no stamp yet sorts last.
                dispatched_at = process_info.current_inference_started_at or float("inf")
                snapshot = snapshot if snapshot is not None else self.snapshot()
                baseline = self._model_metadata.get_baseline(referenced.model) if referenced.model else None
                baseline_id = str(baseline) if baseline is not None else None
                waiters.append(
                    ClearanceWaiter(
                        process_id=process_info.process_id,
                        priority=int(dispatched_at * 1000.0) if dispatched_at != float("inf") else 2**62,
                        job_id=str(referenced.id_) if referenced.id_ is not None else None,
                        sampling_reserve_mb=pricing.sampling_reserve_mb(
                            snapshot,
                            referenced,
                            baseline_id,
                            device_index=device_index,
                        ),
                        weights_mb=(
                            0.0
                            if pricing.candidate_weights_resident(snapshot, referenced.model, process_info.process_id)
                            else predict_job_weight_mb(referenced, baseline_id)
                        ),
                    ),
                )
            elif process_info.is_sampling_owned_job() and referenced.id_ is not None:
                # A pinned sampler re-bound inside its previous job's sample-result tick is in neither population
                # until its next report: it is not primed for the new job, and the sampling it still reports
                # (with that job's step progress) is the previous job's. Read as the new job sampling, the
                # controller would flag it unpriced and never clear its real wait.
                samplers.append(
                    ActiveSampler(
                        process_id=process_info.process_id,
                        job_id=str(referenced.id_),
                        progress_fraction=process_info.progress_fraction(),
                        remaining_sampling_seconds=self._remaining_sampling_seconds(process_info),
                    ),
                )
        return ClearanceInputs(
            staged_waiters=tuple(waiters),
            active_grants=tuple(samplers),
            device_free_mb=self._measured_device_free_mb(device_index),
            device_free_measured_at=self._measured_device_free_at(device_index),
            device_free_is_device_wide=self._device_wide_free_mb(device_index) is not None,
            vram_reserve_mb=self._vram_budget.reserve_mb,
            paging_active=self._retention.wddm_paging_active,
            incoming_load_seconds=self._process_map.recent_vram_load_seconds(device_index),
        )

    def clearance_admit_process(self, process_id: int) -> bool:
        """Full-price fit-or-evict for a staged child's job at the clearance VRAM moment.

        The injected ``admit_fn`` the clearance controller calls before granting a child its load-and-sample
        window. The decision is :func:`decide_clearance_admit` over this cycle's snapshot, and this method executes
        it. A fit books the job's dispatch reservation through :meth:`_book_granted_job` and clears the
        clearance-hold record. A non-fit runs the described eviction through the single reclaim owner and records
        the hold, so the child
        stays staged until room frees (or samples via hordelib's lease-acquire timeout, liveness over pricing).
        The co-residency mutex is read here too, since clearance is the VRAM moment for a leased job.

        The waiter's clearance clock runs from the first hold at which waiting could not help and stops at any
        pass where it could: a grant, a post-processing hold, an eviction still in flight, or another lane's work
        on the card. A reclaim rung this pass applies leaves it running, since an accepted command frees nothing
        until its room arrives. :meth:`_settle_staged_waiter_clocks` restarts the clock when the card's measured
        free shows that room.
        """
        process_info = self._process_map.get(process_id)
        job = process_info.current_inference_job() if process_info is not None else None
        deferred = (
            process_info is not None
            and job is not None
            and job.model is not None
            and self._should_defer_dispatch_for_post_processing(job, process_with_model=process_info)
        )
        if job is not None and job.id_ is not None:
            self._clearance_held_since.setdefault(str(job.id_), self._clock())
        plan = decide_clearance_admit(
            self.snapshot(),
            process_id,
            arbiter=self._ensure_preload_arbiter(),
            post_processing_deferred=deferred,
            waiter_clock=self._staged_waiter_clock(process_info, job, lane_rung_grade=self._grade_lane_rung(job)),
        )
        if process_info is None or job is None or plan.decision is ClearanceDecision.UNPRICED:
            self._stop_staged_waiter_clock(job)
            if plan.grants:
                self._note_clearance_granted(job)
                if job is not None:
                    self._record_clearance_decision(job, plan, DecisionVerdict.ADMIT, "granted unpriced")
            return plan.grants
        if plan.decision is ClearanceDecision.HOLD_POST_PROCESSING:
            self._stop_staged_waiter_clock(job)
            self._note_clearance_hold(job)
            self._log_clearance_hold(process_id, job, reason=plan.reason, verdict=None)
            self._record_clearance_decision(job, plan, DecisionVerdict.DEFER, "held beside a post-processing chain")
            return False
        if plan.decision is ClearanceDecision.BUDGET_INACTIVE:
            self._stop_staged_waiter_clock(job)
            self._resolve_clearance_hold(job)
            self._note_clearance_granted(job)
            self._record_clearance_decision(job, plan, DecisionVerdict.ADMIT, "granted with the budget inactive")
            return True
        assert plan.priced is not None and plan.verdict is not None and job.model is not None
        if plan.decision is ClearanceDecision.ADMIT:
            self._stop_staged_waiter_clock(job)
            if plan.verdict.measured_attempt:
                self._mark_measured_attempt(job, plan.priced.request, device_index=plan.priced.device_index)
            self._resolve_clearance_hold(job)
            self._note_clearance_granted(job)
            booking_change = self._book_granted_job(
                job,
                process_info,
                plan,
                moment=_ClearanceBookingMoment.SAMPLE_GRANT,
            )
            if plan.verdict.measured_attempt:
                granted_as = "granted a measured load attempt"
            elif plan.verdict.partial_seat:
                granted_as = "granted at its partial-load seat"
            else:
                granted_as = "granted by price"
            measured = plan.verdict.measured
            observation = ", ".join(
                f"{name}={value}" for name, value in self._clearance_observation_inputs(plan).items()
            )
            request = plan.priced.request
            logger.debug(
                f"Clearance grant for job {str(job.id_)[:8]} on process {process_id} ({job.model}): {granted_as}. "
                f"Candidate {request.candidate_delta_mb} MB net of {request.candidate_held_mb} MB held, "
                f"device free {measured.device_free_mb} MB, available {measured.available_mb} MB, "
                f"outstanding reservations {measured.outstanding_reservations_mb:.0f} MB. Observed: {observation}.",
            )
            self._record_clearance_decision(
                job,
                plan,
                DecisionVerdict.ADMIT,
                granted_as,
                booking_change=booking_change,
            )
            return True

        applied = self._actuate_materialization_verdict(
            job,
            process_info,
            plan.priced,
            plan.verdict,
            is_head_of_queue=True,
        )
        waiting_can_help = not applied and self._waiting_can_help_staged_waiter(process_info)
        if applied:
            self._note_lane_rung_applied(job, applied)
            self._note_clearance_rung_applied(job, process_info)
        elif waiting_can_help:
            self._stop_staged_waiter_clock(job)
        elif (terminal_evidence := self._terminal_refusal_evidence(plan, job.model)) is not None:
            # A refusal past the waiter's attempt deadline leaves the child one exit, sampling unpriced at its
            # lease-acquire timeout. That sample can succeed, because clearance prices the whole weights and
            # ComfyUI can load a checkpoint partially, so the waiter stays held unless the sample is known to
            # crash natively. A native crash is never classified as a resource failure, so there the job is
            # faulted for reissue and the lane replaced deliberately, a bounded cost.
            self._stop_staged_waiter_clock(job)
            self._resolve_clearance_hold(job)
            logger.warning(
                f"Clearance refused outright for process {process_id} ({job.model}): {plan.reason} "
                f"({terminal_evidence}). The staged job cannot be served on this card, so it is faulted for reissue "
                "and the lane is replaced.",
            )
            self._process_lifecycle._replace_inference_process(
                process_info,
                intentional_reason="clearance refused outright: the staged job cannot be held on this card",
                resource_fault_reason=f"clearance refused outright: {plan.reason} ({terminal_evidence})",
            )
            self._record_clearance_decision(
                job,
                plan,
                DecisionVerdict.DENY,
                f"refused outright: {terminal_evidence}",
                applied=applied,
            )
            return False
        elif job.id_ is not None:
            self._clearance_starved_since.setdefault(str(job.id_), self._clock())
        self._note_clearance_hold(job)
        self._log_clearance_hold(
            process_id,
            job,
            reason=plan.reason,
            verdict=plan.verdict,
            candidate_mb=plan.candidate_delta_mb,
            actuations=applied,
        )
        self._record_clearance_decision(
            job,
            plan,
            DecisionVerdict.DENY if plan.verdict.disposition is VramDisposition.DENY else DecisionVerdict.DEFER,
            plan.verdict.reason,
            applied=applied,
            waiting_can_help=waiting_can_help,
        )
        return False

    def clearance_stage_admit_process(self, process_id: int) -> bool:
        """Price a staged child's weight upload ahead of its sample window, granting it only on a measured fit.

        The injected ``stage_admit_fn`` the clearance controller calls for the head waiter of a card whose sampler
        is running. The decision is :func:`decide_clearance_stage_admit` over this cycle's snapshot. A fit re-books
        the job's dispatch reservation from the encode charge to the weights against the job's encode boundary
        report (:meth:`_book_granted_job`), so the booking decays as the weights land and the sample clearance then
        books the activation. The job is
        also recorded as granted, so another waiter priced beside it keeps its whole charge rather than netting it
        as an encode already inside the device-free reading.

        A refusal runs no eviction: the stage is an optimisation, and a waiter whose weights do not fit beside the
        running peak waits for the single clear, which runs the reclaim ladder as it always has. The refusal is
        logged through the clearance-hold throttle with "stage" in its reason, so it reads apart from a sample
        hold. An unpriceable job is refused silently, as it is no hold.
        """
        process_info = self._process_map.get(process_id)
        job = process_info.current_inference_job() if process_info is not None else None
        if process_info is None or job is None or job.id_ is None:
            return False
        plan = decide_clearance_stage_admit(self.snapshot(), process_id, arbiter=self._ensure_preload_arbiter())
        if plan.decision is ClearanceDecision.ADMIT:
            self._dispatch_holds.note_clearance_granted(str(job.id_))
            booking_change = self._book_granted_job(
                job,
                process_info,
                plan,
                moment=_ClearanceBookingMoment.STAGE_GRANT,
            )
            self._record_clearance_decision(
                job,
                plan,
                DecisionVerdict.ADMIT,
                "stage granted by price",
                booking_change=booking_change,
            )
            return True
        if plan.decision is ClearanceDecision.HOLD and plan.verdict is not None:
            self._log_clearance_hold(
                process_id,
                job,
                reason=f"stage {plan.reason}",
                verdict=plan.verdict,
                candidate_mb=plan.candidate_delta_mb,
            )
        return False

    def _record_clearance_decision(
        self,
        job: ImageGenerateJobPopResponse,
        plan: ClearancePlan,
        verdict: DecisionVerdict,
        reason: str,
        *,
        applied: tuple[ActuatorCommand, ...] = (),
        waiting_can_help: bool | None = None,
        booking_change: _ClearanceBookingChange | None = None,
    ) -> None:
        """Record one clearance pass for ``job`` with the figures and clocks it was decided on.

        A held waiter idles the card while nothing samples, so a bundle has to be able to say which term held it:
        the price against the room, the starved clock against the probe delay, the lease wait against the
        deadline, or a card that still reads as having something to reclaim. Repeats of an unchanged hold coalesce
        in the sink. A grant also records the job's dispatch booking before and after it, and whether the encode
        boundary report had arrived.
        """
        if self._decision_sink is None or job.id_ is None:
            return
        inputs: FlatScalarMap = {"model": str(job.model), "process_id": plan.process_id}
        inputs.update(self._clearance_observation_inputs(plan))
        if waiting_can_help is not None:
            inputs["waiting_can_help"] = waiting_can_help
        if booking_change is not None:
            inputs["booking_before_mb"] = round(booking_change.before_mb, 1)
            inputs["booking_after_mb"] = round(booking_change.after_mb, 1)
            inputs["encode_boundary_arrived"] = booking_change.boundary_arrived
        if applied:
            inputs["reclaim_applied_kinds"] = ",".join(command.kind.value for command in applied)
        if plan.priced is not None:
            request = plan.priced.request
            inputs.update(
                {
                    "device_index": plan.priced.device_index,
                    "candidate_delta_mb": _round_or_none(request.candidate_delta_mb),
                    "candidate_held_mb": _round_or_none(request.candidate_held_mb),
                    "partial_seat_mb": _round_or_none(request.partial_seat_mb),
                    "starved_seconds": round(request.starved_seconds, 1),
                    "lease_wait_seconds": _round_or_none(request.lease_wait_seconds),
                    "attempt_deadline_seconds": _round_or_none(request.attempt_deadline_seconds),
                    "probe_after_seconds": round(request.probe_after_seconds, 1),
                    "sole_residency_holder": request.sole_residency_holder,
                    "measured_attempt_spent": request.measured_attempt_already_spent,
                    "reclaimable_idle_model": request.has_reclaimable_idle_model,
                    "reclaimable_idle_tenancy": request.has_reclaimable_idle_tenancy,
                    "idle_contexts_teardownable": request.idle_contexts_teardownable,
                },
            )
        if plan.verdict is not None:
            measured = plan.verdict.measured
            inputs.update(
                {
                    "device_free_mb": _round_or_none(measured.device_free_mb),
                    "available_mb": _round_or_none(measured.available_mb),
                    "outstanding_reservations_mb": round(measured.outstanding_reservations_mb, 1),
                    "noise_buffer_mb": round(measured.noise_buffer_mb, 1),
                },
            )
            if plan.verdict.room is not None:
                inputs.update(plan.verdict.room.as_inputs())
        self._decision_sink(
            decision_kind=DecisionKind.CLEARANCE,
            subject=str(job.id_),
            verdict=verdict,
            reason=reason,
            inputs=inputs,
        )

    def _clearance_observation_inputs(self, plan: ClearancePlan) -> FlatScalarMap:
        """Return the slot reservation and the ages of both clearance readings in seconds when available.

        The scheduler subtracts the reported reservation from the job's memory requirement and compares the
        remainder with free memory on the card. The readings come from different sources at different times.
        If the slot loads or releases memory between readings, that change can affect both sides of the
        comparison or neither. A reliable verdict requires readings taken close together.
        """
        observation: FlatScalarMap = {}
        process_info = self._process_map.get(plan.process_id)
        if process_info is not None:
            observation["slot_reserved_mb"] = process_info.process_reserved_mb
            if process_info.report_sampled_at is not None:
                observation["slot_report_age_seconds"] = round(self._clock() - process_info.report_sampled_at, 1)
        if plan.priced is not None:
            measured_at = self._measured_device_free_at(plan.priced.device_index)
            if measured_at is not None:
                observation["device_reading_age_seconds"] = round(time.monotonic() - measured_at, 1)
        return observation

    def _terminal_refusal_evidence(self, plan: ClearancePlan, model: str) -> str | None:
        """Name why a refused staged waiter's unpriced sample would crash natively, or None to keep it held.

        Only a waiter past its deadline qualifies, and only on evidence of a native crash: the driver paging the
        worker's allocations for this request, or the job's model having crashed an inference child natively
        this session.
        """
        if not self._staged_waiter_past_its_deadline(plan):
            return None
        assert plan.priced is not None
        if plan.priced.request.wddm_paging_active:
            return "the card is paging the worker's allocations"
        if self._process_lifecycle.model_has_crashed_a_child_natively(model) is True:
            return f"{model} has crashed an inference child natively this session"
        return None

    @staticmethod
    def _staged_waiter_past_its_deadline(plan: ClearancePlan) -> bool:
        """Whether a refused staged waiter has waited past the deadline its one real load was bounded by.

        The deadline sits inside the child's lease-acquire timeout by the card's probe and load seconds, so a
        waiter still refused at the deadline has no priced path left before the child samples on its own.
        """
        if plan.verdict is None or plan.priced is None or plan.verdict.disposition is not VramDisposition.DENY:
            return False
        request = plan.priced.request
        deadline = request.attempt_deadline_seconds
        lease_wait = request.lease_wait_seconds
        return deadline is not None and lease_wait is not None and lease_wait >= deadline

    def _staged_waiter_clock(
        self,
        process_info: HordeProcessInfo | None,
        job: ImageGenerateJobPopResponse | None,
        *,
        lane_rung_grade: LaneRungGrade = LaneRungGrade.NO_RUNG,
    ) -> StagedWaiterClock:
        """Return the staged job's clearance clock, its card's measured load seconds and its lane-rung grade.

        The clock also includes the job's expected seconds per step and the card's measured weight-upload rate,
        which size the share of weights a partial-load seat must hold.
        """
        job_id = str(job.id_) if job is not None and job.id_ is not None else None
        since = self._clearance_starved_since.get(job_id) if job_id is not None else None
        held_since = self._clearance_held_since.get(job_id) if job_id is not None else None
        return StagedWaiterClock(
            starved_seconds=0.0 if since is None else max(0.0, self._clock() - since),
            lease_wait_seconds=None if held_since is None else max(0.0, self._clock() - held_since),
            load_seconds=(
                self._process_map.recent_vram_load_seconds(process_info.device_index)
                if process_info is not None
                else None
            ),
            lane_rung_grade=lane_rung_grade,
            seconds_per_step=self._expected_seconds_per_step(job) if job is not None else None,
            upload_mb_per_second=(
                self._card_upload_mb_per_second(process_info.device_index) if process_info is not None else None
            ),
            sole_residency_holder=(
                process_info is not None
                and job is not None
                and lane_rung_grade is LaneRungGrade.NO_RUNG
                and self._is_sole_residency_holder(process_info, job)
            ),
        )

    def _is_sole_residency_holder(self, process_info: HordeProcessInfo, job: ImageGenerateJobPopResponse) -> bool:
        """Whether the staged job's process holds its card alone and the card cannot still free room.

        To qualify, the card's teardown residency must be for the job's model, and the card must not have another
        inference process. A process that is ending counts, because its memory has yet to return. A rung-1 run does
        not qualify, since it leaves the sibling processes running. Unfinished work in another process on the card
        and a rung whose room has not arrived also disqualify the job, because its shortfall may then close without
        a load. A job does not qualify while the driver is paging the worker's allocations, since the paging may
        end within the delay and a native out-of-memory crash can follow a load into a paging card.
        """
        if self._retention.wddm_paging_active:
            return False
        residency = self._whole_card_ledger.get(self._routing_device_index(process_info))
        if (
            residency is None
            or job.model is None
            or residency.model != job.model
            or residency.rung is not DominanceRung.CANNOT_CO_RESIDE
        ):
            return False
        has_sibling = any(
            other.process_type is HordeProcessType.INFERENCE
            and other.process_id != process_info.process_id
            and other.device_index == process_info.device_index
            for other in self._process_map.values()
        )
        return (
            not has_sibling
            and str(job.id_) not in self._clearance_rungs_awaiting_room
            and not self._waiting_can_help_staged_waiter(process_info)
        )

    def _expected_seconds_per_step(self, job: ImageGenerateJobPopResponse) -> float | None:
        """The performance model's expected seconds per sampling step for the job, or None when it has no rate."""
        if self._performance_model is None or job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        signature = signature_from_job(job, str(baseline) if baseline is not None else None)
        if signature is None:
            return None
        iterations_per_second = self._performance_model.expected_its(signature)
        if iterations_per_second is None or iterations_per_second <= 0.0:
            return None
        return 1.0 / iterations_per_second

    def _card_upload_mb_per_second(self, device_index: int) -> float | None:
        """The median weight-upload rate (MB/s) of the last job each inference lane on the card reported."""
        rates = [
            rate
            for process_info in self._process_map.values()
            if process_info.process_type is HordeProcessType.INFERENCE
            and process_info.device_index == device_index
            and process_info.last_job_metrics is not None
            and (rate := pricing.job_upload_mb_per_second(process_info.last_job_metrics)) is not None
        ]
        return statistics.median(rates) if rates else None

    def _stop_staged_waiter_clock(self, job: ImageGenerateJobPopResponse | None) -> None:
        """Stop the staged job's clearance clock and end its starvation episode.

        The next hold where waiting cannot help restarts the clock, and a lane rung then waits the grace again.
        """
        if job is not None and job.id_ is not None:
            self._clearance_starved_since.pop(str(job.id_), None)
            self._clearance_rungs_awaiting_room.pop(str(job.id_), None)
            self._lane_rung_episodes.pop(str(job.id_), None)

    def _note_clearance_rung_applied(self, job: ImageGenerateJobPopResponse, process_info: HordeProcessInfo) -> None:
        """Keep the waiter's clock running past a rung just applied for it, and await the rung's room.

        The clock starts at the send if it was not already running, unless something else on the card can still
        change the waiter's fit. A rung re-sent before its room arrives is the same request, so the reading at the
        first unrealised send stays the baseline and room that lands gradually across several sends still counts.
        """
        if job.id_ is None:
            return
        job_id = str(job.id_)
        self._clearance_rungs_awaiting_room.setdefault(
            job_id,
            _ClearanceRungAwaitingRoom(
                device_index=process_info.device_index,
                device_free_at_send_mb=self._measured_device_free_mb(process_info.device_index),
            ),
        )
        if self._waiting_can_help_staged_waiter(process_info):
            self._clearance_starved_since.pop(job_id, None)
        else:
            self._clearance_starved_since.setdefault(job_id, self._clock())

    def _settle_clearance_rung_room(self) -> None:
        """Restart the clock of each waiter whose applied rung's room has arrived, from the moment it is seen.

        The room has arrived once the card's measured free has risen by the drain logic's progress epsilon since
        the rung was sent. Read every tick, so the restart lands on the tick the room shows. A waiter whose clock
        is stopped keeps it stopped. The record is retired either way.
        """
        for job_id, awaiting in list(self._clearance_rungs_awaiting_room.items()):
            free_now_mb = self._measured_device_free_mb(awaiting.device_index)
            if free_now_mb is None or awaiting.device_free_at_send_mb is None:
                continue
            if free_now_mb < awaiting.device_free_at_send_mb + PENDING_GPU_START_PROGRESS_EPSILON_MB:
                continue
            del self._clearance_rungs_awaiting_room[job_id]
            if job_id in self._clearance_starved_since:
                self._clearance_starved_since[job_id] = self._clock()

    def _note_lane_rung_applied(
        self,
        job: ImageGenerateJobPopResponse,
        applied: tuple[ActuatorCommand, ...],
    ) -> None:
        """Start grading a starved-head lane rung just applied for ``job``, recording the launches it ends."""
        lane_types = [_LANE_RUNG_PROCESS_TYPES[c.kind] for c in applied if c.kind in _LANE_RUNG_PROCESS_TYPES]
        if not lane_types or job.id_ is None:
            return
        self._lane_rung_episodes[str(job.id_)] = StarvedLaneRungEpisode(
            applied_at=self._clock(),
            lane_launches=frozenset(
                (process_info.process_id, process_info.process_launch_identifier)
                for process_info in self._process_map.values()
                if process_info.process_type == lane_types[-1]
            ),
        )

    def _grade_lane_rung(self, job: ImageGenerateJobPopResponse | None) -> LaneRungGrade:
        """Advance the grade of the lane rung last applied for ``job`` by one evaluation and return it."""
        episode = self._lane_rung_episodes.get(str(job.id_)) if job is not None and job.id_ is not None else None
        if episode is None:
            return LaneRungGrade.NO_RUNG
        was_graded = episode.graded
        lane_exited = not any(
            self._process_map.is_launch_active(process_id, launch) for process_id, launch in episode.lane_launches
        )
        grade = episode.grade(now=self._clock(), lane_exited=lane_exited)
        if not was_graded and episode.graded_at_bound and job is not None:
            logger.info(
                f"A service lane paused for staged job {job.id_} ({job.model}) has not exited after "
                f"{self._clock() - episode.applied_at:.1f}s. Its rung is graded on the card's current free VRAM, "
                "so a lane that never exits cannot hold the head.",
            )
        return grade

    def _waiting_can_help_staged_waiter(self, process_info: HordeProcessInfo) -> bool:
        """Whether something on the waiter's card may still change its fit without a load of its own.

        Another inference lane past its own clearance (sampling, loading, decoding) frees or takes room as it
        runs, a post-processing chain returns its room when it ends, and an eviction issued but not yet evidenced
        at the device frees room when it lands. A lane still primed is another waiter, which changes nothing
        while it waits.
        """
        pending_evictions = self._retention.pending_eviction_process_ids()
        for other in self._process_map.values():
            if other.process_id == process_info.process_id or other.device_index != process_info.device_index:
                continue
            if other.process_id in pending_evictions:
                return True
            if (
                other.process_type == HordeProcessType.POST_PROCESS
                and other.last_process_state == HordeProcessState.POST_PROCESSING
            ):
                return True
            if other.process_type != HordeProcessType.INFERENCE:
                continue
            if other.current_inference_job() is not None and (
                other.last_process_state != HordeProcessState.INFERENCE_PRIMED
            ):
                return True
        return False

    def _settle_staged_waiter_clocks(self, device_index: int) -> None:
        """Stop the clocks of the card's waiters that waiting can help, and drop those of jobs no longer staged.

        A waiter whose applied rung's room has arrived has its clock restarted first.
        """
        in_progress_ids = {str(job.id_) for job in self._job_tracker.jobs_in_progress if job.id_ is not None}
        for job_id in [job_id for job_id in self._clearance_starved_since if job_id not in in_progress_ids]:
            del self._clearance_starved_since[job_id]
        for job_id in [job_id for job_id in self._clearance_rungs_awaiting_room if job_id not in in_progress_ids]:
            del self._clearance_rungs_awaiting_room[job_id]
        self._settle_clearance_rung_room()
        for job_id in [job_id for job_id in self._clearance_held_since if job_id not in in_progress_ids]:
            del self._clearance_held_since[job_id]
        for job_id in [job_id for job_id in self._lane_rung_episodes if job_id not in in_progress_ids]:
            del self._lane_rung_episodes[job_id]
        for process_info in self._process_map.values():
            if process_info.device_index != device_index:
                continue
            if process_info.last_process_state != HordeProcessState.INFERENCE_PRIMED:
                continue
            if self._waiting_can_help_staged_waiter(process_info):
                self._stop_staged_waiter_clock(process_info.current_inference_job())

    def _log_clearance_hold(
        self,
        process_id: int,
        job: ImageGenerateJobPopResponse,
        *,
        reason: str,
        verdict: VramVerdict | None,
        candidate_mb: float | None = None,
        actuations: tuple[ActuatorCommand, ...] = (),
    ) -> None:
        """Edge-log a clearance hold with its concrete denial arithmetic, coalesced per distinct cause.

        A persistent clearance hold starving a card is otherwise opaque: the slot-duty line names the bucket
        but not why admission refused this specific child. This names the disposition, the measured terms
        (device free, reserve, outstanding reservations), the candidate charge net of what the child already
        holds, and the reclaim the arbiter ran, once per distinct ``(process, reason)`` rather than every
        tick, so a held card's cause is readable from the line alone. A partial seat or measured attempt held
        because the card's free memory is below the job's non-weight reserve says so at the end of the line and
        coalesces apart from the job's other defers.
        """
        reserve_held = verdict is not None and verdict.reserve_shortfall_mb is not None
        suppressed = self._diagnostics.suppressed_count("clearance_hold", (str(process_id), reason, reserve_held))
        if suppressed is None:
            return
        if verdict is not None:
            measured = verdict.measured
            free = "n/a" if measured.device_free_mb is None else f"{measured.device_free_mb:.0f}MB"
            avail = "n/a" if measured.available_mb is None else f"{measured.available_mb:.0f}MB"
            candidate = "unpriced" if candidate_mb is None else f"{candidate_mb:.0f}MB"
            process_info = self._process_map.get(process_id)
            staged = process_info.process_reserved_mb if process_info is not None else None
            staged_note = "unreported" if staged is None else f"{staged:.0f}MB"
            reclaim = ", ".join(command.kind.value for command in actuations) or "none"
            device_index = process_info.device_index if process_info is not None else None
            # Each booking behind the outstanding figure, with its target's latest reported reservation, so a
            # charge still standing beside an allocation it should have decayed against is visible.
            reserved_by_pid = self._process_map.reserved_by_pid(device_index)
            units = self._reserve_ledger.outstanding_planned_units(
                reserved_by_pid,
                target_process_ids=self._process_ids_on_card(device_index),
            )
            composition = (
                ", ".join(
                    f"{flow}:{unit[:8]}@p{target} {mb:.0f}MB (reports {reserved_by_pid.get(target, 0.0):.0f}MB)"
                    for flow, unit, target, mb in units
                )
                or "none"
            )
            detail = (
                f"candidate {candidate} (child already holds {staged_note}) vs device free {free}, "
                f"available {avail}, reserve {self._vram_budget.reserve_mb:.0f}MB, "
                f"outstanding reservations {measured.outstanding_reservations_mb:.0f}MB, "
                f"noise buffer {measured.noise_buffer_mb:.0f}MB; reclaim run: {reclaim}; "
                f"outstanding by unit: {composition}"
            )
            if verdict.reserve_shortfall_mb is not None:
                detail = (
                    f"{detail}; the job's non-weight reserve does not fit, short by "
                    f"{verdict.reserve_shortfall_mb:.0f}MB of device free net of outstanding reservations"
                )
        else:
            detail = "post-processing co-residency mutex held the card for an in-flight or pending chain"
        logger.info(
            f"Clearance held for process {process_id} ({job.model}): {reason}; {detail}. The staged child waits "
            f"for room (or samples via its lease-acquire timeout); this repeats at most once per distinct cause.",
        )

    def _note_clearance_hold(self, job: ImageGenerateJobPopResponse) -> None:
        """Record that ``job``'s clearance was withheld this pass, so the empty sampling slot is attributed.

        The clearance counterpart of :meth:`_note_dispatch_hold`, keyed on the primed in-progress job rather
        than a pending head. The clearance clock tracks what a rung applied for the job returned
        (:meth:`_settle_clearance_rung_room`).
        """
        if job.id_ is not None:
            self._dispatch_holds.note_clearance_hold(str(job.id_))

    def _note_clearance_granted(self, job: ImageGenerateJobPopResponse | None) -> None:
        """Record that ``job`` was granted its load-and-sample window, so its charges stand in full beside a head.

        The job's lease wait ends with the grant, so a later staging of the same job starts a fresh one.
        """
        if job is not None and job.id_ is not None:
            self._dispatch_holds.note_clearance_granted(str(job.id_))
            self._clearance_held_since.pop(str(job.id_), None)

    def _resolve_clearance_hold(self, job: ImageGenerateJobPopResponse) -> None:
        """Clear any clearance hold on ``job`` now that its materialisation fits (idempotent)."""
        if job.id_ is not None:
            self._dispatch_holds.resolve_clearance_hold(str(job.id_))

    def clearance_held_seconds_for_process(self, process_id: int) -> float:
        """Total seconds the clearance gate has withheld ``process_id``'s current staged job, 0.0 when none.

        The liveness watchdog's read: a primed child emitting no step beat while the parent itself withholds
        its clearance grant is waiting, not hung, so the pre-first-step grace is widened by this figure. It
        spans the job's whole staged phase (closed hold spans plus any live one), because a hold that
        resolved after consuming most of the grace has still consumed it.
        """
        process_info = self._process_map.get(process_id)
        if process_info is None:
            return 0.0
        job = process_info.current_inference_job()
        if job is None or job.id_ is None:
            return 0.0
        return self._dispatch_holds.clearance_held_seconds(str(job.id_))

    def _jobs_in_progress_on_card(self, device_index: int) -> list[ImageGenerateJobPopResponse]:
        """The in-progress jobs whose live inference process is pinned to ``device_index``.

        Cards are independent sampling/VRAM domains, so the per-card concurrency gates compare a candidate
        only against the jobs sharing its card. A job whose running slot cannot be identified is omitted (it
        is attributed to no card), which only ever relaxes the per-card count, never inflates it.
        """
        on_card: list[ImageGenerateJobPopResponse] = []
        for job in self._job_tracker.jobs_in_progress:
            running_process = self._process_map.process_running_job(job)
            if running_process is not None and running_process.device_index == device_index:
                on_card.append(job)
        return on_card

    def _expire_stale_model_map_entries(self) -> list[str]:
        """Run the model map's stale-entry sweep, log each removal, and re-arm measured attempts for a gone owner.

        The rule is the map's (:meth:`HordeModelMap.expire_stale_entries`); this is its act site. A process
        that is gone (cycled for RAM, scaled down, replaced) makes its card a different state, so pending jobs
        for the expired model earn a fresh measured-load probe there.
        """
        expired = self._horde_model_map.expire_stale_entries(self._process_map, now=self._clock())
        for entry in expired:
            match entry.reason:
                case StaleEntryReason.PROCESS_GONE:
                    self._job_tracker.rearm_measured_attempts_for_model(entry.model)
                    logger.warning(
                        f"Expiring stale model-map entry for {entry.model}: process {entry.process_id} is gone.",
                    )
                case StaleEntryReason.LOADING_ABANDONED:
                    state = entry.process_state.name if entry.process_state is not None else "unknown"
                    # A job dispatched onto the slot supersedes its preload; that is routine, not a fault.
                    level = "DEBUG" if entry.process_state == HordeProcessState.INFERENCE_PRIMED else "WARNING"
                    logger.log(
                        level,
                        f"Expiring stale loading entry for {entry.model} on process {entry.process_id}: "
                        f"process is {state}.",
                    )
                case StaleEntryReason.DISPLACED:
                    # Log contract: analysis/log_signatures.py (displaced_entry_expired).
                    logger.debug(
                        f"Expiring displaced entry for {entry.model} on process {entry.process_id}: "
                        f"the slot now holds {entry.holder_model}.",
                    )
        return [entry.model for entry in expired]

    @property
    def executor(self) -> PlanExecutor:
        """The act site for governance decisions and arbiter verdicts."""
        return self._executor

    @property
    def ram_reclaim(self) -> RamReclaimLedger:
        """Reuse credits awaiting reconciliation and the clocks bounding RAM reclaim actuations."""
        return self._ram_reclaim

    def _replace_stale_ram_unload_process(self, *, protect_process_id: int | None = None) -> bool:
        """Cycle an idle inference process to return retained RAM to the OS; return whether one was cycled.

        The victim comes from :func:`select_ram_cycle_victim`: creep containment first (RSS above
        :data:`CREEP_CONTAINMENT_RSS_BYTES` is leak, and cycles even the protected staging target), then the
        stale-unload reclaim, the RAM-verdict last resort for a model-less idle slot that did not release RAM
        after an ``UNLOAD_MODELS_FROM_RAM`` request. ``protect_process_id`` spares the head's staging target from
        the stale trigger so the reclaim does not destroy the retained pages the reuse credit priced its preload
        against. The cycle is a deliberate reclaim of a healthy slot, kept out of the crash bookkeeping so
        sustained RAM pressure cannot quarantine it.
        """
        ledger = self._ram_reclaim
        now = self._clock()
        selected = select_ram_cycle_victim(
            self._process_map.values(),
            now=now,
            protect_process_id=protect_process_id,
            cycled_at=ledger.stale_cycled_at,
            creep_ceiling_bytes=(
                (self._ram_per_process_ceiling_mb() or float("inf"))
                if config_number(self._runtime_config.bridge_data.ram_per_process_max_mb) is not None
                else 18432.0
            )
            * 1024
            * 1024,
            stale_replace_bytes=stale_ram_unload_replace_bytes(self._measured_total_ram_mb()),
        )
        if selected is None:
            return False
        victim, reason = selected
        if reason is RamCycleReason.CREEP:
            logger.warning(
                f"Idle process {victim.process_id} holds {victim.ram_usage_bytes} bytes "
                "(above the creep-containment ceiling); cycling it to return the crept RAM to the OS.",
            )
        else:
            logger.warning(
                f"Idle process {victim.process_id} still holds {victim.ram_usage_bytes} bytes "
                "after a RAM unload (the allocator retains the freed model's pages); cycling it to return "
                "the RAM to the OS.",
            )
            ledger.stale_cycled_at[victim.process_id] = now
        self._process_lifecycle._replace_inference_process(victim, intentional_reclaim=True)
        ledger.void_credit(victim.process_id)
        # The slot now respawns and the next head must preload onto it; the grace keeps the recovery supervisor
        # from reading that deliberate window as a wedge and faulting the servable backlog.
        ledger.note_cycle()
        self._record_churn("process_cycle")
        return True

    def _contain_idle_lane_ram(self) -> None:
        """Ask each idle service lane holding excess resident RAM to unload its models, throttled per lane.

        Runs every governance tick as a bounded sawtooth over :func:`idle_lanes_over_ram_ceiling`. The unload
        never interrupts a stage: a lane handles its pipe messages serially and finishes any in-flight encode or
        decode before it reads the control message, then re-pages its encoders on its next stage. The ceiling
        sits well below the host RAM danger floor, so service lanes take part in the RAM-pressure response rather
        than being exempt from it.
        """
        now = self._clock()
        ledger = self._ram_reclaim
        for lane in idle_lanes_over_ram_ceiling(
            self._process_map.values(),
            now=now,
            contained_at=ledger.lane_contained_at,
        ):
            logger.opt(ansi=True).info(
                f"<fg #ff8c69>Idle {lane.process_type.name} lane {lane.process_id} holds "
                f"{lane.ram_usage_bytes / (1024 * 1024):.0f}MB resident (above the lane RAM "
                f"containment ceiling); unloading its models from RAM. It re-pages on its next stage.</>",
            )
            ledger.lane_contained_at[lane.process_id] = now
            self.unload_from_ram(lane.process_id)

    def _send_preload(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        *,
        planned_charge_mb: float | None,
        planned_ram_mb: float = 0.0,
    ) -> bool:
        """Send the preload command for ``job``'s model to ``available_process`` and record the load.

        Resets the preload-delay tracker, sends the PRELOAD_MODEL message inside a telemetry span, and on a
        successful send records the churn/ledger entry and advances the model map and process map into the LOADING
        state. The caller restarts the head-starvation clock, since only a preload that is progress for the head
        may restart it. ``planned_charge_mb`` is the candidate delta the admission was
        priced at, recorded on the reserve ledger as the load's planned charge; ``planned_ram_mb`` is the
        checkpoint RAM it stages, booked the same way against the process's private growth. Returns whether the send
        succeeded: a failed send leaves the model map and the reserve ledger untouched, so the caller records
        it as a stopped pass rather than an admitted load.
        """
        if job.model is None:
            raise ValueError(f"job.model is None ({job})")

        self._preload_delay_notified = False
        # Log contract: analysis/log_signatures.py (model_preloading).
        logger.debug(f"Preloading model {job.model} on process {available_process.process_id}")
        logger.debug(f"Available inference processes: {self._process_map}")
        only_active_models = {
            model_name: model_info
            for model_name, model_info in self._horde_model_map.root.items()
            if model_info.horde_model_load_state.is_active()
        }
        logger.debug(f"Horde model map (active): {only_active_models}")

        will_load_loras = job.payload.loras is not None and len(job.payload.loras) > 0
        seamless_tiling_enabled = job.payload.tiling is not None and job.payload.tiling

        # A swap is a preload that displaces a *different* model already resident on this process;
        # that prior model's load work is thrown away. A fresh slot (None) or re-preload of the same
        # model is not churn. Captured before the send so the process's prior model is still readable.
        prior_model = available_process.loaded_horde_model_name
        is_model_swap = prior_model is not None and prior_model != job.model

        # A preload of another model is the slot's model change, so weights it retains for an earlier model go back
        # ahead of it on the same pipe, as they do ahead of a cross-model dispatch. Left booked, they sit under a
        # slot that reads busy once preloaded, which every eviction actuator refuses, and a dispatch held for them
        # never gets them back.
        self.evict_retained_resident_for_model_change(available_process, job.model)

        with span_preload_model(model_name=job.model, process_id=available_process.process_id):
            preload_sent = available_process.safe_send_message(
                HordePreloadInferenceModelMessage(
                    control_flag=HordeControlFlag.PRELOAD_MODEL,
                    horde_model_name=job.model,
                    will_load_loras=will_load_loras,
                    seamless_tiling_enabled=seamless_tiling_enabled,
                    sdk_api_job_info=job,
                    diffusion_model_only=self._is_disaggregation_class_eligible(job),
                ),
            )

        if preload_sent:
            available_process.last_control_flag = HordeControlFlag.PRELOAD_MODEL
            available_process.last_preload_requested_at = time.time()
            if is_model_swap:
                self._record_churn("model_swap")
            if self._event_sink is not None:
                self._event_sink(
                    WorkerEventKind.PRELOAD_STARTED,
                    workload=WorkloadKind.IMAGE_GENERATION,
                    model=job.model,
                    job_id=str(job.id_) if job.id_ is not None else None,
                    process_id=available_process.process_id,
                    device_index=available_process.device_index,
                    # The displaced model rather than a bare "swap": a reader asking why a load is
                    # happening again wants to know whose weights paid for it.
                    detail=f"replacing {prior_model}" if is_model_swap else None,
                )
            self._process_lifecycle.action_ledger.record(
                LedgerEventType.PRELOAD_REQUESTED,
                process_id=available_process.process_id,
                os_pid=available_process.os_pid,
                launch_identifier=available_process.process_launch_identifier,
                job_id=str(job.id_) if job.id_ is not None else None,
                detail={"model": job.model},
            )

            self._horde_model_map.update_entry(
                horde_model_name=job.model,
                load_state=ModelLoadState.LOADING,
                process_id=available_process.process_id,
            )

            model_baseline = self._model_metadata.get_baseline(job.model)

            self._process_map.on_model_load_state_change(
                process_id=available_process.process_id,
                horde_model_name=job.model,
                horde_model_baseline=model_baseline,
                last_job_referenced=job,
            )

            # Record the grant into the planned overlay the moment the load is admitted, so a second admission
            # in this same scheduling cycle (before the per-cycle reconcile runs) sees this charge and cannot
            # over-admit against the same measured floor. The charge is the candidate delta the admission priced
            # (sampler-only or whole-job, net of any resident credit), taken before the model map recorded this
            # load so the map's own entry cannot credit the weights as already resident; the admit-time
            # reservation baseline is the target's reserved right now, so the charge decays one-for-one as this
            # process's own reservation materialises the load. The per-cycle reconcile then prunes it once the
            # process leaves the loading set (finished, faulted, or dead), with no explicit release on those paths.
            self._reserve_ledger.set_planned(
                PRELOAD_ADMISSION_FLOW,
                str(available_process.process_id),
                vram_mb=planned_charge_mb if planned_charge_mb is not None else 0.0,
                target_process_id=available_process.process_id,
                reserved_at_admit_mb=float(available_process.process_reserved_mb or 0),
            )
            self._reserve_ledger.set_planned_ram(
                PRELOAD_ADMISSION_FLOW,
                str(available_process.process_id),
                ram_mb=planned_ram_mb,
                target_process_id=available_process.process_id,
                private_at_admit_mb=available_process.ram_working_set_bytes / (1024 * 1024),
            )

        return preload_sent

    def _reclaim_ram_for_overbudget_admit(
        self,
        job: ImageGenerateJobPopResponse,
        baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None,
    ) -> None:
        """Reclaim idle system RAM ahead of an over-budget classified load, only when the host is short.

        A heavy head loads its checkpoint through system RAM before it reaches the device, so an admit on
        a RAM-tight host must first evict an idle resident copy. On a host with ample available RAM that
        eviction buys nothing and costs a warm cache: the sibling's model drops to disk, and the next job
        for it pays a full checkpoint reload (with the allocator-stuck slot the unload leaves behind then
        recycled, compounding the churn). So the reclaim is gated on the RAM budget's own verdict for the
        incoming load rather than performed unconditionally.
        """
        ram_verdict = self._ram_budget.check_job(
            job,
            baseline,
            self._measured_admissible_ram_mb(),
            committed_reserve_mb=self._reserve_ledger.total_ram_mb(),
            staging_charge_mb=self._whole_job_ram_charge_mb(job),
            danger_floor_mb=self._ram_danger_floor_mb(),
            outstanding_planned_mb=self._outstanding_planned_ram_mb(),
        )
        if ram_verdict.fits:
            return
        self.unload_models(under_pressure=True, for_head_of_queue=True)

    def _ram_danger_floor_mb(self) -> float:
        """The absolute available-RAM danger floor (MB) below which the host must degrade rather than load.

        The same floor the whole-host RAM-pressure governor uses, read here so the marginal RAM credit never
        credits a preload into a floor breach (see :meth:`_apply_ram_verdict`).
        """
        pause_pct, min_free_mb = self._ram_pressure_floor_config()
        return ram_pressure_floor_mb(
            self._measured_total_ram_mb(),
            pause_percent=pause_pct,
            min_free_mb=min_free_mb,
        )

    def _note_credited_admission(
        self,
        job: ImageGenerateJobPopResponse,
        target: HordeProcessInfo,
        verdict: BudgetVerdict,
        *,
        commit_verdict: BudgetVerdict | None,
    ) -> None:
        """Log a credited RAM admission (edge-triggered) and record it for the measured-truth reconciliation.

        Emitted once per distinct credited admission (target, model, rounded charge) so the sub-second loop
        cannot spam an unchanged decision. The line names physical RAM as the test the credit lowered and
        states the commit charge beside it, since a new mapping charges the whole file to commit whatever pages
        the target retained. The record lets :meth:`_reconcile_reuse_credit` later compare the target's settled
        RSS growth to the charge the credit priced the swap at.
        """
        retained_mb = staging_reuse_credit_mb(target)
        charge_key = int(verdict.predicted_mb) if verdict.predicted_mb is not None else 0
        if self._ram_reclaim.announce_admission((target.process_id, job.model, charge_key)):
            uncredited = verdict.uncredited_predicted_mb if verdict.uncredited_predicted_mb is not None else 0.0
            commit_clause = "commit not priced"
            if (
                commit_verdict is not None
                and commit_verdict.predicted_mb is not None
                and commit_verdict.available_mb is not None
            ):
                commit_clause = (
                    f"commit charged the whole mapping ~{commit_verdict.predicted_mb:.0f} MB "
                    f"of {commit_verdict.available_mb:.0f} MB committable"
                )
            logger.opt(colors=True).info(
                "<fg #8fd6a0>RAM credit admitting preload of {} "
                f"onto process {target.process_id}: "
                f"predicted ~{uncredited:.0f} MB, credit {verdict.reusable_credit_mb:.0f} MB applied to physical RAM "
                f"(retained reusable {retained_mb:.0f} MB), effective charge ~{charge_key:.0f} MB, "
                f"{commit_clause}.</>",
                job.model,
            )
        if job.model is not None:
            self._record_load_for_learning(job, target, verdict, ReuseCreditKind.PAGE_REUSE)

    def _note_component_admission(
        self,
        job: ImageGenerateJobPopResponse,
        target: HordeProcessInfo,
        verdict: BudgetVerdict,
    ) -> None:
        """Log a UNet-only component admission (edge-triggered) and record it for the measured-truth check.

        The disaggregation-class analogue of :meth:`_note_credited_admission`: emitted once per distinct
        (target, model, rounded charge) so the sub-second loop cannot spam it, and recorded so
        :meth:`_reconcile_reuse_credit` can compare the target's settled RSS growth to the component charge the
        stage was priced at. The record carries :attr:`ReuseCreditKind.COMPONENT` so the reconciliation
        wording reflects a UNet-only charge rather than a retained-page reuse credit.
        """
        charge_key = int(verdict.predicted_mb) if verdict.predicted_mb is not None else 0
        if self._ram_reclaim.announce_admission((target.process_id, job.model, charge_key)):
            whole = verdict.uncredited_predicted_mb if verdict.uncredited_predicted_mb is not None else 0.0
            logger.opt(colors=True).info(
                "<fg #8fd6a0>RAM UNet-only charge admitting preload of {} onto process "
                f"{target.process_id}: whole-checkpoint ~{whole:.0f} MB, component charge ~{charge_key:.0f} MB "
                "(disaggregation-class sampler stages the UNet only).</>",
                job.model,
            )
        if job.model is not None:
            self._record_load_for_learning(job, target, verdict, ReuseCreditKind.COMPONENT)

    def _reconcile_reuse_credit(self) -> None:
        """Log each settled credited admission whose real RSS growth exceeded its charge (the measured-truth check).

        Growth below the charge is the intended outcome of both credit kinds and stays silent; the wording tells
        a UNet-only component charge from a retained-page reuse credit so the constants can be retuned. See
        :meth:`RamReclaimLedger.settle_credits`.
        """
        for discrepancy in self._ram_reclaim.settle_credits(self._process_map):
            record = discrepancy.record
            if record.kind is ReuseCreditKind.COMPONENT:
                logger.opt(colors=True).warning(
                    "<fg #f0beff>UNet-only component charge for {} "
                    f"on process {discrepancy.process_id} "
                    f"under-priced the stage: private RAM peaked ~{discrepancy.growth_mb:.0f} MB above its admit "
                    f"reading against a component charge of ~{record.effective_charge_mb:.0f} MB; the reload shared "
                    "fewer pages than the residual implied.</>",
                    record.model,
                )
            elif record.kind is ReuseCreditKind.WHOLE:
                logger.opt(colors=True).warning(
                    "<fg #f0beff>RAM checkpoint charge for {} "
                    f"on process {discrepancy.process_id} under-priced the stage: "
                    f"private RAM peaked ~{discrepancy.growth_mb:.0f} MB above its admit reading against a "
                    f"charge of ~{record.effective_charge_mb:.0f} MB; the load's peak feeds the model's RAM "
                    "estimate.</>",
                    record.model,
                )
            else:
                logger.opt(colors=True).warning(
                    "<fg #f0beff>RAM reuse credit for {} "
                    f"on process {discrepancy.process_id} was too generous: "
                    f"private RAM peaked ~{discrepancy.growth_mb:.0f} MB above its admit reading against an "
                    f"effective charge of ~{record.effective_charge_mb:.0f} MB; the retained pages were less "
                    "reusable than priced.</>",
                    record.model,
                )

    def _checkpoint_staging_charge_mb(self, job: ImageGenerateJobPopResponse) -> float | None:
        """Return the whole checkpoint's staging RAM without feature RAM: measured peak when trusted, else file bytes.

        Learned observations are taken at load completion, before any job runs on the slot, so they price the
        checkpoint alone and the caller adds each job's own features.
        """
        if job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        size_mb = self._checkpoint_file_mb(job.model)
        learned = self._ram_reclaim.learned_ram.measured_estimate_mb(
            job.model,
            ReuseCreditKind.WHOLE,
            baseline=None if baseline is None else str(baseline),
            size_mb=size_mb,
        )
        if learned is not None:
            return max(predict_checkpoint_staging_ram_mb(baseline, job.model, 0) or 0.0, learned)
        return predict_checkpoint_staging_ram_mb(
            baseline,
            job.model,
            None if size_mb is None else int(size_mb * 1024 * 1024),
        )

    def _learned_swap_charge_mb(self, job: ImageGenerateJobPopResponse) -> float | None:
        """Return the trusted learned growth of swapping the job's checkpoint onto a retaining slot, else None."""
        if job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        return self._ram_reclaim.learned_ram.measured_estimate_mb(
            job.model,
            ReuseCreditKind.PAGE_REUSE,
            baseline=None if baseline is None else str(baseline),
            size_mb=self._checkpoint_file_mb(job.model),
        )

    def _checkpoint_file_mb(self, model: str) -> float | None:
        """Return the model's checkpoint file size (MB), or None when it cannot be resolved or statted."""
        path = self._resolve_checkpoint_path(model)
        if path is None:
            return None
        try:
            return path.stat().st_size / (1024 * 1024)
        except OSError as error:
            self._log_component_charge_fallback_once(model, str(error))
            return None

    def _record_load_for_learning(
        self,
        job: ImageGenerateJobPopResponse,
        target: HordeProcessInfo,
        verdict: BudgetVerdict,
        kind: ReuseCreditKind,
    ) -> None:
        """Record an admitted load so its completion report prices this checkpoint and its baseline."""
        if job.model is None:
            return
        baseline = self._model_metadata.get_baseline(job.model)
        if kind is ReuseCreditKind.COMPONENT:
            sidecar = self._read_component_sidecar(job.model)
            size_mb = None if sidecar is None else sidecar.residual_tensor_bytes / (1024 * 1024)
        else:
            size_mb = self._checkpoint_file_mb(job.model)
        self._ram_reclaim.record_credit(
            target,
            model=job.model,
            effective_charge_mb=self._checkpoint_part_of_charge_mb(job, verdict),
            kind=kind,
            baseline=None if baseline is None else str(baseline),
            size_mb=size_mb,
        )

    def _checkpoint_part_of_charge_mb(self, job: ImageGenerateJobPopResponse, verdict: BudgetVerdict) -> float:
        """Return the checkpoint share of an admitted charge, the figure load-completion growth is checked against."""
        if verdict.predicted_mb is None:
            return 0.0
        return max(0.0, verdict.predicted_mb - self._job_feature_ram(job).total_mb)

    def _unet_component_charge_mb(self, job: ImageGenerateJobPopResponse) -> float | None:
        """The UNet-only RAM staging charge (MB) for a disaggregation-class ``job`` with a readable sidecar, else None.

        None means "price the whole checkpoint": the job is not disaggregation-class, it has no model, or no
        component-identity sidecar (hence no UNet residual) can be read for its checkpoint. A readable sidecar
        yields the floored UNet residual charge (:func:`predict_job_unet_only_ram_mb`). Whether the checkpoint is
        already staged on the target slot is the snapshot's to answer. The class predicate is the stable one the
        VRAM side charges against, so RAM and VRAM stay class-consistent within a cycle.
        """
        if not self._is_disaggregation_class_eligible(job):
            return None
        if job.model is None:
            return None
        sidecar = self._read_component_sidecar(job.model)
        if sidecar is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        learned = self._ram_reclaim.learned_ram.measured_estimate_mb(
            job.model,
            ReuseCreditKind.COMPONENT,
            baseline=None if baseline is None else str(baseline),
            size_mb=sidecar.residual_tensor_bytes / (1024 * 1024),
        )
        if learned is not None:
            return max(predict_job_unet_only_ram_mb(0), learned)
        return predict_job_unet_only_ram_mb(sidecar.residual_tensor_bytes)

    def _checkpoint_models_held_on(self, process_id: int) -> frozenset[str]:
        """The models whose diffusion weights are staged in ``process_id``'s RAM component cache, by bare name.

        Empty when no residency map is wired (unit tests, or a worker whose budgeted component
        cache is disabled), so a component charge then defaults to the full UNet residual.
        """
        if self._component_residency_map is None:
            return frozenset()
        return frozenset(self._component_residency_map.checkpoint_models_held_on([process_id]))

    def _read_component_sidecar(self, model_name: str) -> ComponentIdentitySidecar | None:
        """Return ``model_name``'s component-identity sidecar (torch-free, cached), or None when unavailable.

        Resolves the checkpoint path once per model (see :meth:`_resolve_checkpoint_path`) and reads the sidecar
        beside it. The parsed sidecar is cached keyed on the checkpoint's on-disk size, so an unchanged
        checkpoint is not re-parsed every sub-second cycle while a replaced one (a different size) re-reads;
        this leans on the sidecar's own ``ckpt_size_bytes`` staleness check, which
        :func:`horde_model_reference.component_identity.read_sidecar` applies on a fresh read. A missing path,
        an unstattable checkpoint, or an absent/malformed/stale sidecar returns None (the whole-checkpoint
        fallback) and logs a debug notice once per model so the loop cannot spam it.
        """
        ckpt_path = self._resolve_checkpoint_path(model_name)
        if ckpt_path is None:
            self._log_component_charge_fallback_once(model_name, "no checkpoint path resolved")
            return None
        try:
            current_size = ckpt_path.stat().st_size
        except OSError:
            self._log_component_charge_fallback_once(model_name, "checkpoint not on disk")
            return None
        cached = self._component_sidecar_cache.get(model_name)
        if cached is not None and cached[0] == current_size:
            return cached[1]

        from horde_model_reference.component_identity import read_sidecar

        sidecar = read_sidecar(ckpt_path)
        if sidecar is None:
            self._log_component_charge_fallback_once(model_name, "no component-identity sidecar")
            return None
        self._component_sidecar_cache[model_name] = (current_size, sidecar)
        return sidecar

    def _resolve_checkpoint_path(self, model_name: str) -> Path | None:
        """Resolve ``model_name``'s on-disk monolithic checkpoint path (torch-free, cached), or None.

        The path is stable once the reference is loaded, so it is resolved once and cached per model. Resolution
        uses the same on-disk layout authority the download path does
        (:func:`horde_model_reference.on_disk_layout.file_paths_for`) over the env-resolved weights root, picking
        the checkpoint file (the download entry that is not routed to a sibling component folder). None is
        returned and cached when no reference is loaded, the model has no record, or resolution raises, so the
        caller falls back to the whole-checkpoint charge.
        """
        if model_name in self._checkpoint_path_cache:
            return self._checkpoint_path_cache[model_name]
        path = self._compute_checkpoint_path(model_name)
        self._checkpoint_path_cache[model_name] = path
        return path

    def _compute_checkpoint_path(self, model_name: str) -> Path | None:
        """Resolve ``model_name``'s checkpoint path from the loaded reference, or None (see caller)."""
        reference = self._model_metadata.reference
        if reference is None:
            return None
        record = reference.get(model_name)
        if record is None:
            return None
        try:
            from horde_model_reference.on_disk_layout import resolve_weights_root

            from horde_worker_regen.model_download_plan import primary_checkpoint_path_for

            if self._weights_root is None:
                self._weights_root = resolve_weights_root()
            return primary_checkpoint_path_for(record, self._weights_root)
        except Exception as e:  # noqa: BLE001 - path resolution is best-effort; any failure fails safe to None.
            logger.debug(f"Checkpoint path resolution for {model_name!r} failed: {type(e).__name__}: {e}")
            return None

    def _log_component_charge_fallback_once(self, model_name: str, reason: str) -> None:
        """Log the whole-checkpoint fallback for a disaggregation-class model once, keyed by model name."""
        if model_name in self._component_charge_fallback_logged:
            return
        self._component_charge_fallback_logged.add(model_name)
        logger.debug(
            f"UNet-only RAM charge unavailable for {model_name!r} ({reason}); charging the whole checkpoint.",
        )

    def _apply_ram_verdict(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        *,
        is_head_blocker: bool,
        no_live_resource_consumer: bool,
        snapshot: SchedulingSnapshot | None = None,
        fit_only: bool = False,
    ) -> bool:
        """Apply the system-RAM budget verdict for a preload: admit, reclaim idle RAM, or best-effort admit.

        With ``fit_only`` a miss records its reason and returns False before any reclaim runs.

        The verdict is :func:`decide_ram_admission` over the phase snapshot (the component charge or the
        page-reuse credit, both marginal accountings of the same load). A fit records the accounting it was
        admitted under for the measured-truth reconciliation and returns True. Otherwise the reclaim attempts
        run (gentle eviction, escalated for the head, then cycling an allocator-stuck idle slot that is *not*
        this target) and
        [`decide_ram_reclaim_outcome`][horde_worker_regen.process_management.scheduling.governance.preload_admission.decide_ram_reclaim_outcome]
        resolves over the reclaim booleans, never a fresh reading: reclaim progress is always worth waiting
        for, and only a head-of-queue blocker with no live job holding memory is admitted best-effort once
        nothing more can be reclaimed.
        """
        if job.id_ is None:
            raise ValueError(f"job.id_ is None ({job})")
        self._reconcile_reuse_credit()
        if snapshot is None:
            snapshot = self.snapshot()
        admission = decide_ram_admission(snapshot, str(job.id_), available_process.process_id)
        ram_verdict = admission.verdict
        if admission.fits:
            self._diagnostics.forget("ram_budget_defer")
            if admission.kind is RamChargeKind.COMPONENT:
                self._note_component_admission(job, available_process, ram_verdict)
            elif admission.kind is RamChargeKind.PAGE_REUSE:
                self._note_credited_admission(
                    job,
                    available_process,
                    ram_verdict,
                    commit_verdict=admission.commit_verdict,
                )
            elif job.model is not None and ram_verdict.predicted_mb is not None:
                self._record_load_for_learning(job, available_process, ram_verdict, ReuseCreditKind.WHOLE)
            self._resolve_head_ram_defer(job, reason="admitted")
            return True

        if fit_only:
            self._last_budget_defer_reason = admission.reason()
            return False

        suppressed = self._diagnostics.suppressed_count(
            "ram_budget_defer",
            (job.model, admission.kind, admission.commit_bound),
        )
        if suppressed is not None:
            logger.opt(colors=True).warning(
                f"<fg #f0beff>RAM budget deferring preload of {{}}: {admission.reason()}. Reclaiming idle RAM."
                f"{suppressed_suffix(suppressed)}</>",
                job.model,
            )
        reclaimed = self.unload_models(under_pressure=True)
        if not reclaimed and is_head_blocker:
            # Gentle reclaim freed nothing; for the head of the queue, escalate to reclaim a queued
            # model's RAM before falling back to cycling an allocator-stuck idle slot.
            reclaimed = self.unload_models(under_pressure=True, for_head_of_queue=True)
        # Spare the staging target from the cycle: its retained pages are the reuse the credited verdict
        # priced against, and cycling it would force the very cold load the credit exists to avoid. A
        # genuinely crept slot is still cycled by the creep-containment override inside the callee.
        cycled = (
            False
            if reclaimed
            else self._replace_stale_ram_unload_process(protect_process_id=available_process.process_id)
        )

        outcome = decide_ram_reclaim_outcome(
            reclaimed=reclaimed,
            cycled_stale_slot=cycled,
            is_head_blocker=is_head_blocker,
            no_live_resource_consumer=no_live_resource_consumer,
        )
        if outcome is RamReclaimOutcome.DEFER:
            if is_head_blocker:
                self._govern_head_ram_defer(job, made_reclaim_progress=reclaimed or cycled)
            return False

        logger.opt(colors=True).warning(
            "<fg #f0beff>RAM budget cannot fit head-of-queue model {} even after "
            "reclaiming all idle RAM, and no live job holds memory; admitting it best-effort "
            "rather than wedging the queue.</>",
            job.model,
        )
        self._resolve_head_ram_defer(job, reason="admitted best-effort")
        return True

    def _admit_preload_under_budget(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        *,
        is_head_blocker: bool,
        snapshot: SchedulingSnapshot | None = None,
        fit_only: bool = False,
    ) -> bool:
        """Return whether ``job`` may be admitted for preload, with the VRAM arbiter as the deciding authority.

        With ``fit_only`` (a single-card cold copy, which the head does not need to run) the preload is admitted
        only on a plain fit of both VRAM and RAM as the card stands. Neither the whole-card demand nor a measured
        attempt is consulted, and a refusal runs no reclaim, rung or eviction.

        True means proceed to send the preload; False means defer this cycle. The whole-card residency state
        machine is consulted first (pre-stage, defer, or fall through once its teardown has cleared the card to
        sole residency). Otherwise the arbiter prices the preload against the frozen cycle measurement: a FITS
        admits and runs the RAM verdict, and a DEFER (or the structural-impossibility DENY) runs the described
        pressure-relief actuations so the over-commit is relieved before the request re-asks next cycle. There
        is no overcommit-admit path: a head that never becomes admittable while the device is idle is rerouted by the
        structural-queue-wedge recovery supervisor. Every decision is scoped to the card this preload would land
        on (None keeps the worker-wide reading on a single-GPU host). ``snapshot`` is the pass's frozen picture;
        the whole-card demand may act on the card, so the pricing that follows it reads a fresh one.
        """
        if job.model is None or job.id_ is None:
            raise ValueError(f"job.model or job.id_ is None ({job})")
        job_id = str(job.id_)
        arbiter = self._ensure_preload_arbiter()
        if snapshot is None:
            snapshot = self.snapshot()
        if job_id not in snapshot.queue.jobs:
            raise ValueError(f"preload admission requires a tracked job ({job})")

        # Each return below names why it declined, so the recorded admission decision (and the dispatch-stall
        # line that quotes it) includes the deciding block instead of the generic gate label. The recorded text
        # is compared across cycles by the stall-line throttle and across recovery settling windows, so it is
        # the stable half of a verdict and never the arithmetic. Cleared per call so a later decline can never
        # inherit an earlier one's reason. The decision is carried beside it, typed, for the one decline that is
        # not a budget refusal. A head standing down for the establish-rate limiter leaves the card to the jobs
        # behind it rather than ending the pass.
        self._last_budget_defer_reason = None
        self._last_budget_defer_decision = None

        baseline = self._model_metadata.get_baseline(job.model)
        target_device_index = self._routing_device_index(available_process)
        # A head waiting behind live work is queued, not starved. With no live job holding this card, the
        # starved-seconds value feeds the arbiter diagnostic and the RAM branch can still decide that exhausted
        # system-RAM reclaim should proceed.
        if target_device_index is None:
            no_live_resource_consumer = len(self._job_tracker.jobs_in_progress) == 0
        else:
            no_live_resource_consumer = len(self._jobs_in_progress_on_card(target_device_index)) == 0

        # Yield the card to a crash-looping safety pool whose GPU start is deferred for want of headroom on it:
        # holding new inference off the card (and nudging idle reclaim toward it) is the only way the card
        # drains enough for the safety pool to come up. Held whatever the arbiter's own verdict would be.
        if self._safety_recovery_hold_active(target_device_index):
            self._last_budget_defer_reason = "the card is held for a safety pool whose GPU start is deferred"
            return False

        forecast = pricing.forecast_streaming(snapshot, job, baseline, device_index=target_device_index)
        # Trace the forecast for every budget-gated load so the logs show the residency dynamics, not just the
        # action taken. Unchanged observations are coalesced by _log_stream_forecast.
        self._log_stream_forecast(
            job,
            forecast,
            admitted_candidate_mb=preload_candidate_delta_mb(snapshot, job_id, available_process.process_id),
        )

        if fit_only:
            return self._admit_preload_if_it_fits(
                job,
                available_process,
                arbiter=arbiter,
                forecast=forecast,
                no_live_resource_consumer=no_live_resource_consumer,
            )

        whole_card = self._decide_whole_card_demand(
            job,
            available_process,
            forecast,
            baseline,
            is_head_blocker=is_head_blocker,
            target_device_index=target_device_index,
        )
        if whole_card is _WholeCardDemandOutcome.DEFER_GOVERNOR:
            self._last_budget_defer_decision = AdmissionDecision.DEFER_RESIDENCY_GOVERNOR
            return False
        if whole_card is _WholeCardDemandOutcome.DEFER:
            # The residency path names its own arithmetic where it has any (which governor, what it has spent);
            # the generic label only stands in when the deferral was the teardown itself still running.
            self._last_budget_defer_reason = (
                self._last_budget_defer_reason or "a whole-card residency demand for this model is deferred"
            )
            return False
        if whole_card is _WholeCardDemandOutcome.PRESTAGE:
            # A RAM-only pre-stage of a whole-card head: the VRAM budget deliberately does not fit it
            # co-resident (that is *why* it gets the whole card), so the VRAM verdict is skipped. The child still
            # maps the checkpoint into host RAM and commit, so the RAM verdict every preload passes decides it.
            # A deferral leaves the residency recorded and the head re-asks next cycle.
            return self._apply_ram_verdict(
                job,
                available_process,
                is_head_blocker=is_head_blocker,
                no_live_resource_consumer=no_live_resource_consumer,
                snapshot=self.snapshot(),
            )

        # The whole-card demand may have acted on the card (a residency established, idle siblings unloaded), so
        # the pricing reads the card after it, and the predictive verdict and the arbiter read one frozen picture
        # each rather than the predictive gate reading live free VRAM beside the arbiter's snapshot.
        snapshot = self.snapshot()
        priced = price_preload(
            snapshot,
            job_id,
            available_process.process_id,
            arbiter=arbiter,
            is_head_blocker=is_head_blocker,
            forecast=forecast,
        )
        request = priced.priced.request
        max_resident = priced.max_resident
        verdict = arbiter.evaluate(request)

        if verdict.disposition is VramDisposition.FITS:
            if verdict.measured_attempt:
                self._mark_measured_attempt(job, request, device_index=target_device_index)
            # A FITS is a real fit against the truthful device-free reading (the identity already accounts for
            # baseline and foreign load, which are physically inside that reading). The model still loads
            # through system RAM, so the marginal RAM verdict runs.
            return self._apply_ram_verdict(
                job,
                available_process,
                is_head_blocker=is_head_blocker,
                no_live_resource_consumer=no_live_resource_consumer,
                snapshot=snapshot,
            )

        # The static budget admitted this candidate on the free-VRAM reading and the measured arbiter refused
        # it: the physical over-commit the run metrics count as a measured-floor denial.
        if priced.predictive.fits:
            self._head_admission.note_measured_floor_denial(target_device_index)

        # A structural-impossibility DENY for the true head, with no other card that could ever seat it, is a
        # permanent wall: the model's demand exceeds this card's achievable ceiling (total net of the noise
        # buffer and the sustained foreign floor), so deferring only wedges the queue behind a head that no
        # reclaim can admit and no reroute can rescue. Fault the head terminally so the horde reissues it and
        # head protection releases, and quarantine the model for the session so it is not popped into the same
        # wall again. A DENY with a live reroute target, or for a non-head demand, still falls through to the
        # ordinary defer-and-reclaim path below.
        if (
            verdict.disposition is VramDisposition.DENY
            and is_head_blocker
            and not arbiter.any_other_device_can_seat(request, exclude_device_index=target_device_index)
        ):
            self._fault_unroutable_head(job, arbiter, request, device_index=target_device_index)
            return False

        # DEFER (or a structural DENY that can still reroute or is not the head): run the described
        # pressure-relief commands so the over-commit is relieved, then defer. There is no overcommit admit: a
        # head that stays deferred while the device is idle is rerouted by the structural-queue-wedge recovery
        # supervisor, and the arbiter emits a starvation diagnostic naming the arithmetic before then.
        # Completion is observed via the next cycle's frozen snapshot; the actuations are never awaited inline.
        # Emitted whatever the predictive forecast said. A defer against a candidate the static forecast calls
        # a fit is the case most worth naming: the arithmetic the arbiter objects to is then visible nowhere
        # else, and a head can sit deferred behind it for as long as the queue holds. Coalesced on the stable
        # reason rather than latched, so a changed objection always speaks and an unchanged one is counted;
        # the line itself renders the arithmetic behind that reason, which moves every cycle.
        self._last_budget_defer_reason = verdict.reason
        suppressed = self._diagnostics.suppressed_count(
            "preload_budget_defer",
            (str(job.model), verdict.disposition.value, verdict.reason),
        )
        if suppressed is not None:
            forecast_note = "" if not priced.predictive.fits else " (the static forecast calls this a fit)"
            logger.opt(colors=True).warning(
                f"<fg #f0beff>VRAM arbiter deferring preload of {{}}: {verdict.stated}{forecast_note}. "
                f"Reclaiming idle VRAM.{suppressed_suffix(suppressed)}</>",
                job.model,
            )
        self._executor.execute_actuations(
            verdict.required_actuations,
            device_index=target_device_index,
            for_head_of_queue=is_head_blocker,
            head=HeadReclaimContext(
                model=job.model,
                target_process_id=available_process.process_id,
                max_resident=max_resident,
                beneficiary=str(job.id_),
            ),
        )
        return False

    def _admit_preload_if_it_fits(
        self,
        job: ImageGenerateJobPopResponse,
        available_process: HordeProcessInfo,
        *,
        arbiter: VramArbiter,
        forecast: StreamForecast,
        no_live_resource_consumer: bool,
    ) -> bool:
        """Return whether a preload fits the card's VRAM and the host's RAM as they stand, acting on nothing.

        The pricing is the ordinary preload's, so the copy's fit is judged exactly as any load's is. Only a plain
        FITS counts, since a measured attempt is the starved head's escape hatch and never applies to a load the
        head does not need. A refusal records its reason and returns, leaving every resident where it is.
        """
        if job.id_ is None:
            raise ValueError(f"job.id_ is None ({job})")
        snapshot = self.snapshot()
        priced = price_preload(
            snapshot,
            str(job.id_),
            available_process.process_id,
            arbiter=arbiter,
            is_head_blocker=False,
            forecast=forecast,
        )
        verdict = arbiter.evaluate(priced.priced.request)
        if verdict.disposition is not VramDisposition.FITS or verdict.measured_attempt:
            self._last_budget_defer_reason = verdict.reason
            return False
        return self._apply_ram_verdict(
            job,
            available_process,
            is_head_blocker=False,
            no_live_resource_consumer=no_live_resource_consumer,
            snapshot=snapshot,
            fit_only=True,
        )

    def _mark_measured_attempt(
        self,
        job: ImageGenerateJobPopResponse,
        request: VramRequest,
        *,
        device_index: int | None,
    ) -> None:
        """Tag a job admitted through the arbiter's measured-load escape hatch, recording the attempted demand.

        The arbiter emits the one attempt-start log line (edge-triggered on its own one-shot), so this only
        records the tag and the candidate the attempt was taken under. The tag rides on the job so that a
        subsequent child OOM is routed to a terminal scheduling-recovery fault that arms the ceiling hold with
        real-attempt evidence (the candidate the load actually failed at), rather than to the ordinary degraded
        retry that would bang the same converged-empty card again.
        """
        self._job_tracker.mark_measured_attempt(
            job,
            candidate_mb=request.candidate_delta_mb or 0.0,
            device_index=device_index,
        )

    def _fault_unroutable_head(
        self,
        job: ImageGenerateJobPopResponse,
        arbiter: VramArbiter,
        request: VramRequest,
        *,
        device_index: int | None,
    ) -> None:
        """Terminally fault an unroutable head and place a conditional ceiling hold on its model.

        Reached only for the true head when the measured achievable ceiling (total net of the noise buffer and
        the sustained foreign floor) cannot hold its predicted demand on any card. The job is faulted now as a
        scheduling-recovery action so the horde reissues it while it cannot fit (a job is time-bound) and the
        give-up/head-protection machinery sees the head resolved; the fault is excluded from the
        consecutive-failure pop pause (a card-fit verdict the recovery path owns, not a generation outcome). The
        model is placed on a conditional ceiling hold, not a permanent quarantine: pop advertising and dispatch
        stop offering it *while* the ceiling holds, and it becomes advertisable again on its own once the ceiling
        recedes (the foreign floor drops). The operator warning is edge-triggered on each fresh arm.
        """
        state = arbiter.device_state(device_index)
        candidate_mb = request.candidate_delta_mb or 0.0
        ceiling_mb = state.achievable_ceiling_mb() if state is not None else None
        foreign_mb = state.foreign_floor_mb if state is not None else None
        arithmetic = (
            f"model {job.model} needs {candidate_mb:.0f} MB; this card can currently offer at most "
            f"{ceiling_mb:.0f} MB with {foreign_mb:.0f} MB held by other processes"
            if ceiling_mb is not None and foreign_mb is not None
            else f"model {job.model} exceeds this card's current achievable VRAM ceiling"
        )
        newly_armed = self._job_tracker.hold_model_by_ceiling(
            job.model,
            device_index=device_index,
            candidate_mb=candidate_mb,
        )
        if newly_armed:
            logger.opt(colors=True).warning(
                "<fg #f0beff>VRAM: {}. It is held (not offered) while other processes hold that "
                "VRAM, and its jobs are faulted for reissue meanwhile. The hold frees automatically once that "
                "VRAM is released (close other GPU apps), or you can remove the model from this worker's "
                "config.</>",
                arithmetic,
            )
        self._job_tracker.handle_job_fault_now(
            job,
            retryable=False,
            fault_reason=f"unroutable head (ceiling hold): {arithmetic}",
            fault_origin=JobFaultOrigin.SCHEDULING_RECOVERY,
        )

    def _ensure_preload_arbiter(self) -> VramArbiter:
        """Return the preload-admission arbiter, priming a private one with the current measurement if unwired.

        In the running worker the manager injects the shared arbiter and freezes its cycle once per
        control-loop iteration, so this returns that instance with the tick's snapshot intact. A scheduler
        exercised on its own (no manager tick, no injected cycle) gets a private arbiter primed with a
        freshly-built snapshot, so admission stays fully governed rather than falling to an ungoverned path.
        """
        arbiter = self._vram_arbiter
        if arbiter is None:
            arbiter = VramArbiter()
            self._vram_arbiter = arbiter
            self._owns_private_vram_arbiter = True
        if self._owns_private_vram_arbiter:
            # Nothing else advances a private arbiter's cycle, so priming it only while it has none would
            # freeze the very first measurement for the rest of the session: every later admission would be
            # priced against a card state that has since been reclaimed, and a head the reclaim made room for
            # would be declined forever on a reading that no longer describes the device. Re-prime each time
            # so "the current measurement" stays true past the first request.
            arbiter.begin_cycle(self.build_vram_arbiter_snapshot())
        elif not arbiter.has_cycle:
            arbiter.begin_cycle(self.build_vram_arbiter_snapshot())
        return arbiter

    def _record_dispatch_reservation(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        *,
        baseline: str | None,
        staging_only: bool = False,
    ) -> None:
        """Register the outstanding reservation for a dispatch the moment it is sent inference.

        Under the clearance lease a dispatch stages the job (checkpoint disk load, prompt encode) without
        loading the diffusion weights to VRAM, which happens inside the leased sample call at clearance. With
        ``staging_only`` the reservation is booked at the family's encode charge
        (:func:`pricing.staging_charge_mb`) rather than the full activation-inclusive peak, so a staged job holds
        only the device footprint it actually incurs. :meth:`_upgrade_dispatch_reservation_to_full` re-books it at
        what is left to materialise when the job is cleared (``set_planned`` refreshes the same ``(flow, unit)``
        entry in place, re-charging in full and resetting its materialisation watermark, so the encode charge is
        upgraded, never double-booked).

        A dispatch onto an already-resident model materialises the job's activation-inclusive peak (net of the
        resident-weight credit the model already holds) over the sampling window the device-free reading does
        not yet reflect. Recording that peak as a reservation keyed by the job id, targeting the sampling
        process and baselined at the process's current reservation, means a second admission in the same window
        sees it and cannot over-admit into the same physical room; the reservation decays one-for-one as this
        process's own reservation materialises the activation, and drops by omission once the job leaves the
        in-progress set (finalised, faulted, or process-dead). An unpriceable job reserves nothing rather than
        pinning the overlay at a fabricated figure.

        The full charge is priced sampler-only for a disaggregation-class-eligible job (its weights load and
        decode run off the sampling process), matching how every other measured-admission site prices the same
        job, so the upgrade never over-books a disaggregated job's peak at the monolithic whole-job figure.
        """
        if job.id_ is None:
            return
        if staging_only:
            charge_mb: float | None = pricing.staging_charge_mb(baseline)
        else:
            charge_mb = self._measured_admission_candidate_delta_mb(
                job,
                baseline,
                process_id=process_info.process_id,
                disaggregated=self._is_disaggregation_class_eligible(job),
            )
        self._book_dispatch_reservation(job, process_info, charge_mb=charge_mb)

    def _book_dispatch_reservation(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        *,
        charge_mb: float | None,
        reserved_at_admit_mb: float | None = None,
        floor_mb: float = 0.0,
    ) -> None:
        """Book ``charge_mb`` as the job's dispatch reservation, decaying by growth past a lane report.

        The report is ``reserved_at_admit_mb``, or the lane's current report when that is None. Growth does not
        consume the ``floor_mb`` part of the charge until the entry is booked again. None (an unpriceable job)
        books zero.
        """
        if job.id_ is None:
            return
        baseline_mb = (
            reserved_at_admit_mb if reserved_at_admit_mb is not None else float(process_info.process_reserved_mb or 0)
        )
        self._reserve_ledger.set_planned(
            DISPATCH_ADMISSION_FLOW,
            str(job.id_),
            vram_mb=charge_mb if charge_mb is not None else 0.0,
            target_process_id=process_info.process_id,
            reserved_at_admit_mb=baseline_mb,
            floor_mb=floor_mb,
        )
        self._reserve_ledger.set_planned_ram(
            DISPATCH_ADMISSION_FLOW,
            str(job.id_),
            ram_mb=self._job_feature_ram(job).sampling_mb,
            target_process_id=process_info.process_id,
            private_at_admit_mb=process_info.ram_working_set_bytes / (1024 * 1024),
            keep_progress=True,
        )

    def _upgrade_dispatch_reservation_to_full(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        *,
        remaining_mb: float | None,
        reserved_at_admit_mb: float | None = None,
    ) -> None:
        """Re-book a staged job's dispatch reservation at what clearance priced it to materialise.

        ``remaining_mb`` is the clearance price, ``staged_materialization_delta_mb``. It is the full peak net of
        what the lane reports holding, capped at the granted room for a job admitted at a partial-load seat.
        ``reserved_at_admit_mb`` is that report, the job's encode boundary report for a monolithic job, and None
        reads the lane's current report. A stage grant books its weights (``stage_weights_delta_mb``) here first,
        and the sample clearance re-books the same entry at the peak net of the report that by then includes them.
        The booking decays by growth past that same report, so it reaches zero as the job reaches its peak.
        Booked gross against that baseline, the staged holdings would stay outstanding
        through the whole sample and be charged against the next waiter. Re-registering the same
        ``(DISPATCH_ADMISSION_FLOW, job id)`` entry refreshes it in place and resets its watermark, so the upgrade
        is not a second, additive booking.
        """
        self._book_dispatch_reservation(
            job,
            process_info,
            charge_mb=remaining_mb,
            reserved_at_admit_mb=reserved_at_admit_mb,
        )

    def _dispatch_booking_outstanding_mb(self, job_id: str, device_index: int | None) -> float:
        """Return the job's dispatch booking (MB) still outstanding against the lanes' current reports."""
        return self._reserve_ledger.planned_charge_for_unit(
            DISPATCH_ADMISSION_FLOW,
            job_id,
            self._process_map.reserved_by_pid(device_index),
        )

    def _book_granted_job(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        plan: ClearancePlan,
        *,
        moment: _ClearanceBookingMoment,
    ) -> _ClearanceBookingChange | None:
        """Book an admitted grant's window for ``job``, at the job's encode boundary report or held until it arrives.

        hordelib releases the text encoder just before the child's first lease acquire of the job, and the child
        reports memory there (``clearance_wait_entry``). A grant can reach the child before that, while the
        lane's report still includes encoder bytes that the diffusion weights will replace. Netted against that
        report the window's charge is under-booked, and the encoder's growth past it consumes the charge.

        With the boundary report in, the grant books against it. Without it, the booking is the encode charge
        still outstanding plus the window's charge netted against the lane's lowest report since dispatch, and
        the window's charge is held whole until :meth:`_rebook_granted_jobs_at_encode_boundary` books against
        the report on arrival. A disaggregated sampler encoded on another lane, and a job whose need cannot be
        priced, book against the lane's current report. Returns the booking change for the decision
        record, or None for a job without an id.
        """
        if job.id_ is None:
            return None
        job_id = str(job.id_)
        device_index = process_info.device_index
        before_mb = self._dispatch_booking_outstanding_mb(job_id, device_index)
        ownership = process_info.inference_ownership
        encoded_elsewhere = ownership is not None and ownership.disaggregated
        boundary = process_info.clearance_boundary_for(job_id)
        booking = plan.booking
        if booking is None or encoded_elsewhere:
            state = _EncodeBoundaryState.NOT_AWAITED
            self._pending_boundary_bookings.pop(job_id, None)
            self._upgrade_dispatch_reservation_to_full(job, process_info, remaining_mb=plan.booking_mb)
        elif boundary is not None:
            state = _EncodeBoundaryState.ARRIVED
            self._pending_boundary_bookings.pop(job_id, None)
            self._upgrade_dispatch_reservation_to_full(
                job,
                process_info,
                remaining_mb=booking.booking_mb_at(boundary.reserved_mb),
                reserved_at_admit_mb=boundary.reserved_mb,
            )
        else:
            state = _EncodeBoundaryState.PENDING
            self._hold_booking_until_encode_boundary(job, process_info, booking)
        after_mb = self._dispatch_booking_outstanding_mb(job_id, device_index)
        self._log_clearance_booking(job_id, process_info.process_id, before_mb, after_mb, moment=moment, state=state)
        return _ClearanceBookingChange(
            before_mb=before_mb,
            after_mb=after_mb,
            boundary_arrived=boundary is not None,
        )

    def _hold_booking_until_encode_boundary(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        booking: ClearanceBooking,
    ) -> None:
        """Keep the window's charge as the booking floor for a grant issued during encoding.

        Use the lane's lowest reported reservation since dispatch to credit the job's resident weights.
        This reading excludes encoder memory and prevents a second charge for the same weights.
        Add the outstanding encode charge, which decreases as the reservation grows. The floor does not
        decrease when encoder memory exceeds that charge or when the child releases the encoder.
        A second grant for the job before the boundary (a sample grant after a stage grant) replaces the
        first grant's charge and keeps the same pre-encode report. If the job lacks a dispatch booking,
        reserve the full grant.

        While an unload is pending, the lowest reservation reported since dispatch still includes memory due
        to be freed. Charge the full grant until the child reports the encode boundary using a sample taken
        after the unload.
        """
        assert job.id_ is not None
        job_id = str(job.id_)
        outstanding_mb = self._dispatch_booking_outstanding_mb(job_id, process_info.device_index)
        previous = self._pending_boundary_bookings.get(job_id)
        if previous is not None:
            encode_outstanding_mb = max(0.0, outstanding_mb - previous.floor_mb)
            pre_encode_reserved_mb = previous.pre_encode_reserved_mb
        else:
            encode_outstanding_mb = outstanding_mb
            pre_encode_reserved_mb = (
                None
                if process_info.device_copy_departing
                else self._reserve_ledger.planned_growth_baseline_mb(DISPATCH_ADMISSION_FLOW, job_id)
            )
        floor_mb = booking.booking_mb_at(pre_encode_reserved_mb)
        self._book_dispatch_reservation(
            job,
            process_info,
            charge_mb=encode_outstanding_mb + floor_mb,
            floor_mb=floor_mb,
        )
        self._pending_boundary_bookings[job_id] = _PendingBoundaryBooking(
            process_id=process_info.process_id,
            process_launch_identifier=process_info.process_launch_identifier,
            booking=booking,
            pre_encode_reserved_mb=pre_encode_reserved_mb,
            floor_mb=floor_mb,
        )

    def _rebook_granted_jobs_at_encode_boundary(self, device_index: int) -> None:
        """Re-book each job on ``device_index`` granted before the encode boundary, once the report arrives.

        The booking is the grant's, netted against the boundary report and decaying by growth past it, so weights
        uploaded by the child after the report count as landed. A pending booking whose lane was replaced, or whose
        lane does not own the job, is dropped without a booking. The ledger drops that job's entry by omission.
        """
        for job_id, pending in list(self._pending_boundary_bookings.items()):
            process_info = self._process_map.get(pending.process_id)
            if process_info is None or process_info.process_launch_identifier != pending.process_launch_identifier:
                self._pending_boundary_bookings.pop(job_id, None)
                continue
            job = process_info.current_inference_job()
            if job is None or job.id_ is None or str(job.id_) != job_id:
                self._pending_boundary_bookings.pop(job_id, None)
                continue
            if process_info.device_index != device_index:
                continue
            boundary = process_info.clearance_boundary_for(job_id)
            if boundary is None:
                continue
            self._pending_boundary_bookings.pop(job_id, None)
            before_mb = self._dispatch_booking_outstanding_mb(job_id, device_index)
            self._upgrade_dispatch_reservation_to_full(
                job,
                process_info,
                remaining_mb=pending.booking.booking_mb_at(boundary.reserved_mb),
                reserved_at_admit_mb=boundary.reserved_mb,
            )
            after_mb = self._dispatch_booking_outstanding_mb(job_id, device_index)
            self._log_clearance_booking(
                job_id,
                process_info.process_id,
                before_mb,
                after_mb,
                moment=_ClearanceBookingMoment.ENCODE_BOUNDARY,
                state=_EncodeBoundaryState.ARRIVED,
            )

    @staticmethod
    def _log_clearance_booking(
        job_id: str,
        process_id: int,
        before_mb: float,
        after_mb: float,
        *,
        moment: _ClearanceBookingMoment,
        state: _EncodeBoundaryState,
    ) -> None:
        """Log one re-booking of a cleared job's dispatch reservation, once per grant and once per boundary."""
        if state is _EncodeBoundaryState.ARRIVED:
            detail = "It is booked against the encode boundary report."
        elif state is _EncodeBoundaryState.PENDING:
            detail = "The encode boundary report has not arrived, so the grant's charge is held whole until it does."
        else:
            detail = "It is booked against the lane's current report."
        logger.debug(
            f"Clearance booking for job {job_id[:8]} on process {process_id} went from {before_mb:.0f} MB to "
            f"{after_mb:.0f} MB at the {moment}. {detail}",
        )

    def release_dispatch_reservation(self, job: ImageGenerateJobPopResponse) -> None:
        """Drop a dispatch's outstanding reservation on clean finalization (a latency tightener over omission).

        Reconcile-by-omission already releases a dispatch reservation the next cycle a job leaves the
        in-progress set, so this is not the correctness guarantee: it only shortens the window between a job
        completing and its reservation clearing, so the freed room is available to the next admission sooner.
        Idempotent and safe for a job that never reserved (no-op).
        """
        if job.id_ is None:
            return
        self._reserve_ledger.release(DISPATCH_ADMISSION_FLOW, str(job.id_))

    def _displaced_head_outstanding_mb(
        self,
        displaced_head: ImageGenerateJobPopResponse,
        *,
        device_index: int | None,
    ) -> float | None:
        """Return the head-of-queue demand (MB) a line-skipper must not consume, or None when unpriceable.

        The head a line-skip jumped is still downloading, so its weights are not yet resident: its outstanding
        demand is its full priced candidate (no resident-weight credit). Head protection uses this to hold the
        skipper when admitting it would leave the card short of the room the head needs. None (an unpriceable
        head, or a model-less one) skips the protection rather than fabricating a figure, degrading to admitting
        the skipper.

        Head protection is also released once the head has been parked past
        :data:`HEAD_PROTECTION_MAX_STARVE_SECONDS` without dispatching. Reserving room for a head is only
        worth anything if the head eventually takes it: a head whose own admission keeps declining holds the
        card empty while runnable siblings that fit are turned away, which serves nobody. The head keeps its
        queue position and first claim on the next opportunity; it simply stops blocking work in the meantime.

        It is released while every lane on the card holding the head's model is running a job
        (:meth:`_head_waits_on_its_busy_lane`): that head cannot take the room before its lane frees. The same
        holds while the post-processing gate is holding the head, which cannot take the room before the lane's
        chain finishes.

        It is released the same way while a churn governor is deferring this head's whole-card establishment
        on this card. For the length of that deferral the head is not asking for the card at all (normal
        scheduling continues around it by design), so reserving its whole-card demand against smaller ready
        work would idle the card against a claim nobody is making. Once the deferral clears, or its record
        outlives the rate limiter's window, the head's normal charge applies again.

        It does not apply on a card the head is not eligible for. Dispatch does not place the head there, so
        room held for it on that card stays empty.
        """
        if displaced_head.model is None:
            return None
        if (
            self._multi_gpu_routing_active
            and device_index is not None
            and device_index not in self._card_eligibility(displaced_head).eligible_card_indices
        ):
            return None
        if self._whole_card_ledger.governor_deferred_head(device_index, now=self._clock()) == displaced_head.model:
            self._note_head_protection_governor_deferred(displaced_head)
            return None
        if self._head_starved_seconds(displaced_head) >= HEAD_PROTECTION_MAX_STARVE_SECONDS:
            self._note_head_protection_released(displaced_head)
            return None
        if self._head_waits_on_its_busy_lane(displaced_head, device_index=device_index):
            return None
        if displaced_head.id_ is not None and str(displaced_head.id_) in self._dispatch_holds.pp_defer_holds:
            return None
        baseline = self._model_metadata.get_baseline(displaced_head.model)
        return self._measured_admission_candidate_delta_mb(
            displaced_head,
            baseline,
            process_id=None,
            disaggregated=self._is_disaggregation_class_eligible(displaced_head),
        )

    def _head_waits_on_its_busy_lane(
        self,
        head: ImageGenerateJobPopResponse,
        *,
        device_index: int | None,
    ) -> bool:
        """Whether every lane on the card holding the head's model is running a job.

        Such a head cannot use room before its lane frees, and that lane's sampler returns its own memory when
        it does. A lane mid-preload of the head's model runs no job, so it keeps the protection: the head
        dispatches the moment the preload lands. A head with no lane on the card keeps it too, since on a
        multi-card host a copy may be funded there. ``device_index`` None is the worker-wide key.
        """
        if head.model is None:
            return False
        lanes = self._process_map.get_processes_by_horde_model_name(
            head.model,
            allowed_cards=None if device_index is None else {device_index},
        )
        return bool(lanes) and all(
            not lane.can_accept_job() and lane.current_inference_job() is not None for lane in lanes
        )

    def _note_head_protection_governor_deferred(self, head: ImageGenerateJobPopResponse) -> None:
        """Disclose that a head whose whole-card ask is governor-deferred has stopped reserving card room."""
        if head.id_ is None:
            return
        if self._decision_sink is not None:
            self._decision_sink(
                decision_kind=DecisionKind.INFERENCE_DISPATCH,
                subject=str(head.id_),
                verdict=DecisionVerdict.NO_OP,
                reason="head protection released: the head's whole-card establishment is governor-deferred",
                inputs={"model": str(head.model)},
            )
        suppressed = self._diagnostics.suppressed_count(
            "head_protection_governor_deferred",
            (str(head.id_),),
        )
        if suppressed is None:
            return
        logger.opt(colors=True).warning(
            "<fg #ff8c69>Head {} ({}) is not asking for this card while a governor defers its whole-card "
            "residency, so it no longer reserves card room from the jobs behind it; a fitting sibling may "
            f"dispatch. The head keeps its queue position.{suppressed_suffix(suppressed)}</>",
            str(head.id_)[:8],
            head.model,
        )

    def _note_head_protection_released(self, head: ImageGenerateJobPopResponse) -> None:
        """Disclose that a starved head has stopped reserving room from the jobs behind it."""
        if head.id_ is None:
            return
        starved_seconds = self._head_starved_seconds(head)
        if self._decision_sink is not None:
            self._decision_sink(
                decision_kind=DecisionKind.INFERENCE_DISPATCH,
                subject=str(head.id_),
                verdict=DecisionVerdict.NO_OP,
                reason="head protection released: the head has not dispatched within its protection window",
                inputs={
                    "model": str(head.model),
                    "starved_seconds": round(starved_seconds, 1),
                },
            )
        suppressed = self._diagnostics.suppressed_count(
            "head_protection_released",
            (str(head.id_),),
        )
        if suppressed is None:
            return
        logger.opt(colors=True).warning(
            "<fg #ff8c69>Head {} ({}) has been parked {:.0f}s without dispatching, so it no longer reserves "
            "card room from the jobs behind it; a fitting sibling may dispatch. The head keeps its queue "
            f"position.{suppressed_suffix(suppressed)}</>",
            str(head.id_)[:8],
            head.model,
            starved_seconds,
        )

    def _target_slot_is_spared(
        self,
        process_info: HordeProcessInfo,
        *,
        make_room_for_model: str | None,
    ) -> bool:
        """Return whether the slot a load is aimed at must be spared from the reclaim being performed for it.

        Reclaim aimed at seating a model on a slot spares that slot: whatever it holds is about to be written
        anyway, so evicting it buys nothing and costs a reload. That reasoning covers the slot's own copy of
        the model being seated (its residency is credit against the load, not memory to reclaim) and a slot
        that is already mid-load, whose weights are arriving rather than idle. It does not cover a *different*
        model sitting idle on the slot: those weights are the ordinary cost of a model swap, and on a worker
        whose card has one inference lane they are the only memory a starved head can be given.

        ``make_room_for_model`` None means the caller named no model to seat (a bare pressure sweep, where the
        slot is passed purely as a process to protect), so the slot is spared outright.
        """
        if make_room_for_model is None:
            return True
        if process_info.process_type is not HordeProcessType.INFERENCE:
            return True
        # PRELOADING_MODEL / PRELOADED_MODEL / DOWNLOADING_MODEL all report busy, so a slot whose weights are
        # on their way is never mistaken for an idle resident.
        if process_info.is_process_busy():
            return True
        loaded_model = process_info.loaded_horde_model_name
        return loaded_model is None or loaded_model == make_room_for_model

    def _card_bridge_data(self, device_index: int | None) -> reGenBridgeData:
        """The effective config for ``device_index``: its per-card resolution when one exists, else the global."""
        if device_index is not None:
            card = self._card_runtimes.get(device_index)
            if card is not None:
                return card.config
        return self._runtime_config.bridge_data

    def card_admission_margin_mb(self, device_index: int | None, total_vram_mb: float | None) -> float:
        """Return the admission margin (MB) for ``device_index``: the card's override, else the platform default.

        The parent also uses it for the paging verdict, as the free dedicated memory at or under which a card is short.
        """
        override = self._card_bridge_data(device_index).vram_admission_noise_mb
        return admission_margin_mb(
            total_vram_mb,
            override_mb=None if override is None else float(override),
            platform=self._platform,
        )

    def _probe_after_seconds(self, device_index: int | None) -> float:
        """How long the head must have starved before the measured-load probe may fire on ``device_index``."""
        return float(self._card_bridge_data(device_index).measured_load_probe_seconds)

    def _starved_head_lane_reclaim_permitted(self, device_index: int | None) -> bool:
        """Whether policy lets a starved head stop an idle service lane once cheaper reclaim is exhausted.

        The operator's out for the lane rungs. Read by the device-state builder (which decides per lane whether a
        pause is offerable now) and by the forecast's unpausable tenancy (a lane policy withholds is tenancy no
        teardown returns).
        """
        return bool(self._card_bridge_data(device_index).starved_head_lane_reclaim)

    def _starved_head_utilities_pause_permitted(self, device_index: int | None) -> bool:
        """Whether the image-utilities lane is among the lanes a starved head may stop on ``device_index``."""
        return bool(self._card_bridge_data(device_index).starved_head_utilities_pause)

    def release_cache(self, process_id: int) -> bool:
        """Return an idle lane's cached allocator reservation to the device (:class:`VramActuator`).

        The arbiter's release and the ladder's are one actuation, so this declines what
        :meth:`release_idle_cache` declines.
        """
        return self.release_idle_cache(process_id)

    def evict_idle_model(
        self,
        device_index: int | None,
        *,
        for_head_of_queue: bool,
        head: HeadReclaimContext | None = None,
    ) -> bool:
        """Evict an idle resident model on the card to reclaim its weights (:class:`VramActuator`).

        The head being admitted keeps its own model's weights wherever they sit, including on its own target
        slot, and no live in-progress model is ever touched. A *different* model idle on that target slot is
        evictable: seating the head there is a model swap, and it is the only reclaim a single-lane card has.
        """
        anchor = (
            self._process_map.get(head.target_process_id)
            if head is not None
            else self._pressure_reclaim_anchor(device_index=device_index)
        )
        if anchor is None:
            return False
        return self.unload_models_from_vram(
            anchor,
            under_pressure=True,
            for_head_of_queue=for_head_of_queue,
            device_index=device_index,
            make_room_for_model=head.model if head is not None else None,
        )

    def reduce_live_contexts(self, device_index: int | None, *, head: HeadReclaimContext | None = None) -> bool:
        """Reduce the live inference-context count for the current head (:class:`VramActuator`).

        Stops the card's idle inference contexts down to the depth the rejected peak sized and evicts the idle
        residents on the other processes, so the VRAM a live process retains for its context returns to the
        card. That is the whole of it: this is a reclaim actuation, not a policy grant. Reserving the worker
        for the head, stamping a residency lease and its cooldown, moving safety off the GPU, pausing the
        service lanes and opening the establish grace window are commitments of a *whole-card residency*, and
        they belong to the grant that asks for one (:meth:`_establish_whole_card_residency`), which may itself
        request a reduction through this same surface. Taking them here would impose them on an operator who
        declined that policy, since emergency reclaim is not gated on a steady-state preference.

        The reduction is booked with the reclaim ladder as a restore obligation, so the pool it shrank is
        grown back when the card recovers (:meth:`restore_live_contexts`) rather than leaving the worker at
        emergency depth for the rest of the session.

        A no-op without a head context, when the target could not be sized, when the command is stale and the
        live pool is already at or below its target, or while another reduction on this card is still inside
        :data:`_CONTEXT_REDUCTION_MIN_INTERVAL_SECONDS`.
        """
        if head is None:
            return False
        holder = self._process_map.get(head.target_process_id)
        if holder is None:
            return False
        target = head.max_resident
        live_processes = self._process_map.num_loaded_inference_processes(device_index=device_index)
        if target is None or target >= live_processes:
            return False
        # A head re-asks every cycle, so without a floor on the rate one rejected peak can buy a reduction per
        # cycle: each costs a cold start, and the pool it shrinks is regrown between them.
        last_reduction = self._context_reduction_at.get(device_index)
        if last_reduction is not None and (self._clock() - last_reduction) < _CONTEXT_REDUCTION_MIN_INTERVAL_SECONDS:
            return False
        # The head's own holder is the process the reduction is making room for, so it is named here to spare
        # it and to drop the "spare any process whose model is queued" protection, which would otherwise let a
        # sibling holding a model queued *behind* the head pin the count above the target and free nothing.
        after = self._process_lifecycle.scale_inference_processes(
            target,
            device_index=device_index,
            protected_model=head.model,
        )
        self.unload_models_from_vram(
            holder,
            under_pressure=True,
            for_head_of_queue=True,
            device_index=device_index,
        )
        if self._reclaim_ladder is not None:
            self._reclaim_ladder.record_context_reduction(device_index, beneficiary=head.beneficiary)
        # Stamped only once the reduction has actually been taken, so a bail-out added above can never charge
        # the rate limit for a reduction that did not happen.
        self._context_reduction_at[device_index] = self._clock()
        self._record_churn("context_reduction")
        logger.info(
            f"Reclaiming live inference contexts for {head.model} "
            f"(inference processes {live_processes} -> {after} of {self._max_inference_processes}, target "
            f"{target}); the pool is grown back once the card recovers.",
        )
        return True

    def restore_live_contexts(self, device_index: int | None) -> bool:
        """Regrow a card's inference pool after a reclaim reduction (reclaim-ladder actuator).

        The unwind of :meth:`reduce_live_contexts`, driven by the reclaim ladder once the governor calls the
        card HEALTHY. Stands down while a rung-2 whole-card residency is held: the residency's own restore
        (:meth:`_restore_siblings_after_whole_card`) owns the regrowth then, and growing the pool underneath a
        held residency would re-add the very contexts it cleared. A rung-1 run cleared none, so it does not
        stand the restore down. Reports no-op when the pool is already at its configured size.
        """
        if self._whole_card_ledger.teardown_held():
            return False
        ceiling = self._residency_restore_ceiling(device_index)
        current = self._process_map.num_loaded_inference_processes(device_index=device_index)
        if current >= ceiling:
            return False
        after = self._process_lifecycle.scale_inference_processes(ceiling, device_index=device_index)
        self._reconcile_worker_shed_to_pool()
        self._record_churn("context_restore")
        logger.info(
            f"Card recovered; restoring the inference contexts reclaimed under pressure "
            f"({current} -> {after} of {ceiling}).",
        )
        return True

    def cycle_safety_off_gpu(self, device_index: int | None) -> bool:
        """Cycle the safety model off the GPU to reclaim its context (:class:`VramActuator`)."""
        return self.safety_off_gpu(device_index)

    def _safety_weights_demotable(self, device_index: int | None) -> bool:
        """Whether safety's resident weights can be demoted to host RAM in place right now.

        Gated on ``safety_on_gpu`` alone among the operator settings, on a live on-GPU safety process that is
        not mid-rebuild, and on an empty safety backlog (queued checks would only re-stage them).
        ``whole_card_residency_safety_off_gpu`` governs only whether the process may leave the card for a
        residency, and this rung keeps the process on the card. A fixed residency
        (:meth:`_safety_residency_fixed`) withholds it as it withholds the process-level one: the card owes
        safety its whole footprint for the session, so the weights are part of what it owes.
        """
        if (
            not self._safety_on_gpu_permitted
            or self._safety_residency_fixed_on(device_index)
            or self._safety_placement.weights_demoted
            or self._process_lifecycle.is_safety_gpu_paused
            or self._process_lifecycle.safety_placement_transition_pending is True
            or self._job_tracker.safety_backlog_depth > 0
        ):
            return False
        return self._process_map.num_safety_processes(device_index=device_index) > 0

    def _safety_weights_reclaimable(self, device_index: int | None) -> bool:
        """Whether a reclaim ladder may take safety's weights off the card for a request that does not fit.

        Narrower than :meth:`_safety_weights_demotable`. The room a demotion returns is handed to the
        request that asked for it, and the next evaluation needs it back to stage the weights, so a ladder
        that demotes on every refusal trades the card away under safety with nothing holding the way back.
        The ladders therefore take the weights only where the operator lets safety leave the card for a
        residency (``whole_card_residency_safety_off_gpu``), the permission the process-level rung reads.
        Sustained pressure still demotes them through the placement reconciler, which waits out a dwell
        first and reads :meth:`_safety_weights_demotable` directly.
        """
        return bool(
            self._runtime_config.bridge_data.whole_card_residency_safety_off_gpu,
        ) and self._safety_weights_demotable(device_index)

    def demote_safety_weights(self, device_index: int | None) -> bool:
        """Ask the safety process to hold its weights in host RAM between evaluations (reclaim actuator).

        The cheap rung below :meth:`safety_off_gpu`: the process and its CUDA context stay up, so there is no
        rebuild, no cooldown and no placement transition to reconcile. The placement reconciler promotes the
        weights back once the card demonstrably has room for them.
        """
        if not self._safety_weights_demotable(device_index):
            return False
        safety_process = self._process_map.get_safety_process()
        if safety_process is None:
            return False
        delivered = safety_process.safe_send_message(
            HordeControlMessage(control_flag=HordeControlFlag.DEMOTE_SAFETY_WEIGHTS),
        )
        if delivered:
            self._safety_placement.weights_demoted = True
            logger.info(
                "Reclaim: demoting the safety process's weights to host RAM in place (its context stays on the "
                "card); they are promoted back once the card has room.",
            )
        return delivered

    def build_reclaim_ladder_candidates(
        self,
        device_index: int | None,
        *,
        protected_models: frozenset[str] = frozenset(),
    ) -> LadderCandidates:
        """Assemble the idle-filtered inputs the verified reclaim ladder orders into rungs for a card.

        Every actively-sampling process is excluded, so a busy tenant can never become a rung. Idle inference
        processes still holding a model (and not serving in-progress or caller-protected demand) are unload
        candidates, ranked by recency via their last model-state report. ``protected_models`` lets SOS protect
        the exact resident capacity a wedged queue is waiting to dispatch without weakening ordinary
        device-pressure reclaim, which may evict queued lookahead to make room for the head. The
        reclaimable-cache targets reuse the arbiter's release-cache selection (idle processes whose reservation
        exceeds allocation by the release threshold, holding no model). Lane and safety candidates are included
        only while their context is on the GPU, in the fixed pause order the ladder escalates through.
        Promised-free figures are the tenants' measured reservations where known; lane pauses additionally
        charge each stopped process's CUDA-context constant, since stopping the process is what returns that
        VRAM. Verification compares realized frees against these expectations.
        """
        now_monotonic = time.monotonic()
        now_wall = time.time()
        idle_residents = self._idle_reclaim_residents(device_index, protected_models=protected_models)

        idle_cache_ids, _busy = self._gpu_process_activity_ids(device_index)
        cache_targets: list[CacheReleaseTarget] = []
        for process_id in idle_cache_ids:
            process_info = self._process_map.get(process_id)
            if process_info is None or process_info.process_reserved_mb is None:
                continue
            reclaimable_mb = float(process_info.process_reserved_mb) - float(process_info.process_allocated_mb or 0)
            cache_targets.append(
                CacheReleaseTarget(
                    process_id=process_id,
                    tenant_label=f"{process_info.process_type.name.lower()}#{process_id}",
                    materialized_monotonic=process_info.reclaim_recency_key(now_monotonic, now_wall),
                    reclaimable_mb=reclaimable_mb,
                ),
            )

        lanes = self._reclaim_lane_candidates(device_index)
        safety = self._reclaim_safety_candidate(device_index)
        return LadderCandidates(
            device_index=device_index,
            idle_residents=tuple(idle_residents),
            cache_targets=tuple(cache_targets),
            lanes=lanes,
            safety_weights=self._reclaim_safety_weights_candidate(device_index),
            safety=safety,
        )

    def _idle_reclaim_residents(
        self,
        device_index: int | None,
        *,
        protected_models: frozenset[str],
    ) -> list[IdleResidentModel]:
        """Return the idle inference residents on the card an unload could take, ranked by their recency key.

        The reclaim ladder and the post-processing chain's single-step eviction share this exclusion rule. A slot
        is skipped when it is busy, holds no model, holds its model only in system RAM, has an unload outstanding,
        owns a dispatched job, or holds a model a job in progress or a name in ``protected_models`` needs. Only
        inference slots are considered, so a lane's models are never chosen.

        A slot keeps ``loaded_horde_model_name`` after its copy moves back to system RAM, and unloading that copy
        does not free anything on the card. Offering it would promise the model's footprint for a release an
        unload cannot realize. On-card residency is read from
        :meth:`~horde_worker_regen.process_management.models.horde_model_map.HordeModelMap.weights_resident_on_process`,
        the same check admission and the resident-footprint observer use.
        """
        now_monotonic = time.monotonic()
        now_wall = time.time()
        in_progress_models = {job.model for job in self._job_tracker.jobs_in_progress}
        idle_residents: list[IdleResidentModel] = []
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.is_process_busy() or process_info.loaded_horde_model_name is None:
                continue
            if not self._horde_model_map.weights_resident_on_process(
                process_info.loaded_horde_model_name,
                process_info,
            ):
                continue
            if process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                # An unload is already outstanding on this slot, so :meth:`unload_idle_model` would refuse it
                # and the rung would be a same-tick no-op the engine advances straight past. Leaving such a slot
                # in the ladder spends the cheap resident rungs on nothing and opens every later episode
                # directly onto the lane and safety rungs.
                continue
            if process_info.current_inference_job() is not None:
                # :meth:`unload_idle_model` refuses a slot that owns a dispatched job, for the same reason.
                continue
            if (
                process_info.loaded_horde_model_name in in_progress_models
                or process_info.loaded_horde_model_name in protected_models
            ):
                continue
            footprint_mb = (
                float(process_info.process_reserved_mb)
                if process_info.process_reserved_mb
                else self._idle_resident_footprint_mb(process_info, process_info.loaded_horde_model_name)
            )
            idle_residents.append(
                IdleResidentModel(
                    process_id=process_info.process_id,
                    tenant_label=process_info.loaded_horde_model_name,
                    materialized_monotonic=process_info.reclaim_recency_key(now_monotonic, now_wall),
                    footprint_mb=footprint_mb,
                ),
            )
        return idle_residents

    def _reclaim_safety_weights_candidate(self, device_index: int | None) -> LaneReclaimCandidate | None:
        """Build the in-place safety weight demotion rung, promised at safety's measured reservation."""
        if not self._safety_weights_reclaimable(device_index):
            return None
        reserved_mb = self._process_map.reserved_mb_for_type(HordeProcessType.SAFETY, device_index)
        promised_mb = (
            reserved_mb
            if reserved_mb > 0
            else max(0.0, self._safety_footprint_mb() - self.resolved_context_constant_mb())
        )
        if promised_mb <= 0:
            return None
        return LaneReclaimCandidate(
            kind=ReclaimRungKind.DEMOTE_SAFETY_WEIGHTS,
            tenant_label="safety weights",
            promised_mb=promised_mb,
        )

    def _idle_resident_footprint_mb(self, process_info: HordeProcessInfo, model_name: str) -> float:
        """What a slot holding ``model_name`` costs the card, for a slot whose reservation is unreported.

        The ladder grades a rung against what it promised and scales its verification budget by that promise, so
        an idle resident priced at zero is graded on the base allowance alone and its release is escalated past
        while it is still arriving. A model's resident cost is knowable independently of whether the slot's
        allocator reservation has been reported and independently of whether the slot is retention-tracked: the
        measured per-checkpoint watermark where one exists, otherwise the same static resident-footprint
        estimate :meth:`_retained_resident_footprint_mb` charges a tracked resident at.

        Returns zero only for a genuinely unknown footprint (no watermark, no job to key the estimate on, or no
        baseline), which leaves the unverifiable-rung path to grade it on an honest absence of evidence.
        """
        baseline = self._model_metadata.get_baseline(model_name)
        learned_mb = self._learned_resident_footprint_mb(model_name, baseline, device_index=process_info.device_index)
        if learned_mb is not None:
            return learned_mb
        job = process_info.last_job_referenced
        if job is None:
            return 0.0
        return predict_job_footprint_mb(job, baseline) or 0.0

    def _post_processing_lane_has_committed_work(self) -> bool:
        """Return true if the shared post-processing lane has queued or active work.

        Image post-processing lives in JobTracker. Graph-backed alchemy shares the same child process but
        owns its queue in AlchemyCoordinator, so the manager wires that count in through a provider.
        """
        if self._job_tracker.post_processing_backlog_depth > 0:
            return True
        try:
            return self._post_processing_lane_commitments_provider() > 0
        except Exception:
            logger.exception("Failed to read post-processing lane commitments; preserving the lane this cycle")
            return True

    def _has_idle_post_process_process_for_reclaim(self, device_index: int | None) -> bool:
        """Return true when a post-processing process is live, idle, and on the requested card."""
        return self._has_idle_service_lane_for_reclaim(HordeProcessType.POST_PROCESS, device_index)

    def _has_idle_service_lane_for_reclaim(
        self,
        process_type: HordeProcessType,
        device_index: int | None,
    ) -> bool:
        """Return whether a live service lane of ``process_type`` is idle on the requested card.

        Lane teardown returns a real CUDA context but is more disruptive than releasing cache or weights, so
        both candidate-specific PP reclaim and the verified saturation ladder use this same last-moment liveness
        check. A lane that is encoding, decoding, or post-processing is never offered as a reclaim target.
        """
        for process_info in self._process_map.values():
            if process_info.process_type != process_type:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.can_accept_job():
                return True
        return False

    def _reclaim_lane_candidates(self, device_index: int | None) -> tuple[LaneReclaimCandidate, ...]:
        """Build the lane-pause rungs in fixed escalation order for lanes currently on the GPU."""
        lifecycle = self._process_lifecycle
        bridge_data = self._runtime_config.bridge_data
        lanes: list[LaneReclaimCandidate] = []
        if (
            bridge_data.allow_post_processing
            and bridge_data.post_processing_lane_enabled
            and not lifecycle.is_post_process_gpu_paused
            and not self._post_processing_lane_has_committed_work()
            and self._has_idle_post_process_process_for_reclaim(device_index)
        ):
            lanes.append(
                LaneReclaimCandidate(
                    kind=ReclaimRungKind.PAUSE_PP_LANE,
                    tenant_label="post-processing lane",
                    promised_mb=self._lane_promised_free_mb(HordeProcessType.POST_PROCESS, device_index),
                ),
            )
        if (
            lifecycle.vae_lane_enabled()
            and not lifecycle.is_vae_lane_gpu_paused
            and self._process_map.num_vae_lane_processes(device_index=device_index) > 0
            and self._has_idle_service_lane_for_reclaim(HordeProcessType.VAE_LANE, device_index)
        ):
            lanes.append(
                LaneReclaimCandidate(
                    kind=ReclaimRungKind.PAUSE_VAE_LANE,
                    tenant_label="VAE lane",
                    promised_mb=self._lane_promised_free_mb(HordeProcessType.VAE_LANE, device_index),
                ),
            )
        if (
            lifecycle.component_lane_enabled()
            and not lifecycle.is_component_gpu_paused
            and self._process_map.num_component_processes(device_index=device_index) > 0
            and self._has_idle_service_lane_for_reclaim(HordeProcessType.COMPONENT, device_index)
        ):
            lanes.append(
                LaneReclaimCandidate(
                    kind=ReclaimRungKind.PAUSE_COMPONENT_LANE,
                    tenant_label="component lane",
                    promised_mb=self._lane_promised_free_mb(HordeProcessType.COMPONENT, device_index),
                ),
            )
        return tuple(lanes)

    def _reclaim_safety_candidate(self, device_index: int | None) -> LaneReclaimCandidate | None:
        """Build the safety-off-GPU rung when the operator allows safety to leave the GPU.

        None while safety's residency is fixed (:meth:`_safety_residency_fixed`): a rung the actuator will
        refuse promises room the ladder then spends a verification window failing to find.
        """
        if (
            not self._safety_on_gpu_permitted
            or self._safety_residency_fixed_on(device_index)
            or not self._runtime_config.bridge_data.whole_card_residency_safety_off_gpu
            or self._process_lifecycle.is_safety_gpu_paused
            or self._process_lifecycle.safety_placement_transition_pending is True
        ):
            return None
        reserved_mb = self._process_map.reserved_mb_for_type(HordeProcessType.SAFETY, device_index)
        return LaneReclaimCandidate(
            kind=ReclaimRungKind.SAFETY_OFF_GPU,
            tenant_label="safety",
            promised_mb=reserved_mb if reserved_mb > 0 else self._safety_footprint_mb(),
        )

    def _lane_promised_free_mb(self, process_type: HordeProcessType, device_index: int | None) -> float:
        """Price a lane pause's promised free as each live process's context charge plus its reservation.

        A lane pause stops the lane's process off the GPU, so the give-back is the process's full device
        footprint (``context_constant + process_reserved_mb``), not the allocator reservation alone: an idle
        lane whose allocator is empty still returns its CUDA context. Priced with the same resolved context
        constant the committed-VRAM ledger charges, so a lane rung never promises zero while a real context
        give-back stands behind it; where the driver has already demoted the context, the shortfall surfaces
        through the ladder's promised-vs-realized verification instead of a silent zero promise.
        """
        context_constant_mb = self.resolved_context_constant_mb()
        total_mb = 0.0
        for process_info in self._process_map.values():
            if process_info.process_type != process_type:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            total_mb += context_constant_mb + float(process_info.process_reserved_mb or 0)
        return total_mb

    def unload_idle_model(self, process_id: int, device_index: int | None = None) -> bool:
        """Unload one idle process's resident model from VRAM to RAM (reclaim-ladder actuator).

        Targets a single named process rather than sweeping the card, so the verified ladder controls exactly
        which resident it gives back and in what order. Never touches an actively-sampling process or one that
        owns a dispatched job, and treats
        a process already unloading (or without a resident model) as a no-op so the engine does not open a
        verification window on a rung that frees nothing.
        """
        process_info = self._process_map.get(process_id)
        if process_info is None:
            return False
        if process_info.is_process_busy() and not self._slot_is_reclaimable_while_busy(process_info):
            return False
        if process_info.current_inference_job() is not None:
            return False
        if process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
            return False
        model_name = process_info.loaded_horde_model_name
        if model_name is None and not process_info.held_components:
            return False
        # A lane holding component-cache entries but no tracked checkpoint is still holding the card, and it
        # is precisely the tenancy no job boundary returns. Refusing it here made this rung a no-op against
        # the one holder a starved head cannot outwait, so the whole-slot unload is issued instead: the child
        # frees what it holds, named model or not.
        message: HordeControlMessage = (
            HordeControlMessage(control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM)
            if model_name is None
            else HordeControlModelMessage(
                control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM,
                horde_model_name=model_name,
            )
        )
        if not process_info.safe_send_message(message):
            return False
        process_info.note_vram_unload_sent()
        process_info.clear_job_references()
        self._retention.note_evicted_unused(process_info)
        process_info.clear_retained_resident()
        process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        self._record_churn("vram_eviction")
        logger.info(
            f"Reclaim ladder: unloading {model_name or 'the held component tenancy'} from VRAM on idle "
            f"process {process_id}",
        )
        return True

    def _slot_is_reclaimable_while_busy(self, process_info: HordeProcessInfo) -> bool:
        """Whether a slot the busy predicate covers may still have its residency reclaimed.

        The one case: a slot parked on a completed preload whose dispatch never came. It stays busy so no
        dispatch races it, and past the retention staleness horizon (the same falsified-prediction horizon a
        retained copy is judged on: a preload and a retention both assert an imminent same-slot job) its
        weights are the ladder's to take back.
        """
        return process_info.is_parked_preload(
            now=self._clock(),
            dwell_seconds=retention.RETENTION_STALE_HOLD_SECONDS,
        )

    def reclaim_coldest_idle_resident(self, *, device_index: int | None = None) -> str | None:
        """Unload the coldest idle resident model's VRAM to make room for another tenant; return its name.

        Unloads the :meth:`_coldest_idle_resident` selection's weights to RAM (the RAM copy is retained, so a
        later job re-stages it cheaply). Returns the unloaded model's name, or None when there is no such
        resident or the unload could not be sent. The safety process's return to the GPU frees its room here.

        ``device_index`` scopes the search to one card on a multi-GPU host; None considers every card.
        """
        candidate = self._coldest_idle_resident(device_index)
        if candidate is None:
            return None
        if not self.unload_idle_model(candidate.process_id, device_index=device_index):
            return None
        return candidate.model_name

    def has_evictable_idle_resident(self, device_index: int | None) -> bool:
        """Return whether :meth:`evict_coldest_idle_model` has a resident to unload on the card right now."""
        candidate = self._coldest_idle_resident(
            device_index,
            protected_models=self._models_protected_from_chain_reclaim(),
        )
        return candidate is not None

    def evict_coldest_idle_model(self, device_index: int | None, *, shortfall_mb: float | None = None) -> bool:
        """Unload one idle inference resident on the card for a post-processing chain (:class:`VramActuator`).

        The arbiter issues this eviction only for a chain, so it applies the chain's protection rule
        (:meth:`_models_protected_from_chain_reclaim`) and covers ``shortfall_mb`` in one unload when a single
        resident can.
        """
        candidate = self._coldest_idle_resident(
            device_index,
            protected_models=self._models_protected_from_chain_reclaim(),
            shortfall_mb=shortfall_mb,
        )
        if candidate is None:
            return False
        return self.unload_idle_model(candidate.process_id, device_index=device_index)

    def _models_protected_from_chain_reclaim(self) -> frozenset[str]:
        """Return the models with idle copies spared by a post-processing chain's reclaim.

        A queued job names each of these models.

        A model is left out while the dispatch pass's post-processing co-residency gate holds a job that names it.
        The protection spares a reload, but that job cannot start until the chain runs and the chain cannot run
        until a copy leaves the card, so keeping the copy wedges both. The held job does not have to be the queue
        head, because a job ahead of it that waits on something else still leaves the two holds standing.
        One held job is enough to leave its model out. Even a smaller follower must not keep the chain
        waiting for the same weights. The candidate search is limited to the chain's card.
        """
        held_job_ids = self._dispatch_holds.pp_defer_holds
        pending = [job for job in self._job_tracker.jobs_pending_inference if job.model is not None]
        held_models = {job.model for job in pending if job.id_ is not None and str(job.id_) in held_job_ids}
        return frozenset(job.model for job in pending if job.model is not None and job.model not in held_models)

    def _head_held_for_post_processing_drain(self) -> bool:
        """Whether the dispatch pass's post-processing co-residency gate is holding the undispatched head."""
        head = self._job_tracker.undispatched_head()
        return head is not None and head.id_ is not None and str(head.id_) in self._dispatch_holds.pp_defer_holds

    def _coldest_idle_resident(
        self,
        device_index: int | None,
        *,
        protected_models: frozenset[str] | None = None,
        shortfall_mb: float | None = None,
    ) -> IdleResidentCandidate | None:
        """Return the least-recently-demanded idle inference resident no queued or running job needs, if any.

        Candidates come from :meth:`_idle_reclaim_residents`, the reclaim ladder's exclusion rule. Without
        ``protected_models``, every model named by a pending job is protected, since unloading one of those would
        only force an immediate reload. A caller with a narrower rule passes its own set. With ``shortfall_mb``,
        the smallest resident that covers it alone goes ahead of the coldest. ``device_index`` scopes the search
        to one card, and None considers every card.
        """
        if protected_models is None:
            protected_models = frozenset(
                job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None
            )
        residents = self._idle_reclaim_residents(device_index, protected_models=protected_models)
        chosen = smallest_covering_resident(residents, shortfall_mb) or min(
            residents,
            key=lambda resident: resident.materialized_monotonic,
            default=None,
        )
        if chosen is None:
            return None
        return IdleResidentCandidate(process_id=chosen.process_id, model_name=chosen.tenant_label)

    def release_idle_cache(self, process_id: int) -> bool:
        """Release an idle process's reclaimable allocator cache back to the card (reclaim-ladder actuator).

        Declines a lane that owns a dispatched job, as :meth:`unload_idle_model` does. The lane is committed to
        that job until its first step, and the release would queue ahead of its start.
        """
        process_info = self._process_map.get(process_id)
        if process_info is not None and process_info.current_inference_job() is not None:
            return False
        return self.release_allocator_cache(process_id)

    def pause_post_process_lane(self, device_index: int | None) -> bool:
        """Pause the post-processing lane off the GPU to reclaim its context (reclaim-ladder actuator)."""
        return self._note_lane_cycle(
            self._process_lifecycle.pause_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER)
        )

    def _vae_lane_pause_deferred_for_decode(self, *, requester: VaeLanePauseRequester) -> bool:
        """Whether a VAE-lane pause must be withheld because disaggregated work still needs the lane.

        Pausing the lane out from under a queued or in-flight decode strands a job whose sampling already
        finished: it reroutes monolithic and discards that sampling, to free room for a dispatch the decode
        itself clears within seconds. Every path that stops this lane asks here first (the reclaim ladder's
        actuator, which both the governor's saturation rung and a post-processing borrow route through, and the
        whole-card residency's establish and converge passes), so the eligibility rule is stated once and each
        caller simply treats the pause as not eligible this tick.

        ``requester`` selects how wide "still needs the lane" is. The reclaim ladder is buying VRAM relief now,
        so only a queued or in-flight decode outweighs it. A whole-card residency is pre-staging a head that
        cannot claim the card until the in-flight work drains regardless, so it also waits on a job that is
        merely sampling: pausing under one frees the lane's context seconds before the residency could use it
        and discards the sample the short decode hold cannot outlast.

        Emits one edge-latched INFO per deferral episode naming ``requester`` and the blocking count, re-armed
        once the work has drained, so a per-cycle caller cannot spam the log.

        Args:
            requester: The subsystem asking to pause the lane; names it in the log and picks the count.

        Returns:
            True when the pause must be withheld this tick.
        """
        whole_card = requester is VaeLanePauseRequester.WHOLE_CARD_RESIDENCY
        blocking = self._vae_lane_bound_job_count() if whole_card else self._vae_decode_pending_count()
        if blocking <= 0:
            self._vae_pause_deferred_for_decode = False
            return False
        if not self._vae_pause_deferred_for_decode:
            self._vae_pause_deferred_for_decode = True
            waiting_on = (
                f"{blocking} disaggregated job(s) still bound for the VAE lane"
                if whole_card
                else f"{blocking} disaggregated decode(s) are queued or in flight on it"
            )
            logger.info(
                f"{requester.value}: holding the VAE-lane pause while {waiting_on}; the lane frees itself "
                "sooner than the monolithic reroute a pause would force, which discards the finished sampling.",
            )
        return True

    def pause_vae_lane(self, device_index: int | None) -> bool:
        """Pause the VAE lane off the GPU to reclaim its context (reclaim-ladder actuator).

        Reports no-op (does not pause) while a disaggregated decode still needs the lane
        (:meth:`_vae_lane_pause_deferred_for_decode`). Both reclaim paths that stop this lane (the governor's
        saturation rung and a post-processing borrow) route through here, so a no-op makes each move to its next
        relief option exactly as any rung whose target has gone away does.
        """
        if self._vae_lane_pause_deferred_for_decode(requester=VaeLanePauseRequester.RECLAIM_LADDER):
            return False
        return self._note_lane_cycle(self._process_lifecycle.pause_vae_lane_off_gpu(owner=PauseOwner.RECLAIM_LADDER))

    def pause_component_lane(self, device_index: int | None) -> bool:
        """Pause the component lane off the GPU to reclaim its context (reclaim-ladder actuator)."""
        return self._note_lane_cycle(self._process_lifecycle.pause_component_off_gpu(owner=PauseOwner.RECLAIM_LADDER))

    def _note_lane_cycle(self, paused: bool) -> bool:
        """Count a service-lane pause that acted as churn, passing the actuator's answer through.

        Only a pause that acted costs anything: the lane is stopped now and cold-starts when it is restored,
        so the pause is the countable event and its restore is the second half of the same cycle.
        """
        if paused:
            self._record_churn("lane_cycle")
        return paused

    def safety_off_gpu(self, device_index: int | None) -> bool:
        """Move the on-GPU safety context off the card to reclaim it (reclaim-ladder actuator).

        Unlike lane pauses, this files a one-shot request with the recurring safety-placement reconciler. The
        reconciler applies it immediately without advancing fit hysteresis, then consumes it only after the
        off-GPU child reaches readiness. Restoration is also reconciled there, so the ladder cannot overlap a
        residency or runtime-policy transition.

        Reports no-op while safety's residency is fixed (:meth:`_safety_residency_fixed`), so a request filed
        by a path that did not consult the candidate builder still frees nothing rather than parking a request
        the reconciler will never apply.
        """
        if (
            self._safety_placement.reclaim_pause_requested
            or self._safety_residency_fixed_on(device_index)
            or self._process_lifecycle.is_safety_gpu_paused
            or self._process_lifecycle.safety_placement_transition_pending is True
        ):
            return False
        self._safety_placement.reclaim_pause_requested = True
        self._reconcile_runtime_safety_placement(update_policy=False)
        return True

    def restore_post_process_lane(self, device_index: int | None) -> bool:
        """Restart a ladder-paused post-processing lane once the card has recovered (reclaim-ladder actuator).

        Stands down while a rung-2 whole-card residency holds the card, as :meth:`restore_live_contexts` does:
        the residency advertises its model alone, so the next job is another whole-card job on the same lane, and
        a lane context restored between two of them is reclaimed again before the next can clear. The ladder
        keeps the obligation and restores the lane once the residency has drained. A rung-1 model samples beside
        a context, so a run does not stand the restore down.

        The stand-down holds only while nothing is waiting for or on the post-processing lane. Jobs in that backlog
        are the residency's own and cannot drain without the lane, so refusing the restore would keep the residency
        from ever draining.
        """
        if self._whole_card_ledger.teardown_held() and self._job_tracker.post_processing_backlog_depth == 0:
            return False
        return self._process_lifecycle.restore_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER)

    def restore_vae_lane(self, device_index: int | None) -> bool:
        """Restart a ladder-paused VAE lane once the card has recovered (reclaim-ladder actuator)."""
        return self._process_lifecycle.restore_vae_lane_off_gpu(owner=PauseOwner.RECLAIM_LADDER)

    def restore_component_lane(self, device_index: int | None) -> bool:
        """Restart a ladder-paused component lane once the card has recovered (reclaim-ladder actuator)."""
        return self._process_lifecycle.restore_component_off_gpu(owner=PauseOwner.RECLAIM_LADDER)

    def pause_utilities_lane(self, device_index: int | None) -> bool:
        """Stop the idle image-utilities lane so its context returns to the card (reclaim actuator)."""
        return self._note_lane_cycle(self._process_lifecycle.pause_utilities_off_gpu(owner=PauseOwner.RECLAIM_LADDER))

    def restore_utilities_lane(self, device_index: int | None) -> bool:
        """Restart a ladder-paused image-utilities lane once the card has recovered (reclaim-ladder actuator).

        Stands down under a held rung-2 whole-card residency, and restores under one while post-processing
        waits, for the reasons :meth:`restore_post_process_lane` gives.
        """
        if self._whole_card_ledger.teardown_held() and self._job_tracker.post_processing_backlog_depth == 0:
            return False
        return self._process_lifecycle.restore_utilities_off_gpu(owner=PauseOwner.RECLAIM_LADDER)

    def record_calibration_event(self, rung: ReclaimRung, *, promised_mb: float, realized_mb: float) -> None:
        """Record a verified reclaim shortfall as a calibration counter (reclaim-ladder actuator).

        The freed figure is not a footprint peak and no complete footprint key is reconstructable at reclaim
        time, so the raise-only footprint store does not apply; the signal is kept as a count for calibration
        visibility that a rung's promised free over-stated what the hardware returned.
        """
        self._reclaim_calibration_events += 1

    def preload_models(self) -> bool:
        """Preload models that are likely to be used soon.

        Housekeeping first (rung-1 run grants at a first step, whole-card residency restore and convergence,
        safety placement, stale model-map expiry, clearing preloads the queue no longer needs), then one pass over
        the pending queue in placement
        order: each job's gate plan is decided over the cycle's snapshot and executed until one preloads or a
        gate stops the pass. A plan that faulted a job changes the queue the remaining decisions read, so the
        snapshot is re-taken behind it.

        Where the worker drives more than one card, a stop that names a card (:func:`stop_is_card_scoped`)
        stops only that card: the walk goes on over jobs whose load would land elsewhere, and any later job
        aimed at a stopped card is refused for the reason already recorded against it. A stop about the host
        or the queue head stops everything, and one preload per cycle is still the ceiling. A single card has
        nowhere else to continue to, so the pass exits at the first stop. An ``EXCLUSIVE_IN_PROGRESS`` refusal is
        the exception on any number of cards. The pass goes on over the held card and skips every job there except
        the card's exclusive admit (:func:`is_exclusive_beneficiary`).

        Returns:
            True if a model was preloaded, False otherwise.
        """
        self._head_admission.begin_preload_pass()
        self._grant_dominant_runs_at_first_step()
        self._restore_siblings_after_whole_card()
        self._converge_whole_card_residency()
        self._reconcile_runtime_safety_placement()
        self._expire_stale_model_map_entries()

        if self._pending_post_processing_should_hold_preload():
            return False

        pending_models = {job.model for job in self._job_tracker.jobs_pending_inference}
        for process in self._process_map.values():
            if (
                process.last_process_state == HordeProcessState.PRELOADED_MODEL
                and process.loaded_horde_model_name not in pending_models
            ):
                # Log contract: analysis/log_signatures.py (preload_cleared).
                logger.debug(
                    f"Clearing preloaded model {process.loaded_horde_model_name} "
                    f"from process {process.process_id} as it is no longer needed",
                )
                self._process_map.on_process_state_change(
                    process_id=process.process_id,
                    new_state=HordeProcessState.WAITING_FOR_JOB,
                )

        self.reconcile_head_starvation()
        snapshot = self.snapshot()
        loaded_models = loaded_or_loading_models(snapshot)
        if every_pending_model_accounted_for(snapshot, loaded_models):
            return False

        # The head is the first queued job not in progress and not awaiting auxiliary preparation. Only when
        # its model is the one that cannot be loaded may the budget gate escalate to evicting another queued
        # model; a later job whose turn has not come never displaces a resident head.
        head_job_id = preload_head(snapshot)
        head_job = snapshot.queue.payloads[head_job_id] if head_job_id is not None else None
        self._update_head_starvation_timer(head_job, snapshot)
        self._reconcile_head_priority_barrier(head_job)
        cards_yielded_to_head = self._cards_yielded_to_resident_head(head_job)
        if cards_yielded_to_head is None:
            return False

        residency_lanes = self._residency_promoted_lanes()
        stopped_cards: set[int] = cards_yielded_to_head
        cards_held_for_exclusive_admit: set[int | None] = set()
        for job_id in snapshot.queue.pending_in_placement_order:
            if job_id not in snapshot.queue.jobs:
                continue
            plan = decide_preload_gates(snapshot, job_id, head_job_id=head_job_id, loaded_models=loaded_models)
            reserved_model = (
                residency_lanes.get(plan.target_process_id) if plan.target_process_id is not None else None
            )
            if reserved_model is not None and snapshot.queue.jobs[job_id].model != reserved_model:
                # The promoted job is waiting for its slot (another lane's work, or its isolation), not for a
                # load. Loading a foreign model here would unload the very weights the promotion kept it for.
                continue
            plan_card = self._preload_plan_card(snapshot, plan)
            if plan_card in stopped_cards:
                # An earlier job already stopped this card for a reason that still stands, so this job's load
                # onto it is refused for the same reason. Deciding it again would only restate that.
                continue
            if plan_card in cards_held_for_exclusive_admit and not is_exclusive_beneficiary(
                snapshot.queue.jobs[job_id],
                plan_card,
            ):
                # The card is held for an exclusive admit. That job is the only one the pass preloads there.
                continue
            step = self._run_preload_plan(plan, snapshot)
            if step.control is PreloadPassControl.PRELOAD_SENT:
                return True
            if step.decision is AdmissionDecision.EXCLUSIVE_IN_PROGRESS:
                # A job refused for the hold can be queued ahead of the card's exclusive admit. Stopping here
                # would leave the admit without a preload and the card idle until the residency is released.
                cards_held_for_exclusive_admit.add(step.device_index)
            elif step.control is PreloadPassControl.STOP_PASS and (
                not self._multi_gpu_routing_active or step.stops_every_card
            ):
                return False
            elif step.control is PreloadPassControl.STOP_PASS and step.device_index is not None:
                stopped_cards.add(step.device_index)
            if plan.commands:
                snapshot = self.snapshot()

        return False

    def _preload_plan_card(self, snapshot: SchedulingSnapshot, plan: PreloadGatePlan) -> int | None:
        """The card a gate plan's preload would land on, or None when it named no target (or one card is driven)."""
        if plan.target_process_id is None:
            return None
        slot = snapshot.slots.get(plan.target_process_id)
        return snapshot.routing_device_index(slot) if slot is not None else None

    def _run_preload_plan(self, plan: PreloadGatePlan, snapshot: SchedulingSnapshot) -> PreloadPassStep:
        """Execute one gate plan: its commands, the once-per-episode notices, and on admit the budget step and send.

        The decision recorded is the final one: a plan the gates admit can still defer at the budget, lose its
        target to a whole-card scale-down during admission, or fail its send. The card returned is the one the
        preload was last aimed at, which is what a card-scoped stop is a statement about. When the growth hold
        declines the head's preload, the scheduler unloads the copy that a released whole-card residency left on
        that card (:meth:`_return_released_teardown_copies_for_head`).
        """
        self.executor.execute_commands(plan.commands)
        job = snapshot.queue.payloads[plan.job_id]
        decision = plan.decision
        reason = plan.reason
        process = self._process_map.get(plan.target_process_id) if plan.target_process_id is not None else None
        if plan.admits and process is not None:
            decision, process, reason = self._admit_and_send_preload(job, process, plan, snapshot)
        elif plan.admits:
            decision, reason = AdmissionDecision.NO_TARGET, "the preload target left the pool before admission"
        elif decision is AdmissionDecision.DEFER_CONCURRENCY and not self._preload_delay_notified:
            logger.opt(colors=True).info("<fg #7b7d7d>{}</>", plan.notice)
            self._preload_delay_notified = True
        elif decision is AdmissionDecision.DEFER_RAM_PRESSURE and not self._ram_pressure_notified:
            logger.opt(colors=True).warning("<fg #ff8c69>{}</>", plan.notice)
            self._ram_pressure_notified = True
        elif decision is AdmissionDecision.DEFER_VRAM_GROWTH_HOLD and plan.is_head_blocker and process is not None:
            # The hold releases when the card's measured free VRAM recovers. A copy left by a released whole-card
            # residency can be what holds the card under the soft floor, and the reclaim behind this gate does
            # not run for a preload that the gate declined.
            self._return_released_teardown_copies_for_head(job, device_index=self._routing_device_index(process))
        if plan.records_admission:
            self._record_preload_admission(decision, job=job, process=process, reason=reason)
        return PreloadPassStep(
            control=pass_control_for(decision),
            decision=decision,
            device_index=self._routing_device_index(process) if process is not None else None,
            is_head_blocker=plan.is_head_blocker,
        )

    def _admit_and_send_preload(
        self,
        job: ImageGenerateJobPopResponse,
        process: HordeProcessInfo,
        plan: PreloadGatePlan,
        snapshot: SchedulingSnapshot,
    ) -> tuple[AdmissionDecision, HordeProcessInfo | None, str]:
        """The budget step and the send behind an admitting gate plan.

        A fresh preload loads the model's weights into VRAM and system RAM, so it is admitted only when both
        cover its estimated cost plus their reserves; otherwise reclaim starts and the preload defers rather
        than over-committing. Admission is not read-only: a whole-card residency establish scales the pool
        down, and this preload's idle, empty target is exactly what that scale-down retires, so the target is
        re-selected onto a surviving lane rather than addressed after it is gone.
        """
        if snapshot.budget_active and not self._admit_preload_under_budget(
            job,
            process,
            is_head_blocker=plan.is_head_blocker,
            snapshot=snapshot,
            fit_only=plan.cold_copy,
        ):
            defer_reason = self._last_budget_defer_reason or "VRAM/RAM budget gate"
            if plan.cold_copy:
                # The head keeps its resident lane, so a copy that does not fit the card as it stands is not
                # loaded, and the pass reads the head as already resident, as it would without the copy.
                return (
                    AdmissionDecision.ALREADY_LOADED,
                    None,
                    f"model already resident and a cold copy does not fit the card as it stands ({defer_reason})",
                )
            return self._last_budget_defer_decision or AdmissionDecision.DEFER_BUDGET, process, defer_reason
        if plan.cold_copy and self._process_map.get(process.process_id) is not process:
            return (
                AdmissionDecision.ALREADY_LOADED,
                None,
                "model already resident and the cold copy's lane left the pool",
            )
        if self._process_map.get(process.process_id) is not process:
            reselected = self._select_preload_process(job, sorted(plan.disallowed_process_ids))
            if reselected is None:
                return (
                    AdmissionDecision.NO_TARGET,
                    None,
                    "the preload target was retired during admission and no other slot is free",
                )
            process = reselected
        send_snapshot = self.snapshot()
        planned_charge_mb = preload_candidate_delta_mb(send_snapshot, plan.job_id, process.process_id)
        planned_ram_mb = preload_ram_stage_mb(send_snapshot, plan.job_id, process.process_id)
        if preload_restarts_head_starvation(send_snapshot, plan.job_id, process.process_id):
            self._clear_head_starvation_timer()
        if self._send_preload(
            job,
            process,
            planned_charge_mb=planned_charge_mb,
            planned_ram_mb=planned_ram_mb,
        ):
            return AdmissionDecision.ADMIT, process, "preload sent"
        return AdmissionDecision.STOP_PASS, process, "preload send failed"

    def _pending_post_processing_should_hold_preload(self) -> bool:
        """Whether a pending post-processing chain holds every preload this cycle: the single-card answer.

        A post-processing lane is one card's tenant, and a chain waiting for it competes for that card's VRAM
        and no other's. With one card that is every preload, so the pass exits here and nothing else in it
        runs. Where the worker drives more than one card the hold belongs to the target's card and is decided
        per job in the gate ladder (:data:`AdmissionDecision.DEFER_POST_PROCESSING`), which is the same scope
        the dispatch-side hold has always used.

        The early exit is kept for the single-card path rather than routing it through the ladder because it
        suppresses more than the loads: with it, the cycle also skips the stale-preload sweep, the head
        starvation and barrier clocks and every recorded admission. Reproducing that from inside the ladder
        would change the one topology whose behaviour must stay identical.
        """
        return not self._multi_gpu_routing_active and self._pending_post_processing_reserve_mb(device_index=None) > 0

    def _post_processing_lane_card_index(self) -> int | None:
        """The card the idle post-processing lane sits on, or None when no lane is free to take a chain.

        Read from the lane the pending reserve is measured against rather than from the lifecycle's
        configured placement, so the card and the reserve can never describe different lanes.
        """
        post_process_process = self._process_map.get_first_available_post_process_process()
        return post_process_process.device_index if post_process_process is not None else None

    def _cards_yielded_to_resident_head(self, head_job: ImageGenerateJobPopResponse | None) -> set[int] | None:
        """The cards the preload pass leaves to a resident queue head, or None when the whole pass yields to it.

        A head that can already try dispatch gets the cycle before any speculative load, so the pass yields
        whole. Two holds relax that. A head held by the post-processing gate is not about to dispatch however
        ready its lane is, and the hold can last a whole chain, so every card's loads go ahead and the result is
        empty. A head held by the residency-reconciliation gate keeps its own card, where reclaim is still
        closing room for it, and the loads go ahead on every other card. The hold's card is the card of the lane
        holding the head's copy. A single card has no other card to load onto, so the pass yields whole there.
        """
        if head_job is None or not self._job_dispatchable_now(head_job):
            return set()
        if self._post_processing_hold_frees_preload(head_job):
            return set()
        if self._residency_hold_frees_preload(head_job):
            held_copy = self.resident_process_for_job(head_job)
            held_card = self._routing_device_index(held_copy) if held_copy is not None else None
            if held_card is not None:
                return {held_card}
        return None

    def _residency_hold_frees_preload(self, head_job: ImageGenerateJobPopResponse) -> bool:
        """Whether the residency-reconciliation gate is holding ``head_job``, so loads behind it need not wait."""
        return head_job.id_ is not None and str(head_job.id_) in self._dispatch_holds.hold_since

    def _post_processing_hold_frees_preload(self, head_job: ImageGenerateJobPopResponse) -> bool:
        """Whether the post-processing gate is holding ``head_job``, so loads behind it need not wait for it."""
        return head_job.id_ is not None and str(head_job.id_) in self._dispatch_holds.pp_defer_holds

    def _job_dispatchable_now(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``job`` could be dispatched this cycle: its model is resident on a free slot under the cap.

        The preload pass asks this of the queue head before spending a cycle on a speculative load, since
        dispatch beats staging whenever it is available.
        """
        if job.model is None:
            return False
        if self._process_lifecycle.is_model_load_quarantined(job.model):
            return False

        process_with_model = self.resident_process_for_job(job)
        if process_with_model is None or not process_with_model.can_accept_job():
            return False

        target_card = self._dispatch_cap_card(job, process_with_model)
        jobs_in_progress_count = self._jobs_in_progress_in_cap_scope(target_card)
        return jobs_in_progress_count < self._max_jobs_in_progress_allowed(card=target_card, job=job)

    def _dispatch_cap_card(
        self,
        job: ImageGenerateJobPopResponse,
        process: HordeProcessInfo | None,
    ) -> CardRuntime | None:
        """The card whose concurrency cap scopes ``job``'s dispatch onto ``process``, or None for the whole worker.

        On a multi-GPU host the resident process gives the card the dispatch would land on. An exclusive job on
        that card other than ``job`` widens the scope to the whole worker, where the job tracker's conservative
        fallback suppresses every card. The dispatch and the stall classifier both read the scope here.
        """
        if not self._multi_gpu_routing_active or process is None:
            return None
        card = self._card_runtimes.get(process.device_index)
        if card is None:
            return None
        if self._job_tracker.is_admitted_exclusive(job) or not self._job_tracker.has_exclusive_job_in_progress(
            card.device_index,
        ):
            return card
        return None

    def _jobs_in_progress_in_cap_scope(self, card: CardRuntime | None) -> int:
        """The in-progress count the concurrency cap is compared against: ``card``'s jobs, or the worker's."""
        if card is not None:
            return len(self._jobs_in_progress_on_card(card.device_index))
        return len(self._job_tracker.jobs_in_progress)

    def pending_inference_in_placement_order(self) -> tuple[ImageGenerateJobPopResponse, ...]:
        """The pending-inference queue in the order the scheduler places work from, retained copies first.

        The queue's own order is FIFO, and on a model rotation wider than the lane pool that puts a cold job at
        the head while a slot sits idle holding the retained weights of another model still queued. The cold head
        is then loaded onto whichever slot is free, which is routinely that retainer: the weights a queued job was
        about to reuse are evicted, that job re-uploads them onto another slot, and two models trade lanes for the
        rest of a session at a full host-to-device upload per job.

        This moves the jobs a retainer can already serve ahead of the head, keeping their relative order and the
        relative order of everything behind them. Every consumer of this ordering then reaches the same
        conclusion without being told about retention: the preload pass takes the promoted job as its head and so
        yields to dispatch, dispatch seats it on the retainer at no upload, a disaggregation-class promoted job
        goes to the pipeline exactly as it would from the head, and a preload that does run targets the lane its
        own job needs. Nothing is surrendered and no load is withheld, which is what keeps the pass from trading
        a cycle for a cycle.

        A read-only view, deliberately: the tracker owns queue order, and every other reader of
        ``jobs_pending_inference`` (age accounting, counts, telemetry, the submit path) means the order work
        arrived in. Only the two placement sites consume this.

        The bounds are the displaced head's own, unchanged: no reorder happens once it has aged past the
        anti-starvation fraction of its ttl, and none once it has been passed its skip ceiling. The ceiling is
        the operative one, because a reorder that seats a job *is* a committed pass of the head and advances that
        budget exactly as a line-skip does, so a head is passed a bounded number of times whatever its ttl.
        """
        pending = self._job_tracker.jobs_pending_inference
        head_job = next(
            (
                j
                for j in pending
                if j not in self._job_tracker.jobs_in_progress
                and not self._job_tracker.job_requires_aux_preparation(j)
                and not self.job_awaits_utilities_lane(j)
            ),
            None,
        )
        promoted = [job for job, _retainer in self._retention_affinity_candidates(head_job)]
        if not promoted:
            return pending
        promoted_ids = {id(job) for job in promoted}
        return (*promoted, *(job for job in pending if id(job) not in promoted_ids))

    def _reordered_head_displaced_by(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
    ) -> ImageGenerateJobPopResponse | None:
        """The queue head this dispatch was seated ahead of by the placement order, or None.

        Read at the dispatch commit, where the dispatched job is still pending, so the queue's own head is still
        resolvable. Selection reaches a job that is not that head only through the placement order (a line-skip
        is the other way past a head, and its callers handle it separately), so a mismatch here identifies a
        reorder without the selection path having to report one.
        """
        fifo_head = next(
            (
                job
                for job in self._job_tracker.jobs_pending_inference
                if job not in self._job_tracker.jobs_in_progress
                and not self._job_tracker.job_requires_aux_preparation(job)
                and not self.job_awaits_utilities_lane(job)
            ),
            None,
        )
        if fifo_head is None or fifo_head.id_ == dispatched_job.id_:
            return None
        return fifo_head

    def _note_retention_reorder(
        self,
        job: ImageGenerateJobPopResponse,
        displaced_head: ImageGenerateJobPopResponse,
        process: HordeProcessInfo,
    ) -> None:
        """Log a reorder, edge-triggered on the model and slot it seated work onto.

        A rotation seats several jobs onto the same retainer in a row, so the (model, slot) pair is the edge
        worth a line. The count includes the rest.
        """
        edge = (job.model, process.process_id)
        if edge == self._retention_affinity_logged_edge:
            return
        self._retention_affinity_logged_edge = edge
        logger.debug(
            f"Seating job {str(job.id_)[:8]} ({job.model}) ahead of head {str(displaced_head.id_)[:8]} "
            f"({displaced_head.model}) on process {process.process_id}: process {process.process_id} already "
            "retains those weights, where serving the head first would evict them.",
        )

    def _retention_affinity_candidates(
        self,
        head_job: ImageGenerateJobPopResponse | None,
    ) -> list[tuple[ImageGenerateJobPopResponse, HordeProcessInfo]]:
        """Pending jobs a slot's retained weights can serve at no upload, once a sampling slot is free.

        The candidates the placement order promotes ahead of the head (see
        :meth:`pending_inference_in_placement_order`), in queue order.

        Candidacy is deliberately *not* conditioned on this instant's concurrency headroom. Where the worker
        samples one job at a time the cap is spent for the whole of every sampling window, which is exactly when
        the preload pass runs, so a candidate that had to be dispatchable this instant would never be named in
        the regime the loss lives in. What makes a candidate is that the weights are already on a slot that can
        take work (``retained_resident_model`` plus ``can_accept_job``), so serving it costs no upload as soon as
        a slot frees.

        Nor is candidacy conditioned on the retainer being dispatchable *at all*. The retainer is located with
        ``include_reserved=True``, the carve-out :meth:`resident_process_for_job` documents for the residency and
        pricing queries: a disaggregation-pinned sampler lane is a lane no job may be dispatched onto yet, and it
        is still a lane carrying weights on the device. Whether those weights may be thrown away is a residency
        question and the answer does not change because a pin is standing, since the pin lifts when the pinned
        job's sampling ends and the queued job is seated there afterwards. Excluding pinned lanes empties the scan
        on a disaggregating worker, where a lane is pinned for most of every job.

        The priority tiers the selection loops honour are not bypassed: a job filtered by quarantine, auxiliary
        preparation, degraded-retry isolation, or in-progress status is never a candidate, so a reorder can only
        promote a job that was already eligible to be placed.

        A job whose dispatch would establish a whole-card teardown that the card does not hold is not a candidate
        on either ground (:meth:`_dispatch_would_take_the_card`). Only the head may take the card. A promoted job
        that took it would stop the lane where the head is loading. The head could not load under the residency,
        and head protection would hold the promoted job for the head.

        A job for the model a held whole-card residency is for is a candidate on any free slot holding that model,
        retained or only staged in RAM (:meth:`_residency_reorder_resident`). Serving the head there first unloads
        the residency's model between two of its own jobs, so the next one pays a full reload and a second
        teardown. Such a job skips the free-win test, which the residency fails by construction (its teardown
        leaves the head no other lane), and is bounded instead by the head's ttl: it is promoted only while the
        head would still start within the anti-starvation share of its ttl after the expected sampling of every
        job promoted ahead of it. A job with no expected sampling time is not promoted, since its cost to the
        head cannot be foreseen.
        """
        if head_job is None or head_job.model is None:
            return []
        head_job_id = str(head_job.id_) if head_job.id_ is not None else None
        if not affinity_skip_allowed(
            self._affinity_skip_state,
            head_job_id,
            self._clock(),
            affinity_budget_seconds(self._state.recent_job_ttl),
            _AFFINITY_MAX_SKIPS,
        ):
            self._trace_empty_affinity_scan("skip budget spent", head_job)
            return []
        if self._head_aged_past_anti_starvation(head_job):
            self._trace_empty_affinity_scan("head aged past anti-starvation bound", head_job)
            return []

        in_progress = self._job_tracker.jobs_in_progress
        candidates: list[tuple[ImageGenerateJobPopResponse, HordeProcessInfo]] = []
        rejections: list[str] = []
        residency_promoted_seconds = 0.0
        for job in self._job_tracker.jobs_pending_inference:
            if job is head_job or job.model is None or job.model == head_job.model:
                rejections.append(f"{job.model}: head/same-model")
                continue
            if (
                job in in_progress
                or self._job_tracker.job_requires_aux_preparation(job)
                or self.job_awaits_utilities_lane(job)
            ):
                rejections.append(f"{job.model}: in-progress/aux-gated/lane-held")
                continue
            # A degraded retry must run isolated (see the diversity path), so it is never a bypass target.
            if self._job_tracker.is_degraded_dispatch_pending(job):
                rejections.append(f"{job.model}: degraded-retry")
                continue
            if self._process_lifecycle.is_model_load_quarantined(job.model):
                rejections.append(f"{job.model}: quarantined")
                continue
            residency_resident = self._residency_reorder_resident(job)
            if residency_resident is not None:
                if self._dispatch_would_take_the_card(job, residency_resident):
                    rejections.append(f"{job.model}: only the head may take the card, and its dispatch would")
                    continue
                expected_seconds = self._expected_sampling_seconds(job, self._model_metadata.get_baseline(job.model))
                if expected_seconds is None:
                    rejections.append(f"{job.model}: residency reorder has no expected sampling time")
                    continue
                if not self._head_starts_within_ttl_share(head_job, residency_promoted_seconds + expected_seconds):
                    rejections.append(f"{job.model}: residency reorder would start the head past its ttl share")
                    continue
                residency_promoted_seconds += expected_seconds
                candidates.append((job, residency_resident))
                continue
            resident = self.resident_process_for_job(job, include_reserved=True)
            if resident is None or resident.retained_resident_model != job.model:
                rejections.append(
                    f"{job.model}: no-retainer"
                    f" (resident={'none' if resident is None else resident.process_id},"
                    f" retained={'-' if resident is None else resident.retained_resident_model})",
                )
                continue
            # A slot running live work is not holding weights *for* this job; it is using them for its own. Note
            # that a pinned lane between disaggregation stages reports an accepting state while it waits for its
            # conditioning, which is precisely the window its retained weights are most exposed in.
            if not resident.can_accept_job():
                rejections.append(f"{job.model}: retainer-busy ({resident.last_process_state.name})")
                continue
            if self._dispatch_would_take_the_card(job, resident):
                rejections.append(f"{job.model}: only the head may take the card, and its dispatch would")
                continue
            if not self._reorder_is_pareto_admissible(head_job, resident):
                rejections.append(f"{job.model}: pareto (head has no other load target)")
                self._retention.note_reorder_pareto_veto()
                continue
            candidates.append((job, resident))
        if not candidates and rejections:
            self._trace_empty_affinity_scan("; ".join(rejections), head_job)
        return candidates

    def _residency_promoted_lanes(self) -> dict[int, str]:
        """The lanes holding a model whose queued job the placement order promoted for a held residency.

        Keyed by process id, valued by the model each holds. The promoted job runs on that lane as soon as its
        slot frees, so the preload pass keeps every other model off it in the meantime.
        """
        pending = self._job_tracker.jobs_pending_inference
        head_job = next(
            (
                job
                for job in pending
                if job not in self._job_tracker.jobs_in_progress
                and not self._job_tracker.job_requires_aux_preparation(job)
                and not self.job_awaits_utilities_lane(job)
            ),
            None,
        )
        return {
            process.process_id: job.model
            for job, process in self._retention_affinity_candidates(head_job)
            if job.model is not None
            and self._whole_card_ledger.holds_model_on_card(job.model, self._routing_device_index(process))
        }

    def _residency_reorder_resident(self, job: ImageGenerateJobPopResponse) -> HordeProcessInfo | None:
        """The free slot on a held whole-card residency's card that holds ``job``'s model, or None.

        None unless the card of the resident slot holds a residency for the model of ``job``, so only that model's
        queued jobs qualify.
        """
        # A residency for the model on any card is a precondition for one on the resident's card. Checking it first
        # skips the resident lookup for every job whose model has no residency.
        if not self._whole_card_ledger.holder_for_model(job.model)[0]:
            return None
        resident = self.resident_process_for_job(job, include_reserved=True)
        if resident is None or not resident.can_accept_job():
            return None
        if not self._whole_card_ledger.holds_model_on_card(job.model, self._routing_device_index(resident)):
            return None
        return resident

    def _head_starts_within_ttl_share(self, head_job: ImageGenerateJobPopResponse, promoted_seconds: float) -> bool:
        """Whether ``head_job`` still starts inside the anti-starvation share of its ttl after ``promoted_seconds``.

        The same bound :meth:`_head_aged_past_anti_starvation` applies to the head's age now, applied to the age
        it would have once the promoted jobs have sampled.
        """
        tracked = self._job_tracker.get_tracked_job(head_job.id_) if head_job.id_ is not None else None
        return not head_aged_past_anti_starvation(
            now=self._clock() + promoted_seconds,
            popped_at=tracked.time_popped if tracked is not None else None,
            ttl=float(head_job.ttl) if head_job.ttl is not None else None,
            fallback_ttl=self._state.recent_job_ttl,
        )

    def _reorder_is_pareto_admissible(
        self,
        head_job: ImageGenerateJobPopResponse,
        retainer: HordeProcessInfo,
    ) -> bool:
        """Whether seating a job on ``retainer`` can be done without delaying ``head_job``'s own completion.

        Fairness before reuse. A reorder is only ever a free win when the head was going to spend this cycle
        loading anyway *and* that load has somewhere else to go: the head's load is then the critical path and
        runs in parallel with the promoted job's sampling, so the head finishes no later than it would have.

        Both halves are required. The head must actually need a load (a head that is resident and merely waiting
        on capacity is delayed by anything seated ahead of it), and there must be an admissible preload target
        that is not the retaining lane. Where the retainer is the head's only possible target, the head keeps
        strict priority and its load evicts the retained weights: a reorder there would buy an upload back by
        making the head wait for a whole other job, which is a trade the head's deadline cannot be asked to fund.
        """
        if self.resident_process_for_job(head_job) is not None:
            return False
        return self._select_preload_process(head_job, [retainer.process_id]) is not None

    def _trace_empty_affinity_scan(self, reason: str, head_job: ImageGenerateJobPopResponse) -> None:
        """Log why the affinity scan named no candidate, throttled, while any slot retains weights.

        The scan runs every scheduling cycle and empty is its common answer, so the line is emitted only
        while retained weights exist to protect and at most once per throttle window; the gate that empties
        the scan is the diagnosis when retained copies are being evicted with their reusers pending.
        """
        if not any(p.retained_resident_model is not None for p in self._process_map.values()):
            return
        now = self._clock()
        if now - self._affinity_scan_trace_last < _AFFINITY_SCAN_TRACE_SECONDS:
            return
        self._affinity_scan_trace_last = now
        head_age = None
        if head_job.id_ is not None:
            tracked = self._job_tracker.get_tracked_job(head_job.id_)
            if tracked is not None and tracked.time_popped is not None:
                head_age = now - tracked.time_popped
        logger.debug(
            f"Affinity scan named no candidate: {reason}. head={head_job.model}"
            f" age={'-' if head_age is None else f'{head_age:.0f}s'}"
            f" ttl={head_job.ttl} recent_ttl={self._state.recent_job_ttl}",
        )

    def _record_preload_admission(
        self,
        decision: AdmissionDecision,
        *,
        job: ImageGenerateJobPopResponse | None = None,
        process: HordeProcessInfo | None = None,
        reason: str = "",
    ) -> None:
        """Remember one preload-admission decision for operator diagnostics, and record it as a decision.

        The stored record, kept per job for the pass, is what the status surfaces show for a head that is not
        loading. The decision event gives offline analysis the same reason. The sink coalesces repeats, so a head
        declined for the same reason every cycle costs one event.
        """
        self._head_admission.record_preload_admission(
            decision,
            job_id=str(job.id_) if job is not None and job.id_ is not None else None,
            model=job.model if job is not None else None,
            process_id=process.process_id if process is not None else None,
            reason=reason,
        )
        if self._decision_sink is None or job is None or job.id_ is None:
            return
        self._decision_sink(
            decision_kind=DecisionKind.VRAM_ADMISSION,
            subject=str(job.id_),
            verdict=_PRELOAD_ADMISSION_VERDICTS.get(decision, DecisionVerdict.DEFER),
            reason=reason or decision.value,
            inputs={
                "model": str(job.model),
                "decision": decision.value,
                "process_id": process.process_id if process is not None else None,
            },
        )

    def _select_idle_thread_diversity_job(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
    ) -> tuple[ImageGenerateJobPopResponse, HordeProcessInfo] | None:
        """A pending distinct-model job resident on a free process that may overlap the in-flight work.

        When the head's own process cannot take work right now because it is busy sampling the head's model,
        a later job for a *different* model that is already resident on an idle process can run concurrently
        instead of leaving the thread idle. Preferring a distinct model also avoids loading a duplicate copy
        of the head's model onto a second process: with several same-model jobs ahead of a lone different
        model (a run of one checkpoint followed by another), threading the different model alongside the run
        processes it for free under the run, rather than idling a thread and tacking the second model on at
        the end as its own load. The overlap-headway gate still applies (two heavy models are not stacked
        without headway), degraded retries that must run isolated are skipped, a model the card's rung bars
        from sampling beside other work is skipped (:meth:`_line_skip_seat_barred_by_rung`), and the head keeps
        its queue position (the caller records a line-skip) so it dispatches the moment its process frees.

        The rung question is asked of the candidate's card: a rung-1 candidate is barred only while that card
        has a job in progress, so behind a head the establish-rate limiter withholds on a free lane it may
        start its run on an otherwise idle card.
        """
        for candidate_job in candidates:
            if candidate_job.model is None or candidate_job.model == head_job.model:
                continue
            if self._job_tracker.is_degraded_dispatch_pending(candidate_job):
                continue
            candidate_process = self._seatable_resident_process(candidate_job)
            if candidate_process is None:
                continue
            if self._line_skip_seat_barred_by_rung(
                candidate_job.model,
                candidate_process,
                beside_sampling_work=self._card_has_job_in_progress(candidate_process),
            ):
                continue
            return candidate_job, candidate_process
        return None

    def _card_has_job_in_progress(self, process: HordeProcessInfo) -> bool:
        """Whether a job is in progress on ``process``'s card, or anywhere on the worker without card routing."""
        if self._multi_gpu_routing_active:
            return bool(self._jobs_in_progress_on_card(process.device_index))
        return bool(self._job_tracker.jobs_in_progress)

    def _line_skip_seat_barred_by_rung(
        self,
        model: str,
        process: HordeProcessInfo,
        *,
        beside_sampling_work: bool,
    ) -> bool:
        """Whether the card's dominance rung bars a line-skip seat from placing ``model`` on ``process``'s card.

        A line skip bypasses :meth:`_resident_whole_card_head_ready`, which only a head dispatch runs, so the seat
        asks the rung itself. Rung 2 needs the teardown that only the head path performs, unless the model already
        holds its teardown residency on the card. Rung 1 cannot sample beside any other model, which bars a seat
        placed ``beside_sampling_work`` and leaves a seat on a cold card free to start the run. A card with no
        verdict yet does not bar anything.
        """
        device_index = self._routing_device_index(process)
        verdict = pricing.model_dominance(
            self.card_dominance(device_index),
            self._footprint_store,
            model,
            self._model_metadata.get_baseline(model),
        )
        if verdict is None or verdict.rung is DominanceRung.NONE:
            return False
        if verdict.cannot_co_reside:
            held = self._whole_card_ledger.get(device_index)
            teardown_held_for_model = (
                held is not None and held.model == model and held.rung is DominanceRung.CANNOT_CO_RESIDE
            )
            return beside_sampling_work or not teardown_held_for_model
        return beside_sampling_work

    def _seatable_resident_process(
        self,
        candidate_job: ImageGenerateJobPopResponse,
    ) -> HordeProcessInfo | None:
        """The idle resident process ``candidate_job`` could be dispatched onto this instant, else None.

        One statement of "this job can be seated right now", shared by the diversity fill and the cross-card
        fallback so the two can never reach different answers: the job's model is resident on a process that
        can take work, that process's card admits the overlap, and -- where the worker drives more than one
        card -- that card is under its own concurrency cap and carries no exclusive job holding it. The
        per-card legs are inert on a single-GPU host, whose caller has already compared the worker-wide
        count against the worker-wide cap, so a one-card answer is the resident-and-idle question exactly as
        it was before cards were routed separately.
        """
        candidate_process = self.resident_process_for_job(candidate_job)
        if candidate_process is None or not candidate_process.can_accept_job():
            return None
        candidate_device_index = candidate_process.device_index
        if self._multi_gpu_routing_active:
            candidate_card = self._card_runtimes.get(candidate_device_index)
            if candidate_card is None:
                return None
            if not self._job_tracker.is_admitted_exclusive(candidate_job) and (
                self._job_tracker.has_exclusive_job_in_progress(candidate_device_index)
                or self._exclusive_dispatch_suppression_active(candidate_device_index)
            ):
                return None
            if len(self._jobs_in_progress_on_card(candidate_device_index)) >= self._max_jobs_in_progress_allowed(
                card=candidate_card,
                job=candidate_job,
            ):
                return None
        if not self._concurrent_overlap_allowed(candidate_job, target_device_index=candidate_device_index):
            return None
        return candidate_process

    def _select_job_behind_post_processing_hold(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
    ) -> tuple[ImageGenerateJobPopResponse, HordeProcessInfo] | None:
        """A pending job that can be seated now and fits beside the post-processing lane's work.

        Offered when the head was withheld for the lane. The head waits for a chain to finish, and a job that
        shares the card with that chain neither delays the chain nor takes the head's lane, so every other lane
        need not idle for the length of the hold. A job for the head's own model is left alone, because it would
        be seated on the lane the head is waiting to use. A degraded retry must run isolated and is never
        seated beside other work.
        """
        for candidate_job in candidates:
            if candidate_job is head_job or candidate_job.model is None or candidate_job.model == head_job.model:
                continue
            if self._job_tracker.is_degraded_dispatch_pending(candidate_job):
                continue
            candidate_process = self._seatable_resident_process(candidate_job)
            if candidate_process is None:
                continue
            if not self._multi_gpu_routing_active and len(
                self._job_tracker.jobs_in_progress,
            ) >= self._max_jobs_in_progress_allowed(card=None, job=candidate_job):
                continue
            overlap = self._post_processing_overlap(candidate_job, candidate_process.device_index)
            if overlap is not None and not self._post_processing_overlap_fits(
                candidate_job,
                overlap,
                device_index=candidate_process.device_index,
            ):
                continue
            return candidate_job, candidate_process
        return None

    def _select_dominant_run_job(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
        *,
        head_device_index: int | None,
    ) -> tuple[ImageGenerateJobPopResponse, HordeProcessInfo] | None:
        """A pending job of a rung-1 run on the head's card, seatable now on the lane holding the run's weights.

        Offered for a head of another model in two cases: a residency gate withheld the head's dispatch, or the
        head is cold and the budget declined its preload (:meth:`_dominant_run_seat_for_cold_head`). The run's
        weights stay on the card while the run has a next job (:func:`pricing.copy_belongs_to_dominant_run`), and
        the run ends only once its own work drains or the head passes the anti-starvation bound
        (:meth:`_restore_siblings_after_whole_card`), so a run job left behind the head would keep the head waiting
        on itself. The run's job loads nothing and takes no room the head waits for. The cold-head residency
        bypass in :meth:`get_next_job_and_process` passes a held residency's jobs on the same ground. A degraded
        retry must run isolated and is never seated this way.
        """
        for candidate_job in candidates:
            if candidate_job is head_job or candidate_job.model is None or candidate_job.model == head_job.model:
                continue
            # A run of the model on any card is a precondition for one on the candidate's card. Checking it first
            # skips the resident lookup for every candidate whose model has no run.
            if not self._whole_card_ledger.holder_for_model(candidate_job.model)[0]:
                continue
            if self._job_tracker.is_degraded_dispatch_pending(candidate_job):
                continue
            candidate_process = self._seatable_resident_process(candidate_job)
            if candidate_process is None:
                continue
            # Only the run on the card the job would sample on can seat it, because a run of the same model on
            # another card does not hold this card's weights.
            run_device = self._routing_device_index(candidate_process)
            if (
                not self._whole_card_ledger.holds_model_on_card(candidate_job.model, run_device)
                or self._whole_card_ledger.state_for(run_device).rung is not DominanceRung.CANNOT_CO_SAMPLE
            ):
                continue
            if run_device is not None and head_device_index is not None and run_device != head_device_index:
                continue
            if not self._multi_gpu_routing_active and len(
                self._job_tracker.jobs_in_progress,
            ) >= self._max_jobs_in_progress_allowed(card=None, job=candidate_job):
                continue
            return candidate_job, candidate_process
        return None

    def _dominant_run_seat_for_cold_head(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
    ) -> tuple[ImageGenerateJobPopResponse, HordeProcessInfo] | None:
        """The ``dominant_run`` seat for a cold head whose preload the budget declined in the latest pass, or None.

        The sweep spares a run's copy while the run has a next job, so the room the declined preload needs can be
        held by the run itself. The run's queued jobs are then the only work that can end the run before the
        anti-starvation bound does. The seat is scoped to the card the declined preload targeted. On a multi-card
        host a decline with no target process is not tied to a card, so no seat is offered.
        """
        admission = self.preload_admission_for_job(head_job)
        if admission is None or admission.decision is not AdmissionDecision.DEFER_BUDGET:
            return None
        target = self._process_map.get(admission.process_id) if admission.process_id is not None else None
        if target is None and self._multi_gpu_routing_active:
            return None
        return self._select_dominant_run_job(
            head_job,
            candidates,
            head_device_index=target.device_index if target is not None else None,
        )

    def _select_cross_card_job(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
        *,
        head_device_index: int | None,
    ) -> tuple[ImageGenerateJobPopResponse, HordeProcessInfo] | None:
        """A pending job seatable on a card other than the head's, when the head itself cannot be seated.

        Cards are independent sampling domains, so a head that has to wait -- its own card at that card's
        cap, its resident lane busy, or its model not resident anywhere yet -- is a fact about one card.
        Returning nothing at that point would idle every other card for as long as the head waits, which on
        a host with many cards is nearly the whole fleet. This resumes the placement-order walk and returns
        the first job that another card can serve immediately.

        The head's own card is excluded outright. Where the head is waiting for a lane there, that card's
        capacity is the head's to claim the moment it frees, and its cap would refuse the candidate anyway;
        excluding it says so directly rather than relying on the arithmetic. Any card a dispatch gate has
        already withheld a job from this cycle is excluded for the same reason, and the withheld jobs
        themselves are never re-offered: their gates have answered for this cycle.

        A cold head names no card of its own, but it may already have a load in flight, and a cycle preloads
        *and* dispatches. The card carrying that load is excluded too (:meth:`_cards_loading_model`): seating
        another job there could put it at its cap by the time the weights land, so the head would wait a whole
        sampling window for capacity its own load was already staged against. Cards with no in-flight copy of
        the head's model withhold nothing from it and stay available.

        A cold head whose preload was declined by the budget waits for room on the card that preload targeted, and
        that card is excluded as well (:meth:`_cards_a_cold_head_waits_for`). A job seated there takes the room the
        head's next preload needs, and a ``cross_card`` skip does not spend the head's skip budget or read the
        anti-starvation bound. Jobs resident on that card still pass the head through the seats that those two
        clocks cover.

        The head keeps its queue position, and the skip costs it nothing: the affinity skip budget bounds a
        head being passed *for the lane it is waiting on*, and a dispatch onto another card takes nothing
        from it (see the ``cross_card`` line-skip reason, which the dispatch path deliberately does not
        count).
        """
        if not self._multi_gpu_routing_active:
            return None
        excluded_cards = (
            {head_device_index} if head_device_index is not None else self._cards_a_cold_head_waits_for(head_job)
        )
        # Every card a gate has already withheld a dispatch from this cycle is excluded on the same ground as
        # the head's own: that capacity belongs to the job waiting on it the moment its gate releases.
        excluded_cards |= self._dispatch_holds.declined_cards()
        for candidate_job in candidates:
            if candidate_job is head_job or candidate_job.model is None:
                continue
            if candidate_job.id_ is not None and str(candidate_job.id_) in self._dispatch_holds.cycle_declines:
                continue
            # A degraded retry must run isolated (as in the diversity and resident-bypass paths), so it is
            # never seated beside other work.
            if self._job_tracker.is_degraded_dispatch_pending(candidate_job):
                continue
            candidate_process = self._seatable_resident_process(candidate_job)
            if candidate_process is None or candidate_process.device_index in excluded_cards:
                continue
            return candidate_job, candidate_process
        return None

    def _cards_a_cold_head_waits_for(self, head_job: ImageGenerateJobPopResponse) -> set[int]:
        """Return the cards with capacity that a head with no resident copy is waiting for.

        With a load in flight these are the cards where the load runs (:meth:`_cards_loading_model`). Without one, it
        is the card where the budget declined the head's preload in the latest pass, because the room that
        preload needs is on that card. The run's own jobs reach that card through
        :meth:`_dominant_run_seat_for_cold_head`, which reads the same decision and ends with the run. A head
        whose preload was declined for another reason is not waiting for one card's room, so the set is empty.
        """
        loading_cards = self._cards_loading_model(head_job)
        if loading_cards:
            return loading_cards
        admission = self.preload_admission_for_job(head_job)
        if admission is None or admission.decision is not AdmissionDecision.DEFER_BUDGET:
            return set()
        target = self._process_map.get(admission.process_id) if admission.process_id is not None else None
        return {target.device_index} if target is not None else set()

    def _cards_loading_model(self, job: ImageGenerateJobPopResponse) -> set[int]:
        """The cards where a load of ``job``'s model is in flight right now.

        A load in flight is capacity already spoken for: the job it is being staged for will want a sampling
        slot on that card as soon as the weights land. Both records of an in-flight load count, since they
        describe different moments of the same one: the model map's LOADING entry (the send has gone out) and
        a slot sitting in PRELOADING_MODEL or PRELOADED_MODEL holding the model (the child is reading, or has
        finished and is waiting for the dispatch).
        """
        model = job.model
        if model is None:
            return set()
        cards: set[int] = set()
        if self._horde_model_map.is_model_loading(model):
            entry = self._horde_model_map.root.get(model)
            owner = self._process_map.get(entry.process_id) if entry is not None else None
            if owner is not None:
                cards.add(owner.device_index)
        cards.update(
            process_info.device_index
            for process_info in self._process_map.values()
            if process_info.process_type == HordeProcessType.INFERENCE
            and process_info.loaded_horde_model_name == model
            and process_info.last_process_state
            in (HordeProcessState.PRELOADING_MODEL, HordeProcessState.PRELOADED_MODEL)
        )
        return cards

    def _cross_card_selection(
        self,
        head_job: ImageGenerateJobPopResponse,
        candidates: list[ImageGenerateJobPopResponse],
        *,
        head_device_index: int | None,
    ) -> NextJobAndProcess | None:
        """Build (and cache) the cross-card line-skip for an unseatable head, or None if no card can help.

        The cache is set here for the same reason the ordinary line-skip path sets it: selection runs twice
        per cycle (a look-ahead and the real dispatch) and both calls must name the same pair. Nothing is
        mutated beyond that cache, so the look-ahead stays free of side effects.
        """
        seated = self._select_cross_card_job(head_job, candidates, head_device_index=head_device_index)
        if seated is None:
            return None
        candidate_job, candidate_process = seated
        selection = NextJobAndProcess(
            next_job=candidate_job,
            process_with_model=candidate_process,
            line_skip=LineSkip(displaced_job=head_job, reason="cross_card"),
        )
        self._pending_line_skip = selection
        return selection

    @property
    def _multi_gpu_routing_active(self) -> bool:
        """Whether per-card dispatch routing applies (the worker drives more than one card).

        A single card (or the empty plan unit tests construct) keeps the original card-agnostic dispatch,
        so all multi-GPU routing below is a strict no-op on a single-GPU host.
        """
        return len(self._card_runtimes) > 1

    def _routing_device_index(self, process_info: HordeProcessInfo) -> int | None:
        """The card a slot's memory is scoped to: its device on a multi-GPU host, the whole worker otherwise."""
        return process_info.device_index if self._multi_gpu_routing_active else None

    def _eligible_card_indices(self, job: ImageGenerateJobPopResponse) -> set[int]:
        """Device indices of the cards ``job`` may be dispatched onto right now.

        Cards whose effective config can serve it (see ``gpu_eligibility``: they offer the job's model, fit its
        weights, enable every feature it needs, and allow its resolution), less any card the safety-backlog
        exclusion is holding new dispatches off (:attr:`SafetyPlacementLedger.backlog_excluded_card`). An
        unknown fact never excludes a card (the eligibility primitive abstains), so this only ever narrows
        routing on a genuine mismatch or a standing exclusion.

        Kept separate from :meth:`_card_eligibility`, which answers whether any card can *ever* serve the job
        and faults it when none can: an exclusion is a card that is busy catching up, not a card that cannot
        do the work, so a job whose only card is excluded waits rather than being faulted. Where the exclusion
        leaves it nowhere to go this cycle, that is recorded as a dispatch decline so the idle card has a
        stated cause.
        """
        eligible = self._card_eligibility(job).eligible_card_indices
        excluded_card = self._safety_placement.backlog_excluded_card
        if excluded_card is None or excluded_card not in eligible:
            return eligible
        eligible.discard(excluded_card)
        if not eligible and job.id_ is not None:
            self._dispatch_holds.note_decline(
                DispatchDecline(
                    job_id=str(job.id_),
                    bucket=SlotDutyBucket.SAFETY_BACKLOG_EXCLUSION,
                    device_index=excluded_card,
                    detail=(
                        "the only card that can serve it hosts the safety process and is holding new "
                        "dispatches off while its safety check backlog drains"
                    ),
                ),
            )
        return eligible

    def _card_eligibility(self, job: ImageGenerateJobPopResponse) -> CardEligibilityVerdict:
        """Return exact per-card reasons behind the routing verdict for ``job``."""
        return held_job_eligibility(
            job, self._card_runtimes, self._model_metadata, self.fixed_reserved_vram_mb_by_card()
        )

    def fixed_reserved_vram_mb_by_card(self) -> dict[int, float]:
        """Device VRAM (MB) each card owes a tenant that no teardown returns, for the whole-card weight fit.

        Only a fixed safety residency (:meth:`_safety_residency_fixed`) produces one. That card holds safety's
        whole-device footprint for the session, so a whole-card model is checked against the remainder and
        seats on a sibling when it does not fit. Empty on every other topology, where the check uses the
        card's whole total. Dispatch eligibility, the pop offer and the card snapshots read it.
        """
        if not self._safety_residency_fixed():
            return {}
        safety_card = self._process_lifecycle.safety_gpu_card_index()
        if safety_card is None:
            return {}
        return {safety_card: self._safety_footprint_mb()}

    def _unserviceable_job_reason(self, job: ImageGenerateJobPopResponse) -> str | None:
        """Return a fault reason when no serving card can ever host this job's model minimum.

        Checked with the verdict function the pop offer runs, so the gate faults only what the offer would not have
        advertised (a stale job popped before a card shrank, or one accepted under a promise this worker cannot
        keep). A job the offer admits passes here. A rung-2 or pinned model is checked by the same partial-load
        seat the offer reads, against the card's total net of the admission margin only. The offer's ceiling also
        subtracts the learned foreign floor, which moves, and a job accepted before the floor rose is owed its one
        real load instead of a fault. The offer and the gate do not read the WDDM paging state. Core weights over
        the card's weight budget fault in every case, and a model below the extra-large tier does not have a seat
        and keeps the resident rule. The gate checks weights against each card's whole total. It does not
        subtract the fixed safety reservation that the offer subtracts, so a job popped before the reservation
        applied is not faulted here as a resource failure. Dispatch eligibility decides which card runs it.
        """
        if job.model is None or not self._card_runtimes:
            return None
        verdicts = model_serviceability_verdicts(
            job.model,
            card_runtimes=self._card_runtimes,
            model_metadata=self._model_metadata,
            admission_baseline_provider=self.serviceability_baseline_mb,
            max_pixels=None,
            whole_card_seat_provider=self._preload_gate_whole_card_seat,
        )
        if not verdicts or any(verdict.serviceable for _, verdict in verdicts):
            return None
        return f"model minimum footprint cannot fit any serving card; {serviceability_arithmetic(verdicts)}"

    def _fault_ineligible_job(self, job: ImageGenerateJobPopResponse, verdict: CardEligibilityVerdict) -> None:
        """Fault a job no configured card can execute and disclose every card's reasons."""
        reason = f"no configured card can serve the accepted job; {verdict.reason_summary()}"
        logger.warning(f"Faulting ineligible job {job.id_} for model {job.model}: {reason}")
        self._job_tracker.handle_job_fault_now(
            job,
            retryable=False,
            scheduling_fault=True,
            fault_reason=reason,
        )

    def _pick_best_resident_process(self, candidates: list[HordeProcessInfo]) -> HordeProcessInfo:
        """Choose which resident process to dispatch to: prefer one ready now, then the least-loaded card.

        The "sticky, then least-loaded" policy at the process level: every candidate already holds the model
        (sticky), so among them a process that can take work immediately is preferred, and ties break to the
        card running the fewest inference jobs so a hot model spreads across cards instead of queueing on one.

        A free lane is only ready now when its card is also under its sampling cap. Busy lanes alone cannot
        tell the two apart: a lane loading the next job's model counts as busy without running a job, so a
        free copy on a card whose only busy lane is loading ties with a free copy beside a sampling sibling,
        and the one beside the sampler cannot start until that job ends.
        """
        ready = [p for p in candidates if p.can_accept_job()]
        startable = [p for p in ready if self._card_under_sampling_cap(p.device_index)]
        pool = startable or ready or candidates
        return min(pool, key=lambda p: self._process_map.card_inference_load(p.device_index))

    def _card_under_sampling_cap(self, device_index: int) -> bool:
        """Whether the card runs fewer in-progress jobs than its concurrent-sampling ceiling."""
        card = self._card_runtimes.get(device_index)
        if card is None:
            return False
        return len(self._jobs_in_progress_on_card(device_index)) < self.card_thread_limit(card)

    def resident_process_for_job(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        include_reserved: bool = False,
    ) -> HordeProcessInfo | None:
        """The resident process to dispatch ``job`` to, honoring per-card eligibility on a multi-GPU host.

        Single-GPU: identical to :meth:`ProcessMap.get_process_by_horde_model_name` (the first resident
        process), so the dispatch path is byte-identical. Multi-GPU: restrict to processes pinned to cards
        eligible for this job, then apply the sticky-then-least-loaded policy. Returns None when the model is
        resident only on cards that cannot serve this particular job, or is not resident anywhere.

        Pinned disaggregation-sampler lanes are excluded by default (a dispatch may never land on a pinned
        lane). ``include_reserved=True`` includes them, for the residency and pricing queries that must see a
        model's weights even where they sit on a lane no job may be dispatched onto yet.

        A free slot that holds the model's *retained* weights wins over any other resident candidate. Both
        record the model as loaded, but only the retainer still has it on the device, so seating the job
        anywhere else pays a full RAM->VRAM re-upload for weights the card already carries.

        On one card a model has a second copy only when the preload gate loaded one because it starts the head
        sooner than waiting for the busy lane
        (:func:`~horde_worker_regen.process_management.scheduling.admission.preload.single_card_cold_copy_may_serve`).
        Of two copies, one that can accept the job wins over a busy one, so the head lands on whichever lane frees
        first.
        """
        if job.model is None:
            return None
        if not self._multi_gpu_routing_active:
            resident = self._process_map.get_process_by_horde_model_name(job.model, include_reserved=include_reserved)
            resident = self._prefer_free_retainer(job.model, resident, include_reserved=include_reserved)
            if resident is None or resident.can_accept_job():
                return resident
            free_copy = next(
                (
                    candidate
                    for candidate in self._process_map.get_processes_by_horde_model_name(
                        job.model,
                        include_reserved=include_reserved,
                    )
                    if candidate.can_accept_job()
                ),
                None,
            )
            return free_copy if free_copy is not None else resident
        allowed = self._eligible_card_indices(job)
        candidates = self._process_map.get_processes_by_horde_model_name(
            job.model,
            allowed_cards=allowed,
            include_reserved=include_reserved,
        )
        if not candidates:
            return None
        free_retainers = [
            candidate
            for candidate in candidates
            if candidate.retained_resident_model == job.model and candidate.can_accept_job()
        ]
        return self._pick_best_resident_process(free_retainers or candidates)

    def _prefer_free_retainer(
        self,
        model: str,
        resident: HordeProcessInfo | None,
        *,
        include_reserved: bool,
    ) -> HordeProcessInfo | None:
        """Swap a resident-by-name choice for a free slot that holds ``model``'s retained weights, if one exists.

        ``loaded_horde_model_name`` records that a slot has served a model, not that its weights are still on
        the device; the retention record is the parent's device-level truth. Where the two name different
        slots, the retaining one is the dispatch destination.
        """
        if resident is None or resident.retained_resident_model == model:
            return resident
        for process_info in self._process_map.values():
            if process_info.retained_resident_model != model or process_info.loaded_horde_model_name != model:
                continue
            if not include_reserved and self._process_map.is_reserved_for_disaggregation(process_info.process_id):
                continue
            if not process_info.can_accept_job():
                continue
            return process_info
        return resident

    def _retention_affinity_retainer(
        self,
        job: ImageGenerateJobPopResponse,
        current_choice: HordeProcessInfo | None,
    ) -> HordeProcessInfo | None:
        """The busy slot holding ``job``'s model on the device that ``job`` must wait for, else None.

        A same-model successor seated on any other slot funds a second full copy of weights the card is
        already carrying. Where that copy does not fit beside the retained one, the head holds its queue
        position for the retainer instead, on the pinned-lane precedent: the wait is not funding a fresh copy,
        so it lets other resident work bypass it while the retainer finishes and becomes the destination.

        The hold is bounded by the ttl-derived affinity budget and ends the moment the retention record clears
        (an eviction, a death, a completed job that retained nothing). Falling through is safe rather than
        merely tolerable: the dispatch admission gate then prices the fresh copy against the same residents.
        A retainer that is free needs no wait, since ordinary dispatch already prefers it.

        Pinned disaggregation lanes stay excluded here, unlike in the retention-protection scan, and the
        difference is what the returned slot is *for*. This one becomes the caller's ``process_with_model``, the
        dispatch destination, and a job may never be dispatched onto a pinned lane; the only thing standing
        between a widened scan and that dispatch would be the busy check below, which a pinned lane fails for
        much of its life (it reports an accepting state between stages while it waits for conditioning). The
        residency question a widened scan would answer is already answered for pinned lanes by
        :meth:`_pinned_lane_resident_for_job`, whose branch holds the head's queue position until the pin
        releases and is deliberately exempt from this budget because it funds no second copy.
        """
        model = job.model
        if model is None:
            return None
        if current_choice is not None and current_choice.retained_resident_model == model:
            return None
        allowed = self._eligible_card_indices(job) if self._multi_gpu_routing_active else None
        for process_info in self._process_map.values():
            if process_info.retained_resident_model != model:
                continue
            if allowed is not None and process_info.device_index not in allowed:
                continue
            if self._process_map.is_reserved_for_disaggregation(process_info.process_id):
                continue
            if process_info.can_accept_job():
                continue
            if self._retention_affinity_budget_spent(job):
                return None
            target = current_choice or self._select_preload_process(
                job,
                disallowed_processes=[process_info.process_id],
            )
            if target is None:
                return None
            device_index = self._routing_device_index(process_info)
            if self._fits_beside_retained_residents(job, target=target, device_index=device_index) is False:
                return process_info
        return None

    def _retention_affinity_budget_spent(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether a head has held for a retaining slot longer than the affinity budget allows.

        Measured from the job's pop against the same ttl-derived budget the resident-bypass window uses, so a
        head can never age out its deadline behind a retainer that is not releasing. A head whose wait cannot
        be timed at all (no id, untracked, no pop time) counts as spent: an untimeable wait is the one shape
        that could become unbounded, and falling through prices the fresh copy through dispatch admission.
        """
        job_id = job.id_
        if job_id is None:
            return True
        tracked = self._job_tracker.get_tracked_job(job_id)
        if tracked is None or tracked.time_popped is None:
            return True
        ttl = float(job.ttl) if job.ttl is not None else self._state.recent_job_ttl
        return (self._clock() - tracked.time_popped) > affinity_budget_seconds(ttl)

    def _pinned_lane_resident_for_job(self, job: ImageGenerateJobPopResponse) -> HordeProcessInfo | None:
        """The disaggregation-pinned lane holding ``job``'s model when that is the only resident copy, else None.

        The dispatch query (:meth:`resident_process_for_job`) excludes pinned lanes, so a job whose model is
        resident only on a pinned sampler lane reads as not-resident and would otherwise be priced a fresh
        preload that cannot fit beside the pinned residents. This names that case: an unreserved resident copy
        does not exist, but a pinned lane holds the model. The head then holds for the pin to release (dispatch
        onto the resident lane, priced as resident) instead of funding a second copy; a job is never dispatched
        onto the returned pinned lane.
        """
        if self.resident_process_for_job(job) is not None:
            return None
        resident = self.resident_process_for_job(job, include_reserved=True)
        if resident is not None and self._process_map.is_reserved_for_disaggregation(resident.process_id):
            return resident
        return None

    def _resident_only_on_ineligible_cards(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``job``'s model is resident somewhere, but on no card eligible to serve this job.

        This is not a missing model: the weights are where the model map says they are, on a card whose
        effective config cannot serve this particular job. The job needs its own copy on an eligible card,
        which is the preload pass's business, so dispatch falls through instead of treating a truthful
        residency record as stale and expiring it.
        """
        model = job.model
        if model is None or not self._multi_gpu_routing_active:
            return False
        if self.resident_process_for_job(job, include_reserved=True) is not None:
            return False
        return self._process_map.get_process_by_horde_model_name(model, include_reserved=True) is not None

    def _head_aged_past_anti_starvation(self, head_job: ImageGenerateJobPopResponse) -> bool:
        """Whether a queued head has waited past the anti-starvation fraction of its ttl and must not be bypassed.

        Measures the head's absolute age since pop against its own ttl (the per-job value when the horde supplied
        one, else the most recent ttl the worker saw). Returns False when neither a ttl nor a pop time is known,
        so a job the horde gave no ttl keeps the pure skip-budget behaviour and is never forced off the bypass
        path by this gate.
        """
        job_id = head_job.id_
        if job_id is None:
            return False
        tracked = self._job_tracker.get_tracked_job(job_id)
        return head_aged_past_anti_starvation(
            now=self._clock(),
            popped_at=tracked.time_popped if tracked is not None else None,
            ttl=float(head_job.ttl) if head_job.ttl is not None else None,
            fallback_ttl=self._state.recent_job_ttl,
        )

    def _note_anti_starvation_override(self, head_job: ImageGenerateJobPopResponse) -> None:
        """Log once (edge-triggered) when the age override first suppresses resident-model bypass for a head."""
        if head_job.id_ is None:
            return
        job_id = str(head_job.id_)
        if job_id == self._anti_starvation_logged_head_id:
            return
        self._anti_starvation_logged_head_id = job_id
        tracked = self._job_tracker.get_tracked_job(head_job.id_)
        age_since_pop = self._clock() - tracked.time_popped if tracked is not None and tracked.time_popped else 0.0
        logger.info(
            f"Anti-starvation override: head job {job_id[:8]} (model {head_job.model}) has waited "
            f"{age_since_pop:.0f}s since pop, past the anti-starvation fraction of its ttl; resident-model bypass "
            "yields so its preload runs.",
        )

    def _slots_holding_the_head_model(
        self,
        job: ImageGenerateJobPopResponse,
        disallowed_processes: list[int],
    ) -> list[int]:
        """Slots holding the queue head's model that a preload for ``job`` must not take, else an empty list.

        A preload placed on the head's own warm slot displaces the copy the head is waiting to run: the head
        loses its residency, its dispatch falls back to a cold load, and the slot it lost is now busy staging
        somebody else's model. That is a priority inversion, and it is worst exactly when it is most likely,
        because the head reaching its anti-starvation window is what makes the scheduler push a later job's
        preload past it in the first place.

        Two conditions, either sufficient. A slot the head's copy is on is refused outright whenever another
        idle slot can take the preload: the placement costs nothing to move and the head keeps its copy. With
        no other slot free the refusal holds only while the head is inside its anti-starvation window, so a
        single-slot worker still swaps models between jobs as it always has, and only a head the queue is
        actually starving is protected from having its own copy taken.

        A preload for the head itself, or for the model the head needs, displaces nothing and is never
        refused.
        """
        head = next(iter(self._job_tracker.jobs_pending_inference), None)
        if head is None or head.model is None:
            return []
        if head.id_ == job.id_ or head.model == job.model:
            return []
        holders = [
            process_info.process_id
            for process_info in self._process_map.values()
            if process_info.process_type == HordeProcessType.INFERENCE
            and process_info.loaded_horde_model_name == head.model
            and process_info.process_id not in disallowed_processes
        ]
        if not holders:
            return []
        alternative = self._process_map.get_first_available_inference_process(
            disallowed_processes=[*disallowed_processes, *holders],
        )
        if alternative is not None or self._head_aged_past_anti_starvation(head):
            return holders
        return []

    def _cards_serving_model_at_capacity(self, model_name: str | None) -> frozenset[int]:
        """The cards holding ``model_name`` whose busy lanes have reached their own sampling cap.

        A further copy of the model on such a card cannot sample until the job already running there ends, so
        placement ranks these last rather than first (:func:`card_preload_order`). A serving card with spare
        cap and a free lane is absent from this set and keeps its sticky preference.
        """
        if model_name is None:
            return frozenset()
        serving = {
            process.device_index
            for process in self._process_map.values()
            if process.loaded_horde_model_name == model_name
        }
        at_capacity: set[int] = set()
        for device_index in serving:
            if device_index is None:
                continue
            card = self._card_runtimes.get(device_index)
            cap = self.card_thread_limit(card) if card is not None else self._max_concurrent_inference_processes
            if self._process_map.card_inference_load(device_index) >= cap:
                at_capacity.add(device_index)
        return frozenset(at_capacity)

    def _select_preload_process(
        self,
        job: ImageGenerateJobPopResponse,
        disallowed_processes: list[int],
    ) -> HordeProcessInfo | None:
        """The inference slot to preload ``job``'s model onto, choosing the card on a multi-GPU host.

        Single-GPU: identical to :meth:`ProcessMap.get_first_available_inference_process`, so the preload path
        is byte-identical. Multi-GPU: restrict to cards eligible for this job and pick the placement card by the
        same sticky-then-least-loaded policy dispatch uses: a card already holding this model first (its copy
        is the one the job would rather reuse), then the card running the fewest inference jobs (balance fresh
        loads). A card holding the model with no spare sampling capacity ranks last instead of first, since a
        further copy there could not run until the job already on it ends. Returns the first available slot on
        the best such card, or None when no eligible card has a free slot.

        Slots carrying the queue head's own copy are excluded first
        (:meth:`_slots_holding_the_head_model`), on either topology.
        """
        head_slots = self._slots_holding_the_head_model(job, disallowed_processes)
        if head_slots:
            disallowed_processes = [*disallowed_processes, *head_slots]
        if not self._multi_gpu_routing_active:
            return self._process_map.get_first_available_inference_process(disallowed_processes=disallowed_processes)
        eligible = self._eligible_card_indices(job)
        if not eligible:
            return None

        cards_already_serving_model = {
            process.device_index
            for process in self._process_map.values()
            if process.loaded_horde_model_name == job.model
        }
        placement_order = card_preload_order(
            eligible,
            cards_already_serving_model=cards_already_serving_model,
            card_busy_counts={
                device_index: self._process_map.card_inference_load(device_index) for device_index in eligible
            },
            card_free_vram_mb={
                device_index: self._measured_free_vram_mb(device_index=device_index) for device_index in eligible
            },
            cards_serving_at_concurrency_cap=self._cards_serving_model_at_capacity(job.model),
        )
        for device_index in placement_order:
            candidate = self._process_map.get_first_available_inference_process(
                disallowed_processes=disallowed_processes,
                device_index=device_index,
            )
            if candidate is not None:
                return candidate
        return None

    def _missing_model_recovery_latched(self) -> bool:
        """Whether the missing-model recovery latch still holds, within the preload budget.

        The latch is set when the head's model was expected resident but no process held it, and the next
        committed dispatch selection clears it. No dispatch is guaranteed to follow, so the latch also expires
        on ``preload_timeout``: the fresh preload the recovery released the job for either lands inside that
        window or has failed. Unbounded, one recovery would bar every later one for the rest of the run and
        would keep telling the recovery coordinator a load is still in flight. Read-only; the flag is left as
        written and only ever read through this bound.
        """
        budget = self._runtime_config.bridge_data.preload_timeout
        budget_seconds = float(budget) if isinstance(budget, int | float) else MISSING_MODEL_LATCH_FALLBACK_SECONDS
        return self._head_admission.missing_model_latched(budget_seconds)

    async def _handle_process_missing(self, job: ImageGenerateJobPopResponse) -> None:
        """Recover when the head's model was expected resident but no process holds it.

        Reached only when the model map holds a settled entry for the model and no process is tagged with it
        (dispatch skips a model with no entry or a LOADING one), so the map entry is the stale half: it is
        expired and the job is released from in-progress so a fresh preload can be scheduled. Guarded by the
        missing-model latch so the recovery runs at most once per preload budget.
        """
        if self._missing_model_recovery_latched():
            return
        logger.warning(
            f"Expected to find a process with model {job.model} but none was found. Attempt to load it now...",
        )
        logger.debug(f"Horde model map: {self._horde_model_map}")
        logger.debug(f"Process map: {self._process_map}")

        if job.model is not None:
            logger.debug(f"Expiring entry for model {job.model}")
            self._horde_model_map.expire_entry(job.model)

            logger.debug(f"Horde model map: {self._horde_model_map}")
            logger.debug(f"Process map: {self._process_map}")

            logger.debug(f"Last missing time: {self._head_admission.model_recently_missing_at}")
            self._head_admission.latch_missing_model()

            if not await self._job_tracker.release_in_progress(job):
                logger.debug(f"Job {job.id_} not found in jobs_in_progress.")

    def _line_skip_cache_valid(self, cached: NextJobAndProcess) -> bool:
        """Whether a cached line-skip pair's premises still hold, including the residency it rested on.

        The pair was chosen because its target held the job's model; a RAM clear strips that name
        synchronously mid-cycle, and a pair that outlives its premise pins selection on a lane that can
        no longer serve it. The per-cycle cache scope bounds how long a stale pair could survive, and this
        check is the premise-level guard consulted where the cache is spent.
        """
        cached_job = cached.next_job
        cached_job_id = str(cached_job.id_) if cached_job.id_ is not None else None
        if cached_job_id is not None and cached_job_id in self._dispatch_holds.cycle_declines:
            # A gate withheld this pair after it was cached. Re-offering it would re-ask the gate that has
            # already answered for this cycle, and the dispatch loop would never reach the work another card
            # can still take.
            return False
        return (
            cached_job in self._job_tracker.jobs_pending_inference
            and cached_job not in self._job_tracker.jobs_in_progress
            and cached.process_with_model.can_accept_job()
            and cached.process_with_model.loaded_horde_model_name == cached_job.model
        )

    async def get_next_job_and_process(
        self,
        information_only: bool = False,
    ) -> NextJobAndProcess | None:
        """Get the next job and process that can be started, if any.

        A single scheduling cycle calls this twice: once with ``information_only=True``
        (to look ahead for heavy-model / single-inference decisions) and once from
        :meth:`start_inference` to actually launch. The two calls must agree on which
        job is selected. Normal selection is deterministic given the queue and process
        states, but the line-skip branch below depends on transient process state
        (e.g. a process being mid aux-model download), so a line-skip decision is
        cached in ``self._pending_line_skip`` and returned on the second call. The
        cache is cleared at the start of each scheduling cycle (see
        :meth:`run_scheduling_cycle`) and at the end of :meth:`start_inference`.

        A head that cannot be seated stops dispatch only for its own card. Where the worker drives more than
        one, each point below that would return nothing instead resumes the placement-order walk for work
        another card can take now (:meth:`_cross_card_selection`); the head keeps its position, its claim on
        the card it waits for, and its skip budget.
        """
        cached = self._pending_line_skip
        if cached is not None:
            if self._line_skip_cache_valid(cached):
                return cached
            self._pending_line_skip = None

        next_job: ImageGenerateJobPopResponse | None = None
        next_n_jobs: list[ImageGenerateJobPopResponse] = []
        # The placement order, not the queue's own: a job a slot already retains the weights for is seated ahead
        # of a cold head rather than bypassing it, so it arrives here as the head and needs no line-skip. The
        # gates below are unchanged and still filter it, so a promoted job is one that was already placeable.
        for job in self.pending_inference_in_placement_order():
            if job in self._job_tracker.jobs_in_progress:
                continue
            # Never make a quarantined model the dispatch head: it can never become resident (preload_models
            # skips it and faults it for reissue), so selecting it here would only stall the scheduler.
            if self._process_lifecycle.is_model_load_quarantined(job.model):
                continue
            # An aux-unprepared job is invisible to dispatch: it holds nothing and cannot sample until the
            # pop-time prefetch pipeline clears its preparation gate. Skipping it here lets a fitting sibling
            # become the dispatch head and be GPU-fed while the gated job waits, so no lane idles behind it.
            if self._job_tracker.job_requires_aux_preparation(job):
                continue
            # A job held for the image-utilities lane is skipped for the same reason. It cannot sample until the
            # lane serves its control type, and the jobs behind it should not idle meanwhile.
            if self.job_awaits_utilities_lane(job):
                continue
            if next_job is None:
                next_job = job
            if job.id_ is not None and str(job.id_) in self._dispatch_holds.cycle_declines:
                # A gate withheld this job earlier in this cycle. It keeps its queue position, its holds keep
                # their clocks, and it is still the head if it was; it is simply not offered again until the
                # next cycle re-asks its gate, so the rest of the pass cannot loop on the same verdict.
                continue
            next_n_jobs.append(job)

        if next_job is None:
            return None

        if next_job.model is None:
            raise ValueError(f"next_job.model is None ({next_job})")

        declined_head = (
            self._dispatch_holds.cycle_declines.get(str(next_job.id_)) if next_job.id_ is not None else None
        )
        if declined_head is not None:
            # The head's own dispatch was withheld this cycle, which is a fact about the card it would have
            # landed on. Resume the placement-order walk for work another card can take now, exactly as the
            # cap and cold-head sites do; the head's own gates are not re-asked, so nothing is charged twice.
            if declined_head.bucket is SlotDutyBucket.POST_PROCESSING_DEFER:
                # The head waits for the post-processing lane, which a job that fits beside the lane's work
                # does not delay, so its own card can still take such a job.
                behind = self._select_job_behind_post_processing_hold(next_job, next_n_jobs)
                if behind is not None:
                    behind_job, behind_process = behind
                    selection = NextJobAndProcess(
                        next_job=behind_job,
                        process_with_model=behind_process,
                        line_skip=LineSkip(displaced_job=next_job, reason="post_processing_hold"),
                    )
                    self._pending_line_skip = selection
                    return selection
            if declined_head.bucket is SlotDutyBucket.RESIDENCY_RECONCILIATION:
                run_job = self._select_dominant_run_job(
                    next_job,
                    next_n_jobs,
                    head_device_index=declined_head.device_index,
                )
                if run_job is not None:
                    selection = NextJobAndProcess(
                        next_job=run_job[0],
                        process_with_model=run_job[1],
                        line_skip=LineSkip(displaced_job=next_job, reason="dominant_run"),
                    )
                    self._pending_line_skip = selection
                    return selection
            return self._cross_card_selection(
                next_job,
                next_n_jobs,
                head_device_index=declined_head.device_index,
            )

        if (unserviceable_reason := self._unserviceable_job_reason(next_job)) is not None:
            if not information_only:
                self.executor.execute_commands(
                    (FaultJob(next_job, FaultCause.UNSERVICEABLE, unserviceable_reason),),
                )
            return None

        if self._card_runtimes:
            eligibility = self._card_eligibility(next_job)
            if not eligibility.eligible_card_indices:
                if not information_only:
                    self._fault_ineligible_job(next_job, eligibility)
                return None

        process_with_model = self.resident_process_for_job(next_job)
        # A slot busy with its own job may still be holding this model's weights on the device under an
        # earlier retention grant. Seating the head anywhere else would load a second copy of those same
        # weights; where that copy does not fit beside them, the retainer is the head's destination and the
        # head waits for it (the busy-slot handling below keeps the card fed with other resident work).
        retention_retainer = self._retention_affinity_retainer(next_job, process_with_model)
        if retention_retainer is not None:
            process_with_model = retention_retainer
        line_skip: LineSkip | None = None

        # On a multi-GPU host the head's resident process gives the card this dispatch would land on, so the
        # concurrency cap and exclusive hold are scoped to that card. An unattributed exclusive job still
        # suppresses every card through JobTracker's conservative fallback.
        target_card = self._dispatch_cap_card(next_job, process_with_model)
        jobs_in_progress_count = self._jobs_in_progress_in_cap_scope(target_card)
        max_jobs_allowed = self._max_jobs_in_progress_allowed(card=target_card, job=next_job)
        if jobs_in_progress_count >= max_jobs_allowed:
            exclusive_scope = target_card.device_index if target_card is not None else None
            if self._job_tracker.has_exclusive_job_in_progress(exclusive_scope):
                logger.debug(
                    "Dispatch held at the concurrency cap while an exclusive in-progress job requires isolation "
                    f"(jobs_in_progress={jobs_in_progress_count}, cap={max_jobs_allowed}).",
                )
            # The cap that stopped the head belongs to the head's card. Every other card has its own, so the
            # queue is walked on for work another card can take now; the head keeps its position and its
            # claim on the card it is waiting for.
            return self._cross_card_selection(
                next_job,
                next_n_jobs,
                head_device_index=process_with_model.device_index if process_with_model is not None else None,
            )

        if process_with_model is None:
            if next_job.model is None:
                raise ValueError(f"next_job.model is None ({next_job})")

            # The head's model may be resident only on a disaggregation-pinned sampler lane, which the dispatch
            # query excludes so no job is ever dispatched onto a pinned lane. That copy becomes dispatchable when
            # the pin releases (its disaggregated job's sampling finishes), so the head must wait for it rather
            # than fund a second copy that cannot fit beside the pinned residents.
            pinned_resident = self._pinned_lane_resident_for_job(next_job)

            # The head's model is not resident on any dispatchable process. Let a later already-resident job
            # bypass it so the card is not idle while the head is cold, but only within a bound: the affinity
            # skip window (a wall-clock budget from the job ttl plus a hard skip ceiling), keyed to the head's
            # identity and advanced only on committed dispatch. This covers both the forecast case (a preload is
            # already on the way) and the plain cold head during a preload-defer window; both are now bounded so
            # a head cannot age past its ttl behind a stream of resident work. The old perpetual-bypasser fear is
            # answered by the bound, not by refusing to bypass a non-forecast head. A pin-wait (the head's only
            # copy is on a disaggregation-pinned lane it is waiting to reuse) stays exempt: it is not funding a
            # fresh copy, so it bypasses unconditionally until the pin releases. When the window is spent (and no
            # pin-wait), the loop is skipped and dispatch falls through exactly as a non-forecast head does
            # today: the head keeps its slot claim and the room-making machinery runs, with no skips until it
            # dispatches.
            head_job_id = str(next_job.id_) if next_job.id_ is not None else None
            affinity_budget = affinity_budget_seconds(self._state.recent_job_ttl)
            within_affinity_budget = affinity_skip_allowed(
                self._affinity_skip_state,
                head_job_id,
                self._clock(),
                affinity_budget,
                _AFFINITY_MAX_SKIPS,
            )
            # Absolute age override: the affinity budget runs from the first bypass, not from pop, so a head
            # that aged in queue before its first skip could still be bypassed past a winnable window. Once the
            # head has waited more than the anti-starvation fraction of its ttl since pop, resident-model bypass
            # yields so its own preload runs (a pin-wait head stays exempt: it funds no fresh copy).
            if within_affinity_budget and self._head_aged_past_anti_starvation(next_job):
                within_affinity_budget = False
                self._note_anti_starvation_override(next_job)
            # While a whole-card residency claims the card, a foreign job must not be pulled forward onto it:
            # materialising another model there is precisely the weight eviction the residency was taken out
            # to prevent, and the job it would serve is one the queue can serve after the release. Only the
            # claimed model may still bypass, so a burst for it keeps flowing.
            pop_claim = self.whole_card_pop_claim()
            # A teardown residency held for a model other than the head's bars the head from loading at all
            # until it drains, and the only work that drains it is that model's own queued jobs. Those jobs
            # therefore bypass regardless of the affinity budget, on the same ground as the pin-wait exemption.
            # They do not fund a fresh copy, and the head was not going to run in the meantime, so no
            # bypass budget is being spent against it. A rung-1 run does not tear anything down, so the run's jobs
            # have no such claim here. Past the budget they reach the card through the ``dominant_run`` seat, which
            # is offered when the head's preload was declined by the budget (below) or the head's dispatch was
            # withheld by a residency gate. The pop-claim restriction above still applies.
            residency_bypass_models = {
                residency.model
                for _residency_device_index, residency in self._whole_card_ledger.teardown_held()
                if residency.model is not None and residency.model != next_job.model
            }
            if pinned_resident is not None or within_affinity_budget or residency_bypass_models:
                for candidate_job in next_n_jobs:
                    if candidate_job.model is None or candidate_job.model == next_job.model:
                        continue
                    if pop_claim is not None and candidate_job.model != pop_claim.model:
                        continue
                    if (
                        pinned_resident is None
                        and not within_affinity_budget
                        and candidate_job.model not in residency_bypass_models
                    ):
                        continue
                    # A degraded retry must run isolated (see the diversity path), so it is never a bypass target.
                    if self._job_tracker.is_degraded_dispatch_pending(candidate_job):
                        continue
                    candidate_process = self.resident_process_for_job(candidate_job)
                    if (
                        candidate_process is not None
                        and candidate_process.can_accept_job()
                        and not self._line_skip_seat_barred_by_rung(
                            candidate_job.model,
                            candidate_process,
                            beside_sampling_work=False,
                        )
                    ):
                        line_skip = LineSkip(displaced_job=next_job, reason="resident_bypass")
                        next_job = candidate_job
                        process_with_model = candidate_process
                        break

            if process_with_model is None and pinned_resident is None:
                # The budget declined the cold head's preload, and the room it needs can be held by a rung-1 run's
                # copy, which the sweep spares while the run has a next job. Left behind the head, the run's jobs
                # would keep the head waiting until the anti-starvation bound ends the run, and the card idles once
                # the skip budget is spent. The seat does not spend that budget.
                run_seat = self._dominant_run_seat_for_cold_head(next_job, next_n_jobs)
                if run_seat is not None:
                    selection = NextJobAndProcess(
                        next_job=run_seat[0],
                        process_with_model=run_seat[1],
                        line_skip=LineSkip(displaced_job=next_job, reason="dominant_run"),
                    )
                    self._pending_line_skip = selection
                    return selection

            if process_with_model is None:
                # The head is cold and stays that way this cycle. It names no card of its own, so nothing is
                # withheld from it by seating another card's already-resident work; resolved once here and
                # returned from each branch below, so the head's own handling (pin staging, missing-model
                # recovery) still runs first and unchanged.
                cross_card_selection = self._cross_card_selection(next_job, next_n_jobs, head_device_index=None)

                if pinned_resident is not None:
                    # The head's only resident copy is on a disaggregation-pinned sampler lane. Never fund a
                    # fresh preload (it cannot fit beside the pinned residents and would wedge the card); hold
                    # the head's queue position until the pin releases and the resident lane becomes
                    # dispatchable, then it dispatches onto that lane priced as already resident.
                    #
                    # Holding does not mean idling. A disaggregation-eligible head needs the component lane and
                    # the encode working set to produce its conditioning, not a free sampler, so that half of
                    # its pipeline can run against the pinned lane's sample rather than behind it. Admit it into
                    # the disaggregated pipeline now with no sampler; it binds the lane when the pin releases.
                    if not information_only and self._stage_ahead_of_pin_enabled:
                        await self._stage_head_ahead_of_pin(next_job, pinned_resident)
                    return cross_card_selection

                next_job_model = next_job.model
                if next_job_model is None:
                    raise ValueError(f"next_job.model is None ({next_job})")

                # The model is resident, but only on a card that cannot serve this job. Nothing is
                # missing, so the recovery must not run: expiring the entry would discard a truthful
                # residency and latch the missing-model flag against a card that is serving. The job needs
                # its own copy on an eligible card, which the preload pass admits.
                if self._resident_only_on_ineligible_cards(next_job):
                    return cross_card_selection

                # The model map records only loads that were sent. No entry means no preload went out (one the
                # budget deferred, or none yet), so nothing is stale to expire; a deferred head belongs to the
                # arbiter's starvation diagnostic and the structural-wedge reroute, which a latch would hide.
                if (
                    self._preload_delay_notified
                    or next_job_model not in self._horde_model_map.root
                    or self._horde_model_map.is_model_loading(next_job_model)
                    or information_only
                ):
                    return cross_card_selection
                await self._handle_process_missing(next_job)
                return cross_card_selection

        if not process_with_model.can_accept_job():
            # The head's own process is busy sampling its model, so the head cannot run yet. Rather than
            # idle a free inference process, fill it with a pending job for a *different* model already
            # resident there: a multi-threaded worker covers more distinct models per concurrent slot and
            # avoids duplicate-loading the head's model. The head keeps its queue position via the
            # line-skip. Falls through to None when nothing distinct is runnable (so a run of same-model
            # jobs still waits for the busy process rather than duplicating its model).
            diversity = self._select_idle_thread_diversity_job(next_job, next_n_jobs)
            if diversity is None:
                # Nothing distinct fits beside the head's busy lane. The head is waiting on that one card,
                # so the rest of the fleet is still free to take resident work from further down the queue.
                return self._cross_card_selection(
                    next_job,
                    next_n_jobs,
                    head_device_index=process_with_model.device_index,
                )
            diversity_job, diversity_process = diversity
            line_skip = LineSkip(displaced_job=next_job, reason="diversity")
            next_job = diversity_job
            process_with_model = diversity_process

        dispatch_scope = self._routing_device_index(process_with_model)
        if not self._job_tracker.is_admitted_exclusive(next_job) and self._exclusive_dispatch_suppression_active(
            dispatch_scope,
        ):
            if line_skip is not None or not self._head_takes_exclusive_claim(next_job, dispatch_scope):
                self._note_exclusive_dispatch_suppression(next_job, dispatch_scope)
                return None
            if not information_only:
                self._transfer_exclusive_claim_to_head(next_job, dispatch_scope)

        self._head_admission.clear_missing_model()

        if (
            not information_only
            and line_skip is None
            and not self._resident_whole_card_head_ready(next_job, process_with_model)
        ):
            # A head the establish-rate limiter withholds is stepped past here as the preload pass steps past it,
            # so a different model resident on a free lane runs while the head waits for the window. The diversity
            # fill above does not reach this case, because it runs only when the head's own lane is busy.
            governor_deferred = (
                self._whole_card_ledger.governor_deferred_head(
                    self._routing_device_index(process_with_model),
                    now=self._clock(),
                )
                == next_job.model
            )
            behind_governed_head = (
                self._select_idle_thread_diversity_job(next_job, next_n_jobs) if governor_deferred else None
            )
            if behind_governed_head is None:
                # The stall classifier re-derives most gates, but this one decides on the residency's live
                # teardown and drain, which no later read reproduces exactly; the pass's own record names it.
                if next_job.id_ is not None:
                    self._dispatch_holds.note_decline(
                        DispatchDecline(
                            job_id=str(next_job.id_),
                            bucket=SlotDutyBucket.WHOLE_CARD_CONVERGENCE,
                            device_index=process_with_model.device_index,
                            detail=(
                                "its whole-card residency has not yet cleared the card for it: the teardown is "
                                "incomplete or the freed memory has not finished draining"
                            ),
                        ),
                    )
                self._pending_line_skip = None
                return None
            line_skip = LineSkip(displaced_job=next_job, reason="diversity")
            next_job, process_with_model = behind_governed_head

        # Hold a would-be concurrent job back until the in-flight job(s) have made size-appropriate
        # headway, so two heavy models (or a batch / extra-large model) do not stack their loads and
        # activation peaks on the card and thrash a sampler into a watchdog teardown. The line-skip
        # bypass is exempt: it is a resident-model bypass or diversity fill that is already size-appropriate
        # and keeps the GPU fed while the displaced head waits on its own load. information_only look-ahead
        # is not gated here so callers still see the next job; the real dispatch path below enforces the hold.
        if (
            not information_only
            and line_skip is None
            and not self._concurrent_overlap_allowed(next_job, target_device_index=process_with_model.device_index)
        ):
            self._pending_line_skip = None
            return None

        next_job_and_process = NextJobAndProcess(
            next_job=next_job,
            process_with_model=process_with_model,
            line_skip=line_skip,
        )

        if line_skip is not None:
            self._pending_line_skip = next_job_and_process

        return next_job_and_process

    # ---- VRAM retention ---------------------------------------------------------------------------------
    # Grant policy, pricing, dispatch holds and evictions for weights left on the card across jobs. The state
    # and the pure arithmetic live in :mod:`horde_worker_regen.process_management.scheduling.ledgers.retention`;
    # what remains here needs the scheduler's other collaborators (budget, overhead model, metadata) or issues
    # unloads.

    @property
    def retention(self) -> RetentionLedger:
        """Session tallies and in-flight state for VRAM retention."""
        return self._retention

    def _commit_retention_verdict(
        self,
        next_job: ImageGenerateJobPopResponse,
        model: str,
        process_with_model: HordeProcessInfo,
        *,
        evict_other_model: bool,
    ) -> bool:
        """Settle retention for a dispatch committing now; returns whether its weights stay resident afterwards.

        The reuse is counted first. A monolithic dispatch then evicts any other model the slot retains before it
        loads, so the verdict prices the card the job will actually run on; a disaggregated sampler binds its lane
        because the lane already holds its model, so there is nothing to evict. The dispatch is recorded last
        because the gate asks what the slot ran previously.
        """
        self._retention.note_reuse_if_retained(process_with_model, model)
        if evict_other_model:
            self.evict_retained_resident_for_model_change(process_with_model, model)
        keep_resident = self._should_keep_model_resident(
            next_job,
            process_with_model=process_with_model,
            device_index=self._routing_device_index(process_with_model),
        )
        self._retention.record_slot_dispatch(process_with_model.process_id, model)
        return keep_resident

    def _should_keep_model_resident(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
        *,
        process_with_model: HordeProcessInfo,
        device_index: int | None,
    ) -> bool:
        """Whether ``dispatched_job``'s model should stay resident in VRAM after it runs.

        Granted on evidence, never assumed: the actuation must be live, the budget on, the driver not paging, the
        card HEALTHY, the slot's trailing dispatches must contain this model, and the card total must absorb the
        job's peak beside what the card already carries. The measured admission floor is deliberately not
        re-checked: retaining materialized weights adds no bytes, and a measured veto here only reintroduces
        committed-figure noise. Even when granted, hordelib's overflow guard remains the backstop.

        Where the weights belong to a rung-1 run that has a next job (:meth:`_weights_belong_to_dominant_run`), the
        governor gate does not apply. The pressure the
        governor reads is often the run's own retained copy beside a sibling's job, and the reclaim ladder
        answers pressure by evicting idle residents elsewhere, so dropping the run's weights would only make the
        next job reload them. The same holds for a model that holds the card's rung-2 residency and whose next job is
        its own (:meth:`_rung_two_holder_has_next_job`). It is alone on the card, so the pressure comes from its own
        copy and the card does not hold anything else that can be reclaimed.

        Such a holder's job that fails the static fit is priced again at its partial-load seat
        (:meth:`_holder_seat_retention`). A checkpoint too large for the card to hold whole samples in that seat,
        and the kept copy is part of the seat.
        """
        model = dispatched_job.model
        if model is None:
            return False
        if self._runtime_config.bridge_data.legacy_comfy_vram_unload is True:
            return self._deny_retention(
                model,
                process_with_model,
                RetentionDenialReason.ACTUATION_DISABLED,
                "actuation disabled (legacy_comfy_vram_unload): the child unloads at end of prompt regardless",
            )
        if not self._budget_active():
            self._retention.note_denial(RetentionDenialReason.BUDGET_INACTIVE)
            return False
        if self._retention.wddm_paging_active:
            return self._deny_retention(
                model,
                process_with_model,
                RetentionDenialReason.WDDM_PAGING,
                "WDDM paging verdict active",
            )
        governor_state = self.governor_state(device_index)
        rung_two_holder = self._rung_two_holder_has_next_job(
            model,
            device_index=device_index,
            dispatched_job=dispatched_job,
        )
        if (
            governor_state is not GovernorState.HEALTHY
            and not rung_two_holder
            and not self._weights_belong_to_dominant_run(
                model,
                device_index=device_index,
                dispatched_job=dispatched_job,
            )
        ):
            return self._deny_retention(
                model,
                process_with_model,
                RetentionDenialReason.GOVERNOR_STATE,
                f"governor: card {governor_state.value} (the reclaim ladder holds priority over new residents)",
            )
        residency_names_model = self._whole_card_ledger.holds_model_on_card(model, device_index)
        # A held residency advertises this model alone, so the slot's next job is this model by construction.
        # That is the repeat evidence, from the first job. The next job's encode still pages part of a kept copy out
        # to seat the encoder. That job's load moves back only the paged part, which is less than its whole upload
        # when the copy is not kept.
        pending_models = self._pending_models_besides(dispatched_job)
        displacing = self._displacing_pending_models(pending_models, besides=process_with_model)
        if not residency_names_model and not self._retention.slot_has_repeat_evidence(
            process_with_model.process_id,
            model,
            pending_models=pending_models,
            displacing_pending_models=displacing,
        ):
            source = (
                f"pending job(s) for {', '.join(sorted(set(displacing)))} will need a lane freed"
                if displacing
                else f"no pending job names it and this slot's last {retention.RETENTION_REPEAT_EVIDENCE_DISPATCHES} "
                f"dispatch(es) did not run it"
            )
            return self._deny_retention(
                model,
                process_with_model,
                RetentionDenialReason.NO_REPEAT_EVIDENCE,
                f"no repeat evidence: {source}",
            )
        fit = self._retention_fit(
            dispatched_job,
            target=process_with_model,
            device_index=device_index,
            include_target_retained=True,
        )
        if isinstance(fit, RetentionUnpriceable):
            if fit.detail is None:
                self._retention.note_denial(fit.reason)
                return False
            return self._deny_retention(model, process_with_model, fit.reason, fit.detail)
        granted = fit.granted
        reason = fit.describe()
        if not granted and rung_two_holder:
            seat = self._holder_seat_retention(dispatched_job, fit, device_index=device_index)
            if seat is not None:
                granted, reason = seat
        self._log_retention_decision(
            model,
            process_with_model,
            granted=granted,
            reason=reason,
            denial_reason=None if granted else RetentionDenialReason.STATIC_FIT,
        )
        return granted

    def _rung_two_holder_has_next_job(
        self,
        model: str,
        *,
        device_index: int | None,
        dispatched_job: ImageGenerateJobPopResponse,
    ) -> bool:
        """Whether ``model`` holds the card's rung-2 residency and the card's next job is its own.

        ``device_index`` is the routing key (None on a single card), which is also the whole-card ledger's key. The
        next job is read through :func:`pricing.model_has_next_job`, the same rule that keeps a rung-1 run's copy.
        The job being dispatched now is left out. The standing claim counts because, while it stands, the worker
        asks for this model alone. A queued job of another model waits for the residency to end whether or not the
        copy is kept. A grant is wrong only when another job for the model does not arrive, and that costs one
        eviction.
        """
        if not any(
            index == device_index and state.model == model for index, state in self._whole_card_ledger.teardown_held()
        ):
            return False
        return pricing.model_has_next_job(self.snapshot(), model, besides_job_id=str(dispatched_job.id_))

    def _holder_seat_retention(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
        fit: RetentionFit,
        *,
        device_index: int | None,
    ) -> tuple[bool, str] | None:
        """The grant verdict and its log reason for a rung-2 holder's job priced at its partial-load seat.

        The seat is :func:`pricing.partial_seat_mb` at the fallback weight share, as :meth:`_residency_head_need_mb`
        prices a residency head, against the static fit's room and noise. None when the job does not have a seat (a
        LoRA job, or any job on a card whose driver is paging), so the static verdict stands.
        """
        model = dispatched_job.model
        if model is None or fit.predicted_mb is None:
            return None
        baseline = self._model_metadata.get_baseline(model)
        seat_mb = pricing.partial_seat_mb(
            self.snapshot(),
            dispatched_job,
            str(baseline) if baseline is not None else None,
            device_index=device_index,
            weight_fraction=pricing.PARTIAL_SEAT_FALLBACK_WEIGHT_FRACTION,
        )
        if seat_mb is None:
            return None
        available_mb = fit.effective_available_mb
        granted = seat_mb + fit.noise_mb <= available_mb
        reason = (
            f"seat: rung-2 holder's partial-load seat {seat_mb:.0f} + noise {fit.noise_mb:.0f} "
            f"vs {available_mb:.0f}MB (static peak {fit.predicted_mb} did not fit, {fit.describe()})"
        )
        return granted, reason

    def _pending_models_besides(self, dispatched_job: ImageGenerateJobPopResponse) -> tuple[str, ...]:
        """The models of the popped jobs still awaiting dispatch, with ``dispatched_job`` itself left out.

        The dispatch committing now can still sit in the pending set on the tick it commits, and counted it
        would be its own successor.
        """
        return tuple(
            job.model
            for job in self._job_tracker.jobs_pending_inference
            if job.model is not None and job.id_ != dispatched_job.id_
        )

    def _displacing_pending_models(self, models: Iterable[str], *, besides: HordeProcessInfo) -> tuple[str, ...]:
        """The pending models that will need a lane freed: held by no lane but ``besides``, beyond the free lanes.

        A pending job for a model some other lane holds routes to that lane, and one a free lane (holding nothing)
        can take displaces nobody; only the unhomed models left over once the free lanes are spoken for are
        evidence against keeping ``besides`` occupied. Counting free lanes is what keeps a cold start from refusing
        every grant: with every lane empty nothing needs freeing, and a refusal would drop a copy that then reads
        as unhomed at the next decision.
        """
        held_elsewhere: set[str] = set()
        free_lanes = 0
        for process_info in self._process_map.values():
            if (
                process_info.process_type != HordeProcessType.INFERENCE
                or process_info.process_id == besides.process_id
            ):
                continue
            if process_info.loaded_horde_model_name is None:
                free_lanes += 1
            else:
                held_elsewhere.add(process_info.loaded_horde_model_name)
        unhomed = [name for name in dict.fromkeys(models) if name not in held_elsewhere]
        return tuple(unhomed[free_lanes:])

    def _deny_retention(
        self,
        model: str,
        process_with_model: HordeProcessInfo,
        reason: RetentionDenialReason,
        detail: str,
    ) -> bool:
        """Log and tally a refused grant; always False so a gate can ``return`` it."""
        self._log_retention_decision(model, process_with_model, granted=False, reason=detail, denial_reason=reason)
        return False

    def _log_retention_decision(
        self,
        model: str,
        process_with_model: HordeProcessInfo,
        *,
        granted: bool,
        reason: str,
        denial_reason: RetentionDenialReason | None = None,
    ) -> None:
        """Emit the per-dispatch retention verdict with the gate figures that produced it, and tally it."""
        if granted:
            self._retention.note_grant()
        elif denial_reason is not None:
            self._retention.note_denial(denial_reason)
        logger.debug(
            f"VRAM retention for {model} on process {process_with_model.process_id}: "
            f"{'granted' if granted else 'denied'} ({reason})",
        )

    def _retention_fit(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        target: HordeProcessInfo,
        device_index: int | None,
        include_target_retained: bool,
    ) -> RetentionFit | RetentionUnpriceable:
        """Price ``job``'s peak against the card total net of everything retention must charge.

        Shared by the grant gate and the dispatch hold, so the two can never disagree about what fits beside the
        card's retained residents. Nothing here reads measured free VRAM: the gate must hold when the driver's free
        figure cannot be trusted (WDDM demand-paging), so it prices from the reported total, a figure the driver
        cannot misreport under pressure.

        The total is charged the static tenants, the retained residents, the in-flight commitments and the card's
        standing foreign floor (the learned floor or the managed text backend's footprint, whichever is larger).
        Retention cannot page the floor out, and a total-based fit sees it nowhere else. It is read through
        :meth:`current_foreign_floor_mb`, the accessor the ceiling and the other floor readers share, and kept
        out of the static charges so the log line states it as its own figure.
        """
        model = job.model
        if model is None:
            return RetentionUnpriceable(RetentionDenialReason.STATIC_FIT, None)
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        if total_vram_mb is None:
            return RetentionUnpriceable(RetentionDenialReason.STATIC_FIT, None)
        baseline = self._model_metadata.get_baseline(model)
        static_charges_mb = self._retention_static_charges_mb(
            job,
            baseline,
            process_with_model=target,
            device_index=device_index,
        )
        if static_charges_mb is None:
            return RetentionUnpriceable(
                RetentionDenialReason.UNPRICEABLE,
                "static: sibling contexts present but per-context overhead not yet measured",
            )
        retained_resident_mb = self._retained_resident_charges_mb(
            job,
            model,
            process_with_model=target,
            device_index=device_index,
            include_target_retained=include_target_retained,
        )
        if retained_resident_mb is None:
            return RetentionUnpriceable(
                RetentionDenialReason.UNPRICEABLE,
                "static: a retained resident holds the card but its weight footprint is unpriceable",
            )
        committed_reserve_mb = self._committed_vram_reserve_mb(device_index=device_index)
        foreign_floor_mb = max(0.0, self.current_foreign_floor_mb(device_index) or 0.0)
        static_verdict = self._vram_budget.check_job(
            job,
            baseline,
            total_vram_mb - static_charges_mb - retained_resident_mb - foreign_floor_mb,
            committed_reserve_mb=committed_reserve_mb,
            disaggregated=self._is_disaggregation_class_eligible(job),
        )
        return RetentionFit(
            predicted_mb=static_verdict.predicted_mb,
            noise_mb=self.card_admission_margin_mb(device_index, total_vram_mb),
            total_vram_mb=total_vram_mb,
            static_charges_mb=static_charges_mb,
            retained_resident_mb=retained_resident_mb,
            committed_reserve_mb=committed_reserve_mb,
            foreign_floor_mb=foreign_floor_mb,
        )

    def _fits_beside_retained_residents(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        target: HordeProcessInfo,
        device_index: int | None,
        include_target_retained: bool = True,
    ) -> bool | None:
        """Whether loading ``job`` onto ``target`` fits the card beside every retained resident.

        The grant arithmetic asked in the other direction: a retained resident is a priced occupant a fresh load
        may not race. None when the fit cannot be judged on evidence (budget off, no reported total, an
        unpriceable tenant, or no peak estimate); callers treat None as no verdict.
        """
        fit = self._judged_retention_fit(
            job,
            target=target,
            device_index=device_index,
            include_target_retained=include_target_retained,
        )
        return None if fit is None else fit.granted

    def _judged_retention_fit(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        target: HordeProcessInfo,
        device_index: int | None,
        include_target_retained: bool,
    ) -> RetentionFit | None:
        """The retention fit for loading ``job`` onto ``target``, or None when it cannot be judged on evidence."""
        if job.model is None or not self._budget_active():
            return None
        fit = self._retention_fit(
            job,
            target=target,
            device_index=device_index,
            include_target_retained=include_target_retained,
        )
        if isinstance(fit, RetentionUnpriceable) or fit.predicted_mb is None:
            return None
        return fit

    def _retention_static_charges_mb(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
        baseline: str | None,
        *,
        process_with_model: HordeProcessInfo,
        device_index: int | None,
    ) -> float | None:
        """VRAM (MB) the static fit must charge on top of the job's own sampling peak, or None when unpriceable.

        Four of the worker's own tenants share the card with retained weights yet are invisible to the peak
        estimate and to the committed ledger at grant time (the standing foreign floor is the fit's fifth charge,
        taken in :meth:`_retention_fit`): sibling CUDA contexts (charged at the measured marginal per-context cost;
        unpriceable when contexts exist but none has been measured), idle lanes' held component caches at their
        measured device reservation, the part of a concurrently cleared sibling's materialisation the ledger does
        not yet carry, and the job's own post-processing chain, which runs while the weights are held and enters
        the ledger one dispatch too late.
        """
        charges_mb = 0.0
        sibling_contexts = sibling_context_count(
            self._process_map.values(),
            target_id=process_with_model.process_id,
            device_index=device_index,
            safety_on_gpu=self._safety_on_gpu_permitted and not self._process_lifecycle.is_safety_gpu_paused,
        )
        if sibling_contexts > 0:
            override_mb = self._config_overhead_override_mb()
            per_context_mb = self._overhead.marginal_mb(config_override_mb=override_mb, device_index=device_index)
            if per_context_mb is None:
                per_context_mb = self._overhead.per_process_mb(
                    config_override_mb=override_mb,
                    device_index=device_index,
                )
            if per_context_mb <= 0:
                return None
            charges_mb = sibling_contexts * per_context_mb

        if dispatched_job.payload.post_processing:
            own_post_processing_mb = learned_post_process_vram_mb(
                self._footprint_store,
                dispatched_job,
                predict_job_post_processing_vram_mb(dispatched_job, baseline),
                card_total_gb=self._footprint_card_gb(device_index),
            )
            if own_post_processing_mb is not None:
                charges_mb += max(0.0, own_post_processing_mb)

        charges_mb += idle_lane_component_charges_mb(
            self._process_map.values(),
            target_id=process_with_model.process_id,
            device_index=device_index,
        )
        concurrent_grant_mb = self._concurrent_clearance_grant_charges_mb(
            process_with_model=process_with_model,
            device_index=device_index,
        )
        if concurrent_grant_mb is None:
            return None
        return charges_mb + concurrent_grant_mb

    def _concurrent_clearance_grant_charges_mb(
        self,
        *,
        process_with_model: HordeProcessInfo,
        device_index: int | None,
    ) -> float | None:
        """VRAM (MB) a sibling's imminent lease window will materialise beside these retained weights.

        With more than one lease slot two grants can each fit "alone" and jointly overflow the card. Only what the
        shared ledger does not already carry is charged: a staged sibling has booked its encode working set and
        nothing else, so the rest of its materialisation is charged here; a sibling already inside its window had
        its reservation upgraded at clearance and is left to the ledger. None when a staged job cannot be priced.
        """
        if not self._runtime_config.bridge_data.gpu_sampling_lease_enabled:
            return 0.0
        charges_mb = 0.0
        for process_info in self._process_map.values():
            if process_info.process_id == process_with_model.process_id:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if process_info.last_process_state != HordeProcessState.INFERENCE_PRIMED:
                continue
            staged_job = process_info.current_inference_job()
            if staged_job is None or staged_job.model is None:
                continue
            staged_baseline = self._model_metadata.get_baseline(staged_job.model)
            materialisation_mb = (
                predict_job_sampler_only_vram_mb(staged_job, staged_baseline)
                if self._is_disaggregation_class_eligible(staged_job)
                else predict_job_sampling_vram_mb(staged_job, staged_baseline)
            )
            if materialisation_mb is None:
                return None
            charges_mb += max(0.0, materialisation_mb - pricing.staging_charge_mb(staged_baseline))
        return charges_mb

    def _retained_resident_charges_mb(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
        dispatched_model: str,
        *,
        process_with_model: HordeProcessInfo,
        device_index: int | None,
        include_target_retained: bool = True,
    ) -> float | None:
        """VRAM (MB) of weights other grants already hold on the card, priced by this scheduler's footprint model."""
        return retained_resident_charges_mb(
            self._process_map.values(),
            target_id=process_with_model.process_id,
            dispatched_model=dispatched_model,
            device_index=device_index,
            include_target_retained=include_target_retained,
            footprint_mb=lambda process_info, retained_model: self._retained_resident_footprint_mb(
                dispatched_job,
                process_info,
                retained_model,
            ),
        )

    def _retained_resident_footprint_mb(
        self,
        dispatched_job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        retained_model: str,
    ) -> float | None:
        """VRAM (MB) the weights ``process_info`` retains occupy, or None when unpriceable.

        A whole-job residency is charged the model's full resident footprint, keyed on the baseline alone since
        weights do not scale with job shape. A disaggregated sampler's residency is its UNet alone, from the
        checkpoint's component-identity sidecar: its text encoders ran in the encode service and its VAE in the
        image lane, and charging the whole checkpoint would collapse the co-residency disaggregation exists to
        buy. An unreadable sidecar returns None rather than falling back to that over-charge.
        """
        if process_info.retained_resident_component_only:
            sidecar = self._read_component_sidecar(retained_model)
            if sidecar is None:
                return None
            return predict_job_unet_only_ram_mb(sidecar.residual_tensor_bytes)
        return predict_job_footprint_mb(dispatched_job, self._model_metadata.get_baseline(retained_model))

    def _retained_resident_dispatch_holds(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> bool:
        """Whether this dispatch must wait for sibling retained weights to leave the card before it loads.

        Weights another slot holds across jobs are as real a tenant as a sampling peak, and nothing else in the
        dispatch path prices them. Where the load fits only once they are gone, the idle ones are evicted through
        the reclaim actuator and the dispatch holds until the child's own reports evidence the room is back: the
        residency tracking clears the moment the unload is sent, so a dispatch trusting it would load into memory
        still occupied by the copy it asked for back. The slot's own retained weights are not charged, since a
        cross-model dispatch onto it is evicted ahead of START_INFERENCE by
        :meth:`evict_retained_resident_for_model_change`.
        """
        device_index = self._routing_device_index(process_with_model)
        self._retention.prune_confirmed_evictions(
            self._process_map,
            self._horde_model_map,
            measured_free_mb=lambda p: self._measured_free_vram_mb(device_index=self._routing_device_index(p)),
        )
        if not self._retained_resident_hold_applies(next_job, process_with_model):
            return False
        if self._retention.eviction_pending(self._process_map, device_index):
            self._note_retention_dispatch_hold(next_job, reclaiming=True)
            return True
        reclaiming = self._evict_retained_residents_for_dispatch(process_with_model, device_index=device_index)
        self._note_retention_dispatch_hold(next_job, reclaiming=reclaiming)
        return True

    def _retained_resident_hold_applies(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> bool:
        """Whether this dispatch cannot yet load beside the card's retained residents. Read-only.

        The condition :meth:`_retained_resident_dispatch_holds` acts on, without the actuation, so the stall
        diagnostic can name the wait without evicting anything. A dispatch onto the slot that already retains this
        model loads nothing and is never held. The hold applies only when the retained residents decide the fit.
        Where the load does not fit even with their charge returned, evicting them cannot make it fit, so the
        weights stay and the dispatch stands on the measured admission gate.
        """
        model = next_job.model
        if model is None:
            return False
        device_index = self._routing_device_index(process_with_model)
        if self._retention.eviction_pending(self._process_map, device_index):
            return True
        if process_with_model.retained_resident_model == model:
            return False
        if not sibling_retained_resident_present(
            self._process_map.values(),
            target_id=process_with_model.process_id,
            device_index=device_index,
        ):
            return False
        fit = self._judged_retention_fit(
            next_job,
            target=process_with_model,
            device_index=device_index,
            include_target_retained=False,
        )
        return fit is not None and fit.retained_residents_decide

    def _note_retention_dispatch_hold(self, next_job: ImageGenerateJobPopResponse, *, reclaiming: bool) -> None:
        """Disclose (throttled) that a dispatch is waiting for retained weights to come back off the card."""
        suppressed = self._diagnostics.suppressed_count(
            "retained_resident_dispatch_hold",
            (str(next_job.id_), reclaiming),
        )
        if suppressed is None:
            return
        detail = (
            "idle retained weights are being returned to the card"
            if reclaiming
            else "waiting for the retained weights already asked back to leave the device"
        )
        logger.opt(colors=True).info(
            "<fg #f0beff>Holding dispatch of {} until the card's retained residents fit beside it: {}.</>",
            next_job.model,
            detail,
        )

    def _evict_retained_residents_for_dispatch(
        self,
        target: HordeProcessInfo,
        *,
        device_index: int | None,
    ) -> bool:
        """Return idle siblings' retained weights to the card for ``target``'s load; True if any unload issued.

        A busy retainer is left alone: its weights go back when its job ends, and the dispatch keeps holding.
        """
        issued = False
        for process_info in list(self._process_map.values()):
            if process_info.process_id == target.process_id:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if self._issue_retention_eviction(process_info, device_index=device_index):
                issued = True
        return issued

    def _issue_retention_eviction(self, process_info: HordeProcessInfo, *, device_index: int | None) -> bool:
        """Ask one idle slot's retained weights back through the reclaim actuator, tracked until evidenced.

        Every owner of a retention eviction goes through here, so the actuation and its in-flight record cannot
        come apart. The record holds a dispatch on this card until the child's own reports evidence the free.
        Weights that belong to a rung-1 run with a next job (:func:`pricing.copy_belongs_to_dominant_run`) stay,
        as they do in the sweep, and the run's end returns them.
        """
        retained_model = process_info.retained_resident_model
        if retained_model is None or not process_info.can_accept_job():
            return False
        if pricing.copy_belongs_to_dominant_run(
            self.snapshot(), retained_model, self._routing_device_index(process_info)
        ):
            return False
        reserved_baseline_mb = (
            float(process_info.process_reserved_mb) if process_info.process_reserved_mb is not None else None
        )
        if not self.unload_idle_model(process_info.process_id, device_index):
            return False
        self._retention.record_pending_eviction(
            process_info.process_id,
            PendingRetentionEviction(
                model=retained_model,
                reserved_baseline_mb=reserved_baseline_mb,
                device_free_baseline_mb=self._measured_free_vram_mb(device_index=device_index),
            ),
        )
        return True

    def _revoke_stale_retentions_under_pressure(self, device_index: int) -> None:
        """Give back this card's retained weights whose predicted successor never turned up.

        Re-asking the issuance question cannot refute a live grant, since its own dispatch heads the slot's
        history; only the successor failing to arrive can, which is what the hold age measures. A hold the traffic
        keeps coming back for resets its age on every reuse and is never touched. This is not a second reclaim
        ladder: genuine saturation is the verified ladder's to resolve, and retained residents are already
        first-class candidates for it. Busy slots are never touched.
        """
        scoped_device_index = device_index if self._multi_gpu_routing_active else None
        for process_info in list(self._process_map.values()):
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if scoped_device_index is not None and process_info.device_index != scoped_device_index:
                continue
            retained_model = process_info.retained_resident_model
            if retained_model is None or not self._retention.hold_is_stale(process_info):
                continue
            if not self._issue_retention_eviction(process_info, device_index=scoped_device_index):
                continue
            self._retention.note_revoke()
            logger.info(
                f"Revoking the retained copy of {retained_model} on process {process_info.process_id}: the card "
                f"has been off HEALTHY for {retention.RETENTION_PRESSURE_REVOKE_SECONDS:.0f}s and no job has come "
                f"back for those weights in {retention.RETENTION_STALE_HOLD_SECONDS:.0f}s.",
            )

    def _return_released_teardown_copies_for_head(
        self,
        head_job: ImageGenerateJobPopResponse,
        *,
        device_index: int | None,
    ) -> bool:
        """Unload a released rung-2 residency's retained copies from the card and report whether any unload issued.

        Called when the growth hold declines the preload of the queue head. A holder's copy is retained past the
        governor gate because the next job popped is the holder's while its pop claim stands, and such a copy can
        hold the card under the governor's soft floor for as long as it is loaded. After the release the claim has
        ended and the re-entry cooldown keeps the model out of the offer, so the copy does not have a next job.
        The growth hold still declines every other model's preload for the pressure that the copy causes, and the
        budget step that reclaims idle weights runs only for a preload that passed the hold. Unloading the copy
        here lets the hold release on the card's next healthy readings.

        The lanes come from :meth:`released_teardown_copies`, which does not report any lane on a host with more
        than one card. The released model's return is not paced there, so its next job can arrive at once and
        reuse the copy. A retained copy that was not left by a released residency is not returned here. It stays
        until its slot is asked for or the stale-hold sweep takes it
        (:meth:`_revoke_stale_retentions_under_pressure`). :meth:`_issue_retention_eviction` skips a lane that
        cannot accept a job, and the lane is tried again on a later pass.
        """
        issued = False
        for process_id in sorted(self.released_teardown_copies().process_ids):
            process_info = self._process_map.get(process_id)
            if process_info is None or self._routing_device_index(process_info) != device_index:
                continue
            retained_model = process_info.retained_resident_model
            if retained_model is None or retained_model == head_job.model:
                continue
            if not self._issue_retention_eviction(process_info, device_index=device_index):
                continue
            issued = True
            logger.info(
                f"Unloading the retained copy of {retained_model} on process {process_id} from the card. Its "
                f"whole-card residency was released, and the growth hold declined the preload of queued job "
                f"{str(head_job.id_)[:8]} ({head_job.model}).",
            )
        return issued

    def evict_retained_resident_for_model_change(
        self,
        process_info: HordeProcessInfo,
        dispatched_model: str,
    ) -> bool:
        """Return a slot's retained weights to the card before it loads a different model; True if issued.

        Without this a cross-model dispatch onto a retaining slot would materialise the new weights beside the old
        ones. The unload is issued on the same pipe ahead of START_INFERENCE so the child frees before it loads,
        rather than trusting the child's own free view, which is untruthful under WDDM in exactly this regime. A
        same-model dispatch is the retention case proper and is left alone.
        """
        retained_model = process_info.retained_resident_model
        if retained_model is None or retained_model == dispatched_model:
            return False
        if not process_info.safe_send_message(
            HordeControlModelMessage(
                control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM,
                horde_model_name=retained_model,
            ),
        ):
            return False
        process_info.note_vram_unload_sent()
        self._retention.note_evicted_unused(process_info)
        process_info.clear_retained_resident()
        self._record_churn("vram_eviction")
        logger.info(
            f"Evicting retained model {retained_model} from VRAM on process {process_info.process_id} "
            f"before it loads {dispatched_model}",
        )
        return True

    # ---- end VRAM retention -----------------------------------------------------------------------------

    def pp_sampling_coresidency_affordable(
        self,
        *,
        sampling_peak_mb: float | None,
        pp_reserve_mb: float,
        device_index: int | None = None,
    ) -> bool:
        """Whether a sampling job and a post-processing chain can run on this card at the same time.

        Static accounting against the card's reported total (the driver's free figure is untrustworthy
        under WDDM demand-paging, precisely the failure this predicate prevents): the sampling peak, the
        chain's estimated peak, every extra live GPU context, and the configured reserve must all fit
        together. On a card where they cannot, co-running the two silently demand-pages both (sampling
        collapses to a fraction of its rate for the whole overlap), so the dispatch gates time-slice the
        card instead: whichever side arrives second waits for the first to finish. Unknown figures (no
        total, no peak estimate, unmeasured context cost) leave co-running allowed: this gate only ever
        restricts on evidence.
        """
        if sampling_peak_mb is None or pp_reserve_mb <= 0:
            return True
        total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        if total_vram_mb is None:
            return True
        override_mb = self._config_overhead_override_mb()
        per_context_mb = self._overhead.marginal_mb(config_override_mb=override_mb, device_index=device_index)
        if per_context_mb is None:
            per_context_mb = self._overhead.per_process_mb(config_override_mb=override_mb, device_index=device_index)
        if per_context_mb <= 0:
            return True
        safety_context = 1 if self._safety_on_gpu_permitted and not self._process_lifecycle.is_safety_gpu_paused else 0
        extra_contexts = (
            max(0, self._process_map.num_loaded_inference_processes(device_index=device_index) - 1) + safety_context
        )
        return (
            total_vram_mb
            - self._vram_budget.reserve_mb
            - sampling_peak_mb
            - pp_reserve_mb
            - extra_contexts * per_context_mb
            >= 0
        )

    def max_in_progress_sampling_peak_mb(
        self,
        *,
        lane_holds_clearance: Callable[[HordeProcessInfo], bool] | None = None,
    ) -> float | None:
        """The largest sampling peak (MB) among jobs currently in progress, or None when idle.

        Each job's static sampling peak is raised by any learned SAMPLE-stage watermark for its footprint before
        the maximum is taken, so the post-processing co-residency gate this feeds prices in-flight sampling from
        measured activation high-waters, not a seed the hardware has already overshot.

        ``lane_holds_clearance`` reports whether a job's lane has been cleared to sample. A dispatched job whose
        lane holds no sampling slot contributes nothing, because it has only its encode working set on the card
        (plus its weights under a two-phase stage grant) and its sample clearance waits for any pending
        post-processing chain to drain. Charging its full peak would hold that chain behind a sample that cannot
        start until the chain is done, a mutual wait that only the child's lease-acquire timeout breaks by
        sampling unpriced. The measured admission the chain takes next prices what the staged child holds. None
        charges every in-progress job, which is the reading for a worker without the clearance lease.
        """
        peaks: list[float] = []
        for job in self._job_tracker.jobs_in_progress:
            if job.model is None:
                continue
            if lane_holds_clearance is not None:
                lane = self._process_map.process_running_job(job)
                if lane is not None and not lane_holds_clearance(lane):
                    continue
            baseline = self._model_metadata.get_baseline(job.model)
            static_peak_mb = predict_job_sampling_vram_mb(job, baseline)
            if static_peak_mb is None:
                continue
            peaks.append(
                self._learned_sampling_peak_mb(
                    job,
                    baseline,
                    static_seed_mb=static_peak_mb,
                    stage=FootprintStage.SAMPLE,
                    device_index=self._job_card_index(job, None),
                ),
            )
        if not peaks:
            return None
        return max(peaks)

    def estimate_disaggregated_sampling_peak_mb(
        self, job_info: HordeJobInfo, device_index: int | None
    ) -> float | None:
        """Return a disaggregated job's estimated sampling-phase peak VRAM (MB), or None when unavailable.

        Injected into the disaggregation orchestrator's concurrent-sampling gate. Charges the whole-job
        sampling peak (:func:`predict_job_sampling_vram_mb`, weights plus the per-step activation working set),
        a deliberately conservative monolithic bound for v1 rather than the leaner sampler-only figure: the gate
        arbitrates whether two activation peaks may over-commit the card, and erring high there defers a second
        sampler that would otherwise drive the device into WDDM demand-paging. The static figure is the seed of a
        learned SAMPLE_ISOLATED-stage estimate (the disaggregated UNet-only sampler's own key, distinct from the
        monolithic whole-job SAMPLE key), so a measured isolated-sampler high-water for this (baseline,
        resolution, platform) raises the booked peak above the seed and never below it. None (no model, or no
        estimate) leaves the gate to admit, so a missing estimate never wedges the pipeline.
        """
        job = job_info.sdk_api_job_info
        if job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        static_peak_mb = predict_job_sampling_vram_mb(job, baseline)
        if static_peak_mb is None:
            return None
        return self._learned_sampling_peak_mb(
            job,
            baseline,
            static_seed_mb=static_peak_mb,
            stage=FootprintStage.SAMPLE_ISOLATED,
            device_index=device_index,
        )

    def estimate_disaggregated_decode_spike_mb(self, job_info: HordeJobInfo) -> float | None:
        """Return a disaggregated job's VAE tiled-decode activation spike (MB), or None if unsizable.

        Injected into the disaggregation orchestrator's decode gate. The bounded tiled-decode activation working
        set (:func:`predict_job_decode_spike_mb`, the same figure the lane co-residency charge derives from) is
        the concurrent device commitment a decode adds while a sibling samples. None (no model, or a pinned
        hordelib that predates the decode-spike figure) prices the decode as unpriced, so the gate then only
        withholds a decode onto an already over-committed card rather than charging a phantom cost.
        """
        job = job_info.sdk_api_job_info
        if job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        return predict_job_decode_spike_mb(job, str(baseline) if baseline is not None else None)

    def _vae_lane_decode_spike_charge_mb(self, *, device_index: int | None) -> float:
        """The VAE lane's concurrent decode spike (MB) to reserve out of sampling headroom, 0 when off-card.

        Under disaggregation the image lane VAE-decodes the previous job's latent while a sampler runs, so that
        bounded tiled-decode activation is a real concurrent device commitment that must not be handed to a
        second sampler. Charged only while the lane is enabled and on the GPU; sized from an in-flight job's
        bounded decode-spike estimate (via :meth:`_disaggregation_sibling_charge_mb`, which itself falls back to
        the conservative full lane quota when the pinned hordelib predates the decode-spike figure). Zero when
        no in-flight job can size it, so the headroom is never charged a phantom lane spike.
        """
        if not self._process_lifecycle.vae_lane_enabled() or self._process_lifecycle.is_vae_lane_gpu_paused:
            return 0.0
        if self._process_map.num_vae_lane_processes(device_index=device_index) <= 0:
            return 0.0
        for job in self._job_tracker.jobs_in_progress:
            if job.model is None:
                continue
            return self._disaggregation_sibling_charge_mb(
                job,
                self._model_metadata.get_baseline(job.model),
                device_index=device_index,
            )
        return 0.0

    def _sampling_peak_mb(self, job: ImageGenerateJobPopResponse, *, device_index: int | None) -> float | None:
        """Return the sampling peak estimate for ``job`` on the card, raised by the card's SAMPLE-stage watermark."""
        if job.model is None:
            return None
        baseline = self._model_metadata.get_baseline(job.model)
        static_peak_mb = predict_job_sampling_vram_mb(job, baseline)
        if static_peak_mb is None:
            return None
        return self._learned_sampling_peak_mb(
            job,
            baseline,
            static_seed_mb=static_peak_mb,
            stage=FootprintStage.SAMPLE,
            device_index=device_index,
        )

    def _pending_post_processing_reserve_mb(self, *, device_index: int | None) -> float:
        """Return the smallest known pending post-processing peak for an idle lane on ``device_index``.

        The lane orchestrator scans for the first pending chain that can run. For the dispatch-side hold, the
        smallest known pending peak is enough: if the next sampler cannot share the card with even that chain,
        starting it would extend the no-drain window for every pending chain. Unknown estimates do not hold
        inference; every memory gate in this scheduler restricts only on evidence.
        """
        post_process_process = self._process_map.get_first_available_post_process_process()
        if post_process_process is None:
            return 0.0
        if device_index is not None and post_process_process.device_index != device_index:
            return 0.0

        estimates_mb: list[float] = []
        for job_info in self._job_tracker.jobs_pending_post_processing:
            sdk_job = job_info.sdk_api_job_info
            baseline = self._model_metadata.get_baseline(sdk_job.model) if sdk_job.model is not None else None
            baseline_name = str(getattr(baseline, "value", baseline)) if baseline is not None else None
            estimate = learned_post_process_vram_mb(
                self._footprint_store,
                sdk_job,
                predict_job_post_processing_vram_mb(sdk_job, baseline_name),
                card_total_gb=card_total_gb(post_process_process.total_vram_mb),
            )
            if estimate is None or estimate <= 0:
                continue
            estimates_mb.append(estimate)

        if not estimates_mb:
            return 0.0
        return min(estimates_mb)

    def _measured_device_free_mb(self, device_index: int | None) -> float | None:
        """Return the parent's measured device-free VRAM (MB) for this card, or None when unread.

        A None ``device_index`` (single-GPU default) resolves to card 0, matching how the scheduler keys
        its per-card admission state. With no provider wired or no reading yet the answer is None, so the
        measured admission path is unavailable and the caller keeps the static verdict.
        """
        reading = self._device_reading(device_index)
        return None if reading is None else reading.free_mb

    def _measured_device_free_at(self, device_index: int | None) -> float | None:
        """Return the ``time.monotonic()`` of the reading :meth:`_measured_device_free_mb` answers from, or None."""
        reading = self._device_reading(device_index)
        return None if reading is None else reading.measured_at

    def _device_reading(self, device_index: int | None) -> DeviceMemoryReading | None:
        """Return the parent's memory reading for this card, or None when unread. None resolves to card 0."""
        if self._device_reading_provider is None:
            return None
        return self._device_reading_provider(0 if device_index is None else device_index)

    def _device_wide_free_mb(self, device_index: int | None) -> float | None:
        """Return the card's free VRAM (MB) only where the reading covers every tenant of the card.

        A decision that spends measured room on the strength of the reading alone needs a figure another
        process cannot be hiding inside. A process-local or host-memory figure is not that, so it answers
        None here and the caller keeps its static verdict.
        """
        reading = self._device_reading(device_index)
        if reading is None or not reading.is_device_wide:
            return None
        return reading.free_mb

    def measured_device_free_mb(self, device_index: int | None = None) -> float | None:
        """The parent's measured device-free VRAM (MB) for a card, for the stage dispatchers to pass on.

        A disaggregated stage is dispatched by the orchestrator rather than through this scheduler's own
        dispatch path, so it needs the same reading that path puts on a monolithic dispatch: the child's
        process-local free view overstates the card under WDDM, and a sampler is the process whose loads and
        activation reach the card hardest.
        """
        return self._measured_device_free_mb(device_index)

    def _pp_overlap_margin_mb(self, next_job: ImageGenerateJobPopResponse) -> float:
        """Return the co-residency measured second-say margin (MB) that applies to this candidate job.

        Defaults to :data:`_PP_OVERLAP_MEASURED_MARGIN_MB`. A disaggregation-class-eligible job holds only its
        UNet-only sampler peak, so its true overlap headroom differs from a monolithic dispatch; when the
        operator has set ``pp_overlap_margin_mb_disaggregated`` to a real number and this job is class-eligible,
        that override is used in its place. The setting is read with explicit None/float coercion (never bare
        truthiness), so a partially-mocked or unset config falls back to the default. Monolithic-path jobs
        always use the default regardless of the setting.
        """
        override_mb = config_number(self._runtime_config.bridge_data.pp_overlap_margin_mb_disaggregated)
        if override_mb is not None and self._is_disaggregation_class_eligible(next_job):
            return override_mb
        return _PP_OVERLAP_MEASURED_MARGIN_MB

    def _pp_overlap_measured_admits(
        self,
        *,
        sampling_peak_mb: float | None,
        pending_pp_reserve_mb: float,
        device_index: int | None,
        margin_mb: float,
    ) -> bool:
        """Whether measured device truth admits a sampling/post-processing overlap the static gate withheld.

        Consulted only after :meth:`pp_sampling_coresidency_affordable` (static accounting against the
        card's reported total) has said the two cannot share the card. The measured device-free reading
        already reflects an active chain's real allocations, so it is a more accurate second admission path
        than the ledger's worst-case reserve. It admits when the measured free, net of the reserve, the
        sampling peak, and any not-yet-allocated pending chain's predicted reserve, clears ``margin_mb`` (the
        default :data:`_PP_OVERLAP_MEASURED_MARGIN_MB`, or the disaggregation override the caller resolved).

        The path is unavailable (returns False, so the static fence stands) whenever the driver is
        demand-paging (its free figure is then untrustworthy, the exact regime the static gate guards), the
        sampling peak is unpriceable, or no device-wide reading exists. ``pending_pp_reserve_mb`` is zero for an
        active chain (whose allocations the measured free already reflects) and the predicted reserve for a
        pending chain (which has not allocated yet, so its cost must still be charged).
        """
        if self._retention.wddm_paging_active:
            return False
        if sampling_peak_mb is None:
            return False
        device_free_mb = self._device_wide_free_mb(device_index)
        if device_free_mb is None:
            return False
        headroom_mb = device_free_mb - self._vram_budget.reserve_mb - sampling_peak_mb - pending_pp_reserve_mb
        return headroom_mb >= margin_mb

    def _resolve_pp_coresidency_hold(
        self,
        next_job: ImageGenerateJobPopResponse,
        *,
        static_affordable: bool,
        sampling_peak_mb: float | None,
        pending_pp_reserve_mb: float,
        device_index: int | None,
        static_hold_message: str,
    ) -> bool:
        """Resolve one co-residency branch to a hold/admit verdict, consulting the measured path on a static miss.

        When the static gate admits, dispatch proceeds and both edge-log latches clear. When it withholds,
        the measured-truth path (:meth:`_pp_overlap_measured_admits`) gets a second say: if it admits, the
        dispatch proceeds and the admission is edge-logged once with its arithmetic; otherwise the hold
        stands and is edge-logged once with ``static_hold_message``.
        """
        if static_affordable:
            self._forget_pp_mutex_diagnostics()
            return False

        margin_mb = self._pp_overlap_margin_mb(next_job)
        if self._pp_overlap_measured_admits(
            sampling_peak_mb=sampling_peak_mb,
            pending_pp_reserve_mb=pending_pp_reserve_mb,
            device_index=device_index,
            margin_mb=margin_mb,
        ):
            suppressed = self._diagnostics.suppressed_count("pp_mutex_measured_admit", (next_job.model, device_index))
            if suppressed is not None:
                device_free_mb = self._measured_device_free_mb(device_index)
                logger.info(
                    f"Admitting dispatch of {next_job.model} via measured device truth that static "
                    f"co-residency held: {device_free_mb:.0f}MB free, {self._vram_budget.reserve_mb:.0f}MB "
                    f"reserve, {(sampling_peak_mb or 0.0):.0f}MB sampling peak, "
                    f"{pending_pp_reserve_mb:.0f}MB pending chain reserve, "
                    f"{margin_mb:.0f}MB margin.{suppressed_suffix(suppressed)}",
                )
            self._diagnostics.forget("pp_mutex_hold")
            return False

        self._diagnostics.forget("pp_mutex_measured_admit")
        suppressed = self._diagnostics.suppressed_count("pp_mutex_hold", (next_job.model, device_index))
        if suppressed is not None:
            logger.info(
                f"{static_hold_message} (measured second-say margin {margin_mb:.0f}MB){suppressed_suffix(suppressed)}",
            )
        return True

    def _forget_pp_mutex_diagnostics(self) -> None:
        """End the post-processing co-residency episode: its next hold or measured admit speaks as a first."""
        self._diagnostics.forget("pp_mutex_hold")
        self._diagnostics.forget("pp_mutex_measured_admit")

    def _should_defer_dispatch_for_post_processing(
        self,
        next_job: ImageGenerateJobPopResponse,
        *,
        process_with_model: HordeProcessInfo | None = None,
    ) -> bool:
        """Whether this dispatch must wait for post-processing to release or receive the card.

        The counterpart of the orchestrator's chain-admission gate: together they time-slice a card that
        cannot hold a sampling peak and an upscale chain at once. Active chains hold dispatch until their
        result lands. Pending chains can also hold dispatch before the next sampler starts; otherwise a
        fresh sampler can keep the card never-idle and prevent the pending lane work from ever getting its
        turn.

        Each branch first prices co-residency statically against the card's reported total, then, on a
        static miss, gives the parent's measured device-free reading a second say (see
        :meth:`_pp_overlap_measured_admits`): measured truth reflects an active chain's real allocations and
        so admits overlaps the ledger's worst-case reserve would needlessly hold, without over-committing
        the card or trusting the driver's free figure while it is paging.

        The two sides take the card in turns. A job a running chain held is owed the turn after that chain
        (:meth:`post_processing_lane_yields_turn`), so a pending chain does not hold it again.
        """
        device_index = process_with_model.device_index if process_with_model is not None else None
        overlap = self._post_processing_overlap(next_job, device_index)
        if overlap is None:
            self._forget_pp_mutex_diagnostics()
            return False

        if not overlap.chain_running and self._holds_post_processing_turn(next_job):
            # A running chain held this job and has since finished. The lane leaves its pending chains waiting
            # for it, so the pending chain's claim on the next drain window does not apply.
            self._forget_pp_mutex_diagnostics()
            return False

        held = self._resolve_pp_coresidency_hold(
            next_job,
            static_affordable=overlap.static_affordable,
            sampling_peak_mb=overlap.sampling_peak_mb,
            pending_pp_reserve_mb=overlap.unmaterialized_chain_mb,
            device_index=device_index,
            static_hold_message=overlap.hold_message(next_job.model),
        )
        if held and overlap.chain_running and next_job.id_ is not None:
            self._dispatch_holds.claim_pp_turn(str(next_job.id_), device_index)
        return held

    def _post_processing_overlap(
        self,
        next_job: ImageGenerateJobPopResponse,
        device_index: int | None,
    ) -> _PostProcessingOverlap | None:
        """Price ``next_job``'s sampling against the lane's work on ``device_index``, or None when it has none.

        A running chain is priced at what the lane has committed for it. With the lane idle, the smallest
        pending chain is priced instead. Nothing is logged or recorded, so the dispatch gate and the selection
        of work behind a held head read one answer.
        """
        pp_committed_mb = self._reserve_ledger.total_vram_mb() - self._reserve_ledger.total_vram_mb_excluding(
            POST_PROCESS_RESERVE_FLOW,
        )
        pp_busy = any(
            process_info.process_type == HordeProcessType.POST_PROCESS
            and process_info.is_process_busy()
            and (device_index is None or process_info.device_index == device_index)
            for process_info in self._process_map.values()
        )
        if pp_committed_mb > 0 and pp_busy:
            sampling_peak_mb = self._sampling_peak_mb(next_job, device_index=device_index)
            return _PostProcessingOverlap(
                chain_running=True,
                chain_mb=pp_committed_mb,
                sampling_peak_mb=sampling_peak_mb,
                static_affordable=self.pp_sampling_coresidency_affordable(
                    sampling_peak_mb=sampling_peak_mb,
                    pp_reserve_mb=pp_committed_mb,
                    device_index=device_index,
                ),
                # The measured free reflects only what the chain has allocated so far, so charge the part of
                # its planned reserve that has not yet materialised.
                unmaterialized_chain_mb=self._reserve_ledger.effective_planned_vram_mb_for_flow(
                    POST_PROCESS_RESERVE_FLOW,
                    self._process_map.reserved_by_pid(device_index),
                    target_process_ids=self._process_ids_on_card(device_index),
                ),
            )

        pending_pp_reserve_mb = self._pending_post_processing_reserve_mb(device_index=device_index)
        if pending_pp_reserve_mb <= 0:
            return None

        sampling_peak_mb = self._sampling_peak_mb(next_job, device_index=device_index)
        return _PostProcessingOverlap(
            chain_running=False,
            chain_mb=pending_pp_reserve_mb,
            sampling_peak_mb=sampling_peak_mb,
            static_affordable=self.pp_sampling_coresidency_affordable(
                sampling_peak_mb=sampling_peak_mb,
                pp_reserve_mb=pending_pp_reserve_mb,
                device_index=device_index,
            ),
            # The pending chain has not allocated yet, so its predicted reserve must still be charged.
            unmaterialized_chain_mb=pending_pp_reserve_mb,
        )

    def _post_processing_overlap_fits(
        self,
        next_job: ImageGenerateJobPopResponse,
        overlap: _PostProcessingOverlap,
        *,
        device_index: int | None,
    ) -> bool:
        """Whether ``next_job`` may sample beside the lane's work: the static price, then the measured one."""
        return overlap.static_affordable or self._pp_overlap_measured_admits(
            sampling_peak_mb=overlap.sampling_peak_mb,
            pending_pp_reserve_mb=overlap.unmaterialized_chain_mb,
            device_index=device_index,
            margin_mb=self._pp_overlap_margin_mb(next_job),
        )

    def _live_post_processing_turn(self) -> PostProcessingTurn | None:
        """The turn the lane owes a held job, after dropping one that is spent.

        The turn is spent once its job has its sampling window (cleared under the lease, dispatched without
        it), once the job has left the queue, or once the lane has waited on the job as long as the job waited
        on the lane. From the sampling window on, the lane's own co-residency check keeps a chain off the card.
        """
        turn = self._dispatch_holds.pp_turn
        if turn is None:
            return None
        job = next(
            (job for job in self._job_tracker.jobs_pending_inference if str(job.id_) == turn.job_id),
            None,
        )
        if job is None:
            self._dispatch_holds.clear_pp_turn()
            return None
        if job in self._job_tracker.jobs_in_progress and (
            not self._clearance_lease_active() or turn.job_id in self._dispatch_holds.clearance_granted_ids
        ):
            self._dispatch_holds.clear_pp_turn()
            return None
        if self._dispatch_holds.pp_yield_expired(floor_seconds=DISPATCH_STALL_MIN_SECONDS):
            logger.info(
                f"The post-processing lane stops waiting for job {turn.job_id[:8]} ({job.model}): the job was "
                "given the card after a chain and has not started sampling, so the next chain runs first.",
            )
            self._dispatch_holds.clear_pp_turn()
            return None
        return turn

    def _holds_post_processing_turn(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``job`` is the one the lane owes the card's next turn."""
        turn = self._live_post_processing_turn()
        return turn is not None and job.id_ is not None and turn.job_id == str(job.id_)

    def post_processing_lane_yields_turn(self, *, device_index: int | None) -> bool:
        """Whether the idle post-processing lane on ``device_index`` leaves its pending chains waiting.

        A job that cannot share the card with a chain and the lane's chains take the card in turns. Asked by the
        lane before it takes a chain: while a job a running chain held is still owed its turn, the lane takes
        none, so that job is dispatched and cleared ahead of the backlog. A lane that took each chain as the
        last one released would hold such a job for the whole backlog.
        """
        turn = self._live_post_processing_turn()
        if turn is None:
            return False
        if device_index is not None and turn.device_index is not None and turn.device_index != device_index:
            return False
        self._dispatch_holds.begin_pp_yield()
        return True

    def note_wddm_paging(
        self,
        elevated_shared_mb_by_pid: dict[int, float],
        *,
        active: bool,
        figures_by_pid: Mapping[int, WorkerPagingFigures] | None = None,
    ) -> None:
        """Record the parent's WDDM demand-paging verdict and reclaim idle VRAM on its rising edge.

        ``elevated_shared_mb_by_pid`` names the worker child PIDs whose shared (system-backed) GPU usage
        crossed the paging threshold while their card's dedicated memory was short, or while the card did not have
        a device-wide reading (``assess_worker_paging`` in ``utils/wddm_paging_monitor.py``). While active,
        retention is denied outright, since holding weights while the driver is already paging can only deepen
        it. The rising edge additionally reclaims idle resident VRAM through the same LIFO reclaim policy as the
        governor's ladder (newest idle resident first).

        ``figures_by_pid`` holds the sample's local usage and card reading for each process. They are used only
        in the detection line, for each elevated process.

        The PDH-flagged process is deliberately NOT protected. The old sweep spared it on the assumption its
        model was the one in use, but under WDDM the driver demotes the least-recently-touched allocator, so
        the flagged process is usually the idle newcomer that just materialized weights, not the active
        sampler. Protecting it therefore spared exactly the squatter that should be evicted first. Immunity is
        instead structural: the reclaim ladder's candidate assembly excludes every actively-sampling process,
        so a busy slot is never swept whatever PDH flagged, and the newest idle resident (the likeliest
        squatter) is the first eviction target.
        """
        if not self._retention.note_wddm_paging(elevated_shared_mb_by_pid, active=active):
            return

        figures_by_pid = figures_by_pid or {}
        detail = "; ".join(
            figures_by_pid[pid].describe() if pid in figures_by_pid else f"pid {pid}: {shared_mb:.0f}MB shared"
            for pid, shared_mb in sorted(elevated_shared_mb_by_pid.items())
        )
        logger.warning(
            "WDDM demand-paging detected on worker processes "
            f"({detail}): shared GPU usage over the threshold while the card's dedicated memory is short or unread. "
            "Denying model retention and reclaiming idle resident VRAM (newest idle resident first).",
        )

        # Reclaim idle resident models in LIFO order through the single reclaim policy: build the ordered
        # ladder and issue each idle-model unload rung via the same actuator the governor's ladder uses. A
        # busy process is never a candidate, so an actively-sampling slot is untouched.
        ladder = build_reclaim_ladder(self.build_reclaim_ladder_candidates(None))
        for rung in ladder:
            if rung.kind is ReclaimRungKind.UNLOAD_IDLE_MODEL and rung.target_process_id is not None:
                self.unload_idle_model(rung.target_process_id, rung.device_index)

    def wddm_paging_victim_shared_mb_by_pid(self, max_age_seconds: float) -> dict[int, float]:
        """Return the fresh WDDM paging-victim map (os_pid -> shared MB), or empty when none is current.

        The map names the worker child PIDs whose VRAM the driver most recently demoted to system memory
        and by how much (their shared, system-backed GPU MB). It is returned only while it is younger than
        ``max_age_seconds``; a stale or absent verdict yields an empty map, so a caller can never act on a
        paging episode that has already cleared or whose telemetry has stopped arriving. The per-PID
        figures are diagnostic hints only: the counter is unreliable sample-to-sample and the demoted PID
        is usually the idle newcomer rather than the slow sampler, so no reclaim or kill decision gates on
        membership in this map.
        """
        return self._retention.wddm_paging_victims(max_age_seconds)

    def _log_job_dispatch_details(self, next_job: ImageGenerateJobPopResponse) -> None:
        """Log the model, conditioning extras, and the resolution/steps/sampler line for a dispatching job.

        Side-effect-only diagnostics emitted just before an inference dispatch; it reads the job payload
        and writes log lines, mutating no scheduler state.
        """
        # Every line here carries payload text the horde supplied (model, sampler, workflow, control type),
        # so the text is passed as the ``message`` formatting argument rather than spliced into the colour
        # template: loguru parses only the template for tags, so payload markup cannot abort the line.
        color_format_string = "<fg #f0beff>{message}</>"

        logger.opt(colors=True).info(
            color_format_string,
            message=f"  Model: {next_job.model}",
        )
        if next_job.source_image is not None:
            logger.opt(colors=True).info(
                color_format_string,
                message="  Using source image",
            )

        extra_info = ""
        if next_job.payload.control_type is not None:
            extra_info += f"Control type: {next_job.payload.control_type}"
        if next_job.payload.loras:
            if extra_info:
                extra_info += ", "
            extra_info += f"{len(next_job.payload.loras)} LoRAs"
        if next_job.payload.tis:
            if extra_info:
                extra_info += ", "
            extra_info += f"{len(next_job.payload.tis)} TIs"
        if next_job.payload.post_processing is not None and len(next_job.payload.post_processing) > 0:
            if extra_info:
                extra_info += ", "
            extra_info += f"Post processing: {next_job.payload.post_processing}"
        if next_job.payload.hires_fix:
            if extra_info:
                extra_info += ", "
            extra_info += "HiRes fix"

        if next_job.payload.workflow is not None:
            if extra_info:
                extra_info += ", "
            extra_info += f"Workflow: {next_job.payload.workflow}"

        if extra_info:
            logger.opt(colors=True).info(
                color_format_string,
                message=f"  {extra_info}",
            )

        logger.opt(colors=True).info(
            color_format_string,
            message=f"  {next_job.payload.width}x{next_job.payload.height} for "
            f"{next_job.payload.ddim_steps} steps "
            f"with sampler {next_job.payload.sampler_name} for a batch of {next_job.payload.n_iter}",
        )

        # Log contract: analysis/log_signatures.py (batch_ids, batch_id_entry).
        logger.debug(f"All Batch IDs: {next_job.ids}")

    async def _stage_head_ahead_of_pin(
        self,
        next_job: ImageGenerateJobPopResponse,
        pinned_resident: HordeProcessInfo,
    ) -> None:
        """Admit a pin-waiting head into the disaggregated pipeline with no sampler, so its encode runs now.

        On a same-model streak the head's only copy of the weights is on the lane sampling the job in front of
        it, so the head cannot be dispatched and, until it is, nothing of its pipeline runs. Its text encode
        does not need that lane: it needs the component lane and the encode working set. Registering the job
        here starts that encode against the in-flight sample instead of after it, and leaves the sample stage
        the only thing the pin release still gates. The orchestrator binds the lane in ``_resolve_sampler`` the
        moment the reservation drops, which is also where the slot-side dispatch records are made
        (:meth:`note_disaggregated_sampler_bound`); no weights are preloaded anywhere by this.

        Nothing here changes what may be dispatched: the concurrency cap, the exclusive-admit suppression and
        the whole-card pop claim have all already been applied to this head by the caller, and the staged job
        counts against the cap exactly as a dispatched one does (its relaxation to the process ceiling is what
        prices the encode working set of a staged job in the first place). The charge is booked against the
        component lane, the process that actually holds the conditioning, and is returned at the bind
        (:meth:`note_disaggregated_sampler_bound`) or, on any exit that leaves the job unbound, by the dispatch
        flow's reconcile-by-omission once the job is out of the in-progress set.
        """
        if self._register_disaggregated_job is None or next_job.id_ is None:
            return
        if not self._is_disaggregatable_job(next_job):
            return
        encode_lane = self._process_map.get_component_process()
        if encode_lane is None:
            # Without a component lane there is no encode to run ahead, and admitting the job would only park
            # it in the pipeline until the pin releases, which is what holding here already does.
            return
        if not await self._register_disaggregated_job(next_job, None):
            return
        device_index = self._routing_device_index(pinned_resident)
        await self._job_tracker.mark_inference_started(
            next_job,
            device_index=device_index,
            whole_card=self._serving_under_whole_card(next_job.model, device_index),
        )
        self._record_dispatch_reservation(
            next_job,
            encode_lane,
            baseline=self._model_metadata.get_baseline(next_job.model) if next_job.model is not None else None,
            staging_only=True,
        )
        logger.info(
            f"Job {str(next_job.id_)[:8]} staged ahead of the sampler pin on process "
            f"{pinned_resident.process_id}: its text encode runs on the component lane while that lane samples.",
        )

    async def _dispatch_disaggregated(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        *,
        keep_model_resident_after: bool = False,
        dispatched_device_index: int | None,
        degraded_dispatch: bool,
    ) -> bool:
        """Register a disaggregation-eligible job with the orchestrator, pinned to its scheduled process.

        Replaces the monolithic START_INFERENCE at this seam: the orchestrator reserves ``process_with_model``
        as the job's sampler (so the scheduler cannot double-book it), and this applies the same job-progress
        marking a monolithic dispatch does, so concurrency accounting and the orphaned-job watchdog see the
        job as owned. Returns False when the router declines (a role went unhealthy), so the caller falls back
        to a monolithic dispatch.

        The retention verdict is carried here exactly as a monolithic dispatch carries it, marked
        component-only: the sampler runs the same end-of-run eviction every other job does, so a stage
        dispatched without the grant returns the card and the next same-model sample re-uploads the UNet. What
        the slot then holds is that UNet alone, which is what the grant is recorded and priced as. It defaults
        to denied because that is the fail-safe direction: an absent grant costs a reload, while a grant nobody
        asked for records weights the device does not hold.
        """
        assert self._register_disaggregated_job is not None
        model = next_job.model
        if model is None:
            return False
        registered = await self._register_disaggregated_job(next_job, process_with_model)
        if not registered:
            return False

        await self._job_tracker.mark_inference_started(
            next_job,
            device_index=dispatched_device_index,
            whole_card=self._serving_under_whole_card(model, dispatched_device_index),
            process_age_seconds=time.time() - process_with_model.spawned_at,
        )
        self._commit_disaggregated_sampler_slot(
            next_job,
            process_with_model,
            keep_model_resident_after=keep_model_resident_after,
        )
        if degraded_dispatch:
            self._job_tracker.clear_degraded_dispatch(next_job)
        return True

    def _commit_disaggregated_sampler_slot(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        *,
        keep_model_resident_after: bool,
    ) -> None:
        """Make the slot-side records of a dispatch on the process now pinned as ``next_job``'s sampler.

        Shared by the two ways a sampler becomes a job's: pinned at admission, or bound later for a job staged
        ahead of that pin. Everything recorded here describes a slot that is running the job, so it belongs to
        the binding instant in both cases; a staged-ahead job that has not bound owns no slot and must carry
        none of it.
        """
        model = next_job.model
        if model is None:
            return
        # The pinned process references this job so the orphaned-job watchdog credits it as owned across the
        # whole encode-and-sample window (the reservation, not a START_INFERENCE flag, is that ownership
        # record: see WorkerRecoveryCoordinator.inference_slot_owns_job). No sampling-timing stamp is set here;
        # the sampler reports its own INFERENCE_STARTING when the sample stage runs.
        tracked = self._job_tracker.get_tracked_job(next_job.id_) if next_job.id_ is not None else None
        process_with_model.record_inference_ownership(
            next_job,
            attempt_ordinal=(tracked.inference_attempts + 1) if tracked is not None else 1,
            disaggregated=True,
        )
        # The pinned sampler is now executing, the same as a monolithic START_INFERENCE. Without this the slot
        # keeps whatever control flag it last carried; a slot the ladder once told to unload would keep reading
        # as "unload in flight" across every disaggregated job it serves afterwards, since a disaggregated
        # sampler never reports a VRAM materialisation that would retire the flag, and both the reclaim
        # candidate set and the unload actuator would pass it over for good.
        process_with_model.last_control_flag = HordeControlFlag.START_INFERENCE
        process_with_model.loaded_horde_model_name = model
        process_with_model.loaded_horde_model_baseline = self._model_metadata.get_baseline(model)
        # Carry the retention verdict on the sampler lane: the sample stage's completion is synthesized by the
        # parent from the image lane's decode, so this record is the only thing that can tell that completion
        # whether the sampler's UNet stayed on the device.
        process_with_model.note_retention_grant(
            model if keep_model_resident_after else None,
            component_only=True,
        )
        self._process_lifecycle.action_ledger.record(
            LedgerEventType.INFERENCE_DISPATCHED,
            process_id=process_with_model.process_id,
            os_pid=process_with_model.os_pid,
            launch_identifier=process_with_model.process_launch_identifier,
            job_id=str(next_job.id_) if next_job.id_ is not None else None,
            detail={"model": model, "disaggregated": True},
        )
        logger.opt(colors=True).info(
            "<fg #f0beff>Job {} routed to the disaggregated pipeline; sampler pinned "
            f"to process {process_with_model.process_id}.</>",
            str(next_job.id_)[:8],
        )

    def note_disaggregated_sampler_bound(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
    ) -> None:
        """Commit the sampler slot for a staged-ahead job that has just bound one, retention verdict included.

        A job admitted ahead of a pin has no sampler at registration, so the dispatch bookkeeping the pinned
        path performs there runs here instead, at the instant the pin released and the sample is going out. The
        retention verdict is taken now for the same reason: it prices the card as it is when the weights would
        be held, not as it was a job earlier.

        The model-change eviction a monolithic dispatch runs is deliberately not repeated here: this job binds
        this lane precisely because the lane already holds its model, so there is no other model on it to evict.

        The encode charge :meth:`_stage_head_ahead_of_pin` booked against the component lane is returned here:
        the conditioning is produced by the time a sampler binds, and from this instant the job is priced
        exactly as a job dispatched disaggregated at admission is, which is to say it carries no dispatch
        reservation until clearance books its full materialisation peak against the sampler
        (:meth:`clearance_admit_process`). Leaving the encode charge outstanding would hold clearance on room
        the card really has, once per staged job, for as long as each job stayed in progress.
        """
        self.release_dispatch_reservation(next_job)
        model = next_job.model
        if model is None:
            return
        keep_model_resident_after = self._commit_retention_verdict(
            next_job,
            model,
            process_with_model,
            evict_other_model=False,
        )
        self._commit_disaggregated_sampler_slot(
            next_job,
            process_with_model,
            keep_model_resident_after=keep_model_resident_after,
        )

    async def _dispatch_inference_message(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        *,
        keep_model_resident_after: bool,
        dispatched_device_index: int | None,
        degraded_dispatch: bool,
    ) -> None:
        """Send the START_INFERENCE command and record the outcome: mark started on success, fault on failure.

        On a successful send, marks the job started, stamps the slot's in-flight timing for the
        graded-slowdown monitor, records the dispatch in the action ledger, and advances the process state.
        On a failed send, faults the job so the horde reissues it.

        A disaggregation-eligible job is not sent monolithic inference here: this is the single admission
        point, so the scheduler has already preloaded its model onto ``process_with_model`` exactly as for a
        monolithic job, and instead of START_INFERENCE the job is registered with the orchestrator pinned to
        that process as its sampler. All the in-flight/job-progress marking a monolithic dispatch performs is
        applied identically (so the process cannot be double-booked), minus the sampling-timing stamps, which
        the sampler reports itself when the sample stage runs.
        """
        if next_job.model is None:
            raise ValueError(f"next_job.model is None ({next_job})")

        # A disaggregation-eligible job is registered with the orchestrator (its sampler pinned to
        # process_with_model) instead of being sent monolithic inference. If registration is declined (a role
        # went unhealthy between the eligibility check and here) the dispatch falls through to the monolithic
        # path so the job still runs whole rather than being dropped.
        if (
            self._register_disaggregated_job is not None
            and self._is_disaggregatable_job(next_job)
            and await self._dispatch_disaggregated(
                next_job,
                process_with_model,
                keep_model_resident_after=keep_model_resident_after,
                dispatched_device_index=dispatched_device_index,
                degraded_dispatch=degraded_dispatch,
            )
        ):
            return

        bridge_data = self._runtime_config.bridge_data
        # Carry the pre-annotated ControlNet control map, if the image-utilities lane derived one for this
        # job before dispatch; the inference child injects it so hordelib skips re-annotating in the main
        # venv. None (every non-annotated job) preserves the normal in-graph preprocessing path.
        tracked_for_dispatch = self._job_tracker.get_tracked_job(next_job.id_) if next_job.id_ is not None else None
        premade_control_map_bytes = (
            tracked_for_dispatch.premade_control_map_bytes if tracked_for_dispatch is not None else None
        )
        if process_with_model.safe_send_message(
            HordeInferenceControlMessage(
                control_flag=HordeControlFlag.START_INFERENCE,
                horde_model_name=next_job.model,
                sdk_api_job_info=next_job,
                keep_model_resident_after=keep_model_resident_after,
                premade_control_map_bytes=premade_control_map_bytes,
                skipped_aux_models=self._job_tracker.skipped_aux_for_job(next_job),
                # The child's own free-VRAM view overstates the card under WDDM, so it is handed the parent's
                # device-level reading (taken on the control tick that precedes this dispatch) to clamp the
                # shortfall arithmetic its freeing decisions are made on.
                device_free_mb=self._measured_device_free_mb(dispatched_device_index),
            ),
        ):
            await self._job_tracker.mark_inference_started(
                next_job,
                device_index=dispatched_device_index,
                whole_card=self._serving_under_whole_card(next_job.model, dispatched_device_index),
                process_age_seconds=time.time() - process_with_model.spawned_at,
            )
            horde_model_baseline = self._model_metadata.get_baseline(next_job.model)
            # Under the clearance lease a dispatch only stages the job: its weights load at clearance, so book
            # the encode-only charge now and upgrade to the full materialisation peak when the parent clears it.
            self._record_dispatch_reservation(
                next_job,
                process_with_model,
                baseline=horde_model_baseline,
                staging_only=self._clearance_lease_active(),
            )

            dispatch_detail: dict[str, str | int | float | bool | None] = {
                "model": next_job.model,
                "steps": next_job.payload.ddim_steps,
            }
            expected_seconds = self._expected_sampling_seconds(next_job, horde_model_baseline)
            if expected_seconds is not None:
                dispatch_detail["expected_sampling_seconds"] = round(expected_seconds, 2)

            # Stamp the in-flight timing onto the slot so the graded-slowdown monitor can measure this
            # job against its expected sampling time; the level resets so notices escalate per dispatch.
            process_with_model.current_inference_started_at = time.time()
            process_with_model.current_first_step_at = None
            process_with_model.current_job_expected_sampling_seconds = expected_seconds
            process_with_model.current_job_slowdown_level = 0
            process_with_model.consecutive_slow_per_steps = 0
            process_with_model.current_job_per_step_floor_tripped = False

            if degraded_dispatch:
                self._job_tracker.clear_degraded_dispatch(next_job)
                dispatch_detail["degraded_retry"] = True
                logger.warning(
                    f"  Degraded, isolated retry dispatched for job {str(next_job.id_)[:8]} "
                    "after a prior resource failure.",
                )

            self._process_lifecycle.action_ledger.record(
                LedgerEventType.INFERENCE_DISPATCHED,
                process_id=process_with_model.process_id,
                os_pid=process_with_model.os_pid,
                launch_identifier=process_with_model.process_launch_identifier,
                job_id=str(next_job.id_) if next_job.id_ is not None else None,
                detail=dispatch_detail,
            )

            process_with_model.last_control_flag = HordeControlFlag.START_INFERENCE
            tracked = self._job_tracker.get_tracked_job(next_job.id_) if next_job.id_ is not None else None
            process_with_model.record_inference_ownership(
                next_job,
                attempt_ordinal=(tracked.inference_attempts + 1) if tracked is not None else 1,
            )
            process_with_model.loaded_horde_model_name = next_job.model
            process_with_model.loaded_horde_model_baseline = horde_model_baseline
            # Carry the retention verdict on the slot: the completion path cannot see the dispatch decision,
            # and it is what decides whether this job leaves its weights on the card.
            process_with_model.note_retention_grant(next_job.model if keep_model_resident_after else None)
            # Optimistically mark the slot primed at dispatch (staging toward sampling, not yet in the
            # denoise loop); it advances to INFERENCE_STARTING on the first step. Keeps the slot readable
            # as busy-and-owning-the-job the instant START_INFERENCE is sent, before the child confirms.
            self._process_map.on_process_state_change(
                process_id=process_with_model.process_id,
                new_state=HordeProcessState.INFERENCE_PRIMED,
            )

        else:
            logger.error(
                f"Failed to start inference for job {next_job.id_} on process {process_with_model.process_id}",
            )
            await self._job_tracker.handle_job_fault(
                faulted_job=next_job,
                process_info=process_with_model,
                process_timeout=bridge_data.process_timeout,
            )

    @property
    def dispatch_holds(self) -> DispatchHoldLedger:
        """Per-job hold records and session counters for the dispatch, post-processing defer and clearance gates."""
        return self._dispatch_holds

    def _prune_abandoned_dispatch_holds(self) -> None:
        """Drop hold bookkeeping for jobs no longer pending inference (rerouted, faulted, or dispatched).

        An abandoned hold (its job left the pending queue by some path other than a release through the gate)
        is not a release, so it advances neither release counter; it is simply forgotten so the maps stay
        bounded to the live queue.
        """
        pending_ids = {str(job.id_) for job in self._job_tracker.jobs_pending_inference if job.id_ is not None}
        for abandoned in self._dispatch_holds.prune(pending_ids):
            self._record_dispatch_hold_state(
                abandoned.job_id,
                state="abandoned",
                reason="left_pending_queue",
                model=None,
                room_inputs=abandoned.room_inputs,
                extra={"hold_seconds": round(abandoned.hold_seconds, 1)},
            )
            self._resolve_dispatch_decision(abandoned.job_id, reason="left_pending_queue")

    def _note_dispatch_hold(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        reclaim_applied: bool,
        remedy: HoldRemedy,
        room_inputs: FlatScalarMap | None = None,
    ) -> None:
        """Record that the dispatch of ``job`` was held this pass, stamping the first hold and its cause.

        Every hold pass counts a conflict; the first hold for a job also stamps the hold-start instant, counts
        a distinct held dispatch, and records a standing-hold resource-state transition carrying the measured
        room the hold was judged against. A pass whose actuator accepted an eviction command marks the job so
        its eventual release is attributed to reclaim rather than to the card recovering on its own. The
        latest room breakdown is kept so the release record can report what the card held at the start, and
        the latest remedy so the recovery supervisor reads whether waiting on the hold can still release it.

        A hold with no remedy, or with a reroute to another card, on the head that a whole-card residency was
        granted for marks that residency as unable to seat its head. The gate prices the head only after the teardown
        has done all it can, so the residency can never converge, and the release path restores the card on its
        next pass. The release also ends the establish grace, so neither the hold nor the residency defers
        recovery.
        """
        job_id = str(job.id_) if job.id_ is not None else None
        if job_id is None:
            return
        if remedy is HoldRemedy.NONE or remedy is HoldRemedy.REROUTE:
            tracked = self._job_tracker.get_tracked_job(job.id_) if job.id_ is not None else None
            if tracked is not None and tracked.admitted_exclusive:
                # Both residency grants mark the head exclusive on the residency's own card key.
                self._whole_card_ledger.note_head_unseatable(
                    tracked.admitted_exclusive_device_index,
                    model=job.model,
                    now=self._clock(),
                )
        if self._dispatch_holds.note_hold(
            job_id,
            reclaim_applied=reclaim_applied,
            room_inputs=room_inputs,
            remedy=remedy,
        ):
            self._record_dispatch_hold_state(
                job_id,
                state="standing",
                reason="dispatch_residency_hold",
                model=job.model,
                room_inputs=self._dispatch_holds.room_inputs.get(job_id, {}),
                extra={"hold_seconds": 0.0},
            )

    def _resolve_dispatch_hold(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        measured_attempt: bool = False,
        rerouted: bool = False,
        decision_inputs: FlatScalarMap | None = None,
    ) -> None:
        """Close out any dispatch hold on ``job`` now that it fits or is rerouted, folding its duration and cause.

        A no-op for a job that was never held (the common admit-first-pass case). A held job's accumulated
        wait folds into the cumulative hold seconds, and the release is attributed to the measured-load probe
        when that is what admitted it, to a reroute when the gate retired the job's copy on a card that cannot
        seat it, to reclaim when this gate emitted eviction commands during the hold, otherwise to the card
        freeing on its own.
        """
        job_id = str(job.id_) if job.id_ is not None else None
        if job_id is None:
            return
        released = self._dispatch_holds.resolve_hold(job_id, measured_attempt=measured_attempt, rerouted=rerouted)
        if released is None:
            return
        self._job_tracker.note_dispatch_hold_seconds(job, released.hold_seconds)
        self._record_dispatch_hold_state(
            job_id,
            state="released",
            reason=released.release.value,
            model=job.model,
            room_inputs=released.room_inputs,
            extra={"hold_seconds": round(released.hold_seconds, 1)},
        )
        self._resolve_dispatch_decision(
            job_id,
            reason="dispatch_rerouted" if rerouted else "dispatch_admitted",
            inputs=decision_inputs,
        )

    def _record_dispatch_hold_state(
        self,
        job_id: str,
        *,
        state: str,
        reason: str,
        model: str | None,
        room_inputs: FlatScalarMap,
        extra: FlatScalarMap,
    ) -> None:
        """Emit one dispatch-hold resource-state transition with the hold's latest room breakdown attached."""
        if self._resource_state_sink is None:
            return
        inputs: FlatScalarMap = {"job_id": job_id, "model": str(model)}
        inputs.update(room_inputs)
        inputs.update(extra)
        self._resource_state_sink(
            state_kind=ResourceStateKind.DISPATCH_HOLD,
            state=state,
            reason=reason,
            inputs=inputs,
        )

    def _note_post_processing_defer(self, job: ImageGenerateJobPopResponse, *, deferred: bool) -> None:
        """Record whether the post-processing co-residency gate held ``job``'s dispatch on this pass.

        The dispatch path already computed this verdict; caching it lets the read-only stall classifier name
        the same hold without re-deriving the PP arithmetic. A held job is remembered; a job that cleared the
        gate is forgotten, so the cache tracks only heads the gate is actively deferring right now.
        """
        if job.id_ is not None:
            self._dispatch_holds.note_pp_defer(str(job.id_), deferred=deferred)

    def reconcile_utilities_lane_holds(
        self,
        waiting: Iterable[tuple[ImageGenerateJobPopResponse, str]],
    ) -> list[ImageGenerateJobPopResponse]:
        """Hold each extended-ControlNet job waiting for the image-utilities lane while its deadline allows.

        ``waiting`` pairs each job with its control type. The caller has checked that the lane is up or coming up
        and cannot serve that type yet. A held job is skipped by selection, so the jobs behind it dispatch, and an
        empty slot behind it is attributed to ``UTILITIES_LANE_BRING_UP``. The wait is bounded by
        ``dispatch_affinity.utilities_lane_hold_expired``: the job's ttl from pop, less its expected sampling seconds
        from the performance model, less the skip budget, or the anti-starvation share when no sampling figure
        exists. A job past that bound is returned for the caller to fault rather than held. Every hold for a job
        not in ``waiting`` is released.

        Args:
            waiting: The jobs to hold, each with the control type the lane cannot serve yet.

        Returns:
            The jobs whose deadline cannot cover the wait.
        """
        expired: list[ImageGenerateJobPopResponse] = []
        held_ids: set[str] = set()
        for job, control_type in waiting:
            if job.id_ is None:
                continue
            tracked = self._job_tracker.get_tracked_job(job.id_)
            if utilities_lane_hold_expired(
                now=self._clock(),
                popped_at=tracked.time_popped if tracked is not None else None,
                ttl=float(job.ttl) if job.ttl is not None else None,
                recent_job_ttl=self._state.recent_job_ttl,
                expected_sampling_seconds=(
                    None
                    if job.model is None
                    else self._expected_sampling_seconds(job, self._model_metadata.get_baseline(job.model))
                ),
            ):
                expired.append(job)
                continue
            job_id = str(job.id_)
            held_ids.add(job_id)
            if not self._dispatch_holds.note_utilities_lane_hold(job_id):
                continue
            # Log contract: analysis/log_signatures.py (extended_controlnet_lane_hold).
            logger.info(
                f"Holding extended-ControlNet job {job_id[:8]} for the image-utilities lane, which cannot serve "
                f"control type {control_type} yet.",
            )
            if self._decision_sink is not None:
                self._decision_sink(
                    decision_kind=DecisionKind.INFERENCE_DISPATCH,
                    subject=job_id,
                    verdict=DecisionVerdict.WITHHOLD,
                    reason="awaiting_utilities_lane",
                    inputs={"model": str(job.model), "control_type": control_type},
                )
        for job_id, _held_seconds in self._dispatch_holds.release_utilities_lane_holds(held_ids):
            self._resolve_dispatch_decision(job_id, reason="utilities_lane_hold_released")
        return expired

    def job_awaits_utilities_lane(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``job`` is held for the image-utilities lane to serve its control type."""
        return job.id_ is not None and str(job.id_) in self._dispatch_holds.utilities_lane_holds

    def utilities_lane_held_job_ids(self) -> set[str]:
        """The ids of the jobs held for the image-utilities lane, for the deadlock detector's exemption."""
        return set(self._dispatch_holds.utilities_lane_holds)

    def _resolve_dispatch_decision(self, job_id: str, *, reason: str, inputs: FlatScalarMap | None = None) -> None:
        """Close any open dispatch-hold decision for ``job_id`` with a final resolving record.

        A resolving verdict for a subject the recorder is not tracking is dropped, so calling this for a
        job that was never held is harmless. ``inputs`` holds the verdict's terms when the resolving record is the
        pass's only record, as a reroute's is.
        """
        if self._decision_sink is None:
            return
        self._decision_sink(
            decision_kind=DecisionKind.INFERENCE_DISPATCH,
            subject=job_id,
            verdict=DecisionVerdict.NO_OP,
            reason=reason,
            inputs=inputs,
        )

    def _dispatch_hold_is_standing(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``job``'s dispatch hold has stood long enough to be a wedge rather than a tight moment.

        Read from the hold ledger the gate already keeps, so the bound is the hold's own age rather than a
        second clock. A card that is momentarily full while work flows resolves its own holds within a pass
        or two, and stripping an idle lane's tenancy there would trade a warm cache for room the finishing
        job was about to return anyway. Past the stall horizon nothing is finishing, and the tenancy is the
        only thing left to ask.
        """
        if job.id_ is None:
            return False
        return self._dispatch_holds.is_standing(str(job.id_), DISPATCH_STALL_MIN_SECONDS)

    def _reclaim_idle_tenancy_for_head(
        self,
        head_job: ImageGenerateJobPopResponse,
        target_process: HordeProcessInfo,
        *,
        device_index: int | None,
    ) -> bool:
        """Ask idle lanes on this card for tenancy the arbiter cannot name, for a head that does not fit.

        Two holders sit outside the arbiter's eviction description because neither is a resident checkpoint
        it tracks: a lane holding component-cache entries between jobs, and a slot parked on a preload whose
        dispatch never came. Both are the card's, both outlive every job boundary, and neither is returned by
        anything except an unload the parent actuates, so a hold that waits for them to clear waits forever.

        Issued through :meth:`unload_idle_model`, the single reclaim actuator, so this adds a caller rather
        than a second ladder, and one lane at a time: the actuator refuses a slot already unloading, so a
        card needing more than one lane's tenancy gives it up over successive holds rather than being
        stripped in one pass. The head's own target slot is spared, as is any lane holding the head's model
        (reclaiming the copy the head is about to use is the trade this exists to avoid).

        Returns True when at least one unload was issued, which the hold reports as room being on the way.
        """
        active_jobs_on_card = (
            self._jobs_in_progress_on_card(device_index)
            if self._multi_gpu_routing_active and device_index is not None
            else self._job_tracker.jobs_in_progress
        )
        if active_jobs_on_card:
            # A job is sampling on this card, so its completion is the fit the hold is waiting for. Taking an
            # idle lane's cache here would buy room the finishing job is about to return anyway, and pay for
            # it with that lane's next cold load. The tenancy is only worth asking for when nothing on the
            # card is producing a fit at all.
            return False
        head_model = head_job.model
        acted = False
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_id == target_process.process_id:
                continue
            if process_info.loaded_horde_model_name == head_model and head_model is not None:
                continue
            holds_component_tenancy = bool(process_info.held_components)
            if not holds_component_tenancy and not self._slot_is_reclaimable_while_busy(process_info):
                continue
            if self.unload_idle_model(process_info.process_id, device_index=device_index):
                acted = True
                break
        return acted

    def _dispatch_residency_reconciliation_holds(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        *,
        is_head_of_queue: bool = True,
        head_outstanding_mb: float | None = None,
        starvation_clock_job: ImageGenerateJobPopResponse | None = None,
    ) -> bool:
        """Return whether ``next_job``'s dispatch must be held because its VRAM would over-commit the card now.

        The dispatch of an already-RAM-staged job is the moment its weights and first activation actually
        materialise on the device. Admission is consulted at preload and at the second-concurrent-sampler seam,
        but not here, so a job whose materialisation lands beside an idle sibling's still-resident weights can
        tip the card over the paging cliff faster than the tick-paced reclaim reacts. This gate closes that
        seam by pricing the dispatch through the arbiter's single MONOLITHIC_DISPATCH identity (the same
        measured-truth admission math the preload and overlap seams use, testing the candidate against the
        truthful device-free reading net of the outstanding reservations and the noise buffer): a FITS releases
        the dispatch, a DEFER or DENY holds it.

        On a hold the job is never faulted: it keeps its queue position and re-asks on the next scheduling pass.
        The conflicting idle residents are evicted through the one reclaim owner (the same
        :meth:`PlanExecutor.execute_actuations` surface the arbiter's preload-DEFER path drives), never inline and
        never through a second ladder; the head's own target slot is protected. The hold releases only once the
        arbiter next verdicts FITS, matching the verified-reclaim doctrine that a demand is admitted into
        measured reality rather than into hope.

        Model serviceability is decided per model across the worker, so a job can reach this gate pinned by its copy to
        a card whose achievable ceiling it exceeds. A DENY there does not change from tick to tick. When another
        card can seat the same request (:meth:`VramArbiter.any_other_device_can_seat`), the gate retires the copy
        and releases the hold as a reroute (:meth:`_retire_copy_for_reroute`). The next pass places the job through
        the preload path, which can choose another card. A DENY with no other card able to seat the job is held,
        since the arbiter's ceiling attempt owns that case. The arbiter issues that DENY only once the attempt is
        refused or spent, so the hold is recorded with no live remedy (:func:`hold_remedy`) and the recovery
        supervisor reads the queue without waiting out the hold's liveness bound.

        ``is_head_of_queue`` is the truth of whether this dispatch is the genuine head of queue: a line-skip
        dispatch (a smaller ready job selected ahead of a downloading head) is not, so it presents
        ``is_head_of_queue=False`` and ``head_outstanding_mb`` priced from the head it jumped. Head protection
        then holds the line-skipper when admitting it would leave the card without the room the head needs, so
        the head keeps first claim on the physical space rather than being starved behind the skipper. A
        line-skip likewise routes its reclaim through the non-head eviction path, which respects the residency
        and queued-lookahead guards the head escalation would override.

        ``starvation_clock_job`` is the displaced head when a job of the residency's model stands in for it
        (:meth:`_residency_job_stands_in_for_head`), and this dispatch is timed by that head's starvation clock.
        The measured-load probe and the lane rungs wait on that clock, and it runs only for the timed head.
        Without this argument a job with the head's standing would not reach either remedy.
        """
        self._prune_abandoned_dispatch_holds()

        if next_job.model is None:
            return False

        # Under the clearance lease a dispatch only stages the job (weights load at clearance), so price the
        # encode charge here rather than the full materialisation: the full fit-or-evict runs at clearance.
        # Head protection is preserved either way (the head's outstanding charge still reserves room), and the
        # full-price gate that used to park staging on materialisation grounds moves to the clearance VRAM
        # moment. Without the lease this is the VRAM moment, so the full materialisation is priced as before.
        staging_charge_override = pricing.dispatch_staging_charge_mb(
            clearance_lease_active=self._clearance_lease_active(),
            baseline=self._model_metadata.get_baseline(next_job.model),
        )

        # The encode charge is what a staged dispatch uploads, resident diffusion weights or not: the child
        # released its text encoder before the last sampling wait and uploads it again for this encode. It is
        # priced beside a running sampler, whose window the upload would land in. A sibling still waiting for
        # its grant is not one (:meth:`_running_sampler_jobs`): it may be waiting for room this lane holds,
        # and holding this job behind it would leave both waiting until the lease-acquire timeout. Only a
        # family whose encode is charged above the base staging charge is priced. A hold moves the encode
        # from the running sampler's window to after it, which costs every held job the encode's duration,
        # and an encode of the base size beside a sampler has not been seen to overfill a card.
        prices_resident_encode = (
            staging_charge_override is not None
            and staging_charge_override > pricing.staging_charge_mb(None)
            and bool(self._running_sampler_jobs(process_with_model.device_index))
        )
        if prices_resident_encode:
            # The sampler's grant may have been booked in this control-loop iteration, after the arbiter's cycle
            # was frozen, and this upload is large enough to overfill the card beside it. The refresh is limited
            # to this dispatch: a grant and the other lane's next dispatch in one iteration is the ordinary
            # hand-off, and pricing every such dispatch against the new grant holds it until the sampler's
            # weights have landed.
            self.refresh_vram_arbiter_reservations()
        outcome = self._evaluate_materialization_admission(
            next_job,
            process_with_model,
            is_head_of_queue=is_head_of_queue,
            head_outstanding_mb=head_outstanding_mb,
            candidate_delta_override_mb=staging_charge_override,
            resident_dispatch_prices_encode=prices_resident_encode,
            starvation_clock_job=starvation_clock_job,
        )
        verdict = outcome.verdict
        device_index = outcome.device_index

        room = verdict.room
        if verdict.admits:
            admit_inputs: FlatScalarMap | None = None
            if next_job.id_ is not None and str(next_job.id_) in self._dispatch_holds.hold_since:
                # Only a held job gets a resolving record, so the admitting figures are built only for one. The
                # hold's own records show why the job waited, and this one shows what the arbiter measured when
                # it let the job through.
                admit_room_inputs: FlatScalarMap = dict(
                    self._dispatch_hold_context_inputs(
                        next_job,
                        device_index=device_index,
                        starvation_clock_job=starvation_clock_job,
                    ),
                )
                if room is not None:
                    admit_room_inputs.update(room.as_inputs())
                admit_inputs = self._dispatch_decision_inputs(
                    next_job,
                    outcome,
                    is_head_of_queue=is_head_of_queue,
                    room_inputs=admit_room_inputs,
                )
                admit_inputs["admit_reason"] = verdict.reason
                admit_inputs["measured_attempt"] = verdict.measured_attempt
            self._resolve_dispatch_hold(
                next_job,
                measured_attempt=verdict.measured_attempt,
                decision_inputs=admit_inputs,
            )
            return False

        hold_context = self._dispatch_hold_context_inputs(
            next_job,
            device_index=device_index,
            starvation_clock_job=starvation_clock_job,
        )
        room_inputs: FlatScalarMap = dict(hold_context)
        if room is not None:
            room_inputs.update(room.as_inputs())

        # A reroute leaves this card, so it runs before the tenancy reclaim. Evicting an idle sibling here would
        # cost that sibling its warm cache for a head that is about to be placed elsewhere.
        if outcome.other_card_can_seat and self._retire_copy_for_reroute(
            next_job,
            process_with_model,
            device_index=device_index,
            verdict=verdict,
            room_inputs=room_inputs,
            decision_inputs=self._dispatch_decision_inputs(
                next_job,
                outcome,
                is_head_of_queue=is_head_of_queue,
                room_inputs=room_inputs,
            ),
        ):
            return True

        # The arbiter describes evictions in terms of resident checkpoints, so a card held by idle tenancy it
        # cannot name (a lane's component cache, a slot parked on a preload nothing dispatched) yields no
        # command and the hold waits on a fit nothing is producing. Ask those holders for the card back
        # through the one reclaim actuator before recording a hold that reclaims nothing.
        tenancy_reclaimed = False
        if is_head_of_queue and not outcome.actuations_applied and self._dispatch_hold_is_standing(next_job):
            tenancy_reclaimed = self._reclaim_idle_tenancy_for_head(
                next_job,
                process_with_model,
                device_index=device_index,
            )

        reclaim_applied = bool(outcome.actuations_applied) or tenancy_reclaimed
        remedy = hold_remedy(
            denied=verdict.disposition is VramDisposition.DENY,
            reroute_pending=outcome.other_card_can_seat,
            reclaim_applied=reclaim_applied,
            teardown_grace_open=verdict.teardown_grace_open,
            probe_pending=(
                self._job_tracker.is_measured_attempt_on_device(next_job, device_index)
                or not self._job_tracker.has_spent_measured_attempt_on_device(next_job, device_index)
            ),
        )
        self._note_dispatch_hold(
            next_job,
            reclaim_applied=reclaim_applied,
            remedy=remedy,
            room_inputs=room_inputs,
        )

        if self._decision_sink is not None and next_job.id_ is not None:
            self._decision_sink(
                decision_kind=DecisionKind.INFERENCE_DISPATCH,
                subject=str(next_job.id_),
                verdict=DecisionVerdict.DEFER,
                reason=verdict.reason or verdict.disposition.value,
                inputs=self._dispatch_decision_inputs(
                    next_job,
                    outcome,
                    is_head_of_queue=is_head_of_queue,
                    room_inputs=room_inputs,
                ),
            )

        suppressed = self._diagnostics.suppressed_count(
            "dispatch_residency_hold",
            (str(next_job.id_), verdict.disposition.value),
        )
        if suppressed is not None:
            # Only claim the eviction when an actuator accepted it. A proposed command can be declined because
            # its target became busy, protected, or was already reclaimed; that leaves the measured state
            # unchanged and must not be described as room being on the way.
            reclaim_note = (
                " Evicting idle VRAM so the job's materialisation fits the card before it commits to VRAM."
                if outcome.actuations_applied or tenancy_reclaimed
                else (
                    " Reclaim was proposed but no actuator accepted it; the hold remains eligible for escalation."
                    if outcome.actuations_requested
                    else (
                        " Nothing is being reclaimed for this hold; it releases when the arbiter next verdicts a fit."
                        if remedy.live
                        else (
                            " Nothing is being reclaimed for this hold and no remedy is left on this card, so "
                            "recovery reads the queue on its own terms."
                        )
                    )
                )
            )
            room_note = f" Room: {room.describe()}." if room is not None else ""
            logger.opt(colors=True).warning(
                f"<fg #f0beff>Holding dispatch of {{}} to reconcile residency: {verdict.stated}.{reclaim_note}"
                f"{room_note} {self._dispatch_hold_context_phrase(hold_context)}</>",
                next_job.model,
            )
        return True

    @staticmethod
    def _dispatch_decision_inputs(
        job: ImageGenerateJobPopResponse,
        outcome: _MaterializationOutcome,
        *,
        is_head_of_queue: bool,
        room_inputs: FlatScalarMap,
    ) -> FlatScalarMap:
        """Return the terms a dispatch-gate decision record reports for a verdict."""
        measured = outcome.verdict.measured
        candidate_delta_mb = outcome.candidate_delta_mb
        inputs: FlatScalarMap = {
            "model": str(job.model),
            "device_index": outcome.device_index,
            "candidate_delta_mb": None if candidate_delta_mb is None else round(candidate_delta_mb, 1),
            "device_free_mb": None if measured.device_free_mb is None else round(measured.device_free_mb, 1),
            "available_mb": None if measured.available_mb is None else round(measured.available_mb, 1),
            "outstanding_reservations_mb": round(measured.outstanding_reservations_mb, 1),
            "noise_buffer_mb": round(measured.noise_buffer_mb, 1),
            "is_head_of_queue": is_head_of_queue,
            "reclaim_requested": bool(outcome.actuations_requested),
            "reclaim_applied": bool(outcome.actuations_applied),
            "reclaim_requested_kinds": ",".join(command.kind.value for command in outcome.actuations_requested),
            "reclaim_applied_kinds": ",".join(command.kind.value for command in outcome.actuations_applied),
        }
        inputs.update(room_inputs)
        return inputs

    def _retire_copy_for_reroute(
        self,
        job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo,
        *,
        device_index: int | None,
        verdict: VramVerdict,
        room_inputs: FlatScalarMap,
        decision_inputs: FlatScalarMap,
    ) -> bool:
        """Unload the copy that pins ``job`` to a card the arbiter denies, and release the job's hold as a reroute.

        Dispatch places a job on the lane holding its model by name, and only the preload pass places a job across
        cards. While the copy stands, the job is priced on this card every pass and denied every pass. The copy is
        retired by :meth:`_retire_pinning_copy`.

        Returns True when the unload was sent and the hold was released.
        """
        if not self._retire_pinning_copy(job, process_info):
            return False
        # The hold is noted so the release is recorded with this verdict's room. The release is the pass's only
        # decision record.
        self._note_dispatch_hold(job, reclaim_applied=False, remedy=HoldRemedy.REROUTE, room_inputs=room_inputs)
        self._resolve_dispatch_hold(job, rerouted=True, decision_inputs=decision_inputs)
        logger.opt(colors=True).warning(
            f"<fg #f0beff>Rerouting {{}} job {str(job.id_)[:8]} off device {device_index}: {verdict.stated}. "
            f"Another card can seat it, so process {process_info.process_id}'s copy is unloaded from RAM and the "
            "job is placed again by preload.</>",
            job.model,
        )
        return True

    def retire_copy_pinning_given_up_job(self, job: ImageGenerateJobPopResponse) -> bool:
        """Unload the copy that pinned the held ``job``, as save-our-ship gives the job up.

        The give-up calls this only for a job whose dispatch was held (:attr:`dispatch_holds`). It owns this because
        faulting the job leaves its copy on the lane. A copy the scheduler could not
        dispatch from would pin the next job of the same model to the same card, where it is held the same way.
        Without the copy, the next job is placed by preload, which prices every card. The keep-rules are those of
        the dispatch gate's reroute (:meth:`_retire_pinning_copy`).

        Returns True when the unload was sent.
        """
        process_info = self.resident_process_for_job(job)
        if process_info is None or not self._retire_pinning_copy(job, process_info):
            return False
        logger.warning(
            f"Save-our-ship: gave up on {job.model} job {str(job.id_)[:8]}, so process {process_info.process_id}'s "
            f"copy on device {process_info.device_index} is unloaded from RAM and the next job of the model is "
            "placed by preload.",
        )
        return True

    def _retire_pinning_copy(self, job: ImageGenerateJobPopResponse, process_info: HordeProcessInfo) -> bool:
        """Unload from RAM the copy of ``job``'s model on ``process_info``, the lane where dispatch places ``job``.

        The copy is unloaded with :meth:`unload_from_ram`, the reclaim paths' RAM unload. A by-name copy whose
        weights are in host RAM does not hold device memory, so a VRAM unload would not free any and would leave
        the lane recording the model.

        The copy is kept when the lane owns a job or is loading, or when an unload from RAM is already on the way.
        Another queued job for the same model does not keep it, since that job would be pinned to the same copy on
        the same card and held the same way.

        Returns True when the unload was sent.
        """
        model = process_info.loaded_horde_model_name
        if model is None or model != job.model:
            return False
        if process_info.process_type != HordeProcessType.INFERENCE or not process_info.can_accept_job():
            return False
        if (
            process_info.recently_unloaded_from_ram
            or process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM
        ):
            return False
        self.unload_from_ram(process_info.process_id)
        return True

    def _residency_job_stands_in_for_head(
        self,
        job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        line_skip: LineSkip,
    ) -> bool:
        """Return whether a job selected past the head drains the residency that blocks the head on this card.

        True when the card's whole-card residency or dominant run is held for the job's model and the displaced
        head is for a different model. That head cannot take the card until the residency drains, and only jobs
        of the residency's model drain it. A non-head job does not get the lane rungs, the measured-load probe or
        the tenancy reclaim. If only those remedies can close the job's shortfall, the job stays held, the
        residency does not drain and the head waits as well.
        """
        if job.model is None or line_skip.displaced_job.model == job.model:
            return False
        return self._whole_card_ledger.holds_model_on_card(
            job.model,
            self._routing_device_index(process_with_model),
        )

    def _dispatch_hold_context_inputs(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        device_index: int | None,
        starvation_clock_job: ImageGenerateJobPopResponse | None = None,
    ) -> FlatScalarMap:
        """The head's standing with the escape hatches, so a hold record says what it is waiting on.

        ``hold_seconds`` is this gate's own ledger; ``starved_seconds`` is the head-starvation clock the
        measured-load probe is gated on, reported beside its threshold so a reader can see how far the probe
        is; ``probe_state`` names whether that one-shot is still waiting, in progress, or already spent on this
        card; and the whole-card intent fields say whether the forecast is claiming the card for this model or
        has retired that claim on measurement. ``starvation_clock_job`` is the displaced head when a job of the
        residency's model stands in for it. The record then reports that head's clock, which gates the probe.
        """
        held = self._dispatch_holds.held_seconds(str(job.id_)) if job.id_ is not None else None
        hold_seconds = held if held is not None else 0.0
        starved_seconds = self._head_starved_seconds(starvation_clock_job or job)
        if self._job_tracker.is_measured_attempt_on_device(job, device_index):
            probe_state = "in_progress"
        elif self._job_tracker.has_spent_measured_attempt_on_device(job, device_index):
            probe_state = "spent"
        elif starved_seconds >= self._probe_after_seconds(device_index):
            probe_state = "eligible"
        else:
            probe_state = f"waiting_{max(0.0, self._probe_after_seconds(device_index) - starved_seconds):.0f}s"
        inputs: FlatScalarMap = {
            "hold_seconds": round(hold_seconds, 1),
            "starved_seconds": round(starved_seconds, 1),
            "probe_state": probe_state,
        }
        if job.model is not None:
            baseline = self._model_metadata.get_baseline(job.model)
            forecast = self._forecast_streaming(job, baseline, device_index=device_index)
            inputs["whole_card_wants"] = forecast.wants_whole_card
            inputs["whole_card_retired_by_measurement"] = forecast.measured_retires_whole_card_intent
            inputs["whole_card_measured_mb"] = (
                None if forecast.measured_footprint_mb is None else round(forecast.measured_footprint_mb, 1)
            )
            inputs["whole_card_observations"] = forecast.measured_observation_count
        return inputs

    @staticmethod
    def _dispatch_hold_context_phrase(context: FlatScalarMap) -> str:
        """Render the hold context as the tail of the hold line."""
        whole_card = context.get("whole_card_wants")
        if whole_card is True:
            retired = context.get("whole_card_retired_by_measurement") is True
            intent = "whole-card intent retired by measurement" if retired else "whole-card intent standing"
        else:
            intent = "no whole-card intent"
        return (
            f"Held {context.get('hold_seconds', 0)}s, head starved {context.get('starved_seconds', 0)}s, "
            f"probe {context.get('probe_state')}, {intent}."
        )

    def _evaluate_materialization_admission(
        self,
        next_job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        *,
        is_head_of_queue: bool,
        head_outstanding_mb: float | None,
        candidate_delta_override_mb: float | None = None,
        nets_own_dispatch_reservation: bool = False,
        resident_dispatch_prices_encode: bool = False,
        starvation_clock_job: ImageGenerateJobPopResponse | None = None,
    ) -> _MaterializationOutcome:
        """Price a job's VRAM materialisation through the single MONOLITHIC_DISPATCH arbiter identity.

        The core shared by the dispatch residency-reconciliation gate and the clearance gate: the request is
        built from one scheduling snapshot (:func:`build_materialization_request` documents the override and
        the netting), evaluated against one frozen measurement, and on a non-admit the described idle-resident
        eviction runs through the one reclaim owner (:meth:`PlanExecutor.execute_actuations`), sparing the head's
        own target slot. Hold bookkeeping and logging stay with the callers.

        Both callers guarantee a tracked job with a model before pricing.
        """
        if next_job.model is None:
            raise ValueError("materialisation admission requires a job with a model")
        if next_job.id_ is None:
            raise ValueError("materialisation admission requires a tracked job")
        # Freeze the arbiter before taking the snapshot, so the snapshot's card state, the teardown widening
        # and the verdict all read the same measurement.
        arbiter = self._ensure_preload_arbiter()
        priced = build_materialization_request(
            self.snapshot(),
            str(next_job.id_),
            process_with_model.process_id,
            arbiter=arbiter,
            is_head_of_queue=is_head_of_queue,
            head_outstanding_mb=head_outstanding_mb,
            candidate_delta_override_mb=candidate_delta_override_mb,
            nets_own_dispatch_reservation=nets_own_dispatch_reservation,
            resident_dispatch_prices_encode=resident_dispatch_prices_encode,
            starvation_clock_job_id=(
                str(starvation_clock_job.id_)
                if starvation_clock_job is not None and starvation_clock_job.id_ is not None
                else None
            ),
        )
        verdict = arbiter.evaluate(priced.request)
        if verdict.admits:
            if verdict.measured_attempt:
                self._mark_measured_attempt(next_job, priced.request, device_index=priced.device_index)
            applied: tuple[ActuatorCommand, ...] = ()
        else:
            applied = self._actuate_materialization_verdict(
                next_job,
                process_with_model,
                priced,
                verdict,
                is_head_of_queue=is_head_of_queue,
            )
        return _MaterializationOutcome(
            verdict=verdict,
            candidate_delta_mb=priced.candidate_delta_mb,
            device_index=priced.device_index,
            actuations_requested=() if verdict.admits else verdict.required_actuations,
            actuations_applied=applied,
            other_card_can_seat=(
                verdict.disposition is VramDisposition.DENY
                and arbiter.any_other_device_can_seat(priced.request, exclude_device_index=priced.device_index)
            ),
        )

    def _actuate_materialization_verdict(
        self,
        job: ImageGenerateJobPopResponse,
        process_with_model: HordeProcessInfo,
        priced: MaterializationRequest,
        verdict: VramVerdict,
        *,
        is_head_of_queue: bool,
    ) -> tuple[ActuatorCommand, ...]:
        """Run a non-admitting materialisation verdict's evictions through the single reclaim owner.

        The head's own target slot is spared, and the ladder books each lane pause the starved-head rungs
        actuate as a restore obligation held for this job. The caller holds (dispatch or clearance) and re-asks
        next pass, releasing once the arbiter verdicts FITS on the reclaimed room. The verdict's measured deficit
        travels as the head's shortfall, so the idle-model eviction keeps a copy a popped job names while unnamed
        copies cover it.
        """
        return self._executor.execute_actuations(
            verdict.required_actuations,
            device_index=priced.device_index,
            for_head_of_queue=is_head_of_queue,
            head=HeadReclaimContext(
                model=job.model,
                target_process_id=process_with_model.process_id,
                max_resident=priced.max_resident,
                beneficiary=str(job.id_),
            ),
        )

    def head_of_queue_is_parked(self) -> bool:
        """Whether the queue has stopped moving behind a head that is not dispatching.

        The same clock the dispatch-stall diagnostic reads, exposed so resource owners can tell a card that is
        merely idle from one whose queue is not moving. Two facts are required, because either alone is
        ordinary: a head undispatched past the stall threshold is normal backpressure while a sibling samples,
        and an idle pool is normal when there is nothing to serve. Together they are a queue no one is serving.
        """
        if self._process_map.has_inference_in_progress():
            return False
        head = self._job_tracker.undispatched_head()
        if head is None:
            return False
        return self._head_starved_seconds(head) >= DISPATCH_STALL_MIN_SECONDS

    def job_awaits_admission(self, job_id: str) -> bool:
        """Whether a queued job has yet to finish sampling: undispatched, staged, or inside its denoise loop.

        The restore evidence for a lane pause booked for this job, held for the whole sample the head was cleared
        for: the paused lanes' contexts and the sample's remaining growth after its first step do not fit
        together on a card the arbiter had to clear. It reads the job's place in the queue, which it leaves when
        its inference result or fault lands. The card's free memory is not read because the pause changed it,
        and the slot's state is not read because a warm slot reports the previous job's ``INFERENCE_COMPLETE``
        until the new job primes.
        """
        return any(str(job.id_) == job_id for job in self._job_tracker.jobs_pending_inference)

    def latest_affinity_skips(self) -> int:
        """Return the committed affinity line-skips the currently-tracked displaced head has taken (visibility)."""
        return self._affinity_skip_state.skip_count

    def latest_affinity_skip_seconds(self) -> float:
        """Return the wall-clock seconds since the tracked displaced head's first affinity skip (0 if none)."""
        if self._affinity_skip_state.skip_count == 0:
            return 0.0
        return self._clock() - self._affinity_skip_state.first_skip_time

    def latest_safety_placement_card(self) -> int | None:
        """Return the card the safety process currently occupies, or None when safety is off-GPU (on CPU)."""
        return self._process_lifecycle.safety_gpu_card_index()

    def _jobs_in_progress_in_dispatch_scope(self, device_index: int) -> bool:
        """Whether work is already sampling in the scope a dispatch onto ``device_index`` shares memory with.

        One card on a multi-card worker; the whole worker otherwise, which is the single-GPU answer unchanged.
        """
        if not self._multi_gpu_routing_active:
            return len(self._job_tracker.jobs_in_progress) > 0
        return len(self._jobs_in_progress_on_card(device_index)) > 0

    def _barrier_covers_card(self, device_index: int) -> bool:
        """Whether the head-priority barrier withholds a dispatch that would land on ``device_index``.

        The barrier's remedy is the running jobs draining so the barred head's preload reaches the
        no-live-consumer best-effort admit. That escape is judged per card (the admission asks whether *this
        card* has a live job holding it), so the cards that have to empty are the one the head's own load is
        aimed at, and no other: withholding dispatch from a card the head will never load onto costs duty and
        brings the head's admit no closer.

        A barred head that names no card is cold everywhere, so its load has not chosen a card yet; the
        preload pass will choose one among the cards eligible to serve it. The drain therefore has to happen
        on an eligible card and nowhere else. An ineligible card can never host that load, so it goes on
        dispatching; and if some eligible card is already free of live work, the no-live-consumer escape is
        satisfied where the load will land and nothing needs to be withheld at all. Only while every eligible
        card is busy is dispatch onto them withheld, which is the drain the barrier exists to produce.

        A barred head that cannot be found in the queue at all, or names no eligible card, keeps the
        fleet-wide answer: nothing identifies a card whose draining admits it.
        """
        if not self._multi_gpu_routing_active:
            return True
        barred_card = self._barred_head_card_index()
        if barred_card is not None:
            return barred_card == device_index
        eligible_cards = self._barred_head_eligible_cards()
        if not eligible_cards:
            return True
        if any(not self._jobs_in_progress_on_card(card) for card in eligible_cards):
            return False
        return device_index in eligible_cards

    def _barred_head_eligible_cards(self) -> set[int]:
        """The cards whose config can serve the barred head, which are the cards its load may be placed on."""
        barred_head = self._barred_head_job()
        return self._eligible_card_indices(barred_head) if barred_head is not None else set()

    def _barred_head_job(self) -> ImageGenerateJobPopResponse | None:
        """The pending job the head-priority barrier is held for, or None when none is held or it has departed."""
        barrier_job_id = self._head_admission.barrier_job_id
        if barrier_job_id is None:
            return None
        return next(
            (job for job in self._job_tracker.jobs_pending_inference if str(job.id_) == barrier_job_id),
            None,
        )

    def _barred_head_card_index(self) -> int | None:
        """The card the barred head's load is aimed at, or None when it names none.

        Read in the order the head would reach a lane: an eligible resident copy it could be dispatched onto,
        then a load of its model already in flight, then a lane still retaining its weights.
        """
        barred_head = self._barred_head_job()
        if barred_head is None or barred_head.model is None:
            return None
        resident = self.resident_process_for_job(barred_head, include_reserved=True)
        if resident is not None:
            return resident.device_index
        loading_cards = self._cards_loading_model(barred_head)
        if loading_cards:
            return min(loading_cards)
        retainer = next(
            (
                process_info
                for process_info in self._process_map.values()
                if process_info.process_type == HordeProcessType.INFERENCE
                and process_info.retained_resident_model == barred_head.model
            ),
            None,
        )
        return retainer.device_index if retainer is not None else None

    async def start_inference(self) -> bool:
        """Start inference for the next job in jobs_pending_inference, if possible.

        During graceful shutdown the worker keeps draining the queue it already popped rather than
        faulting it: the job popper stops accepting NEW jobs once shutdown is armed, so the only jobs
        that can dispatch here are ones accepted before the stop. They are given a chance to finish,
        bounded by the per-job-scaled shutdown grace and the force-kill backstop; whatever genuinely
        cannot finish in time is still fault-reported so the horde reissues it promptly.

        Three outcomes, not two. A dispatch happens, or nothing selectable is left, or a gate withholds the
        job that was selected. The third is a fact about one card: the withheld job keeps its queue position
        and its gate keeps its clocks, while every other card's ready work is still runnable this cycle. So a
        withheld selection is recorded and the walk resumes for work another card can take, rather than
        reading as "nothing more can start" and idling the fleet behind one held head. On a single-GPU host
        the resumed walk has nowhere else to look and returns nothing, which is the original behaviour: a
        held head ends the loop. Two exceptions apply there. Work that fits beside the post-processing lane's
        chain can still run on the same card when a job is withheld for the lane, and a rung-1 run's job can run
        on the lane holding its weights when a head is withheld for residency (:meth:`_select_dominant_run_job`).
        """
        next_job_and_process = await self.get_next_job_and_process()

        while next_job_and_process is not None:
            withheld = self._dispatch_withheld_by(next_job_and_process)
            if withheld is None:
                await self._commit_dispatch(next_job_and_process)
                return True
            if withheld.job_id in self._dispatch_holds.cycle_declines:
                # The gate has already answered for this job this cycle, so the selection that offered it again
                # has nothing new to find. Ending the walk here keeps a selection that outlives its decline a
                # stalled tick that the starvation backstops break, never a loop with no exit.
                return False
            self._dispatch_holds.note_decline(withheld)
            if not self._multi_gpu_routing_active and withheld.bucket not in (
                SlotDutyBucket.POST_PROCESSING_DEFER,
                SlotDutyBucket.RESIDENCY_RECONCILIATION,
            ):
                return False
            next_job_and_process = await self.get_next_job_and_process()

        return False

    def _dispatch_withheld_by(self, next_job_and_process: NextJobAndProcess) -> DispatchDecline | None:
        """The gate withholding this selected dispatch, or None when every gate passes and it may commit.

        One place to ask "may this pair run right now", so the dispatch loop can tell a withheld selection
        from an empty queue and route around the first without re-deriving any gate's arithmetic. The gates
        keep their own bookkeeping (the barrier's edge-triggered notice, the post-processing defer record, the
        residency and retention hold ledgers) exactly as they had it; what is added is the named record the
        stall explainer and the rest of the cycle read.
        """
        process_with_model = next_job_and_process.process_with_model
        next_job = next_job_and_process.next_job

        def withheld(bucket: SlotDutyBucket, detail: str) -> DispatchDecline:
            """Name this gate's refusal of ``next_job``, against the card the dispatch would have landed on."""
            return DispatchDecline(
                job_id=str(next_job.id_),
                bucket=bucket,
                device_index=process_with_model.device_index,
                detail=detail,
            )

        if self._head_admission.barrier_withholds(
            str(next_job.id_) if next_job.id_ is not None else None,
        ) and self._barrier_covers_card(process_with_model.device_index):
            # A starved head has latched the head-priority barrier: withhold every dispatch but the head's own
            # onto the card its load is aimed at, so that card's running jobs drain and the head reaches its
            # best-effort admit (:meth:`_barrier_covers_card`). The head keeps its queue position and
            # dispatches the moment the barrier releases.
            if not self._head_admission.barrier_withhold_logged:
                logger.opt(colors=True).info(
                    "<fg #7b7d7d><i>Holding dispatch of job {} behind the head-priority "
                    "barrier so running jobs drain for the starved head.</i></>",
                    str(next_job.id_)[:8],
                )
                self._head_admission.barrier_withhold_logged = True
            return withheld(
                SlotDutyBucket.HEAD_PRIORITY_BARRIER,
                "the head-priority barrier is withholding dispatch onto that card so its running jobs drain "
                "and the starved head reaches its best-effort admit",
            )

        if not self._job_tracker.confirm_aux_preparation_at_dispatch(next_job):
            # An unprepared aux job is not dispatchable: it holds no lane and no VRAM reservation while the
            # pop-time prefetch pipeline places its LoRAs/TIs on disk and clears its preparation gate. It is
            # already skipped by dispatch selection and preload admission, so a fitting sibling flows past it;
            # this remains as the terminal gate so such a job can never seize a lane by any path. Readiness is
            # re-run here, line skips included, because the skip list sent with the job is read from the same
            # decision, and a skip that lapsed since the job was prepared sends the job back to preparation.
            return withheld(
                SlotDutyBucket.AUX_PREPARATION,
                "its auxiliary models are still being placed on disk, so it holds no lane and cannot sample",
            )

        if next_job_and_process.line_skip is None and self.job_awaits_utilities_lane(next_job):
            # Selection already skips a lane-held job. This terminal gate keeps one from seizing a lane by any path.
            return withheld(
                SlotDutyBucket.UTILITIES_LANE_BRING_UP,
                "the image-utilities lane cannot serve its control type yet and is coming up to serve it",
            )

        if self._job_tracker.is_degraded_dispatch_pending(next_job) and self._jobs_in_progress_in_dispatch_scope(
            process_with_model.device_index,
        ):
            # A degraded retry (after a resource/OOM failure) runs in isolation to minimise VRAM
            # pressure: defer it until no other job is sampling. It keeps its head-of-queue position, so
            # it dispatches as soon as the in-flight jobs drain rather than being starved. The pressure it
            # avoids is on the card it would land on, so on a multi-card worker it waits for that card only:
            # a sibling card's sampling neither shares its allocator nor its device memory, and waiting for
            # the whole fleet to be empty would leave the retry unrunnable for as long as any card has work.
            return withheld(
                SlotDutyBucket.DEGRADED_ISOLATION_PENDING,
                "its next dispatch must run degraded/isolated and is waiting for the card to clear of other work",
            )

        if self._prestaged_whole_card_not_ready(next_job, process_with_model):
            # The head was pre-staged into RAM while another job held the device; sampling commits its
            # weights to VRAM, so it must wait for the residency to finish collapsing to sole residency
            # (idle siblings stopped, safety off-GPU, the card drained) before it starts. Otherwise a
            # lingering sibling context would force its first step to stream over the bus. It keeps its
            # head-of-queue position, so it dispatches the moment the residency converges.
            return withheld(
                SlotDutyBucket.WHOLE_CARD_CONVERGENCE,
                "its pre-staged whole-card residency has not finished collapsing to sole residency, and "
                "sampling before it does would stream its first step over the bus",
            )

        post_processing_deferred = self._should_defer_dispatch_for_post_processing(
            next_job,
            process_with_model=process_with_model,
        )
        self._note_post_processing_defer(next_job, deferred=post_processing_deferred)
        if post_processing_deferred:
            # Post-processing either holds the card or is waiting for the active sampler to drain, and this
            # job's sampling peak cannot share the card with it.
            return withheld(
                SlotDutyBucket.POST_PROCESSING_DEFER,
                "an in-flight post-processing chain's committed VRAM and this job's sampling peak cannot "
                "share the card, and it dispatches once the chain releases the device",
            )

        line_skip = next_job_and_process.line_skip
        stood_in_head = (
            line_skip.displaced_job
            if line_skip is not None
            and self._residency_job_stands_in_for_head(next_job, process_with_model, line_skip)
            else None
        )
        has_head_standing = line_skip is None or stood_in_head is not None
        if self._budget_active() and self._dispatch_residency_reconciliation_holds(
            next_job,
            process_with_model,
            # A line-skip dispatch is not the true head of queue, so it presents is_head_of_queue=False and the
            # head it jumped priced as head_outstanding_mb. Head protection reserves the card's physical room
            # for a head that could use it now; a head whose lanes are all running a job prices as no demand.
            # A job of the model that holds the card's residency is the exception. The head waits for that
            # residency to drain, so the job takes the head's standing and is timed by the head's clock.
            is_head_of_queue=has_head_standing,
            head_outstanding_mb=(
                None
                if has_head_standing or line_skip is None
                else self._displaced_head_outstanding_mb(
                    line_skip.displaced_job,
                    device_index=self._routing_device_index(process_with_model),
                )
            ),
            starvation_clock_job=stood_in_head,
        ):
            # The staged job's VRAM materialisation would over-commit the card. The job keeps its head-of-queue
            # position and re-asks next pass. The decline reports the remedy the gate recorded for the hold, since a
            # DENY on this card has no reclaim and a DEFER may be waiting on a grace or the probe rather than an
            # eviction. This is the seam where RAM-staged weights commit to VRAM, which neither the preload nor
            # the second-sampler admission consult.
            return withheld(
                SlotDutyBucket.RESIDENCY_RECONCILIATION,
                residency_hold_detail(
                    self._dispatch_holds.remedies.get(str(next_job.id_)) if next_job.id_ is not None else None,
                ),
            )

        if self._retained_resident_dispatch_holds(next_job, process_with_model):
            # Weights another slot holds across jobs occupy the card this dispatch would load into. The job
            # keeps its head-of-queue position while they are asked back, and dispatches once the card has
            # evidenced the free rather than the moment the request went out.
            return withheld(
                SlotDutyBucket.RESIDENCY_RECONCILIATION,
                "a sibling slot holds model weights across jobs that this job's materialisation cannot fit "
                "beside, and it dispatches once the card gives them back",
            )

        return None

    async def _commit_dispatch(self, next_job_and_process: NextJobAndProcess) -> None:
        """Dispatch a selection every gate has passed: record the pass, disclose it, and send the start.

        Split from the gate ladder so a withheld selection can be routed around without any part of the
        commit running. Everything here is downstream of the last gate and unchanged by that split: the
        affinity window advances only on a committed dispatch, and the start logging fires only once the job
        is genuinely going.
        """
        bridge_data = self._runtime_config.bridge_data
        process_with_model = next_job_and_process.process_with_model
        next_job = next_job_and_process.next_job
        line_skip = next_job_and_process.line_skip
        degraded_dispatch = self._job_tracker.is_degraded_dispatch_pending(next_job)

        # Every hold gate is passed, so this dispatch is committed: advance the affinity skip window here
        # (never in get_next_job_and_process, which runs twice a cycle and must stay pure for information_only).
        # A resident_bypass skip is counted against the displaced head; a direct head dispatch (no line-skip)
        # closes the window. A diversity line-skip leaves the window untouched: the head is still pending, its
        # process merely busy, so it is not being aged by the affinity path. A cross_card skip is untouched for
        # the same reason and a stronger one: it lands on a card the head is not waiting for, so it neither
        # delays the head nor spends any part of the window that bounds how long a head may be passed.
        # A placement reorder is counted the same way. The promoted job arrives here as the head (no line-skip
        # was needed to reach it), so without this the direct-dispatch branch below would reset the window every
        # time and the ceiling could never accumulate: a head could then be passed without bound. Seating a job
        # ahead of the head *is* a committed pass of that head, which is exactly what the window counts, and the
        # ceiling is what bounds the reorder on a worker whose jobs carry no ttl for the age override to read.
        reordered_ahead_of = self._reordered_head_displaced_by(next_job) if line_skip is None else None
        if line_skip is not None and line_skip.reason == "resident_bypass":
            displaced_head_id = str(line_skip.displaced_job.id_) if line_skip.displaced_job.id_ is not None else None
            if displaced_head_id is not None:
                self._affinity_skip_state = record_affinity_skip(
                    self._affinity_skip_state,
                    displaced_head_id,
                    self._clock(),
                )
        elif reordered_ahead_of is not None:
            self._note_retention_reorder(next_job, reordered_ahead_of, process_with_model)
            self._retention.note_affinity_reorder()
            displaced_head_id = str(reordered_ahead_of.id_) if reordered_ahead_of.id_ is not None else None
            if displaced_head_id is not None:
                self._affinity_skip_state = record_affinity_skip(
                    self._affinity_skip_state,
                    displaced_head_id,
                    self._clock(),
                )
        elif line_skip is None:
            self._affinity_skip_state = AffinitySkipState()

        if line_skip is not None:
            if line_skip.reason == "resident_bypass":
                skip_detail = affinity_skip_disclosure(
                    self._affinity_skip_state,
                    now=self._clock(),
                    budget_seconds=affinity_budget_seconds(self._state.recent_job_ttl),
                    max_skips=_AFFINITY_MAX_SKIPS,
                )
            elif line_skip.reason == "cross_card":
                skip_detail = (
                    "the displaced job's card cannot seat it right now, and this job runs on a different card "
                    "whose capacity the displaced job is not waiting for"
                )
            elif line_skip.reason == "post_processing_hold":
                skip_detail = (
                    "the displaced job cannot share the card with the post-processing lane's work, and this job can"
                )
            elif line_skip.reason == "dominant_run":
                skip_detail = (
                    "the displaced job waits for a dominant-model run's weights to leave the card, and this job is "
                    "that run's, on the lane already holding them"
                )
            elif (
                self._whole_card_ledger.governor_deferred_head(
                    self._routing_device_index(process_with_model),
                    now=self._clock(),
                )
                == line_skip.displaced_job.model
            ):
                skip_detail = (
                    "the establish-rate limiter is deferring the displaced job's whole-card residency, and this job's "
                    "model is already resident on a free lane"
                )
            else:
                skip_detail = "the displaced job's process is busy sampling its own model"
            # Log contract: analysis/log_signatures.py (line_skip).
            logger.info(
                f"Job {next_job.id_} skipped the line ({line_skip.reason}) and will run on process "
                f"{process_with_model.process_id} ahead of job {line_skip.displaced_job.id_}: {skip_detail}.",
            )

        # The lane's residency at this dispatch, for the performance model's overhead figure. Read from the map
        # before any eviction this commit sends: the child reports an eviction only later, so the map would still
        # say resident for a lane that is about to load cold.
        model_entry = self._horde_model_map.root.get(next_job.model) if next_job.model is not None else None
        resident_at_dispatch = (
            model_entry is not None
            and model_entry.horde_model_load_state is ModelLoadState.LOADED_IN_VRAM
            and model_entry.process_id == process_with_model.process_id
            and not process_with_model.device_copy_departing
        )

        if bridge_data.unload_models_from_vram_often:
            self.unload_models_from_vram(process_with_model)
            resident_at_dispatch = False

        if degraded_dispatch:
            # Reclaim VRAM from idle slots before the degraded retry so the job has the best chance to
            # fit, independent of the unload_models_from_vram_often setting.
            self.unload_models_from_vram(process_with_model)
            resident_at_dispatch = False

        if next_job.model is None:
            raise ValueError(f"next_job.model is None ({next_job})")

        process_with_model.batch_amount = next_job.payload.n_iter
        # Record the card this job runs on (None on a single-GPU host) so its over-budget fault streak is
        # kept per card: a model unservable on a small card can still be advertised and run on a larger one.
        dispatched_device_index = self._routing_device_index(process_with_model)
        keep_model_resident_after = self._commit_retention_verdict(
            next_job,
            next_job.model,
            process_with_model,
            evict_other_model=True,
        )

        # Past every hold/fault gate: this job is dispatching now, so emit the start logging here rather than
        # before the reclaim decision (where a deferred or faulted job would mislead the log as "starting").
        color_format_string = "<fg #f0beff>{message}</>"
        # Log contract: analysis/log_signatures.py (inference_dispatched).
        logger.opt(colors=True).info(
            color_format_string,
            message=f"Starting inference for job {str(next_job.id_)[:8]} on process {process_with_model.process_id}",
        )
        self._log_job_dispatch_details(next_job)
        if self._performance_model is not None and next_job.id_ is not None:
            self._performance_model.note_dispatch_residency(str(next_job.id_), resident=resident_at_dispatch)

        await self._dispatch_inference_message(
            next_job,
            process_with_model,
            keep_model_resident_after=keep_model_resident_after,
            dispatched_device_index=dispatched_device_index,
            degraded_dispatch=degraded_dispatch,
        )
        if next_job in self._job_tracker.jobs_in_progress:
            # A start command that did not reach the lane faults the job, and such a job has not run on the card.
            self._whole_card_ledger.note_job_dispatched(dispatched_device_index, model=next_job.model)

        self._pending_line_skip = None

        # A job dispatched: any prior stall reason is now stale. Clear it so the
        # orchestrator intent's "Holding dispatch" does not stick after the stall resolves.
        self._head_admission.clear_stall()

    def _compute_wanted_models(self) -> set[str]:
        """The set of models the worker is actively serving right now.

        Derived from live scheduler state; every model currently resident on an inference
        process, plus every model referenced by a pending or in-progress job. This mirrors the
        affinity computation in :meth:`preload_models`; ``bridge_data.image_models_to_load`` is
        deliberately not used because the harness/canned path never resolves that config field,
        so live state is the only reliable source.

        Fixed-pool seats are deliberately NOT unioned in. This set sizes ``affinity_active`` and biases
        preload decisions, so a seat for a not-yet-loaded model would flip the whole card between the
        fits and overflow VRAM regimes and starve co-resident lanes of headroom. Seats are an advertising
        and RAM-idle-protection concept only: their RAM hold lives in the seat term of
        :meth:`_residency_protects_from_unload`, and under true RAM pressure an idle seat simply yields
        (:meth:`_evict_unprotected_components_under_pressure`).
        """
        wanted: set[str] = {
            p.loaded_horde_model_name
            for p in self._process_map.values()
            if p.process_type == HordeProcessType.INFERENCE and p.loaded_horde_model_name is not None
        }
        wanted.update(j.model for j in self._job_tracker.jobs_pending_inference if j.model is not None)
        wanted.update(j.model for j in self._job_tracker.jobs_in_progress if j.model is not None)
        return wanted

    def _seat_only_idle_models(self) -> frozenset[str]:
        """The seated pool models with no pending or in-progress job right now.

        A seat is "busy" while any pending or in-progress job references its model; those seats keep full
        residency protection. The remainder are seat-only idle models: the worker still advertises them, but
        no live work needs their weights this instant, so under true RAM pressure they yield their staged
        components to avoid a host-memory deadlock. Busy-versus-idle is derived from the same JobTracker demand
        that :meth:`_compute_wanted_models` reads, so no separate busy-seat provider is needed.
        """
        seats = self._pool_protected_models_provider()
        if not seats:
            return frozenset()
        busy_models = {job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None}
        busy_models.update(job.model for job in self._job_tracker.jobs_in_progress if job.model is not None)
        return seats - busy_models

    def _is_model_forecast_to_load(self, model_name: str | None) -> bool:
        """Whether ``model_name`` is already on track to become resident soon.

        True when the model map marks it loading, or an inference process is currently preloading it or
        already holds it preloaded. In that case the job needing it will get a process shortly, so a
        later already-resident job may bypass it to keep the GPU fed rather than the worker idling until
        the load completes. When the model is *not* forecast to load, no bypass is allowed so the budget
        gate's room-making runs and that job makes progress instead of being starved behind bypassers.
        """
        if model_name is None:
            return False
        if self._horde_model_map.is_model_loading(model_name):
            return True
        return any(
            process.process_type == HordeProcessType.INFERENCE
            and process.loaded_horde_model_name == model_name
            and process.last_process_state in (HordeProcessState.PRELOADING_MODEL, HordeProcessState.PRELOADED_MODEL)
            for process in self._process_map.values()
        )

    def _refresh_model_demand(self) -> None:
        """Stamp the current time against every model with live demand (pending/in-progress job).

        Feeds the residency grace period (:meth:`_is_recently_demanded`). Only genuine demand,
        not mere residency, refreshes the stamp, so a loaded-but-idle model's grace still
        expires. Entries well past the grace window are pruned to bound the dict.
        """
        now = self._clock()
        for job in (*self._job_tracker.jobs_pending_inference, *self._job_tracker.jobs_in_progress):
            if job.model is not None:
                self._model_last_in_demand[job.model] = now

        cutoff = now - (_RESIDENCY_GRACE_SECONDS * 4)
        for model_name in [m for m, last in self._model_last_in_demand.items() if last < cutoff]:
            del self._model_last_in_demand[model_name]

    def _is_recently_demanded(self, model_name: str) -> bool:
        """Whether the model had a pending/in-progress job within the residency grace window."""
        last = self._model_last_in_demand.get(model_name)
        return last is not None and (self._clock() - last) <= _RESIDENCY_GRACE_SECONDS

    def _residency_protects_from_unload(
        self,
        model_name: str | None,
        wanted_models: set[str],
        *,
        vram: bool,
        under_pressure: bool = False,
    ) -> bool:
        """Whether residency policy should keep ``model_name`` loaded rather than evict it now.

        Two regimes:

        - **Working set fits the process count** (``affinity_active``): every actively-served
          model can have its own home process, so keep them all resident in both RAM and VRAM.
          This is the regime the soak measures and the dominant duty-cycle win; it stops a
          process evicting the very model it just used (and is about to reuse) the instant its
          next job has not yet been popped.
        - **More models than processes**: residency cannot be guaranteed, so apply only a RAM
          grace period; cheap to hold, and it avoids the expensive disk reload between a model's
          consecutive jobs. VRAM, the scarce resource, is still reclaimed promptly. A fixed-pool seat
          earns the same RAM protection as a recently-demanded model here, since seating is a standing
          commitment to keep the model ready.

        ``under_pressure`` is the measured-budget override (the WS-1 "aggregate budget"): the
        fits-regime assumption that model-count <= process-count implies the resident set fits the
        device only holds for sd15-class weights, so when the VRAM (or RAM) budget reports the resource
        cannot absorb the next job, residency protection for that resource is dropped to let an idle
        resident model be evicted. It never overrides the in-progress / next-model guards in the caller,
        so live and imminent work is still never evicted.
        """
        if model_name is None:
            return False

        if under_pressure:
            # A model holding a whole-card residency must never be evicted from VRAM, even under
            # budget pressure: evicting it undermines the residency convergence (the pre-staged head
            # cannot reach sole residency and dispatch is permanently blocked until save-our-ship
            # soft-resets the pools). Only the residency holder is spared; other models are still
            # reclaimable. Host-RAM pressure is different: an idle holder no queued job wants, held in
            # system RAM by the only process left, is the footprint the floor needs back, and sparing
            # it left pops paused with nothing able to arrive and release it. The caller still spares
            # a holder whose model is running or queued.
            return vram and any(state.model == model_name for _, state in self._whole_card_ledger.held())

        if affinity_active(len(wanted_models), self._max_inference_processes) and model_name in wanted_models:
            return True

        # A pool seat is a standing commitment to serve the model, so in the overflow regime it earns the same
        # RAM residency the demand grace grants a recently-run model: cheap to hold and it spares a disk reload
        # between the seat's jobs. VRAM, the scarce resource, is still reclaimed promptly (this is the non-
        # pressure branch; the ``under_pressure`` override above never reaches here).
        is_pool_seat = model_name in self._pool_protected_models_provider()
        held_by_grace_or_seat = self._is_recently_demanded(model_name) or is_pool_seat
        return not vram and held_by_grace_or_seat

    def unload_post_process_models_from_vram(self, *, device_index: int | None = None) -> bool:
        """Ask an idle post-processing lane to unload its modules while keeping the lane alive."""
        unloaded_any = False
        for process_info in self._process_map.values():
            if process_info.process_type is not HordeProcessType.POST_PROCESS:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.is_process_busy():
                logger.debug(f"Post-processing process {process_info.process_id} is busy")
                continue
            if process_info.last_command_freed_device_copy():
                continue

            logger.info(f"Unloading post-processing models from VRAM on process {process_info.process_id}")
            if (
                not process_info.safe_send_message(
                    HordeControlMessage(control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM),
                )
                and not self._state.shutting_down
            ):
                logger.warning(
                    f"Failed to send UNLOAD_MODELS_FROM_VRAM to post-processing process "
                    f"{process_info.process_id}; marking the lane for replacement.",
                )
                self._process_lifecycle.post_process_processes_should_be_replaced = True
            process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
            unloaded_any = True
            self._record_churn("vram_eviction")
        return unloaded_any

    def release_allocator_cache(self, process_id: int) -> bool:
        """Ask one process to release its torch allocator cache without unloading its models.

        The cache-only reclaim actuator: an arbiter RELEASE_CACHE command and the post-stage lane policy
        both land here, returning an allocator's reserved-but-unused device blocks to the card without
        evicting any resident model. Mirrors the safe-send path of the unload senders. Returns True if
        the flag was delivered, False if the process is absent or the send failed.
        """
        process_info = self._process_map.get(process_id)
        if process_info is None:
            return False
        delivered = process_info.safe_send_message(
            HordeControlMessage(control_flag=HordeControlFlag.RELEASE_ALLOCATOR_CACHE),
        )
        if delivered:
            process_info.note_release_cache_requested(now=self._clock())
            logger.debug(f"Asked process {process_id} to release its allocator cache")
        return delivered

    def unload_models_from_vram(
        self,
        process_with_model: HordeProcessInfo,
        *,
        under_pressure: bool = False,
        for_head_of_queue: bool = False,
        device_index: int | None = None,
        make_room_for_model: str | None = None,
    ) -> bool:
        """Unload models from VRAM from processes that are not running a job.

        ``under_pressure`` (set by the VRAM budget when the next job does not fit) drops residency
        protection and the single-model hold-back so the coldest idle resident copy is reclaimed,
        while still never touching an in-progress or next-up model.

        ``for_head_of_queue`` is the last-resort escalation when the head-of-queue job cannot be loaded
        and gentle reclaim freed nothing because every idle resident copy is another *queued* job's
        model: it additionally overrides the queued-lookahead guard so the head can be given room. It
        never evicts an in-progress (live) model.

        ``device_index`` restricts eviction to idle resident copies on that one card: reclaiming VRAM for a
        load onto card C must evict from card C, since freeing another card's model returns no VRAM to C.
        None (the single-GPU / worker-wide case) considers every card's idle residents.

        ``make_room_for_model`` names the model ``process_with_model`` is being cleared for, which decides how
        far that slot is spared (:meth:`_target_slot_is_spared`). A caller that names no model is performing a
        bare pressure sweep and the slot is spared outright; a caller that names one keeps the slot's own copy
        of that model and its in-flight load, while a different idle resident there is evicted as the ordinary
        model swap. On a worker with one inference lane that swap is the only reclaim the card has to offer.

        Returns True if an idle resident model's unload was issued (room is on the way), False if there
        was nothing to reclaim.
        """
        configured = self._configured_image_models() if not under_pressure else []
        wanted_models = self._compute_wanted_models()
        next_n_models = list(self._job_tracker.next_models(self._max_inference_processes))
        self._log_next_models_for_vram_unload(
            next_n_models,
            under_pressure=under_pressure,
            for_head_of_queue=for_head_of_queue,
        )

        in_progress_models = {job.model for job in self._job_tracker.jobs_in_progress}
        # Frozen once, before any unload this sweep sends, so every copy is judged against the same queue and lanes.
        sweep_snapshot = self.snapshot()

        unloaded_any = False
        for process_info in self._process_map.values():
            if process_info.process_id == process_with_model.process_id and self._target_slot_is_spared(
                process_info,
                make_room_for_model=make_room_for_model,
            ):
                continue

            if process_info.process_type == HordeProcessType.POST_PROCESS:
                if device_index is not None and process_info.device_index != device_index:
                    continue

                if process_info.is_process_busy():
                    logger.debug(f"Post-processing process {process_info.process_id} is busy")
                    continue

                if process_info.last_command_freed_device_copy():
                    continue

                logger.info(f"Unloading post-processing models from VRAM on process {process_info.process_id}")
                if (
                    not process_info.safe_send_message(
                        HordeControlMessage(control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM),
                    )
                    and not self._state.shutting_down
                ):
                    logger.warning(
                        f"Failed to send UNLOAD_MODELS_FROM_VRAM to post-processing process "
                        f"{process_info.process_id}; marking the lane for replacement.",
                    )
                    self._process_lifecycle.post_process_processes_should_be_replaced = True
                process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
                unloaded_any = True
                self._record_churn("vram_eviction")
                continue

            if process_info.process_type != HordeProcessType.INFERENCE:
                continue

            if device_index is not None and process_info.device_index != device_index:
                continue

            if process_info.is_process_busy() and not self._slot_is_reclaimable_while_busy(process_info):
                logger.debug(f"Process {process_info.process_id} is busy")
                continue

            # A lane that owns a dispatched job can read idle with a resident model while its reports from
            # before the dispatch drain, and the job is about to replace that model anyway, so an unload frees
            # nothing for anyone. pricing.has_reclaimable_idle_model skips the same slot.
            if process_info.current_inference_job() is not None:
                continue

            if process_info.loaded_horde_model_name is not None:
                if configured == [process_info.loaded_horde_model_name]:
                    logger.debug("Not unloading models from VRAM because there is only one model to load.")
                    continue

                if process_info.loaded_horde_model_name in in_progress_models:
                    continue

                slot = sweep_snapshot.slots.get(process_info.process_id)
                if slot is not None and pricing.sweep_spares_idle_copy(
                    sweep_snapshot,
                    slot,
                    target_process_id=process_with_model.process_id,
                    for_head_of_queue=for_head_of_queue,
                    device_index=device_index,
                ):
                    continue

                if not for_head_of_queue and self._residency_protects_from_unload(
                    process_info.loaded_horde_model_name,
                    wanted_models,
                    vram=True,
                    under_pressure=under_pressure,
                ):
                    continue

                if process_info.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                    self._send_idle_model_vram_unload(process_info)
                    unloaded_any = True
            else:
                if process_info.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                    logger.debug(f"Unloading all models from VRAM on process {process_info.process_id}")
                    unload_sent = process_info.safe_send_message(
                        HordeControlMessage(
                            control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM,
                        ),
                    )
                    if unload_sent:
                        process_info.note_vram_unload_sent()
                    elif not self._state.shutting_down:
                        logger.warning(
                            f"Failed to send UNLOAD_MODELS_FROM_VRAM to process {process_info.process_id}. ",
                            "This may indicate the process is unresponsive or has already exited. "
                            "Attempting to replace the process with a new one.",
                        )
                        self._process_lifecycle._replace_inference_process(process_info)
                    self._retention.note_evicted_unused(process_info)
                    process_info.clear_retained_resident()
                    process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
                    unloaded_any = True

        return unloaded_any

    def _send_idle_model_vram_unload(self, process_info: HordeProcessInfo) -> None:
        """Send one idle inference lane's model off the card and forget the lane's retained residency."""
        model = process_info.loaded_horde_model_name
        if model is None:
            return
        logger.info(f"Unloading model {model} from VRAM on process {process_info.process_id}")
        if process_info.safe_send_message(
            HordeControlModelMessage(
                control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_VRAM,
                horde_model_name=model,
            ),
        ):
            process_info.note_vram_unload_sent()
        process_info.clear_job_references()
        self._retention.note_evicted_unused(process_info)
        process_info.clear_retained_resident()
        process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        self._record_churn("vram_eviction")

    def unload_from_ram(self, process_id: int) -> None:
        """Unload models from a process."""
        if process_id not in self._process_map:
            raise ValueError(f"process_id {process_id} is not in the process map")

        process_info = self._process_map[process_id]

        if process_info.process_type in (HordeProcessType.POST_PROCESS, HordeProcessType.SAFETY):
            if process_info.is_process_busy():
                logger.warning(
                    f"{process_info.process_type.name} process {process_id} is busy, not unloading models from RAM",
                )
                return

            logger.debug(f"Unloading {process_info.process_type.name} models from RAM on process {process_id}")
            sent = process_info.safe_send_message(
                HordeControlMessage(
                    control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_RAM,
                ),
            )
            if sent:
                # The VRAM unload senders skip a lane whose last command was this one. A command that was not
                # delivered freed nothing, so it is not recorded and the VRAM unload stays available.
                process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_RAM
            self._process_map.on_model_ram_clear(process_id=process_id)
            return

        if process_info.process_type in (HordeProcessType.COMPONENT, HordeProcessType.VAE_LANE):
            if process_info.is_process_busy():
                logger.warning(f"Service lane {process_id} is busy, not unloading models from RAM")
                return

            logger.debug(f"Unloading service-lane models from RAM on process {process_id}")
            process_info.safe_send_message(
                HordeControlMessage(
                    control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_RAM,
                ),
            )
            process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_RAM
            self._process_map.on_model_ram_clear(process_id=process_id)
            return

        if process_info.process_type != HordeProcessType.INFERENCE:
            logger.warning(
                f"Process {process_id} is not an inference, safety, post-processing, or service-lane process, "
                "not unloading models"
            )
            return

        if process_info.recently_unloaded_from_ram:
            return

        if process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
            return

        if process_info.loaded_horde_model_name is not None and self._horde_model_map.is_model_loaded(
            process_info.loaded_horde_model_name,
        ):
            logger.debug(f"Unloading model {process_info.loaded_horde_model_name} from RAM on process {process_id}")
            # A RAM unload also removes the device copy, so do not credit the last reported reservation.
            if process_info.safe_send_message(
                HordeControlModelMessage(
                    control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_RAM,
                    horde_model_name=process_info.loaded_horde_model_name,
                ),
            ):
                process_info.note_vram_unload_sent()

            self._horde_model_map.update_entry(
                horde_model_name=process_info.loaded_horde_model_name,
                load_state=ModelLoadState.ON_DISK,
                process_id=process_id,
            )

            process_info.clear_job_references()
            process_info.loaded_horde_model_name = None
            process_info.loaded_horde_model_baseline = None
            process_info.recently_unloaded_from_ram = True
            process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_RAM

        else:
            if (
                process_info.last_process_state == HordeProcessState.PROCESS_ENDING
                or process_info.last_process_state == HordeProcessState.PROCESS_ENDED
            ):
                return

            logger.debug(f"Unloading all models from RAM on process {process_id}")
            if process_info.safe_send_message(
                HordeControlMessage(
                    control_flag=HordeControlFlag.UNLOAD_MODELS_FROM_RAM,
                ),
            ):
                process_info.note_vram_unload_sent()
        logger.debug(f"Clearing process {process_id} of model {process_info.loaded_horde_model_name}")
        self._process_map.on_model_ram_clear(process_id=process_id)

    def _evict_unprotected_components_under_pressure(self) -> bool:
        """Evict idle, unprotected staged components from RAM ahead of the whole-RAM unload; return progress.

        The RAM-pressure path's gentle first rung. When the budgeted component cache holds staged checkpoints
        that no queued or in-flight job needs, dropping just those returns host RAM while every model a job
        still needs stays warm, unlike the coarser whole-RAM unload that clears a slot's entire cache. The
        protected set is every model with live demand (:meth:`_compute_wanted_models`: resident, queued, and
        in-progress, which covers the head-of-queue and every dispatched job); each slot's own tracked active
        model is also spared and left to the whole-RAM unload, which keeps the parent's per-slot model
        bookkeeping consistent, so this reclaims only the extra budgeted-cache residents.

        A fixed-pool seat with a live job is protected the same as any demanded model (it appears in the
        wanted set through that job); a seat with no pending or in-progress job carries no protection here at
        all, so it yields its staged components under true RAM pressure. This is the deadlock-avoidance
        posture: seat holds must never keep the host above its RAM floor. Each seat actually yielded
        (:meth:`_seat_only_idle_models` members among the evicted) is reported to the pool via the
        manager-supplied notifier on the rising edge of its yield.

        Returns:
            True when it commanded at least one eviction (this rung made progress, so the caller need not run
            the whole-RAM unload this tick); False when the cache is untracked or everything held is
            protected, so the caller falls through to the existing whole-RAM unload unchanged.
        """
        if self._component_residency_map is None:
            return False

        seat_only_idle_models = self._seat_only_idle_models()
        protected = self._compute_wanted_models()
        acted = False
        yielded_seat_models: set[str] = set()
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE or not process_info.is_process_alive():
                continue
            held = self._component_residency_map.checkpoint_models_held_on([process_info.process_id])
            evictable = held - protected
            if process_info.loaded_horde_model_name is not None:
                evictable = evictable - {process_info.loaded_horde_model_name}
            if not evictable:
                continue
            identities = self._component_residency_map.staged_identities_on(process_info.process_id, evictable)
            if process_info.safe_send_message(HordeEvictComponentsControlMessage(identities=sorted(identities))):
                logger.opt(colors=True).info(
                    f"<fg #ff8c69>RAM pressure: evicting {len(evictable)} idle unprotected staged component(s) "
                    "{} "
                    f"from process {process_info.process_id} before a whole-RAM unload.</>",
                    sorted(evictable),
                )
                acted = True
                yielded_seat_models.update(evictable & seat_only_idle_models)

        self._announce_pool_pressure_yield(frozenset(yielded_seat_models))
        return acted

    def _announce_pool_pressure_yield(self, yielded_seat_models: frozenset[str]) -> None:
        """Notify the pool of seated idle models that yielded staged components under RAM pressure.

        Edge-triggered against the previously-yielded seat set: the manager-supplied notifier fires once per
        model that newly yields (so a seat is not re-reported every sub-second pressure tick while its child
        drains the eviction), and a single summary line names that rising-edge set. Passing an empty set (the
        common case, and every pressure tick that yields no seat) clears the latch so a later re-yield of the
        same model is announced afresh.

        Args:
            yielded_seat_models (frozenset[str]): The seated idle models whose staged components this pass
                actually evicted.
        """
        newly_yielded_models = yielded_seat_models - self._pool_pressure_yielded_models
        self._pool_pressure_yielded_models = yielded_seat_models
        if not newly_yielded_models:
            return

        for model_name in sorted(newly_yielded_models):
            self._on_pool_pressure_eviction(model_name)
        logger.opt(colors=True).info(
            f"<fg #ff8c69>RAM pressure: {len(newly_yielded_models)} seated idle pool model(s) "
            "{} yielded their staged components; the pool has been notified.</>",
            sorted(newly_yielded_models),
        )

    def unload_models(self, *, under_pressure: bool = False, for_head_of_queue: bool = False) -> bool:
        """Unload one idle model from RAM that is no longer needed; return True if one was unloaded.

        ``under_pressure`` (set by the RAM budget when the next job's RAM cost does not fit available
        system memory) drops the RAM residency grace so an idle resident copy is reclaimed rather than
        held, the guard against resident-in-RAM weights forcing the OS to page.

        ``for_head_of_queue`` is the last-resort escalation when the head-of-queue job cannot be loaded
        and gentle reclaim freed nothing because every idle resident copy is another *queued* job's
        model: it additionally overrides the still-needed-by-a-pending-job guard so the head can be
        given room. It never evicts an in-progress (live) model, a resident copy a queued job past its
        anti-starvation age is waiting to run on, or a slot that owns a dispatched job.
        """
        # An empty queue short-circuits the *normal* path (nothing to make room for), but not the pressure
        # path: under the RAM danger floor the held pops drain the queue, and the idle resident footprint
        # left behind is precisely what must be reclaimed to get the host back off its floor. Gating the
        # reclaim on queued work would leave that footprint pinned forever, so the pop hold never lifts.
        if len(self._job_tracker.jobs_pending_inference) == 0 and not under_pressure:
            return False

        # Protect only a current sole model. A reload can leave yesterday's model on the idle lane.
        configured = (
            self._configured_image_models()
            if self._max_concurrent_inference_processes == 1 and not under_pressure
            else []
        )
        wanted_models = self._compute_wanted_models()
        in_progress_models = {job.model for job in self._job_tracker.jobs_in_progress}
        starving_pending_models = (
            {
                job.model
                for job in self._job_tracker.jobs_pending_inference
                if job.model is not None and self._head_aged_past_anti_starvation(job)
            }
            if for_head_of_queue
            else set()
        )

        eligible: list[HordeProcessInfo] = []
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue

            if process_info.is_process_busy() or process_info.last_process_state == HordeProcessState.PRELOADED_MODEL:
                continue

            # A lane that owns a dispatched job can read idle with a resident model while its reports from
            # before the dispatch drain. A RAM unload sent to it lands under the job it is about to start and
            # clears the resident record that job's load reads. unload_models_from_vram skips the same slot.
            if process_info.current_inference_job() is not None:
                continue

            if process_info.loaded_horde_model_name is not None:
                if configured == [process_info.loaded_horde_model_name]:
                    continue
                if self._horde_model_map.is_model_loading(process_info.loaded_horde_model_name):
                    continue

                # The map entry can be expired out from under a still-set loaded_horde_model_name (the
                # stale-loading sweep, or a dead process's entries): a missing entry is not IN_USE, so a
                # raw [] index here would crash the control loop. Treat absence as "free to reclaim".
                model_info = self._horde_model_map.root.get(process_info.loaded_horde_model_name)
                if model_info is not None and model_info.horde_model_load_state == ModelLoadState.IN_USE:
                    continue

                # Live (in-progress) work is never evicted, even when making room for the head. Pending
                # (merely queued) models are protected too in the normal path, but the head-of-queue
                # escalation may reclaim one of them since the head has priority for room.
                if process_info.loaded_horde_model_name in in_progress_models:
                    continue
                if not for_head_of_queue:
                    pending_models = {
                        job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None
                    }
                    if process_info.loaded_horde_model_name in pending_models:
                        continue
                elif process_info.loaded_horde_model_name in starving_pending_models:
                    # The head's priority for room does not reach a resident copy another queued job has waited
                    # as long for: that job runs on these weights the moment the lane is free, while evicting
                    # them buys the head a load now and that job a cold reload of a far larger checkpoint
                    # later. The head keeps deferring, or is admitted best-effort beside the copy.
                    continue

                if not for_head_of_queue and self._residency_protects_from_unload(
                    process_info.loaded_horde_model_name,
                    wanted_models,
                    vram=False,
                    under_pressure=under_pressure,
                ):
                    continue

                eligible.append(process_info)

        if not eligible:
            return False

        # Among the reclaimable idle residents, sacrifice the cheapest cache to rebuild: a light model's
        # checkpoint reloads from disk in a fraction of a card-dominating one's time, so evicting by size
        # tier (map order breaking ties) keeps the most expensive warm copy alive whenever any cheaper
        # candidate can free the RAM instead. A lone heavy resident is still evicted, so the tier
        # preference can never wedge the reclaim.
        victim = min(eligible, key=lambda p: self._model_size_tier(p.loaded_horde_model_name))
        self.unload_from_ram(victim.process_id)
        return True

    def warm_idle_lanes(self) -> int:
        """Ask idle lanes holding pending jobs' models to read their reclaimed checkpoint pages back, after dispatch.

        Runs after the cycle's dispatch pass, the only point at which a job this cycle could not seat is known.
        Under the clearance lease a dispatch only stages the job and the weights move into VRAM at clearance,
        where pages the host dropped while the lane idled are read from disk inside the sampling window; a warm
        starts that read while the job waits. Without the lease a dispatch is the load, and hordelib's job-start
        prefetch covers it, so the pass does nothing.

        Which lanes are warmed is :func:`select_idle_lane_warms`. A warm is a message only: it sets no
        ``last_control_flag``, leaves the model map alone, books no planned RAM or VRAM and emits no preload
        event, since the child's model state does not change. Each (lane, job) pair is warmed once, and the
        record of sent pairs is pruned to jobs still pending.

        Returns:
            The number of warms sent.
        """
        if not self._clearance_lease_active():
            self._idle_lane_warmed.clear()
            return 0
        snapshot = self.snapshot()
        pending_job_ids = set(snapshot.queue.pending_in_pop_order)
        self._idle_lane_warmed = {pair for pair in self._idle_lane_warmed if pair[1] in pending_job_ids}
        if snapshot.host_ram.commit_bound:
            # A warm the loader cannot serve from its cache maps the checkpoint afresh, which charges the whole
            # file to commit. Under a commit-bound host that mapping is the one thing the admission just
            # refused, so no speculative read is started; the dispatch's own load is priced when its turn comes.
            return 0
        sent = 0
        for warm in select_idle_lane_warms(snapshot, warmed=frozenset(self._idle_lane_warmed)):
            process = self._process_map.get(warm.process_id)
            if process is None:
                continue
            if not process.safe_send_message(HordeWarmInferenceModelMessage(horde_model_name=warm.model)):
                continue
            self._idle_lane_warmed.add((warm.process_id, warm.job_id))
            sent += 1
            logger.info(
                f"Warming {warm.model} on process {warm.process_id} ahead of job {warm.job_id} "
                f"({warm.room_mb:.0f} MB of host RAM outside protected checkpoints"
                f"{', commit-bound' if snapshot.host_ram.commit_bound else ''})",
            )
        return sent

    def begin_scheduling_cycle(self) -> None:
        """Discard the selection state that is only valid within one scheduling cycle.

        The cached line-skip exists so the look-ahead and the dispatch of a single cycle agree on which job is
        selected, and its validity rests on process state the cycle itself does not re-derive: the target holds
        the cached job's model. Between cycles the child reports are applied, so that target may have given its
        weights back, and a cached pair naming a lane that holds nothing is undispatchable while suppressing
        selection of every job that is dispatchable. It is therefore scoped to the cycle rather than revalidated,
        and every driver of :meth:`preload_models` / :meth:`start_inference` must open its cycle here.

        The cycle's dispatch declines are discarded for the same reason and with the same scope. A gate that
        withheld a selected job last cycle is re-asked this cycle against the state the child reports have
        just applied, so carrying its verdict over would route work around a gate that has since released.
        """
        self._pending_line_skip = None
        self._dispatch_holds.clear_cycle_declines()

    async def run_scheduling_cycle(self, stable_diffusion_reference: dict[str, ImageGenerationModelRecord]) -> None:
        """Run a single scheduling cycle: preload, start inference, warm idle lanes, unload.

        Both stages run every cycle. A preload stages one model onto one slot and returns; the lanes that
        already hold resident weights are idle while it does, and on a multi-card worker they are mostly not
        even on the card being loaded. Ending the cycle at a sent preload therefore surrendered a dispatch
        opportunity per staged model, worth a whole control-loop tick of every free lane on every card. The
        preload pass's own ceiling of one send per cycle is what bounds the pair.

        This absorbs the inline orchestration block from _process_control_loop.
        """
        self.begin_scheduling_cycle()
        bridge_data = self._runtime_config.bridge_data

        self._refresh_model_demand()

        # Resource governance is not driven here: the process manager runs run_governance_tick() every
        # control-loop iteration, so the danger-floor verdict and shed/restore response are already fresh
        # for this cycle regardless of whether any preload or dispatch happens.
        self.preload_models()

        # Fill every free inference slot this cycle rather than one per ~0.5s control-loop
        # tick: when several jobs complete close together, dispatching them one tick apart
        # leaves the GPU underfed. start_inference() returns False once no more can start
        # (its own concurrency gate: jobs_in_progress >= max_concurrent, no free process,
        # or no eligible job, stops the loop), so this cannot over-subscribe. There is no
        # worker-wide serialisation ahead of it: a workflow's extra weights are priced per
        # card by the admission and overlap gates, like a batch or a card-demanding model.
        started = 0
        while await self.start_inference():
            started += 1
        self.warm_idle_lanes()

        if not started:
            # Nothing dispatched this cycle though the queue has work: if the head has been parked
            # long enough to be a real stall (not a between-jobs gap), explain *why* it is not
            # dispatching. Throttled, read-only; it never changes scheduling.
            self._log_dispatch_stall_if_needed(stable_diffusion_reference)
            # Arm the idle-fill breaker off the same idle-head signal: if the head has been starved
            # long enough with a free sibling, let the popper over-pop a quick no-LoRA fill job.
            self._update_idle_fill_arm(bridge_data)
            self.unload_models()
