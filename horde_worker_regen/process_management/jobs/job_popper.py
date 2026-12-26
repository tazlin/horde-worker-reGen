"""Handles job popping from the AI Horde API."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import hashlib
import random
import time
from asyncio import CancelledError
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk import RequestErrorResponse
from horde_sdk.ai_horde_api.apimodels import (
    ImageGenerateJobPopRequest,
    ImageGenerateJobPopResponse,
)
from horde_sdk.ai_horde_api.consts import RC
from horde_sdk.generation_parameters.alchemy.consts import is_strip_background_form
from horde_sdk.generation_parameters.image.sampler_work import SamplerExecutionContractVersion
from horde_sdk.worker.dispatch.ai_horde.image.convert import apply_image_worker_feature_flags_to_pop_request
from loguru import logger

from horde_worker_regen.capabilities import enabled_workloads
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import PopGate, WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import safety_permitted_card_indices
from horde_worker_regen.process_management.gpu.gpu_eligibility import held_job_eligibility
from horde_worker_regen.process_management.gpu.gpu_pop_shaping import (
    AdvertisedCapabilities,
    CardIntakeLoad,
    HeldJobIntake,
    advertised_capabilities,
    card_intake_loads,
    requires_card_scoped_pops,
    under_fed_cards,
)
from horde_worker_regen.process_management.ipc.action_ledger import LedgerEventType
from horde_worker_regen.process_management.ipc.api_sessions import ApiSessions
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind
from horde_worker_regen.process_management.jobs.job_models import APIWorkerMessage
from horde_worker_regen.process_management.jobs.job_tracker import JobFaultOrigin, JobStage, JobTracker
from horde_worker_regen.process_management.jobs.large_model_pop_governor import (
    LargeModelGovernorStatus,
    LargeModelPopGovernor,
    PacedModelStatus,
    PacedReturn,
    PacedReturnCause,
)
from horde_worker_regen.process_management.jobs.pool_lanes import (
    LaneDecision,
    PoolLaneState,
    PoolLaneTally,
    decide_pool_lane,
    fold_pool_lane_outcome,
    record_fixed_pop_outcome,
)
from horde_worker_regen.process_management.jobs.source_image_downloader import SourceImageDownloader
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.feature_readiness import (
    CONTROLNET_ANNOTATOR_FAILED_DETAIL,
    FeatureInputs,
    GatedFeature,
    build_feature_readiness,
    is_offered,
)
from horde_worker_regen.process_management.models.model_availability import ModelAvailability
from horde_worker_regen.process_management.models.model_sizing import (
    ModelSizeTier,
    is_extra_large_model,
    model_size_tier,
)
from horde_worker_regen.process_management.resources.hysteresis import HysteresisLatch
from horde_worker_regen.process_management.resources.model_serviceability import (
    _CONSTRAINED_LANE_FULL_CYCLES,
    ConstrainedLaneState,
    WholeCardSeat,
    constrained_max_power,
    decide_constrained_offer,
    held_back_from_offer,
    max_power_to_pixels,
    model_serviceability_verdicts,
    serviceability_arithmetic,
)
from horde_worker_regen.process_management.resources.resource_budget import (
    models_held_for_offer,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    ReleasedTeardownCopies,
    WholeCardPopClaim,
    offer_under_pop_claim,
)
from horde_worker_regen.process_management.scheduling.model_pool import PopLane
from horde_worker_regen.process_management.scheduling.pop_affinity import (
    ResidencyBiasDecision,
    ResidencyBiasState,
    decide_residency_advertising,
)
from horde_worker_regen.process_management.scheduling.pop_throttler import (
    CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS,
    PopThrottler,
)
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.process_management.simulation._canned_scenarios import (
    CannedJobSource,
    make_default_dry_run_source,
)
from horde_worker_regen.reporting.maintenance_messenger import MaintenanceModeMessenger
from horde_worker_regen.runtime_version import runtime_version
from horde_worker_regen.server_capabilities import server_supports_extended_controlnet
from horde_worker_regen.telemetry_spans import queue_depth_counter, span_job_pop
from horde_worker_regen.utils.job_queue_analyzer import SUBMIT_MEGAPIXELSTEP_CHARGE
from horde_worker_regen.utils.job_utils import get_single_job_magnitude, small_pop_max_power

if TYPE_CHECKING:
    from horde_worker_regen.bridge_data.data_model import reGenBridgeData
    from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
    from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger
    from horde_worker_regen.process_management.lifecycle.shutdown_manager import ShutdownManager
    from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
    from horde_worker_regen.process_management.resources.run_metrics import WorkerRunMetrics

# Post-inference backpressure tuning. The safety stage sits downstream of inference and (unlike the
# pre-inference queue, bounded by queue_size) had no bound: when inference outran a slow/CPU safety
# stage the post-inference backlog grew until jobs aged past their horde ttl and were server-aborted as
# "too slow", which the horde answers with forced maintenance. The popper therefore refuses to pop while
# the backlog already represents more than a budget's worth of safety work.
POP_REQUEST_TIMEOUT_SECONDS: float = 30.0
"""Ceiling on a single job-pop HTTP request.

The pop loop is a single coroutine, so an unanswered request silences every intake decision the worker
makes until it returns. The shared client session is deliberately left without a session-wide timeout so
submit and upload behaviour is unchanged; the ceiling is applied per await instead. A pop is cheap to
retry and the loop re-issues one on the next tick, so a bound well under the transport default costs
nothing and keeps an unresponsive peer from stalling intake."""

SOURCE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS: float = 120.0
"""Ceiling on fetching one job's source media.

The job is already popped and its ttl clock is running when the download starts, so waiting indefinitely
on a slow or dead media host both wastes the job and blocks the pop loop behind it. On expiry the job is
faulted for whatever media is still missing and proceeds, which is what an exhausted retry loop inside
the downloader produces."""

_DEFAULT_SAFETY_SECONDS = 8.0
"""Per-check safety cost assumed before any real measurement exists (typical CPU safety check)."""
_DEFAULT_JOB_TTL_SECONDS = 150.0
"""Deadline assumed when the horde does not supply a job ttl; conservative so backpressure still bounds
the backlog. Real ttls (when present) override this."""
_POST_INFERENCE_WAIT_BUDGET_FRACTION = 0.5
"""Fraction of the job ttl the post-inference (safety+submit) tail is allowed to consume. Holding the
backlog under this keeps headroom for the inference and submit stages plus per-job variance, so a job
admitted now still clears with margin before its deadline."""
_MIN_POST_INFERENCE_BACKLOG = 2
"""Always allow at least this much post-inference backlog per safety process, so a balanced pipeline
still overlaps inference with safety instead of running them strictly one-at-a-time."""
_SAFETY_BACKLOG_RELEASE_FRACTION = 0.5
"""Fraction of the self-tuning backlog cap the backlog must drain below before intake resumes.

The engage bound and the release bound differ (hysteresis): backpressure engages when the backlog reaches
the cap, then stays engaged until the backlog has drained to half the cap, rather than releasing the instant
one job clears. Without the gap, a backlog sitting at the cap would re-admit one job on every safety
completion and re-engage on the next inference completion, popping the worker in and out of backpressure each
tick (thrash) and defeating the purpose of letting the slow stage catch up. Half the cap gives the safety
stage a full margin to work down before more inference work is admitted, and because it is a fraction of the
same deadline-derived cap it tracks that cap as measured safety speed and the horde ttl move."""

_SERVER_FORCED_MAINTENANCE_MARKER = "dropping too many jobs"
"""Phrase in the horde's maintenance reason that identifies maintenance the horde imposed on the worker.

The horde returns the same return code whichever side set maintenance and includes the reason as free text,
so the reason is the only discriminator available: the horde writes its own reason when it pauses a worker
for dropping too many jobs, where an owner-set pause includes the owner's (or the default owner) message. The
worker treats a reason it does not recognise as operator intent and leaves it alone, so a phrasing change on
the horde costs an auto-clear, never an unwanted one.
"""

_SUPPORTED_SAMPLER_EXECUTION_CONTRACT_VERSION = SamplerExecutionContractVersion.V1
"""Sampler execution contract version the worker supports."""


def _is_server_forced_maintenance(message_lower: str) -> bool:
    """Return whether a maintenance pop-rejection reason is one the horde imposed on the worker itself."""
    return _SERVER_FORCED_MAINTENANCE_MARKER in message_lower


_POST_PROCESSING_OFFER_COMMITMENT_LIMIT = 2
"""Accepted post-processing chains at which the next pop stops advertising post-processing.

This is offer shaping, not intake backpressure. The inference queue can keep accepting ordinary image jobs
while the single post-processing lane catches up; only the capability that would add more downstream work is
temporarily withheld.
"""

# Log contract: analysis/detectors.py (post_processing_offer_withheld). The reasons below are the text of the
# offer's withheld edge. The detector classifies them by fragment, and a test pins each fragment to these.
POST_PROCESSING_OFFER_REASON_CONFIG_OFF = "post-processing is off in the config"
POST_PROCESSING_OFFER_REASON_CARD_OFF = "this card does not offer post-processing"
POST_PROCESSING_OFFER_REASON_BREAKER_PREFIX = "the fault breaker latch: "
POST_PROCESSING_OFFER_REASON_ARBITER = "the VRAM arbiter rules the post-processing peak out on every driven card"
POST_PROCESSING_OFFER_REASON_LANE_PAUSED = "the post-processing lane is paused off the GPU"
POST_PROCESSING_OFFER_REASON_MODELS_NOT_ON_DISK = "post-processing models are not on disk yet"
POST_PROCESSING_OFFER_REASON_JOBS_IN_HAND_SUFFIX = " post-processing jobs are already in hand"

_MAX_CONCURRENT_LORA_JOBS = 2
"""Maximum LoRA-bearing jobs retained in the local inference queue.

The process-count reserve still lowers this ceiling on small pools so at least one process-sized share of
queue capacity remains available for non-LoRA work. Wide pools must not scale LoRA intake without bound:
auxiliary downloads are serialized and can occupy concurrency slots without feeding the GPU.
"""

_MODEL_POP_QUEUE_CAP = 2
"""Concurrently-queued jobs (running plus queued) a single non-resident model may hold before the popper
stops advertising it. Caps how much of the shallow local queue any one cold model can occupy."""

_RESIDENT_MODEL_POP_QUEUE_CAP = 3
"""Raised per-model queue cap for a model currently resident on a sampler slot. A resident model can absorb
one more queued job than a cold one because it runs without a swap, so keeping the card fed with resident
work is cheaper than admitting a cold model that forces an unload+stage+preload."""


def _select_models_for_pop(
    bridge_data: reGenBridgeData,
    process_map: ProcessMap,
    job_tracker: JobTracker,
    max_inference_processes: int,
    *,
    last_pop_had_no_jobs: bool,
    model_availability: ModelAvailability | None = None,
    configured_models: set[str] | None = None,
    multi_gpu_host: bool = False,
    card_runtimes: dict[int, CardRuntime] | None = None,
    model_metadata: ModelMetadata | None = None,
    admission_baseline_provider: Callable[[int | None], float | None] | None = None,
    serviceability_logged: set[str] | None = None,
    whole_card_seat_provider: Callable[[str, int | None], WholeCardSeat | None] | None = None,
    fixed_reserved_vram_provider: Callable[[], Mapping[int, float]] | None = None,
) -> set[str] | None:
    """Choose which models to include in a pop request.

    Args:
        bridge_data: The global worker config (for stickiness, custom models, and the unservable breaker).
        process_map: The live process map (for loaded/free-model stickiness).
        job_tracker: The job tracker (for the one-running-plus-one-queued cap and the unservable streak).
        max_inference_processes: The provisioned inference-process ceiling.
        last_pop_had_no_jobs: Whether the previous pop returned nothing (relaxes stickiness).
        model_availability: When provided, drops models not yet on disk.
        configured_models: The candidate model set in the current safe offer scope. When None it defaults
            to the global ``image_models_to_load``, byte-identical to the legacy single-GPU behaviour.
        card_runtimes: The per-card runtime plan. On a multi-GPU host a model is held back as unservable only
            when it is unservable on *every* card that serves it (so a model fine on a big card keeps being
            advertised).
        multi_gpu_host: Whether a singleton offer still uses per-card fault attribution.
        model_metadata: Loaded model reference metadata for baseline lookups. When unavailable,
            serviceability abstains.
        admission_baseline_provider: Source of the shared device baseline (MB) per card. A missing baseline
            reads as zero so a quiet baseline that has not yet been captured does not falsely de-list models.
        serviceability_logged: Mutable set of log keys already emitted for serviceability exclusions.
        whole_card_seat_provider: A rung-2 or pinned model's partial-load seat and the card's achievable
            ceiling, which judge that model's serviceability. None leaves every model on its other rules.
        fixed_reserved_vram_provider: Returns the device memory (MB) reserved on each card for a fixed safety
            residency, keyed by device index. A whole-card model's weights are checked against the card's
            total minus that figure, as dispatch eligibility checks them. With None, no memory is reserved.

    Returns:
        A set of model names, or ``None`` if no models are eligible (caller should skip the pop).
    """
    configured = set(bridge_data.image_models_to_load) if configured_models is None else set(configured_models)
    models = set(configured)

    # Never advertise a model that is not on disk: a job for it would be popped only to fault when the
    # inference process cannot find the checkpoint. While availability is unknown (no download process)
    # this is a no-op, preserving the behaviour of workers that pre-download everything.
    if model_availability is not None:
        ready_custom_models = set(bridge_data.custom_model_ready_names).intersection(configured)
        models = model_availability.filter_present(models).union(ready_custom_models)

    loaded_models = {
        process.loaded_horde_model_name
        for process in process_map.values()
        if process.loaded_horde_model_name is not None
    }

    # The fixed model pool supersedes probabilistic stickiness: when the pool is enabled its advertising
    # lanes own the narrowing, so the deprecated stickiness roll must not run (nor emit its logs).
    stickiness_superseded = bridge_data.model_pool.enabled
    if (
        not stickiness_superseded
        and len(configured) > max_inference_processes
        and len(loaded_models) == max_inference_processes
    ):
        if (
            (not last_pop_had_no_jobs)
            and bridge_data.horde_model_stickiness > 0
            and random.random() < bridge_data.horde_model_stickiness
        ):
            free_models = {
                process.loaded_horde_model_name
                for process in process_map.values()
                if not process.is_process_busy()
                and process.loaded_horde_model_name is not None
                and (not card_runtimes or process.device_index in card_runtimes)
            }
            # A standby request may have no idle resident. Keep the eligible offer in that case.
            models = (models & free_models) or models
            logger.debug(f"Sticky models: popping only {models}")
            if len(configured) > 10:
                logger.warning(
                    "Model stickiness is intended mostly for slow disks and works best with few models. "
                    f"You have {len(configured)} models configured.",
                )
        elif bridge_data.horde_model_stickiness > 0:
            logger.debug("Models unstuck: asking to pop for all available models.")

    # Cap how many jobs any one model may hold in the shallow local queue. A resident model gets a higher
    # cap than a cold one: it runs without a swap, so keeping the card fed with resident work is cheaper
    # than admitting a cold model that forces an unload+stage+preload.
    models_to_remove = {
        model
        for model, count in collections.Counter(
            [job.model for job in job_tracker.jobs_pending_inference],
        ).items()
        if count >= (_RESIDENT_MODEL_POP_QUEUE_CAP if model in loaded_models else _MODEL_POP_QUEUE_CAP)
    }
    if len(models_to_remove) > 0:
        models = models.difference(models_to_remove)

    # Hold back models the device has shown it genuinely cannot run. A model that faults every
    # over-budget attempt would otherwise be popped only to be dropped, and a steady drop stream trips
    # the horde's "dropping too many jobs" maintenance guard. Shares the scheduler's best-effort-admit
    # breaker policy so popping and admitting agree on which models are locally unservable.
    held_back = models_held_for_offer(bridge_data, job_tracker, models, card_runtimes, multi_gpu_host=multi_gpu_host)
    if held_back:
        logger.debug(f"Not popping models held back as locally unservable: {sorted(held_back)}")
        models = models.difference(held_back)

    serviceability_held_back = _serviceability_held_back_models(
        models,
        card_runtimes=card_runtimes,
        model_metadata=model_metadata,
        admission_baseline_provider=admission_baseline_provider,
        serviceability_logged=serviceability_logged,
        whole_card_seat_provider=whole_card_seat_provider,
        fixed_reserved_vram_provider=fixed_reserved_vram_provider,
    )
    if serviceability_held_back:
        models = models.difference(serviceability_held_back)

    if len(models) == 0:
        if (
            model_availability is not None
            and model_availability.is_known
            and (model_availability.currently_downloading or model_availability.pending)
        ):
            logger.info(
                "No configured models are on disk yet; waiting for downloads "
                f"(downloading: {model_availability.currently_downloading}, "
                f"pending: {len(model_availability.pending)})",
            )
        else:
            logger.debug("Not eligible to pop a job yet")
        return None

    return models


_ADVERTISED_MODELS_LOG_LIMIT = 12
"""Model count above which the per-pop advertised-offer line is summarised rather than listed in full."""


def _describe_advertised_models(models: set[str]) -> str:
    """Render the advertised model set for the per-pop log line.

    A short offer is listed in full. A long one is summarised as its size, a stable digest of the whole set,
    and a sample, which keeps the line readable on a wide worker while still letting two pops be compared and
    an unexpected entry (a blank name among them) be spotted. Names are quoted so a blank or whitespace-only
    entry is visible rather than rendering as nothing.
    """
    ordered = sorted(models)
    if len(ordered) <= _ADVERTISED_MODELS_LOG_LIMIT:
        return f"{len(ordered)} {[repr(name) for name in ordered]}"
    digest = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()[:12]
    sample = [repr(name) for name in ordered[:_ADVERTISED_MODELS_LOG_LIMIT]]
    return f"{len(ordered)} (sha256:{digest}) sample={sample}"


_MAX_IDLE_FILL_RUNG = 3
"""Highest idle-fill ladder index: the four rungs are (light, small), (light, large), (heavy, small),
(heavy, large). The escalation counter is capped here; the shaping helper re-clamps to the concrete rung
count for a worker that has no model for some tier."""


def released_teardown_incumbents(
    copies: ReleasedTeardownCopies,
    *,
    loaded_model_by_process_id: Mapping[int, str | None],
    queued_models: Iterable[str | None],
    is_large_model: Callable[[str | None], bool],
) -> frozenset[str]:
    """Return the very-large models present only as a copy left on a lane by a released teardown residency.

    A job for such a model needs a new establishment, so the re-entry cooldown does not count the model as in
    play. A model with a queued job, or with a copy on a lane not left there by a released residency, stays in
    play.

    Args:
        copies: The lanes that hold a released residency's model, as reported by the scheduler.
        loaded_model_by_process_id: Each process's loaded model, or None for a process without one.
        queued_models: The model of each job pending inference.
        is_large_model: A test of whether a model is in the very-large tier, on which the pop limiters act.
    """
    left_behind: set[str] = set()
    servable_in_place: set[str] = set()
    for process_id, model in loaded_model_by_process_id.items():
        if model is None or not is_large_model(model):
            continue
        if process_id in copies.process_ids:
            left_behind.add(model)
        else:
            servable_in_place.add(model)
    return frozenset(left_behind - servable_in_place - set(queued_models))


def large_teardown_releases(copies: ReleasedTeardownCopies, *, is_large_model: Callable[[str | None], bool]) -> int:
    """Return how many teardown residencies have been released for very-large models."""
    return sum(count for model, count in copies.releases_by_model.items() if is_large_model(model))


def _serviceability_held_back_models(
    models: set[str],
    *,
    card_runtimes: dict[int, CardRuntime] | None,
    model_metadata: ModelMetadata | None,
    admission_baseline_provider: Callable[[int | None], float | None] | None,
    serviceability_logged: set[str] | None,
    whole_card_seat_provider: Callable[[str, int | None], WholeCardSeat | None] | None = None,
    fixed_reserved_vram_provider: Callable[[], Mapping[int, float]] | None = None,
) -> set[str]:
    """Return models whose smallest legal job cannot fit any card in this pop scope.

    A model that fits at some size but not at the operator's ``max_power`` is not held back here; the pop's
    ``max_power`` is lowered for it instead (see :meth:`JobPopper._serviceability_max_power_cap`).
    """
    if model_metadata is None or card_runtimes is None or len(card_runtimes) == 0:
        return set()

    reserved_by_card = fixed_reserved_vram_provider() if fixed_reserved_vram_provider is not None else None
    held_back: set[str] = set()
    for model in models:
        verdicts = model_serviceability_verdicts(
            model,
            card_runtimes=card_runtimes,
            model_metadata=model_metadata,
            admission_baseline_provider=admission_baseline_provider,
            max_pixels=None,
            whole_card_seat_provider=whole_card_seat_provider,
            fixed_reserved_vram_mb_by_card=reserved_by_card,
        )
        if not held_back_from_offer(verdicts):
            continue
        held_back.add(model)
        if serviceability_logged is None:
            continue
        key = f"{model}:{','.join(str(card.device_index) for card, _ in verdicts)}"
        if key in serviceability_logged:
            continue
        serviceability_logged.add(key)
        logger.warning(
            f"Not offering {model}: its smallest legal job (512x512) does not fit any card that serves it, so it "
            f"is removed from every pop. Remove it from your models or free VRAM on the card. "
            f"{serviceability_arithmetic(verdicts)}",
        )
    return held_back


_POP_ROUND_TRIP_SEED_SECONDS = 1.0
"""The pop round trip assumed until the first response is timed."""
_POP_ROUND_TRIP_SMOOTHING = 0.2
"""The weight of the newest request in the smoothed pop round trip."""


@dataclasses.dataclass(frozen=True)
class _CardIntake:
    """One view of capacity shared by the admission gates and their read-only projections."""

    loads: dict[int, CardIntakeLoad]
    eligible: list[set[int]]
    due: frozenset[int]
    occupied: frozenset[int]

    @property
    def allowance(self) -> int:
        return len(self.due | self.occupied)


@dataclasses.dataclass(frozen=True)
class CardIntakeStatus:
    """Represents one card's intake state on a worker that counts intake per card."""

    gate: str | None
    """The per-card pop gate that holds the card's intake, or None while no per-card gate holds it."""
    jobs: int
    """The held jobs charged to the card, running jobs included."""
    job_budget: int
    megapixelsteps: int
    megapixelstep_budget: int
    standby_due: bool = False
    pause_remaining_seconds: float | None = None
    """Seconds left of the card's megapixelstep pause, or None while the card is not paused."""


class JobPopper:
    """Owns job pop logic: requesting new jobs from the API and downloading source images."""

    _state: WorkerState
    _process_map: ProcessMap
    _job_tracker: JobTracker
    _shutdown_manager: ShutdownManager
    _runtime_config: RuntimeConfig
    _api_sessions: ApiSessions

    _pop_throttler: PopThrottler
    _source_image_downloader: SourceImageDownloader

    _replaced_due_to_maintenance: bool
    _api_messages_received: dict[str, APIWorkerMessage]
    _api_call_loop_interval: float
    _fast_pop_interval: float

    _canned_job_source: CannedJobSource | None
    _model_availability: ModelAvailability | None

    _max_inference_processes: int
    _max_threads_ceiling: int
    _card_runtimes: dict[int, CardRuntime]
    _model_metadata: ModelMetadata | None
    _post_processing_lane_commitments_provider: Callable[[], int]
    _extended_controlnet_ready_provider: Callable[[], bool]
    _post_processing_lane_paused_provider: Callable[[], bool]
    _safety_off_gpu_provider: Callable[[], bool]
    _deliberate_safety_rebuild_provider: Callable[[], bool]
    _vram_pressure_provider: Callable[[], bool]
    _withheld_pop_claim_model: Callable[[], str | None]
    _pop_claim_pacing_exempt: Callable[[str], bool]
    _released_teardown_copies: Callable[[], ReleasedTeardownCopies]

    def __init__(
        self,
        *,
        state: WorkerState,
        process_map: ProcessMap,
        job_tracker: JobTracker,
        shutdown_manager: ShutdownManager,
        runtime_config: RuntimeConfig,
        api_sessions: ApiSessions,
        max_inference_processes: int,
        max_concurrent_inference_processes: int,
        dry_run_skip_api: bool = False,
        canned_job_source: CannedJobSource | None = None,
        model_availability: ModelAvailability | None = None,
        card_runtimes: dict[int, CardRuntime] | None = None,
        model_metadata: ModelMetadata | None = None,
        whole_card_residency_active: Callable[[], bool] | None = None,
        released_teardown_copies: Callable[[], ReleasedTeardownCopies] | None = None,
        whole_card_pop_claim: Callable[[], WholeCardPopClaim | None] | None = None,
        whole_card_pop_outcome: Callable[..., None] | None = None,
        withheld_pop_claim_model: Callable[[], str | None] | None = None,
        pop_claim_pacing_exempt: Callable[[str], bool] | None = None,
        admission_baseline_provider: Callable[[int | None], float | None] | None = None,
        whole_card_seat_provider: Callable[[str, int | None], WholeCardSeat | None] | None = None,
        fixed_reserved_vram_provider: Callable[[], Mapping[int, float]] | None = None,
        lane_free_estimate: Callable[[int | None], float | None] | None = None,
        post_processing_lane_commitments_provider: Callable[[], int] | None = None,
        extended_controlnet_ready_provider: Callable[[], bool] | None = None,
        post_processing_lane_paused_provider: Callable[[], bool] | None = None,
        safety_off_gpu_provider: Callable[[], bool] | None = None,
        deliberate_safety_rebuild_provider: Callable[[], bool] | None = None,
        vram_pressure_provider: Callable[[], bool] | None = None,
        staged_models_provider: Callable[[], frozenset[str]] | None = None,
        action_ledger: ActionLedger | None = None,
        on_job_popped: Callable[[ImageGenerateJobPopResponse], None] | None = None,
        background_downloads_enabled: bool = True,
        pool_active_seats_provider: Callable[[], frozenset[str]] | None = None,
        pool_pop_outcome_sink: Callable[..., None] | None = None,
        quarantined_models_provider: Callable[[], frozenset[str]] | None = None,
        run_metrics: WorkerRunMetrics | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialize with all required dependencies for job popping.

        When `dry_run_skip_api` is set, jobs come from `canned_job_source` instead of
        the live API; if no source is given, an endlessly-cycling default is used.

        When `model_availability` is provided, only models present on disk are advertised in
        pop requests (a missing model would otherwise be popped and then fault).

        When `card_runtimes` has more than one card, equivalent card offers are safely unioned. Heterogeneous
        offers rotate through one card at a time because the API cannot preserve correlations between models,
        features, policy and resolution in one union. A single card (or None) advertises the global config.

        `whole_card_residency_active` is queried by the large-model re-entry cooldown to know whether a
        whole-card residency lease is still held; it defaults to "never held" so a worker wired without it
        (and the tests) behaves as if no lease is ever active.

        `released_teardown_copies` returns the lanes holding a model left behind by a released teardown residency,
        and how many teardown residencies have been released for each model. The re-entry cooldown reads both, so the
        cooldown opens when such a residency is released while its model's weights stay on a lane. It defaults to
        an empty set of lanes and empty release counts, so a popper wired without it counts every loaded
        very-large model as in play.

        `whole_card_pop_claim` returns the residency's standing claim over the offer, which narrows this
        cycle's advertised models to the resident one; `whole_card_pop_outcome` reports back whether the
        attempt made under that claim was answered with work, which is the evidence that ends a claim whose
        model the horde has nothing for. Both default to inert, so a worker wired without them advertises
        exactly as it always has.

        `withheld_pop_claim_model` returns the model whose claim a held grant would hold but is withheld because
        the model earns below the rest of its card, and `pop_claim_pacing_exempt` returns whether the policy or
        an exemption now holds the card for a model. The large-model governor reads both to keep such a model out
        of the offer until ``whole_card_low_earning_return_seconds`` after its jobs finish. Both default to inert,
        so a popper wired without them does not pace any model.

        `admission_baseline_provider` supplies the shared device baseline for model serviceability offer
        shaping. A missing provider or uncaptured baseline reads as zero and only defers the exclusion until
        the arithmetic is known.

        `whole_card_seat_provider` gives a rung-2 or pinned model's partial-load seat and the card's achievable
        ceiling, by which the offer judges that model. Without it the model keeps the recommended-minimum rule.

        `fixed_reserved_vram_provider` returns the device memory reserved on each card for a fixed safety
        residency, keyed by device index. The offer and the under-fed card test subtract it for a whole-card
        model, as dispatch eligibility does. Without it, both use each card's whole total.

        `post_processing_lane_commitments_provider` reports non-image work that also occupies the dedicated
        post-processing lane (currently graph alchemy). It is added to image-job post-processing commitments
        for offer shaping, so the worker does not accept more image post-processing work while the shared lane
        is already committed elsewhere.

        `extended_controlnet_ready_provider` reports whether the extended controlnet annotators are servable
        right now. It is ANDed with the operator's `extended_controlnet` flag to decide the per-pop
        `allow_extended_controlnet` offer, so a fresh install advertises extended only once its annotators
        land. It defaults to "never ready", keeping the offer fail-closed when a popper is wired without it.

        `post_processing_lane_paused_provider` reports whether the dedicated post-processing lane is currently
        held off the GPU. A paused lane cannot run an upscale or face-fix, so the pop stops advertising
        post-processing while it is down. It defaults to "never paused", which is the truth for a worker wired
        without a lifecycle manager (and for the tests).

        `safety_off_gpu_provider` reports whether resource governance currently holds the safety process off
        its card. It only shapes the safety-backlog diagnostic's advice, which otherwise tells an operator who
        already set `safety_on_gpu` to set it. It defaults to "on the card", the truth for a worker wired
        without a lifecycle manager.

        `deliberate_safety_rebuild_provider` reports whether the lifecycle manager is rebuilding the safety
        pool on purpose (a placement move or a supervised rebuild). While it is, the safety pop gate admits
        intake with no safety process serving. It defaults to "never", so a popper wired without it holds
        pops whenever no safety process serves.

        `vram_pressure_provider` reports whether every governed card is at or below the device-free governor's
        PRESSURE floor. It gates the very-large-model offer narrowing, which stops advertising models that want
        the whole card while no card has room for one. It defaults to "never under pressure", so a popper wired
        without it advertises the full configured set.

        `staged_models_provider` reports the models staged in RAM (loadable without a fresh download/stage).
        It widens the residency-bias floor beyond the VRAM-resident set so a narrowed pop can also offer work
        the card can start cheaply from RAM. It defaults to "nothing staged", so the floor is the resident set
        alone (still safe: a narrowed offer never empties, falling back to the full offered set).

        `action_ledger`, when provided, records the edge-triggered engage/release of residency advertising
        narrowing for offline diagnosis. It defaults to None (in-memory logging only), so a directly
        constructed popper (and the tests) records no ledger events.

        `pool_active_seats_provider` reports the models the fixed model pool currently seats. When it is
        provided, the pool is enabled, and it reports a non-empty seat set, each non-idle-fill pop is routed
        through a fixed/free advertising lane (see
        :func:`~horde_worker_regen.process_management.jobs.pool_lanes.decide_pool_lane`). It defaults to None,
        so a popper wired without it (and the tests) behaves exactly as before, leaving model selection and the
        residency-bias call untouched. This byte-identical no-provider path is a hard regression contract.

        `pool_pop_outcome_sink` receives each pool-routed pop's outcome (its lane, advertised set, popped model
        name or None, whether that model was already resident, and a monotonic timestamp), matching
        :meth:`~horde_worker_regen.process_management.scheduling.model_pool.ModelPool.on_pop_outcome`. It is
        called only for cycles the pool actually routed, never for pool-disabled or idle-fill pops. It defaults
        to None (no outcome reporting).

        `quarantined_models_provider` reports the models the lifecycle manager has taken out of rotation for
        repeatedly killing the slots they are dispatched to. They come off the offer so the horde stops
        assigning their jobs, which is what ends the drop stream a quarantine would otherwise keep feeding. It
        defaults to "nothing quarantined", so a popper wired without it (and the tests) advertises as before.

        `run_metrics`, when provided, receives this popper's transitions for the worker's event ring: an
        accepted pop, and the horde's maintenance latch closing and opening. It defaults to None, which
        records nothing and changes no pop decision.

        `clock` returns the current time for the pop timestamps and timers in the popper and in `PopThrottler`.
        It defaults to the wall clock. A simulated worker can pass its own clock so that the pop-frequency gate
        and the megapixelstep pause run in simulated time. The pool's pop outcome keeps its monotonic stamp,
        since the pool compares it with its own monotonic readings.
        """
        self._clock: Callable[[], float] = clock if clock is not None else lambda: time.time()
        self._state = state
        self._process_map = process_map
        self._job_tracker = job_tracker
        self._shutdown_manager = shutdown_manager
        self._runtime_config = runtime_config
        self._api_sessions = api_sessions
        self._card_runtimes = card_runtimes if card_runtimes is not None else {}
        self._model_metadata = model_metadata
        self._admission_baseline_provider = admission_baseline_provider
        self._whole_card_seat_provider = whole_card_seat_provider
        self._fixed_reserved_vram_provider = fixed_reserved_vram_provider
        self._serviceability_exclusion_logged: set[str] = set()
        self._serviceability_cap_logged: dict[str, int] = {}
        self._constrained_lane_state = ConstrainedLaneState()
        self._last_pop_reduced_max_power: int | None = None
        """The ``max_power`` the pop being built went out at when the constrained lane lowered it, else None."""
        self._whole_card_residency_active = (
            whole_card_residency_active if whole_card_residency_active is not None else (lambda: False)
        )
        self._released_teardown_copies = (
            released_teardown_copies
            if released_teardown_copies is not None
            else (lambda: ReleasedTeardownCopies(process_ids=frozenset(), releases_by_model={}))
        )
        self._whole_card_pop_claim = whole_card_pop_claim if whole_card_pop_claim is not None else (lambda: None)
        self._whole_card_pop_outcome = whole_card_pop_outcome
        self._withheld_pop_claim_model = (
            withheld_pop_claim_model if withheld_pop_claim_model is not None else (lambda: None)
        )
        self._pop_claim_pacing_exempt = (
            pop_claim_pacing_exempt if pop_claim_pacing_exempt is not None else (lambda _model: False)
        )
        self._post_processing_lane_commitments_provider = (
            post_processing_lane_commitments_provider
            if post_processing_lane_commitments_provider is not None
            else (lambda: 0)
        )
        # Fail-closed: a popper wired without an extended-readiness provider (and the tests) never advertises
        # the extended controlnet types, so an old bridge cannot be tricked into offering them.
        self._extended_controlnet_ready_provider = (
            extended_controlnet_ready_provider if extended_controlnet_ready_provider is not None else (lambda: False)
        )
        # Both default to the benign reading, so a popper wired without them advertises exactly as before: the
        # lane is not paused and no card is under VRAM pressure.
        self._post_processing_lane_paused_provider = (
            post_processing_lane_paused_provider
            if post_processing_lane_paused_provider is not None
            else (lambda: False)
        )
        self._safety_off_gpu_provider = (
            safety_off_gpu_provider if safety_off_gpu_provider is not None else (lambda: False)
        )
        self._deliberate_safety_rebuild_provider = (
            deliberate_safety_rebuild_provider if deliberate_safety_rebuild_provider is not None else (lambda: False)
        )
        self._vram_pressure_provider = (
            vram_pressure_provider if vram_pressure_provider is not None else (lambda: False)
        )
        self._staged_models_provider = (
            staged_models_provider if staged_models_provider is not None else (lambda: frozenset())
        )
        self._quarantined_models_provider = (
            quarantined_models_provider if quarantined_models_provider is not None else (lambda: frozenset())
        )
        # Latch for the edge-triggered warning about a quarantine exclusion that would have emptied the offer.
        self._quarantine_offer_floor_held = False
        self._action_ledger = action_ledger
        # Duty-cycle state for residency-biased advertising, advanced once per built pop request. The
        # narrowing latch is the edge-log/ledger anchor (only offer-narrowing transitions are surfaced), and
        # the last-offered count is the readable status snapshot.
        self._residency_bias_state = ResidencyBiasState()
        self._residency_bias_narrowing = False
        self._residency_bias_offered_count = 0
        self._residency_bias_pop_narrowed = False
        self._residency_bias_last_narrowed_pop_empty = False
        # Fixed-pool advertising: the seat provider and outcome sink are inert by default, so a popper wired
        # without them is byte-identical to the pre-pool worker. The lane state includes the fixed/free
        # interleave across pops; the narrowing latch anchors the edge log/ledger; the last-fixed count and
        # most recently routed lane are readable status snapshots.
        self._pool_active_seats_provider = pool_active_seats_provider
        self._pool_pop_outcome_sink = pool_pop_outcome_sink
        self._pool_lane_state = PoolLaneState()
        self._pool_lane_tally = PoolLaneTally()
        self._pool_lane_narrowing = False
        self._pool_last_fixed_seat_count = 0
        self._pool_lane_this_cycle: PopLane | None = None
        self._pool_last_routed_lane: PopLane | None = None
        # Heterogeneous card offers rotate deterministically when no queue imbalance names a more urgent card.
        # The cursor is local scheduling state; it does not alter or duplicate any capability facts.
        self._card_scoped_pop_cursor = 0
        self._large_model_pop_governor = LargeModelPopGovernor()
        # Edge-log anchor for the VRAM-pressure offer narrowing, so a steady narrow (or steady full) offer is
        # never re-logged pop after pop.
        self._vram_pressure_narrowing = False
        # Notified once per popped job. With background downloads enabled this is the aux-prefetch
        # coordinator's pop trigger (place the job's LoRAs/TIs on disk while it is still pending); without
        # them the manager wires a guard that faults auxiliary-bearing jobs immediately, since nothing could
        # ever prepare one. The no-op default is for tests that construct a popper directly.
        self._on_job_popped = on_job_popped if on_job_popped is not None else (lambda _job: None)
        # Where this popper's transitions (an accepted pop, the horde's maintenance latch opening and
        # closing) land on the worker's event ring. None in the tests that construct a popper directly,
        # which records nothing and changes no pop decision.
        self._run_metrics = run_metrics
        # LoRAs are placed on disk only by the dedicated background download process, so a worker running
        # without it can never prepare a LoRA job. Advertising LoRA support then would only pop jobs that can
        # never be fed. Defaults True so a popper constructed directly (and the tests) keeps advertising.
        self._background_downloads_enabled = background_downloads_enabled

        # The fewest sampling seconds left among the jobs running on a card (None for the whole worker), from
        # the scheduler. Without it the popper does not take a standby job.
        self._lane_free_estimate = lane_free_estimate
        self._pop_round_trip_seconds: float | None = None
        self._standby_pop_logged = False
        self._standby_requests: dict[int, str] = {}
        self._standby_prioritized: set[int] = set()
        self._per_card_intake_logged = False

        self._max_inference_processes = max_inference_processes
        # The constructor value is the provisioned ceiling; the threads advertised in pop requests
        # track the live effective cap (see the _max_concurrent_inference_processes property).
        self._max_threads_ceiling = max_concurrent_inference_processes
        self._dry_run_skip_api = dry_run_skip_api

        self._canned_job_source = canned_job_source
        if dry_run_skip_api and self._canned_job_source is None:
            self._canned_job_source = make_default_dry_run_source()

        self._model_availability = model_availability

        self._pop_throttler = PopThrottler(
            job_tracker=job_tracker,
            on_event=run_metrics.record_event if run_metrics is not None else None,
            clock=self._clock,
        )
        self._source_image_downloader = SourceImageDownloader(
            api_sessions=api_sessions,
            job_tracker=job_tracker,
        )

        self._replaced_due_to_maintenance = False
        self._api_messages_received = {}
        self._api_call_loop_interval = 1
        self._fast_pop_interval = 0.05

        # Last (effective allow_lora, withholding cause) actually logged, so the per-pop advertising line is
        # edge-triggered: it fires only when the outgoing capability (or the reason it is withheld) changes,
        # never once per pop at steady state.
        self._last_logged_lora_advertise: tuple[bool, str] | None = None
        # Last idle-fill offer logged as (rung index, model count, max_power); cleared by a pop the ladder does
        # not shape, so each arm logs its first offer and then only rung changes.
        self._last_logged_idle_fill_offer: tuple[int, int, int] | None = None

        # Digest of the last advertised model set actually logged, so the "Advertising models" line is
        # edge-triggered the same way: it fires only when the offered set changes, never once per pop.
        self._last_logged_advertised_models_digest: str | None = None

    @property
    def _max_concurrent_inference_processes(self) -> int:
        """The live concurrent-inference cap (effective ``max_threads``) advertised to the API."""
        return self._runtime_config.effective_max_threads

    @property
    def _multi_gpu_advertise(self) -> bool:
        """Whether the worker shapes offers from more than one card runtime."""
        return len(self._card_runtimes) > 1

    def _advertised_capabilities(self) -> AdvertisedCapabilities | None:
        """Return the canonical card-profile union, or None before a card plan exists.

        A single-card plan reduces to that card's effective configuration. Returning the same canonical
        envelope for one or several cards keeps pop shaping and post-pop routing on one feature seam. See
        :func:`~horde_worker_regen.process_management.gpu.gpu_pop_shaping.advertised_capabilities`.
        """
        if not self._card_runtimes:
            return None
        return advertised_capabilities(self._card_runtimes)

    def _next_card_scoped_pop(self, open_cards: set[int] | None = None) -> int:
        """Return the next card in the stable fair rotation for a heterogeneous offer.

        With ``open_cards``, the rotation steps past every card outside it, so a pop is never scoped to a
        card whose intake is held. The cursor then moves past the chosen card.

        Raises:
            RuntimeError: The worker does not have a card runtime, or no card runtime is in ``open_cards``.
        """
        card_indices = sorted(self._card_runtimes)
        if not card_indices:
            raise RuntimeError("A card-scoped pop requires at least one card runtime.")
        for step in range(len(card_indices)):
            position = (self._card_scoped_pop_cursor + step) % len(card_indices)
            if open_cards is None or card_indices[position] in open_cards:
                self._card_scoped_pop_cursor = (position + 1) % len(card_indices)
                return card_indices[position]
        raise RuntimeError("A card-scoped pop requires an open card.")

    def _gpu_pop_balance_threshold(self, bridge_data: reGenBridgeData) -> float:
        """The configured fraction of held work a card must be unable to serve before a pop targets it.

        Read tolerantly (a non-numeric mocked value falls back to 0.5) and clamped to ``[0, 1]``.
        """
        raw = bridge_data.gpu_pop_balance_threshold
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return 0.5
        return max(0.0, min(1.0, float(raw)))

    def _targeted_under_fed_card(
        self,
        bridge_data: reGenBridgeData,
        eligible: list[set[int]] | None,
        open_cards: set[int] | None,
    ) -> int | None:
        """Prioritize the worst queue imbalance and consume a rotation turn only to resolve a tie."""
        if not self._multi_gpu_advertise or self._model_metadata is None:
            return None
        candidates = under_fed_cards(
            self._eligible_cards_of_held_jobs() if eligible is None else eligible,
            self._card_runtimes.keys(),
            balance_threshold=self._gpu_pop_balance_threshold(bridge_data),
        )
        if open_cards is not None:
            candidates.intersection_update(open_cards)
        # A standby deadline gets priority only once until it stops being due.
        candidates.difference_update(self._standby_prioritized)
        if len(candidates) > 1:
            return self._next_card_scoped_pop(candidates)
        return next(iter(candidates), None)

    def _eligible_cards_of_held_jobs(self) -> list[set[int]]:
        """Return, for each held job in queue order, the cards that dispatch eligibility allows for it.

        Empty without model metadata, since eligibility cannot be checked then.
        """
        if self._model_metadata is None:
            return []
        reserved_by_card = self._fixed_reserved_vram_mb_by_card()
        return [
            held_job_eligibility(
                job, self._card_runtimes, self._model_metadata, reserved_by_card
            ).eligible_card_indices
            for job in self._job_tracker.jobs_pending_inference
        ]

    @property
    def _per_card_intake(self) -> bool:
        """Whether the intake gates count the work charged to each card against that card's budgets.

        True on a worker whose cards have different profiles, when model metadata is available and every card
        has a megapixelstep budget. A pop can be scoped to one card only on such a worker. Cards with equal
        profiles share one union offer, which would keep feeding a card that is paused, so they keep the
        summed gates. Otherwise the gates count the whole queue against the summed budgets, which on one card
        are that card's budgets.
        """
        return (
            self._multi_gpu_advertise
            and self._model_metadata is not None
            and set(self._job_tracker.card_megapixelstep_budgets) >= set(self._card_runtimes)
            and requires_card_scoped_pops(self._card_runtimes)
        )

    def _card_intake_loads(self, eligible_sets: list[set[int]] | None = None) -> dict[int, CardIntakeLoad]:
        """Return the held work charged to each card (see ``gpu_pop_shaping.card_intake_loads``)."""
        tracker = self._job_tracker
        in_progress = tracker.jobs_in_progress
        cards_holding: dict[str, set[int]] = {}
        for process in self._process_map.get_inference_processes():
            if process.loaded_horde_model_name is not None:
                cards_holding.setdefault(process.loaded_horde_model_name, set()).add(process.device_index)
        if eligible_sets is None:
            eligible_sets = self._eligible_cards_of_held_jobs()
        held = [
            HeldJobIntake(
                # Dispatch prefers a lane that holds the job's model, so a job that several cards can run is
                # charged among the cards that hold the model. Charged to an idle card without the model, the
                # job would fill that card's budget while it usually runs elsewhere.
                eligible_cards=frozenset(eligible & cards_holding.get(job.model or "", set()) or eligible),
                running_card=tracker.dispatched_device_index(job) if job in in_progress else None,
                megapixelsteps=get_single_job_magnitude(job),
                dispatchable=job not in in_progress and not tracker.job_requires_aux_preparation(job),
            )
            for job, eligible in zip(tracker.jobs_pending_inference, eligible_sets, strict=True)
        ]
        first_card = min(self._card_runtimes)
        submit_charge: dict[int, int] = {}
        for job_info in tracker.jobs_pending_submit:
            card = tracker.dispatched_device_index(job_info.sdk_api_job_info)
            if card not in self._card_runtimes:
                card = first_card
            submit_charge[card] = submit_charge.get(card, 0) + SUBMIT_MEGAPIXELSTEP_CHARGE
        return card_intake_loads(
            held,
            {card: self._card_job_budget(card) for card in self._card_runtimes},
            submit_megapixelsteps_by_card=submit_charge,
        )

    def _note_pop_round_trip(self, seconds: float) -> None:
        """Fold one request's send-to-response time into the smoothed round trip."""
        if self._pop_round_trip_seconds is None:
            self._pop_round_trip_seconds = seconds
            return
        self._pop_round_trip_seconds += _POP_ROUND_TRIP_SMOOTHING * (seconds - self._pop_round_trip_seconds)

    def standby_pop_lead_seconds(self) -> float:
        """Return how many seconds before a process frees the popper requests the standby job.

        It is the smoothed round trip of a pop request plus the pop frequency interval, since a request can
        wait that long for its turn. Before the first response the round trip is a fixed seed.
        """
        round_trip = self._pop_round_trip_seconds
        if round_trip is None:
            round_trip = _POP_ROUND_TRIP_SEED_SECONDS
        return round_trip + self._pop_throttler.current_pop_frequency

    def _standby_job_due(self, device_index: int | None, *, waiting_jobs: int) -> bool:
        """Return whether a card should take one job past its budget now.

        True when the operator allows it, the card does not have a job waiting or an inference process that can
        accept a job, and the running job closest to finishing is expected to end within
        :meth:`standby_pop_lead_seconds`. The job then arrives about when the process frees, so it does not
        age in the queue for the length of the running job. ``device_index`` is None for the whole worker.
        """
        if self._lane_free_estimate is None or waiting_jobs > 0:
            return False
        if not self._runtime_config.bridge_data.standby_job_when_busy:
            return False
        if self._process_map.get_first_available_inference_process(device_index=device_index) is not None:
            return False
        remaining = self._lane_free_estimate(device_index)
        return remaining is not None and remaining <= self.standby_pop_lead_seconds()

    def _log_standby_pop(self, card: int | None) -> None:
        """Log a standby request, at INFO for the first of the session and at DEBUG after it."""
        where = f" for card {card}" if card is not None else ""
        message = (
            f"Requesting a standby job{where} because every inference process is busy and a running job is expected "
            f"to end within {self.standby_pop_lead_seconds():.1f}s, a pop request's round trip plus the pop interval."
        )
        if self._standby_pop_logged:
            logger.debug(message)
            return
        self._standby_pop_logged = True
        logger.info(f"{message} Set standby_job_when_busy to false to request the next job after a process frees.")

    def _cards_due_a_standby_job(self, loads: Mapping[int, CardIntakeLoad]) -> frozenset[int]:
        """Return the cards that should take a standby job now, on a worker that counts intake per card."""
        return frozenset(
            card for card, load in loads.items() if self._standby_job_due(card, waiting_jobs=load.waiting_jobs)
        )

    def _card_intake(self) -> _CardIntake:
        eligible = self._eligible_cards_of_held_jobs()
        loads = self._card_intake_loads(eligible)
        due = self._cards_due_a_standby_job(loads)
        tracker = self._job_tracker
        waiting = {str(job.id_) for job in tracker.jobs_pending_inference if job not in tracker.jobs_in_progress}
        # Only an accepted standby that still waits above its card's ordinary depth gets credit.
        # A shared model may have been charged elsewhere. Never turn that into a second allowance.
        occupied = frozenset(
            card
            for card, job_id in self._standby_requests.items()
            if card in loads and job_id in waiting and loads[card].jobs > self._card_job_budget(card)
        )
        return _CardIntake(loads, eligible, due, occupied)

    def _card_job_budget(self, card: int) -> int:
        """Return one card's intake budget in jobs, its running jobs included."""
        config = self._card_runtimes[card].config
        return config.queue_size + config.max_threads

    def _card_intake_gates(
        self,
        *,
        extra_allowance: int,
        megapixelstep_wait: bool,
        loads: dict[int, CardIntakeLoad] | None = None,
        standby_cards: frozenset[int] = frozenset(),
    ) -> dict[int, PopGate | None]:
        """Return the gate that holds each card's intake, or None for a card that a pop may be scoped to.

        The per-card form of three worker-wide gates, checked per card in their order: the card's job count
        at its budget, no free inference process on the card, and the card's megapixelstep pause. A card is
        held only by work charged to it, so jobs that only another card can run do not hold it.

        Args:
            extra_allowance: Extra jobs each card may hold past its budget, for an idle-fill pop.
            megapixelstep_wait: Whether to check the megapixelstep pause. The check starts and ends each
                card's pause timer, so only the pop cycle passes True, once per cycle.
            loads: The cards' loads when the caller has already computed them.
            standby_cards: The cards due a standby job (:meth:`_cards_due_a_standby_job`). The job-count,
                free-process and megapixelstep gates do not hold such a card, because its one extra job is timed to
                arrive as a process frees.
        """
        if loads is None:
            loads = self._card_intake_loads()
        budgets = self._job_tracker.card_megapixelstep_budgets
        gates: dict[int, PopGate | None] = {}
        for card in sorted(self._card_runtimes):
            load = loads[card]
            if card in standby_cards:
                gates[card] = None
            elif load.jobs >= self._card_job_budget(card) + extra_allowance:
                gates[card] = PopGate.QUEUE_FULL
            elif self._process_map.get_first_available_inference_process(device_index=card) is None:
                gates[card] = PopGate.NO_INFERENCE_PROCESS
            elif megapixelstep_wait and self._pop_throttler.card_waits_for_megapixelsteps(
                card,
                pending=load.megapixelsteps,
                budget=budgets[card],
                standby_jobs=load.standby_jobs,
                config=self._card_runtimes[card].config,
            ):
                gates[card] = PopGate.MEGAPIXELSTEP_WAIT
            else:
                gates[card] = None
        return gates

    def _fixed_reserved_vram_mb_by_card(self) -> Mapping[int, float] | None:
        """Return the device memory (MB) reserved on each card for fixed safety, or None without a provider."""
        if self._fixed_reserved_vram_provider is None:
            return None
        return self._fixed_reserved_vram_provider()

    def _baseline_value_for(self, model_name: str | None) -> str | None:
        """The model's baseline value from the loaded reference, or None when metadata is unavailable.

        With no metadata (or no name) the classifier still recognizes the named VRAM-heavy checkpoints by name,
        so Flux/Cascade compact checkpoints are caught even before a reference is loaded.
        """
        if self._model_metadata is None or model_name is None:
            return None
        baseline = self._model_metadata.get_baseline(model_name)
        return baseline.value if isinstance(baseline, KNOWN_IMAGE_GENERATION_BASELINE) else baseline

    def _is_large_model(self, model_name: str | None) -> bool:
        """Whether a model is in the EXTRA_LARGE ('very large') tier the pop limiters govern."""
        return model_name is not None and is_extra_large_model(model_name, self._baseline_value_for(model_name))

    def _serviceability_max_power_cap(
        self,
        models: set[str],
        pop_max_power: int,
        card_runtimes: dict[int, CardRuntime] | None,
    ) -> int:
        """Return ``pop_max_power`` lowered to what every model in ``models`` can host on some serving card.

        The smallest cap over the constrained models (:meth:`_serviceability_model_caps`); unchanged when none
        is constrained. This is the figure a pop that has a constrained model must ask with.
        """
        caps = self._serviceability_model_caps(models, pop_max_power, card_runtimes)
        return min(pop_max_power, *caps.values()) if caps else pop_max_power

    def _shape_offer_for_serviceability(
        self,
        models: set[str],
        pop_max_power: int,
        card_runtimes: dict[int, CardRuntime] | None,
        *,
        idle_fill_wanted: bool,
        pinned_model: str | None = None,
    ) -> tuple[set[str], int]:
        """Return the offer and ``max_power`` for this pop once constrained models have been laned.

        The horde's pop carries one ``max_pixels`` for every model in it, so a model the card fits only at
        reduced size cannot share a pop with the others without capping them too. The lane decision
        (:func:`decide_constrained_offer`) alternates full-size pops of the unconstrained models with a pop of
        the constrained models at their cap; this advances the stored cadence state once per built pop and
        remembers whether the pop went out at a reduced size, so a no-job answer is attributed to the right
        lane. ``pinned_model`` is the model a whole-card residency claims the card for.
        """
        caps = self._serviceability_model_caps(models, pop_max_power, card_runtimes)
        decision = decide_constrained_offer(
            self._constrained_lane_state,
            offered_models=frozenset(models),
            model_caps=caps,
            pop_max_power=pop_max_power,
            idle_fill=idle_fill_wanted,
            pinned_model=pinned_model,
        )
        self._constrained_lane_state = decision.next_state
        self._last_pop_reduced_max_power = decision.pop_max_power if decision.pop_max_power < pop_max_power else None
        if decision.constrained_pop:
            logger.debug(
                f"Constrained-model pop: advertising {sorted(decision.advertised_models)} at max_power "
                f"{decision.pop_max_power} (configured {pop_max_power}); the full-size offer resumes next pop.",
            )
        return set(decision.advertised_models), decision.pop_max_power

    def _serviceability_model_caps(
        self,
        models: set[str],
        pop_max_power: int,
        card_runtimes: dict[int, CardRuntime] | None,
    ) -> dict[str, int]:
        """Return, per constrained model in ``models``, the largest ``max_power`` some serving card fits it at.

        A model whose smallest job fits but whose ``pop_max_power`` job does not fit any serving card is
        constrained; its cap is the best (largest) fitting ``max_power`` across those cards. Models the card
        fits at full size are absent. Each model's cap is logged once per value so an operator sees, at
        model-pick time, which models the card can only run reduced and to what size.
        """
        caps: dict[str, int] = {}
        if self._model_metadata is None or card_runtimes is None or len(card_runtimes) == 0:
            return caps
        for model in sorted(models):
            verdicts = model_serviceability_verdicts(
                model,
                card_runtimes=card_runtimes,
                model_metadata=self._model_metadata,
                admission_baseline_provider=self._admission_baseline_provider,
                max_pixels=max_power_to_pixels(pop_max_power),
                whole_card_seat_provider=self._whole_card_seat_provider,
                fixed_reserved_vram_mb_by_card=self._fixed_reserved_vram_mb_by_card(),
            )
            model_cap = constrained_max_power(verdicts)
            if model_cap is None:
                continue
            if self._serviceability_cap_logged.get(model) != model_cap:
                self._serviceability_cap_logged[model] = model_cap
                logger.warning(
                    f"Offering {model} at reduced max_power {model_cap} (configured {pop_max_power}): the card "
                    f"cannot host it at full size, so it is advertised on its own reduced-size pop, one in every "
                    f"{_CONSTRAINED_LANE_FULL_CYCLES + 1}, and the other models keep the configured max_power. "
                    f"Lower max_power, free VRAM on the card, or remove the model to silence this. "
                    f"{serviceability_arithmetic(verdicts)}",
                )
            caps[model] = model_cap
        return caps

    def _apply_idle_fill_ladder(
        self,
        models: set[str],
        pop_max_power: int,
        bridge_data: reGenBridgeData,
    ) -> tuple[set[str], int]:
        """Shape a fill pop to the current idle-fill rung: a smallest-fastest-first, size-narrowed slice.

        Groups the already-serviceable offered models by size tier (LIGHT = sd15/sd2, HEAVY = sdxl; the
        whole-card EXTRA_LARGE tier can never quick-start, so it is dropped) and builds a smallest-fastest-first
        rung list: (light, small), (light, large), (light and heavy, small), (light and heavy, large), skipping
        any rung whose group the worker has no model for. A heavy rung keeps the light models, so climbing only
        widens the offer and a long arm settles on every quick-start model, never on the heavy group alone.
        The current ``idle_fill_rung`` (clamped to the concrete rung count) selects the offered subset and its
        max-power cap. Falls back to a flat small offer when model metadata is unavailable (baselines would all
        read light) or no light/heavy model is configured, so the fill degrades to a single small pop rather
        than mislabelling a heavy model as light. The caller sets ``allow_lora=False``.
        """
        small_cap = min(
            pop_max_power,
            small_pop_max_power(
                high_performance_mode=bool(bridge_data.high_performance_mode),
                moderate_performance_mode=bool(bridge_data.moderate_performance_mode),
            ),
        )
        large_cap = pop_max_power

        if self._model_metadata is None:
            return models, small_cap

        light: set[str] = set()
        heavy: set[str] = set()
        for model in models:
            tier = model_size_tier(model, self._baseline_value_for(model))
            if tier == ModelSizeTier.LIGHT:
                light.add(model)
            elif tier == ModelSizeTier.HEAVY:
                heavy.add(model)
            # EXTRA_LARGE (Flux/Cascade/Qwen/...) wants the whole card and can never quick-start; drop it.

        rungs: list[tuple[set[str], int]] = []
        if light:
            rungs.append((light, small_cap))
            rungs.append((light, large_cap))
        if heavy:
            rungs.append((light | heavy, small_cap))
            rungs.append((light | heavy, large_cap))

        if not rungs:
            return models, small_cap

        rung_index = min(self._state.idle_fill_rung, len(rungs) - 1)
        rung_models, rung_cap = rungs[rung_index]
        offer = (rung_index, len(rung_models), rung_cap)
        if offer != self._last_logged_idle_fill_offer:
            self._last_logged_idle_fill_offer = offer
            logger.info(
                f"Idle-fill offer: rung {rung_index + 1} of {len(rungs)}, {len(rung_models)} model(s) "
                f"at max_power {rung_cap}",
            )
        return rung_models, rung_cap

    def _large_models_loaded_or_queued(self) -> frozenset[str]:
        """The very-large models currently resident on a process or held in the local queue (incl. in flight)."""
        in_play: set[str] = set()
        for process in self._process_map.values():
            model = process.loaded_horde_model_name
            if model is not None and self._is_large_model(model):
                in_play.add(model)
        for job in self._job_tracker.jobs_pending_inference:
            if job.model is not None and self._is_large_model(job.model):
                in_play.add(job.model)
        return frozenset(in_play)

    def _released_teardown_incumbents(self, copies: ReleasedTeardownCopies) -> frozenset[str]:
        """Return the very-large models present only as a copy left on a lane by a released teardown residency.

        A job for such a model needs a new establishment, so the re-entry cooldown does not count the model as in
        play. A model with a queued job, or with a copy on a lane not left there by a released residency, stays in
        play.
        """
        return released_teardown_incumbents(
            copies,
            loaded_model_by_process_id={
                process.process_id: process.loaded_horde_model_name for process in self._process_map.values()
            },
            queued_models=(job.model for job in self._job_tracker.jobs_pending_inference),
            is_large_model=self._is_large_model,
        )

    def _large_teardown_releases(self, copies: ReleasedTeardownCopies) -> int:
        """Return how many teardown residencies have been released for very-large models."""
        return large_teardown_releases(copies, is_large_model=self._is_large_model)

    @staticmethod
    def _coerce_seconds(value: object, *, default: float) -> float:
        """Coerce a config duration to float, falling back to ``default`` for a non-numeric (e.g. mocked) value."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        return float(value)

    def _resolve_large_model_pop_durations(self, bridge_data: reGenBridgeData) -> tuple[float, float]:
        """Return the effective (switch_min_seconds, reentry_cooldown_seconds), resolving the -1 inherit.

        A negative re-entry value inherits ``whole_card_residency_cooldown_seconds`` (the lease it complements);
        a non-numeric value reads as disabled, so the limiter never crashes the pop cycle.
        """
        switch_min = self._coerce_seconds(bridge_data.large_model_switch_min_seconds, default=0.0)
        reentry_raw = bridge_data.large_model_reentry_cooldown_seconds
        if isinstance(reentry_raw, bool) or not isinstance(reentry_raw, (int, float)):
            reentry = 0.0
        elif reentry_raw < 0:
            reentry = self._coerce_seconds(bridge_data.whole_card_residency_cooldown_seconds, default=0.0)
        else:
            reentry = float(reentry_raw)
        return switch_min, reentry

    def _models_with_work(self) -> frozenset[str]:
        """Return the models with a job pending or in progress."""
        return frozenset(job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None)

    def _low_earning_return_seconds(self, bridge_data: reGenBridgeData) -> float:
        """Return ``whole_card_low_earning_return_seconds``, reading a non-numeric (mocked) value as disabled."""
        return self._coerce_seconds(bridge_data.whole_card_low_earning_return_seconds, default=0.0)

    def _note_paced_model_work(self) -> None:
        """Stamp the finish time of each paced model whose last job finished, on every pop cycle."""
        if not self._large_model_pop_governor.paced_models:
            return
        self._large_model_pop_governor.note_paced_model_work(
            models_with_work=self._models_with_work(), now=self._clock()
        )

    def _apply_low_earning_pacing(self, models: set[str], bridge_data: reGenBridgeData) -> set[str]:
        """Withhold a model that earns below the rest of its card until its paced return.

        See ``LargeModelPopGovernor.evaluate_pacing`` for the window's rule.
        """
        return_seconds = self._low_earning_return_seconds(bridge_data)
        governor = self._large_model_pop_governor
        decision = governor.evaluate_pacing(
            withheld_claim_model=self._withheld_pop_claim_model(),
            models_with_work=self._models_with_work(),
            exempt_models=frozenset(model for model in governor.paced_models if self._pop_claim_pacing_exempt(model)),
            now=self._clock(),
            return_seconds=return_seconds,
            idle_escape=self._job_tracker.num_jobs_total == 0,
        )
        for model in decision.started:
            logger.info(
                f"Not asking the horde for {model} for now, since it earns below the rest of the card. The jobs for "
                f"it already taken finish first. The worker asks for it again {return_seconds:.0f}s after they "
                "finish (whole_card_low_earning_return_seconds), or sooner when the horde has no work for the other "
                "models or the worker has no work at all.",
            )
        self._log_paced_returns(decision.returned, return_seconds=return_seconds)
        if not decision.withheld:
            return models
        return models.difference(decision.withheld)

    @staticmethod
    def _log_paced_returns(returned: tuple[PacedReturn, ...], *, return_seconds: float) -> None:
        """Log one line for each paced model that is asked for again, with the cause."""
        for paced_return in returned:
            causes = {
                PacedReturnCause.INTERVAL_PASSED: f"{return_seconds:.0f}s have passed since its last job finished",
                PacedReturnCause.HORDE_HAD_NO_OTHER_WORK: "the horde had no work for the other models",
                PacedReturnCause.WORKER_IDLE: "the worker has no work at all",
                PacedReturnCause.NO_LONGER_PACED: (
                    "whole_card_claim_policy, whole_card_claim_always_models or an exemption now holds the card for it"
                ),
            }
            logger.info(f"Asking the horde for {paced_return.model} again, because {causes[paced_return.cause]}.")

    def _note_paced_pop_outcome(self, *, popped_model: str | None) -> None:
        """Report what the horde answered this pop with to the pacing window, and log any model it returns.

        Called at the same two sites as the claim's outcome. A maintenance refusal is not reported, unlike for the
        claim, since a horde that refuses every pop does not show that it has no work for the other models.
        """
        returned = self._large_model_pop_governor.note_pop_outcome(popped_model=popped_model)
        if returned:
            self._log_paced_returns(
                returned,
                return_seconds=self._low_earning_return_seconds(self._runtime_config.bridge_data),
            )

    def _apply_large_model_pop_limits(self, models: set[str], bridge_data: reGenBridgeData) -> set[str]:
        """Withhold very-large models from the offer per the switch throttle and re-entry cooldown.

        The switch throttle is off by default, and the re-entry cooldown inherits the residency cooldown by
        default. Both yield to an idle escape (the worker holds no work locally), so the worker does not sit idle
        when a large model is the only work available. The paced return of a model that earns below the rest of
        its card runs first, whatever the two durations are. See
        :class:`~horde_worker_regen.process_management.jobs.large_model_pop_governor.LargeModelPopGovernor`.
        """
        models = self._apply_low_earning_pacing(models, bridge_data)
        switch_min, reentry = self._resolve_large_model_pop_durations(bridge_data)
        if switch_min <= 0 and reentry <= 0:
            return models

        candidate_large = frozenset(model for model in models if self._is_large_model(model))
        released_copies = self._released_teardown_copies()
        decision = self._large_model_pop_governor.evaluate(
            candidate_large_models=candidate_large,
            incumbent_large_models=self._large_models_loaded_or_queued(),
            released_teardown_incumbents=self._released_teardown_incumbents(released_copies),
            teardown_releases=self._large_teardown_releases(released_copies),
            residency_active=bool(self._whole_card_residency_active()),
            now=self._clock(),
            switch_min_seconds=switch_min,
            reentry_cooldown_seconds=reentry,
            idle_escape=self._job_tracker.num_jobs_total == 0,
        )
        if decision.withheld:
            logger.debug(
                f"Large-model pop limiter ({decision.reason}): withholding {sorted(decision.withheld)} from "
                "this pop offer.",
            )
            return models.difference(decision.withheld)
        return models

    def _apply_vram_pressure_model_narrowing(self, models: set[str]) -> set[str]:
        """Drop whole-card (EXTRA_LARGE) models from the offer while every governed card is under VRAM pressure.

        A model that requires the whole card cannot be hosted on a card already below the device-free governor's
        soft floor, so advertising it only earns work that waits on a reclaim that may never come. The pressure
        reading is the governor's own debounced state (two agreeing samples), so the offer does not flap on a
        single dip.

        Two rails bound the narrowing:

        - It never applies while the worker holds no work locally. A worker configured only with whole-card
          models would otherwise offer nothing, be sent nothing, and so never generate the activity that would
          relieve the pressure it is waiting on.
        - It never returns an empty set. When every offered model is whole-card, the full set is offered
          unchanged for the same reason.
        """
        if not self._vram_pressure_provider():
            self._log_vram_pressure_narrowing_edge(narrowing=False, withheld_count=0)
            return models
        if self._job_tracker.num_jobs_total == 0:
            self._log_vram_pressure_narrowing_edge(narrowing=False, withheld_count=0)
            return models
        narrowed = {model for model in models if not self._is_large_model(model)}
        if not narrowed:
            self._log_vram_pressure_narrowing_edge(narrowing=False, withheld_count=0)
            return models
        self._log_vram_pressure_narrowing_edge(narrowing=True, withheld_count=len(models) - len(narrowed))
        return narrowed

    def _apply_quarantine_model_exclusion(self, models: set[str]) -> set[str]:
        """Drop quarantined models from the offer, unless doing so would leave nothing to advertise.

        A quarantined model kills the slot it is dispatched to, so every job the horde sends for it is
        faulted. Continuing to advertise it therefore keeps the drop stream running until the horde force-sets
        maintenance for "dropping too many jobs", which is the failure the quarantine exists to prevent; the
        offer is where that loop is actually cut.

        The exclusion never empties the offer. A worker whose only configured model is quarantined would
        otherwise advertise nothing, be sent nothing, and never reach the work that could clear the
        quarantine, so it keeps offering the model and takes the faults instead of going permanently silent.
        """
        quarantined = self._quarantined_models_provider()
        if not quarantined:
            self._quarantine_offer_floor_held = False
            return models
        remaining = models.difference(quarantined)
        if not remaining:
            if not self._quarantine_offer_floor_held:
                self._quarantine_offer_floor_held = True
                logger.warning(
                    f"Every offered model is quarantined ({sorted(models & quarantined)}); still advertising "
                    "them because a worker that offers nothing is sent nothing and can never recover. Their jobs "
                    "will keep faulting until the quarantine clears or the configuration changes.",
                )
            return models
        self._quarantine_offer_floor_held = False
        withheld = models - remaining
        if withheld:
            logger.debug(f"Not popping quarantined models: {sorted(withheld)}")
        return remaining

    def _log_vram_pressure_narrowing_edge(self, *, narrowing: bool, withheld_count: int) -> None:
        """Emit the edge-triggered engage/release line for the VRAM-pressure offer narrowing."""
        if narrowing == self._vram_pressure_narrowing:
            return
        self._vram_pressure_narrowing = narrowing
        if narrowing:
            logger.info(
                f"VRAM-pressure offer narrowing engaged: withholding {withheld_count} whole-card model(s) from "
                "the pop offer while every governed card sits below the device-free governor's soft floor.",
            )
            return
        logger.info("VRAM-pressure offer narrowing released: advertising the whole-card models again.")

    def _resident_model_names(self) -> frozenset[str]:
        """The models currently resident on a sampler slot (loaded in VRAM on some inference process)."""
        return frozenset(
            process.loaded_horde_model_name
            for process in self._process_map.values()
            if process.process_type is HordeProcessType.INFERENCE
            and process.is_process_alive()
            and process.loaded_horde_model_name is not None
        )

    def _residency_swap_backlog(self, resident_models: frozenset[str]) -> bool:
        """Whether the worker is currently paying model swaps: a queued job needs a non-resident model.

        Requires at least one resident model (nothing to bias toward on a cold start) and at least one queued
        job whose model is not resident (the direct evidence of an imminent unload+stage+preload). An empty
        local queue is not a backlog: the worker should take any work when idle rather than narrow itself.
        """
        if not resident_models:
            return False
        return any(
            job.model is not None and job.model not in resident_models
            for job in self._job_tracker.jobs_pending_inference
        )

    def _apply_residency_advertising_bias(self, models: set[str]) -> set[str]:
        """Narrow the offered set toward residents while a swap backlog persists, duty-cycled.

        Delegates the decision to :func:`decide_residency_advertising` (pure, duty-cycled, floored) and
        advances the stored duty-cycle state. Never returns an empty set when ``models`` was non-empty, and
        never adds a model the worker does not already offer.
        """
        resident = self._resident_model_names()
        staged = self._staged_models_provider()
        decision = decide_residency_advertising(
            self._residency_bias_state,
            swap_backlog=self._residency_swap_backlog(resident),
            resident_models=resident,
            staged_models=staged,
            offered_models=frozenset(models),
            last_narrowed_pop_empty=self._residency_bias_last_narrowed_pop_empty,
        )
        self._residency_bias_state = decision.next_state
        self._residency_bias_offered_count = len(decision.advertised_models)
        # The answer to this pop is recorded at the outcome sites against the narrowing it was made under.
        self._residency_bias_pop_narrowed = decision.narrowed_offer
        self._residency_bias_last_narrowed_pop_empty = False
        self._log_residency_bias_edge(decision)
        return set(decision.advertised_models)

    def _apply_whole_card_pop_claim(self, models: set[str], claim: WholeCardPopClaim | None) -> set[str]:
        """Narrow the offer to the model a whole-card residency claims the card for.

        The strongest of the offer stages and deliberately unfloored: every other model leaves the offer for
        the duration of the claim. A residency is a commitment the rest of the worker has already paid for
        (idle sibling contexts stopped, safety cycled off the card, multiple gigabytes of weights loaded), and
        every foreign job accepted while it stands forces those weights to page back to host RAM or be re-read
        from disk. The other narrowings floor themselves because they are preferences; this one is the offer
        matching what the worker has actually committed to serving.

        Returning an empty set is a real outcome rather than a fault: the claimed model was already withheld
        by an earlier stage, so there is nothing this worker should be asking for this cycle. The caller
        withholds the pop and names the gate.
        """
        return set(offer_under_pop_claim(frozenset(models), claim=claim))

    def _note_whole_card_pop_outcome(self, claim: WholeCardPopClaim | None, *, served: bool) -> None:
        """Report back what an attempt made under the residency's claim came back with.

        Only an attempt that reached the horde and was answered carries evidence: a request that errored or
        timed out says nothing about whether the claimed model has demand, so those paths report nothing and
        the run of empty answers keeps whatever length it had. A maintenance refusal is an answer, and is
        reported as an empty one.
        """
        if claim is None or self._whole_card_pop_outcome is None:
            return
        self._whole_card_pop_outcome(served=served)

    def _log_residency_bias_edge(self, decision: ResidencyBiasDecision) -> None:
        """Emit the edge-triggered engage/release log line and ledger event for offer narrowing.

        Coalesced against the last narrowing state actually surfaced, so a steady narrow (or steady full)
        offer is never re-logged pop after pop; only a transition in whether the offer is narrowed fires.
        """
        if decision.narrowed_offer == self._residency_bias_narrowing:
            return
        self._residency_bias_narrowing = decision.narrowed_offer
        if decision.narrowed_offer:
            logger.info(
                "Residency advertising bias engaged: narrowing the pop offer to "
                f"{len(decision.advertised_models)} resident/staged model(s) while a model-swap backlog "
                "persists.",
            )
            self._record_residency_bias_ledger(
                LedgerEventType.RESIDENCY_ADVERTISING_NARROWED,
                reason="model_swap_backlog",
                offered_count=len(decision.advertised_models),
            )
        else:
            logger.info("Residency advertising bias released: re-advertising the full offered model set.")
            self._record_residency_bias_ledger(
                LedgerEventType.RESIDENCY_ADVERTISING_RELEASED,
                reason="backlog_cleared_or_duty_open",
                offered_count=len(decision.advertised_models),
            )

    def _record_residency_bias_ledger(
        self,
        event_type: LedgerEventType,
        *,
        reason: str,
        offered_count: int,
    ) -> None:
        """Record a residency-advertising edge to the action ledger when one is wired (never raises)."""
        if self._action_ledger is None:
            return
        self._action_ledger.record(event_type, reason=reason, detail={"offered_models": offered_count})

    def latest_residency_bias_narrowing(self) -> bool:
        """Whether the most recent pop actually narrowed its offer toward residents (status snapshot)."""
        return self._residency_bias_narrowing

    def latest_residency_bias_offered_count(self) -> int:
        """The model count advertised on the most recent residency-bias decision (status snapshot)."""
        return self._residency_bias_offered_count

    def _apply_pool_lane(
        self,
        models: set[str],
        bridge_data: reGenBridgeData,
        *,
        idle_fill_wanted: bool,
    ) -> LaneDecision | None:
        """Route this pop through a fixed/free advertising lane, or None when the pool does not run.

        The pool runs only for a non-idle-fill pop when a seat provider is wired, the pool is enabled, and it
        reports at least one seated model. It then chooses the lane (advancing the interleave state) and
        surfaces the edge log/ledger. Returns None whenever the pool does not run, leaving the offer and the
        residency-bias call untouched, so the pool-disabled path is byte-identical to the pre-pool worker.
        """
        self._pool_lane_this_cycle = None
        if idle_fill_wanted or self._pool_active_seats_provider is None or not bridge_data.model_pool.enabled:
            return None
        active_seats = self._pool_active_seats_provider()
        if not active_seats:
            return None

        # The free-lane weight must be measured against the same capacity the auto seat count resolves
        # from (the provisioned process ceiling), or a lower live concurrency cap would hand the free lane
        # capacity the seats already claim and dilute the fixed lane with churn traffic.
        decision = decide_pool_lane(
            self._pool_lane_state,
            eligible=frozenset(models),
            active_seats=active_seats,
            process_count=self._max_inference_processes,
        )
        self._pool_lane_state = decision.next_state
        self._pool_lane_this_cycle = decision.lane
        self._pool_last_routed_lane = decision.lane
        if decision.lane is PopLane.FIXED:
            self._pool_last_fixed_seat_count = len(decision.advertised)
        self._log_pool_lane_edge(decision)
        return decision

    def _report_pool_pop_outcome(self, pool_lane: LaneDecision | None, *, popped_model: str | None) -> None:
        """Report a pool-routed pop's outcome and fold fixed-lane emptiness into the interleave.

        A no-op for cycles the pool did not route (``pool_lane`` is None). Every pool-routed pop advances the
        cumulative lane tally (its lane's pop count, its matched count, and whether a returned model was already
        resident), which the status snapshot reads. A fixed-lane pop also records whether it came back empty
        (feeding the free-weight boost that yields the offer back when the fixed lane stops earning work)
        independently of the sink, then the wired sink is handed the lane, advertised set, popped model (or
        None), and a monotonic timestamp.
        """
        if pool_lane is None:
            return
        resident_hit = popped_model is not None and popped_model in self._resident_model_names()
        self._pool_lane_tally = fold_pool_lane_outcome(
            self._pool_lane_tally,
            lane=pool_lane.lane,
            fulfilled=popped_model is not None,
            resident_hit=resident_hit,
        )
        if pool_lane.lane is PopLane.FIXED:
            self._pool_lane_state = record_fixed_pop_outcome(
                self._pool_lane_state,
                was_empty=popped_model is None,
            )
        if self._pool_pop_outcome_sink is None:
            return
        self._pool_pop_outcome_sink(
            lane=pool_lane.lane,
            advertised=pool_lane.advertised,
            popped_model=popped_model,
            popped_model_was_resident=resident_hit,
            now=time.monotonic(),
        )

    def _log_pool_lane_edge(self, decision: LaneDecision) -> None:
        """Emit the edge-triggered lane-narrowing log line and ledger event.

        Coalesced against the last lane surfaced, so a steady fixed (or steady free) lane is never re-logged
        pop after pop; only a transition between the narrowed fixed lane and the wider free lane fires.
        """
        narrowing = decision.lane is PopLane.FIXED
        if narrowing == self._pool_lane_narrowing:
            return
        self._pool_lane_narrowing = narrowing
        if narrowing:
            logger.info(
                "Fixed model pool: entered the fixed advertising lane, offering "
                f"{len(decision.advertised)} seated model(s); resident-hit telemetry will show whether matches "
                "avoid a model load.",
            )
            self._record_pool_lane_ledger(
                LedgerEventType.MODEL_POOL_LANE_FIXED,
                reason="fixed_lane",
                offered_count=len(decision.advertised),
            )
        else:
            logger.info("Fixed model pool: returned to the free advertising lane, re-opening the wider offer.")
            self._record_pool_lane_ledger(
                LedgerEventType.MODEL_POOL_LANE_FREE,
                reason="free_lane",
                offered_count=len(decision.advertised),
            )

    def _record_pool_lane_ledger(self, event_type: LedgerEventType, *, reason: str, offered_count: int) -> None:
        """Record a pool-lane edge to the action ledger when one is wired (never raises)."""
        if self._action_ledger is None:
            return
        self._action_ledger.record(event_type, reason=reason, detail={"offered_models": offered_count})

    def latest_pool_lane(self) -> PopLane | None:
        """The most recent pool-routed advertising lane, retained across unrelated or idle-fill cycles."""
        return self._pool_last_routed_lane

    def latest_pool_fixed_seat_count(self) -> int:
        """The seated-model count advertised on the most recent fixed-lane pop (status snapshot)."""
        return self._pool_last_fixed_seat_count

    def latest_pool_lane_tally(self) -> PoolLaneTally:
        """The session-cumulative fixed/free lane pop and fulfillment counts (status snapshot)."""
        return self._pool_lane_tally

    def latest_pool_lane_narrowing(self) -> bool:
        """Whether the most recent pool-routed pop narrowed to the fixed lane (status snapshot)."""
        return self._pool_lane_narrowing

    def large_model_governor_status(self, *, now: float, residency_active: bool) -> LargeModelGovernorStatus:
        """Report the live engagement of the two large-model limiters, for the governor registry.

        Resolves the configured durations and the current large-model incumbents the same way the pop filter
        does, then asks the governor for a read-only status (no mutation of its throttle timers).
        """
        bridge_data = self._runtime_config.bridge_data
        switch_min, reentry = self._resolve_large_model_pop_durations(bridge_data)
        return self._large_model_pop_governor.describe(
            incumbent_large_models=self._large_models_loaded_or_queued(),
            released_teardown_incumbents=self._released_teardown_incumbents(self._released_teardown_copies()),
            residency_active=residency_active,
            now=now,
            switch_min_seconds=switch_min,
            reentry_cooldown_seconds=reentry,
        )

    def low_earning_pacing_status(self) -> tuple[PacedModelStatus, ...]:
        """Return each model the paced return keeps out of the offer, for the governor registry and the status."""
        return self._large_model_pop_governor.describe_pacing(
            return_seconds=self._low_earning_return_seconds(self._runtime_config.bridge_data),
        )

    @property
    def is_in_error_backoff(self) -> bool:
        """Whether the pop throttler is backing off the API after recent pop errors."""
        return self._pop_throttler.is_in_error_backoff

    def megapixelstep_wait_remaining(self, bridge_data: reGenBridgeData, *, now: float) -> float | None:
        """Seconds the megapixelstep wait is still holding pops, or None when it is not engaged.

        Only cards with room and an available lane participate in the pause decision.
        """
        if not self._per_card_intake:
            return self._pop_throttler.megapixelstep_wait_remaining(bridge_data, now=now)
        status = self.card_intake_status(now=now)
        if any(card.gate is None for card in status.values()):
            return None
        return min(
            (card.pause_remaining_seconds for card in status.values() if card.pause_remaining_seconds is not None),
            default=None,
        )

    def card_intake_status(self, *, now: float) -> dict[int, CardIntakeStatus]:
        """Return each card's intake state for the dashboard, or an empty dict without per-card intake.

        It does not start, end or clear a card's megapixelstep pause, since only the pop cycle may move a
        pause timer. A card that no other per-card gate holds reads as paused while its pause timer runs and
        its figures still call for a pause.
        """
        if not self._per_card_intake:
            return {}
        intake = self._card_intake()
        loads = intake.loads
        idle_fill = self._state.wants_idle_fill_candidate
        gates = self._card_intake_gates(
            extra_allowance=int(idle_fill), megapixelstep_wait=False, loads=loads, standby_cards=intake.due
        )
        budgets = self._job_tracker.card_megapixelstep_budgets
        status: dict[int, CardIntakeStatus] = {}
        for card, runtime in self._card_runtimes.items():
            gate = gates[card]
            remaining: float | None = None
            if gate is None and card not in intake.due and not idle_fill:
                remaining = self._pop_throttler.card_megapixelstep_wait_remaining(
                    card,
                    pending=loads[card].megapixelsteps,
                    config=runtime.config,
                    now=now,
                )
                if not self._pop_throttler.card_megapixelstep_pause_applies(
                    pending=loads[card].megapixelsteps,
                    budget=budgets[card],
                    standby_jobs=loads[card].standby_jobs,
                    config=runtime.config,
                ):
                    remaining = None
                if remaining is not None:
                    gate = PopGate.MEGAPIXELSTEP_WAIT
            status[card] = CardIntakeStatus(
                standby_due=card in intake.due,
                gate=str(gate) if gate is not None else None,
                jobs=loads[card].jobs,
                job_budget=self._card_job_budget(card),
                megapixelsteps=loads[card].megapixelsteps,
                megapixelstep_budget=budgets[card],
                pause_remaining_seconds=remaining,
            )
        return status

    def set_max_inference_processes(self, max_inference_processes: int) -> None:
        """Mutate the cached worker-wide inference ceiling after the per-card targets change at runtime.

        Fed by :meth:`ProcessLifecycleManager.refresh_max_inference_processes` through the process manager.
        """
        self._max_inference_processes = max_inference_processes

    def set_canned_job_source(self, source: CannedJobSource | None) -> None:
        """Swap the canned job source at runtime (a warm benchmark worker's level boundary)."""
        self._canned_job_source = source

    @property
    def api_messages_received(self) -> dict[str, APIWorkerMessage]:
        """Return the worker messages received from the API, keyed by message ID."""
        return self._api_messages_received

    @property
    def time_spent_no_jobs_available(self) -> float:
        """Return the cumulative seconds spent with no jobs available."""
        return self._pop_throttler._time_spent_no_jobs_available

    @property
    def max_time_spent_no_jobs_available(self) -> float:
        """Return the longest stretch of seconds spent with no jobs available."""
        return self._pop_throttler._max_time_spent_no_jobs_available

    # region api_job_pop helper methods

    def _handle_consecutive_failures(self, bridge_data: reGenBridgeData, cur_time: float) -> bool:
        """Check and handle consecutive job failure state.

        Returns:
            True if the pop should be skipped this cycle.
        """
        if self._state.too_many_consecutive_failed_jobs:
            if cur_time - self._state.too_many_consecutive_failed_jobs_time > CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS:
                self._state.consecutive_failed_jobs = 0
                self._state.too_many_consecutive_failed_jobs = False
                logger.debug("Resuming job pops after too many consecutive failed jobs")
            return True

        if self._state.consecutive_failed_jobs >= 3:
            logger.error(
                "Too many consecutive failed jobs, pausing job pops. "
                "Please look into what happened and let the devs know. "
                f"Waiting {CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS} seconds...",
            )
            if bridge_data.exit_on_unhandled_faults:
                logger.error("Exiting due to exit_on_unhandled_faults being enabled")
                self._shutdown_manager.shutdown()
            self._state.too_many_consecutive_failed_jobs = True
            self._state.too_many_consecutive_failed_jobs_time = cur_time
            self._state.consecutive_failed_jobs_pause_count += 1
            return True

        # A run of failed submit attempts means the remote submit endpoint is stalled: withhold pops so the
        # worker stops accepting work onto a backlog it cannot drain. This is deliberately softer than the
        # consecutive-failure pause above: the stall is remote and self-healing (the in-flight submit retries
        # are the probes; their first success clears the counter), so it neither latches the timed pause nor
        # shuts the worker down under exit_on_unhandled_faults.
        if self._state.consecutive_failed_submit_attempts >= 3:
            if not self._submit_stall_withholding:
                self._submit_stall_withholding = True
                logger.warning(
                    "Withholding job pops: the submit endpoint is not accepting finished generations "
                    f"({self._state.consecutive_failed_submit_attempts} consecutive failed submit attempts). "
                    "Pops resume as soon as a submit succeeds.",
                )
            return True

        if self._submit_stall_withholding:
            self._submit_stall_withholding = False
            logger.info("Resuming job pops: the submit endpoint is accepting generations again.")

        return False

    def _note_pop_gate(self, gate: PopGate | None) -> None:
        """Record which gate ended this pop cycle, or None when the cycle reached the API.

        The since-stamp moves only when the gate name changes, so it measures how long the current gate has
        held rather than when it was last observed. Kept to one comparison and at most two writes: this runs
        on every tick of the sub-second pop loop. The stamp is stored as a plain string so every reader of
        :attr:`WorkerState.last_pop_gate` (the sentinel, the recovery coordinator, the wire snapshots) keeps
        comparing names rather than enum identity.
        """
        name = str(gate) if gate is not None else None
        if self._state.last_pop_gate == name:
            return
        self._state.last_pop_gate = name
        self._state.last_pop_gate_since = self._clock()

    def _is_queue_full(self, bridge_data: reGenBridgeData, *, extra_allowance: int = 0) -> bool:
        """Return True if the job queue already has enough jobs.

        Args:
            bridge_data: The active bridge configuration (supplies queue_size / max_threads).
            extra_allowance: Additional queue slots to tolerate beyond the configured depth. Used by the
                idle-fill ladder to admit one fill job that is expected to dispatch onto an idle sibling
                immediately rather than buffer, so the normal depth cap would otherwise strand the GPU while
                the head waits on its load.
        """
        max_jobs_in_queue = self._intake_budget(bridge_data) + extra_allowance
        return len(self._job_tracker.jobs_pending_inference) >= max_jobs_in_queue

    def _intake_budget(self, bridge_data: reGenBridgeData) -> int:
        """Return the worker-wide cap on jobs held in intake (running jobs included).

        ``jobs_pending_inference`` counts in-progress jobs too, so this cap means "running plus buffered":
        a card may run its ``max_threads`` while ``queue_size`` more jobs wait behind them. That budget is
        per card: on one card this is the original ``queue_size + max_threads``, and on N cards it is the
        sum of every driven card's effective (per-card override applied) budget, because one card's running
        job must not stop the intake that feeds its idle siblings. Each card's figures come from the effective
        config on the card runtime (``CardRuntime.config``). The card eligibility check reads the same config,
        and a config reload refreshes it. Without a card plan (direct construction, CPU paths) the global
        config stands in as a single card's budget.
        """
        if self._card_runtimes:
            return sum(card.config.queue_size + card.config.max_threads for card in self._card_runtimes.values())
        return bridge_data.queue_size + bridge_data.max_threads

    _SAFETY_BACKLOG_LOG_INTERVAL_SECONDS = 30.0
    """Minimum gap between repeats of the "withholding pops: safety backlog" line, so the sub-second pop
    loop cannot spam it while the backpressure stays engaged."""

    _safety_backlog_log_time: float = 0.0
    """Monotonic-ish wall-clock of the last safety-backlog backpressure log (throttle state)."""

    _safety_backpressure_engaged: bool = False
    """Whether safety-backlog backpressure is currently withholding pops (the hysteresis latch state).

    Engaged when the backlog reaches the cap, cleared only once it drains below the release bound (see
    :data:`_SAFETY_BACKLOG_RELEASE_FRACTION`). Holding this state between ticks is what makes the gate
    hysteretic rather than a bare threshold, so the worker does not flap in and out of backpressure while
    the backlog hovers near the cap."""

    _submit_stall_withholding: bool = False
    """Whether the pop side is currently withholding pops because the submit endpoint is stalled.

    A state-change latch so the withhold/resume decision logs only on its edges, never re-emitted each
    sub-second pop tick while the stall persists."""

    _SUBMIT_BACKLOG_MIN = 6
    """Floor on the pending-submit backlog that counts as post-inference backpressure.

    A backlog this deep means finished generations are piling up faster than the submit stage can deliver
    them, so admitting still more work only ages jobs toward their ttl. The effective threshold scales with
    concurrency (see :meth:`_submit_backlog_cap`) but never drops below this floor, so a low-concurrency
    worker still reacts before a modest backlog becomes a stampede."""

    _submit_backpressure_engaged: bool = False
    """Whether a deep pending-submit backlog is currently counted as post-inference backpressure (log latch)."""

    def _safety_backlog_advice(self) -> str:
        """Return the remediation clause for the safety-backlog diagnostic, given where safety is running.

        Telling an operator to enable ``safety_on_gpu`` is only useful advice while no card permits it. Where
        one does, the stage is either already on that card (so the bottleneck is elsewhere) or resource
        governance has moved it off to protect the card's memory, and in that case the backlog is the cost of
        that placement rather than a configuration mistake. A popper wired without card runtimes reads the
        global flag, which is the same answer on the single-GPU worker that has no per-card deltas.
        """
        safety_permitted = (
            bool(safety_permitted_card_indices(self._card_runtimes))
            if self._card_runtimes
            else bool(self._runtime_config.bridge_data.safety_on_gpu)
        )
        if not safety_permitted:
            return "enable safety_on_gpu or speed safety up"
        if self._safety_off_gpu_provider():
            return (
                "note that safety_on_gpu is set but resource governance is holding safety off its card for "
                "memory headroom, so the check is running on the CPU; give the card more room (a smaller "
                "max_power, fewer threads, or a larger card) or speed safety up"
            )
        return "speed safety up (safety_on_gpu is already set), or reduce inference throughput"

    def _max_safe_safety_backlog(self) -> int:
        """How many jobs may wait for safety before a newly popped job would risk aging out.

        Sized from the measured safety cost and the horde-supplied job ttl: a job admitted now must pass
        the whole backlog ahead of it through the (often single, CPU-bound) safety stage before it can be
        submitted, so the backlog the worker tolerates is the deadline budget divided by the per-check
        cost (scaled by the number of safety processes). Self-tunes: faster safety (or a longer ttl)
        raises the cap, a slow safety stage lowers it, with no operator knob.
        """
        avg_safety = self._state.avg_safety_seconds if self._state.avg_safety_seconds > 0 else _DEFAULT_SAFETY_SECONDS
        ttl = self._state.recent_job_ttl if self._state.recent_job_ttl is not None else _DEFAULT_JOB_TTL_SECONDS
        num_safety = max(1, self._process_map.num_safety_processes())
        budget_seconds = ttl * _POST_INFERENCE_WAIT_BUDGET_FRACTION
        capacity = int(budget_seconds * num_safety / avg_safety)
        return max(_MIN_POST_INFERENCE_BACKLOG * num_safety, capacity)

    def _safety_pool_admits_intake(self) -> bool:
        """Return whether the safety pool is serving, or is being rebuilt on purpose.

        A busy safety process counts as serving. The safety-backlog gate bounds the work queued behind it, and
        holding intake here as well idles the card while the queue runs dry. A pool gone by crash or start
        failure holds, since its respawn has not proved it can start.
        """
        return self._process_map.has_serving_safety_process() or self._deliberate_safety_rebuild_provider()

    def _submit_backlog_cap(self) -> int:
        """How deep the pending-submit backlog may grow before it counts as post-inference backpressure.

        Scales with the worker's concurrent-inference ceiling (a wider worker can keep more finished
        generations in flight legitimately) but never falls below :data:`_SUBMIT_BACKLOG_MIN`.
        """
        return max(self._SUBMIT_BACKLOG_MIN, 3 * self._max_threads_ceiling)

    def _is_submit_backlogged(self) -> bool:
        """Return True if finished generations are piling up unsubmitted past the backlog cap."""
        return len(self._job_tracker.jobs_pending_submit) >= self._submit_backlog_cap()

    def post_inference_gates(self) -> tuple[PopGate, ...]:
        """Project both downstream holds without moving the safety latch or emitting transitions."""
        backlog = self._job_tracker.safety_backlog_depth
        cap = self._max_safe_safety_backlog()
        gates: list[PopGate] = []
        if backlog > 0 and HysteresisLatch(self._safety_backpressure_engaged).update(
            backlog,
            engage_at=cap,
            release_at=cap * _SAFETY_BACKLOG_RELEASE_FRACTION,
        ):
            gates.append(PopGate.SAFETY_BACKLOG)
        if self._is_submit_backlogged():
            gates.append(PopGate.SUBMIT_BACKLOG)
        return tuple(gates)

    def update_post_inference_backpressure(self) -> bool:
        """Advance both latches on intake and control ticks, even while one stage blocks the other."""
        gates = self.post_inference_gates()
        self._safety_backpressure_engaged = PopGate.SAFETY_BACKLOG in gates
        submit = PopGate.SUBMIT_BACKLOG in gates
        if submit and not self._submit_backpressure_engaged:
            logger.warning(
                f"Withholding job pops: {len(self._job_tracker.jobs_pending_submit)} finished generations "
                f"are waiting to submit (cap {self._submit_backlog_cap()}) and the submit stage is not "
                "draining them. Intake is paused so the backlog does not deepen.",
            )
        elif self._submit_backpressure_engaged and not submit:
            logger.info("The pending-submit backlog has drained.")
        self._submit_backpressure_engaged = submit
        for gate in (PopGate.SAFETY_BACKLOG, PopGate.SUBMIT_BACKLOG):
            if gate not in gates:
                self._state.last_pop_skipped_reasons.pop(str(gate), None)
        return bool(gates)

    def _post_processing_commitment_depth(self) -> int:
        """Return accepted jobs that the post-processing lane will serve.

        A job counts once when its requested chain includes an upscaler or face fixer. Background removal runs
        on the image-utilities lane, so a strip-only job counts against neither the post-processing lane nor
        this depth, and a job waiting for its strip has already left the post-processing lane. Jobs are
        counted before they reach the lane too. A burst of already-popped large post-processing jobs can
        otherwise sit in the inference queue and only become visible as post-processing pressure after the
        worker has accepted several more. Graph alchemy forms share the same single lane, so an injected
        provider adds their pending and running count without coupling the popper to the alchemy coordinator.
        """
        accepted_before_lane = sum(
            1
            for job in self._job_tracker.jobs_pending_inference
            if any(not is_strip_background_form(form) for form in job.payload.post_processing or ())
        )
        try:
            shared_lane_commitments = max(0, int(self._post_processing_lane_commitments_provider()))
        except Exception as e:  # advisory shaping must never break image popping
            logger.debug(f"Post-processing lane commitment read failed: {type(e).__name__} {e}")
            shared_lane_commitments = 0
        return (
            accepted_before_lane
            + len(self._job_tracker.jobs_pending_post_processing)
            + len(self._job_tracker.jobs_being_post_processed)
            + shared_lane_commitments
        )

    def _post_processing_offer_withheld_reason(self) -> str | None:
        """Return why the worker's post-processing self-protection withholds the capability, or None.

        Three independent reasons, any of which stops the advertising so the worker is not handed more
        upscale/face-fix work it cannot host (which would keep faulting toward the horde's forced-maintenance):
        the reactive fault breaker (repeated unhostable peaks), the proactive headroom gate (the arbiter rules
        the post-processing peak out on every driven card), and the dedicated lane being held off the GPU. The
        first that applies, in that order, is the operator-facing reason.

        The paused-lane read is derived live rather than latched. Whoever paused the lane owns its restore, so
        the offer follows the lane back up on its own; borrowing either latch would instead leave the offer
        gated on a third party clearing state it does not own.
        """
        if self._state.post_processing_disabled_by_breaker:
            detail = self._state.post_processing_disabled_reason or "latched for this session"
            return f"{POST_PROCESSING_OFFER_REASON_BREAKER_PREFIX}{detail}"
        if self._state.post_processing_withheld_for_headroom:
            return POST_PROCESSING_OFFER_REASON_ARBITER
        if self._post_processing_lane_paused_provider():
            return POST_PROCESSING_OFFER_REASON_LANE_PAUSED
        return None

    def _post_processing_offer_withheld(self) -> bool:
        """Whether the worker's post-processing self-protection withholds the capability from this pop."""
        return self._post_processing_offer_withheld_reason() is not None

    def _note_post_processing_offer(self, *, withheld_reason: str | None) -> None:
        """Record the outgoing pop's effective post-processing offer and log it when it changes.

        The wire value folds config, per-card advertising, three self-protection latches, feature readiness
        and commitment depth, so the configured flag alone does not say what the horde was told. The state
        pair feeds the snapshot and status line; the edge-triggered line keeps the wire value in the log
        without repeating it every pop.
        """
        offered = withheld_reason is None
        reason = withheld_reason or ""
        previous = self._state.post_processing_offered
        if previous == offered and self._state.post_processing_offer_withheld_reason == reason:
            return
        self._state.post_processing_offered = offered
        self._state.post_processing_offer_withheld_reason = reason
        before = "unset" if previous is None else ("offered" if previous else "withheld")
        if offered:
            logger.info(f"Post-processing offer changed: {before} -> offered")
        else:
            logger.info(f"Post-processing offer changed: {before} -> withheld ({reason})")

    def _should_withhold_post_processing_offer(self, bridge_data: reGenBridgeData) -> bool:
        """Return whether this pop should stop advertising post-processing until the lane catches up."""
        if not bridge_data.post_processing_lane_enabled:
            return False
        return self._post_processing_commitment_depth() >= _POST_PROCESSING_OFFER_COMMITMENT_LIMIT

    @property
    def _lora_disk_permits(self) -> bool:
        """Whether the worker-wide LoRA disk guard currently permits advertising LoRA support.

        Independent of any per-card ``allow_lora`` choice: LoRA storage is one shared cache, so a full disk
        or an in-progress background download suppresses LoRA advertising for the whole worker.
        """
        if not self._background_downloads_enabled:
            # No background downloader means no path to place a job's LoRAs on disk, so LoRA support must not
            # be advertised regardless of the per-card config flag.
            return False
        if self._model_availability is not None and self._model_availability.downloader_lost:
            # The download process died and the parent has stopped restarting it: with no downloader there is
            # no path to place LoRAs on disk, exactly as if background downloads were never enabled.
            return False
        if self._state.lora_disk_exhausted:
            return False
        # Repeated ad-hoc download teardowns withhold LoRA support for an escalating window; popping
        # more LoRA jobs while the download path is failing only churns slots (see AuxDownloadBackoff).
        if self._state.lora_download_backoff.pops_suppressed(self._clock()):
            return False
        return not (self._model_availability is not None and self._model_availability.background_download_active)

    def _effective_allow_lora(self, bridge_data: reGenBridgeData) -> bool:
        """Return whether this pop should advertise LoRA support (config flag and the worker-wide disk guard)."""
        return bool(bridge_data.allow_lora) and self._lora_disk_permits

    def _lora_advertise_cause(self, bridge_data: reGenBridgeData, *, idle_fill: bool, queue_cap: bool) -> str:
        """Return the first reason this pop is withholding LoRA advertising, or ``"offered"`` if it is not.

        Names the cause the forensics of a LoRA-download-backoff incident needs to read from the logs (the
        outgoing ``allow_lora`` and, when it is off, the specific gate withholding it), in priority order so
        the download backoff is called out distinctly from a plain config opt-out or a full disk.
        """
        if not bridge_data.allow_lora:
            return "config_opt_out"
        if not self._background_downloads_enabled:
            return "no_background_downloader"
        if self._model_availability is not None and self._model_availability.downloader_lost:
            return "no_background_downloader"
        if self._state.lora_disk_exhausted:
            return "disk_exhausted"
        if self._state.lora_download_backoff.pops_suppressed(self._clock()):
            return "download_backoff"
        if self._model_availability is not None and self._model_availability.background_download_active:
            return "background_download_active"
        if idle_fill:
            return "idle_fill"
        if queue_cap:
            return "queue_cap"
        return "offered"

    def _log_lora_advertising(self, bridge_data: reGenBridgeData, *, pop_allow_lora: bool, idle_fill: bool) -> None:
        """Emit one edge-triggered debug line for the outgoing pop's effective LoRA advertising.

        Coalesced against the last line actually logged so an unchanged verdict is never repeated pop after
        pop; it fires only when the effective ``allow_lora`` or the reason it is withheld changes.
        """
        cause = self._lora_advertise_cause(bridge_data, idle_fill=idle_fill, queue_cap=self._lora_queue_cap_reached())
        current = (pop_allow_lora, cause)
        if current == self._last_logged_lora_advertise:
            return
        self._last_logged_lora_advertise = current
        if pop_allow_lora:
            logger.debug("Pop advertising LoRA support (allow_lora=True).")
        else:
            logger.debug(f"Pop withholding LoRA support (allow_lora=False); cause: {cause}.")

    def _lora_queue_cap_reached(self) -> bool:
        """Whether the local queue already holds the most concurrently-queued LoRA jobs we allow.

        Each LoRA job blocks its slot on an ad-hoc download before it can sample, so letting LoRA jobs
        fill every queue slot leaves no non-LoRA job for the scheduler to slip past a blocked LoRA head
        (unless all of the candidate's LoRAs are already cached). The process-count reserve keeps at least
        one slot's worth of room for a skippable non-LoRA job on small pools, while the absolute ceiling
        prevents a wide pool from accumulating an unbounded serialized-download backlog. At least one LoRA
        job remains allowed so single-process workers still serve them.
        """
        cap = min(_MAX_CONCURRENT_LORA_JOBS, max(1, self._max_inference_processes - 1))
        queued_lora_jobs = sum(
            1
            for job in self._job_tracker.jobs_pending_inference
            if job.payload.loras is not None and len(job.payload.loras) > 0
        )
        return queued_lora_jobs >= cap

    def _is_hungry(self, bridge_data: reGenBridgeData) -> bool:
        """Whether the worker should pop again immediately instead of waiting the poll interval.

        True only when work is actively flowing (the last pop returned a job), the local queue
        has room (`_is_queue_full` is False), an inference process is free to take a job, and we
        are not in post-error backoff. In that state the fixed ~1s poll cadence would leave a
        freed GPU slot starved while a job is readily available; popping back-to-back fills the
        buffer so the slot refills without delay. When the queue is full, no process is free, the
        source has no work, or we are backing off, this is False and the loop reverts to polite
        interval polling; so this never increases pressure on the API beyond filling the buffer.
        """
        if self._state.last_pop_no_jobs_available:
            return False
        if self._pop_throttler.is_in_error_backoff:
            return False
        if self._is_queue_full(bridge_data):
            return False
        if self.post_inference_gates():
            return False
        if self._per_card_intake:
            gates = self._card_intake_gates(extra_allowance=0, megapixelstep_wait=False)
            return any(gate is None for gate in gates.values())
        return self._process_map.get_first_available_inference_process() is not None

    def _process_api_messages(self, job_pop_response: object) -> None:
        """Extract and store any worker messages from the pop response."""
        try:
            if not (
                hasattr(job_pop_response, "messages")
                and job_pop_response.messages is not None  # type: ignore[union-attr]
                and len(job_pop_response.messages) > 0  # type: ignore[union-attr]
            ):
                return

            for message in job_pop_response.messages:  # type: ignore[union-attr]
                raw_message = APIWorkerMessage.from_raw_dict(message)
                if raw_message.message_id not in self._api_messages_received:
                    self._api_messages_received[raw_message.message_id] = raw_message
                    logger.debug(
                        f"Message {raw_message.message_id} from {raw_message.message_origin} "
                        f"(expires {raw_message.message_expiry}): {raw_message.message_text}",
                    )
        except Exception as e:
            logger.error(f"Failed to process API messages: {e}")

    def _handle_pop_error_response(
        self,
        response: RequestErrorResponse,
        *,
        pop_claim: WholeCardPopClaim | None = None,
    ) -> None:
        """Log and categorize an error response from the pop API, backing off the pop cadence for real errors.

        A worker in maintenance is refused every pop with ``WorkerMaintenance`` as the return code. That is a
        hold the operator chose or the horde imposed, never an API error, and the horde still hands the owner's
        own jobs to this worker's pops. Backing off would only make the worker the slowest one to reach them,
        so a maintenance reply keeps the normal cadence, as it does in the text and alchemy flows.

        ``pop_claim`` is the whole-card claim the refused offer was made under, if any. A maintenance reply
        is reported to it as an empty pop. Under maintenance that reply is the only answer a pop with no work
        receives, so a claim that ignored it could end only at its maximum hold.
        """
        message_lower = response.message.lower()
        is_maintenance = response.rc == RC.WorkerMaintenance or "maintenance mode" in message_lower

        if is_maintenance:
            if not self._state.last_pop_maintenance_mode:
                forced_by_server = _is_server_forced_maintenance(message_lower)
                logger.warning(f"Failed to pop job (Maintenance Mode): {response}")
                if forced_by_server:
                    MaintenanceModeMessenger.print_maintenance_mode_messages()
                else:
                    # The advice above is for a worker the horde paused for dropped jobs. It would send an
                    # owner who set maintenance on purpose looking for a fault that is not there.
                    logger.info(
                        "This worker is in maintenance on the horde. Only requests from its owner reach it until "
                        "maintenance is lifted. If you did not set maintenance, clear it on the horde's worker page.",
                    )
                self._state.last_pop_maintenance_mode = True
                self._state.server_maintenance_cleared_by_job_pop = False
                self._state.server_maintenance_latched_at = self._clock()
                self._state.server_maintenance_pop_rejections = 0
                self._state.server_maintenance_forced_by_server = forced_by_server
                if self._run_metrics is not None:
                    self._run_metrics.record_event(
                        WorkerEventKind.MAINTENANCE_ON,
                        workload=WorkloadKind.IMAGE_GENERATION,
                        detail=response.message,
                    )
            else:
                logger.trace(f"Image pop refused while in maintenance: {response.message!r}")
            # Counted on every rejection, not only on the edge: the log line above fires once per episode, so
            # this counter is the worker's only measure of how much work the maintenance is costing it.
            self._state.server_maintenance_pop_rejections += 1
            # The throttler is not told either way. A maintenance reply says nothing about whether an earlier
            # real error has cleared, so a backoff that error opened is neither extended nor ended here.
            self._state.last_pop_no_jobs_available = True
            self._note_whole_card_pop_outcome(pop_claim, served=False)
            return

        if "we cannot accept workers serving" in message_lower:
            logger.warning(f"Failed to pop job (Unrecognized Model): {response}")
            logger.error(
                "Your worker is configured to use a model that is not accepted by the API. "
                "Please check your models_to_load and make sure they are all valid.",
            )
        elif "wrong credentials" in message_lower:
            logger.warning(f"Failed to pop job (Wrong Credentials): {response}")
            logger.error("Did you forget to set your worker name (`dreamer_name` in bridgeData.yaml)?")
            logger.error(
                "Horde Worker names must be unique horde-wide. If you haven't used this name before, "
                "try changing your worker name.",
            )
        else:
            logger.error(f"Failed to pop job (API Error): {response}")

        self._pop_throttler.on_pop_error()
        self._state.last_pop_no_jobs_available = True

    @staticmethod
    def _apply_sdk_workarounds(
        job_pop_response: ImageGenerateJobPopResponse,
    ) -> ImageGenerateJobPopResponse:
        """Fix up payload fields that the SDK does not handle correctly yet.

        TODO: move to horde_sdk once the SDK is updated.
        """
        needs_rebuild = False
        new_response_dict = None

        if job_pop_response.payload.seed is None:
            logger.warning(f"Job {job_pop_response.id_} has no seed!")
            new_response_dict = job_pop_response.model_dump(by_alias=True)
            new_response_dict["payload"]["seed"] = random.randint(0, (2**32) - 1)
            needs_rebuild = True

        if job_pop_response.payload.denoising_strength is not None and job_pop_response.source_image is None:
            if new_response_dict is None:
                new_response_dict = job_pop_response.model_dump(by_alias=True)
            new_response_dict["payload"]["denoising_strength"] = None
            needs_rebuild = True

        if needs_rebuild and new_response_dict is not None:
            job_pop_response = ImageGenerateJobPopResponse(**new_response_dict)

        return job_pop_response

    async def _reject_malformed_pop(self, job_pop_response: ImageGenerateJobPopResponse) -> bool:
        """Hand a pop back to the horde when it carries no usable model identity; return whether it was rejected.

        A pop whose model name is absent or blank names nothing this worker (or any worker) can load. Accepted,
        it would be preloaded as a literal empty identity, fault the slot it is dispatched to, and then be
        counted against that empty string as if it were a model, poisoning the per-model incident and quarantine
        state with an identity no job can ever satisfy. The job is therefore faulted terminally at the boundary
        so the horde reissues it immediately, and the fault is attributed to the malformed pop rather than to a
        model, keeping it out of the per-model breakers and the worker-wide fault-rate breaker alike: the
        rejection consumes no slot, so a stream of them is answered by slowing the pop cadence (the error
        backoff below), never by pausing the cards.
        """
        model = job_pop_response.model
        if model is not None and model.strip():
            return False

        await self._job_tracker.record_popped_job(job_pop_response)
        self._job_tracker.handle_job_fault_now(
            job_pop_response,
            retryable=False,
            fault_reason="malformed pop: no model name",
            fault_origin=JobFaultOrigin.MALFORMED_POP,
        )
        # A malformed pop is an API answer the worker cannot use, the same class as an error response: back
        # off the pop cadence so a sustained stream of them self-limits, and so the horde is not hammered
        # with pop/fault round-trips. The next well-formed pop resets the cadence.
        self._pop_throttler.on_pop_error()
        logger.error(
            f"Popped job {job_pop_response.id_} does not include a model name (got {model!r}). "
            "Returning it to the horde for reissue without queueing it. The pop response is malformed. "
            "This does not count as a model failure.",
        )
        return True

    async def _enqueue_popped_job(
        self,
        job_pop_response: ImageGenerateJobPopResponse,
    ) -> None:
        """Add a successfully popped job to the pending inference queue."""
        await self._job_tracker.record_popped_job(job_pop_response)
        # Kick off the pending-queue LoRA/TI prefetch for this job (no-op when it carries none, or when the
        # worker runs without a background download process). Never blocks the pop path on network IO.
        self._on_job_popped(job_pop_response)
        # Remember the horde-supplied deadline so post-inference backpressure can be sized to it; the
        # field stays at its last known value (or None) when a pop omits the ttl.
        if job_pop_response.ttl is not None:
            self._state.recent_job_ttl = float(job_pop_response.ttl)
        jobs = []
        for job in self._job_tracker.jobs_pending_inference:
            if job.id_ is not None:
                jobs.append(f"<{str(job.id_)[:8]}: {job.model}>")
            else:
                jobs.append(f"<{job.model}>")
        # Log contract: analysis/log_signatures.py (job_queue).
        logger.info(f"Job queue: {', '.join(jobs)}")

    # endregion

    @logger.catch(reraise=True)
    async def api_job_pop(self, *, urgent: bool = False) -> None:
        """Pop a job from the API if the queue is not full and preconditions are met.

        The pop time (``WorkerState.last_job_pop_time``) is stamped only when a request is sent to the horde,
        after every gate. An attempt that ends at a gate leaves it unchanged, so the inter-pop frequency gate
        measures from the last sent request and gated attempts do not count as a recent pop.

        Args:
            urgent: When True, skip the inter-pop frequency gate so the local queue can be
                refilled back-to-back while a GPU slot is starved. The caller is responsible for
                only setting this when the worker is genuinely hungry (see :meth:`_is_hungry`);
                all other preconditions (queue-full, free process, megapixelstep wait, error
                backoff) are still enforced below.
        """
        # Before any gate, so a paced model's interval runs from the cycle its last job finished even while the
        # gates below end the cycles that follow.
        self._note_paced_model_work()
        if self._state.workload_intake_paused:
            # Every workload flow shares this boundary (shutdown, operator/self pause, download-only hold, and
            # terminal-recovery park). Keep it centralized on WorkerState so a new flow cannot accidentally
            # accept work under a worker-wide hold.
            self._state.last_pop_no_jobs_available = False
            self._note_pop_gate(PopGate.INTAKE_PAUSED)
            return

        with self._state.track_capacity_pop():
            await self._pop_after_intake_gate(urgent=urgent)

    async def _pop_after_intake_gate(self, *, urgent: bool) -> None:
        if self._state.ram_pressure_pop_hold:
            # Soft, pre-floor RAM hold: system RAM is approaching its danger floor (or an over-ceiling process
            # is being drained). Do not start a new job's ttl clock on work the degraded worker cannot promptly
            # serve, or it ages past its ttl in-queue and the horde aborts it as too slow. In-flight work is
            # unaffected; the hold clears as soon as RAM recovers and no process is draining.
            self._state.last_pop_no_jobs_available = False
            self._state.last_pop_skipped_reasons["ram_pressure"] = (
                self._state.last_pop_skipped_reasons.get("ram_pressure", 0) + 1
            )
            self._note_pop_gate(PopGate.RAM_PRESSURE)
            return

        self._state.last_pop_skipped_reasons.pop("ram_pressure", None)

        if self._state.gpu_torch_incompatible:
            # The installed PyTorch does not carry kernels for this GPU: every job would fail at the first kernel
            # launch, so never pop. Sticky for the session (a build/hardware mismatch); fixed by reinstalling.
            self._state.last_pop_no_jobs_available = False
            self._note_pop_gate(PopGate.TORCH_UNUSABLE)
            return

        if self._state.accelerator_unusable:
            # The device refuses work, so every job would fault at its first move to it and the horde would
            # count each as a drop. Sticky for the session, since the repair is on the host.
            self._state.last_pop_no_jobs_available = False
            self._note_pop_gate(PopGate.ACCELERATOR_FAULT)
            return

        if self._state.torch_build_cpu_only:
            # CPU-only torch build: image generation is impractically slow and is disabled, so this (image)
            # popper never pops. Alchemy runs on its own loop and is unaffected. This is the runtime
            # equivalent of a 'cpu' install sentinel; sticky for the session (a build fact).
            self._state.last_pop_no_jobs_available = False
            self._note_pop_gate(PopGate.TORCH_UNUSABLE)
            return

        cur_time = self._clock()
        bridge_data = self._runtime_config.bridge_data
        if WorkloadKind.IMAGE_GENERATION not in enabled_workloads(bridge_data):
            # Image generation is not served, whether the operator deselected it or the install is CPU-only.
            # The role coercion has already emptied the image model list, so without this gate every cycle
            # would report a configuration error for a configuration that is exactly what was asked for,
            # and the gate it would land on instead reads to recovery as an intake that has stopped.
            self._state.last_pop_no_jobs_available = False
            self._note_pop_gate(PopGate.IMAGE_GENERATION_NOT_SERVED)
            await asyncio.sleep(3)
            return

        # Idle fill yields to a whole-card pop claim. The fill slice holds small models only and the claim narrows
        # the offer to the claimed model, so applying both empties the offer and the claimed model's own work is
        # not asked for during the whole hold. While a claim holds, the fill adds no slice, no urgency and no rung.
        pop_claim = self._whole_card_pop_claim()
        idle_fill_wanted = self._state.wants_idle_fill_candidate and pop_claim is None
        if idle_fill_wanted:
            urgent = True

        if self._handle_consecutive_failures(bridge_data, cur_time):
            self._note_pop_gate(PopGate.CONSECUTIVE_FAILURE_PAUSE)
            return

        # A card whose processes are all busy takes one job past its budget shortly before a running job
        # finishes (see _standby_job_due). On a worker with summed gates the rule applies to the whole worker as
        # one card.
        per_card_intake = self._per_card_intake
        card_loads: dict[int, CardIntakeLoad] = {}
        standby_cards: frozenset[int] = frozenset()
        standby_due = False
        eligible_sets = None
        self._pop_throttler.set_intake_scope(per_card=per_card_intake)
        if per_card_intake:
            if not self._per_card_intake_logged:
                self._per_card_intake_logged = True
                logger.info(
                    "Intake is counted per card. Each card's queue_size and megapixelstep budget count only the "
                    "jobs charged to that card, so one card's queue does not hold the pops for another card.",
                )
            intake = self._card_intake()
            eligible_sets = intake.eligible
            card_loads = intake.loads
            standby_cards = intake.due
            standby_allowance = intake.allowance
            self._standby_prioritized.intersection_update(standby_cards)
        else:
            tracker = self._job_tracker
            standby_due = self._standby_job_due(
                None,
                waiting_jobs=len(tracker.jobs_pending_inference) - len(tracker.jobs_in_progress),
            )
            standby_allowance = int(standby_due)

        # Admit one extra job past the configured depth when an idle-fill is wanted: that job is expected to
        # leave the queue immediately for the idle sibling, so bounding the relaxation to a single slot keeps
        # intake from running away if it cannot be placed this cycle.
        if self._is_queue_full(
            bridge_data,
            extra_allowance=(1 if idle_fill_wanted else 0) + standby_allowance,
        ):
            self._note_pop_gate(PopGate.QUEUE_FULL)
            return

        # On cards with different profiles the work charged to each card is counted against that card's
        # budgets, so jobs that only one card can run do not hold the pops for another card. The summed
        # queue cap above still applies. Below it, the cycle ends at a per-card gate only when that gate or
        # an earlier one holds every card.
        idle_fill_allowance = 1 if idle_fill_wanted else 0
        card_gates: dict[int, PopGate | None] = {}
        if per_card_intake:
            card_gates = self._card_intake_gates(
                extra_allowance=idle_fill_allowance,
                megapixelstep_wait=False,
                loads=card_loads,
                standby_cards=standby_cards,
            )

        # Post-inference backpressure: if the safety stage is backed up enough that a job admitted now
        # would likely age past its ttl waiting for it, stop popping until the backlog drains. Without
        # this the worker keeps accepting work a slow (often CPU) safety stage cannot clear, the backlog
        # grows unbounded, and the horde aborts the aged jobs as too slow and forces maintenance.
        if self.update_post_inference_backpressure():
            self._state.last_pop_no_jobs_available = False
            # The hold can come from either post-inference stage; attribute the skipped reason (and any
            # prose) to the latch actually engaged, or an alert reader chases the wrong stage.
            backlog_gate = PopGate.SAFETY_BACKLOG if self._safety_backpressure_engaged else PopGate.SUBMIT_BACKLOG
            backlog_reason = str(backlog_gate)
            self._state.last_pop_skipped_reasons[backlog_reason] = (
                self._state.last_pop_skipped_reasons.get(backlog_reason, 0) + 1
            )
            self._note_pop_gate(backlog_gate)
            # Surface safety backpressure in prose, throttled so the sub-second pop loop never spams it: a
            # bundle should show pops were stopped *because the safety stage is backed up*, not merely that
            # pops stopped. Names the depth, the self-tuned cap, and the oldest waiting safety job so a
            # slow downstream stage (typically CPU safety) is unmistakable. The submit latch logs its own
            # engage/release lines, so only the safety latch needs this periodic reminder.
            now = self._clock()
            if (
                self._safety_backpressure_engaged
                and (now - self._safety_backlog_log_time) >= self._SAFETY_BACKLOG_LOG_INTERVAL_SECONDS
            ):
                self._safety_backlog_log_time = now
                backlog = self._job_tracker.safety_backlog_depth
                safety_ages = self._job_tracker.stage_age_summary()
                oldest = max(
                    safety_ages.get(JobStage.PENDING_SAFETY_CHECK, (0, 0.0))[1],
                    safety_ages.get(JobStage.SAFETY_CHECKING, (0, 0.0))[1],
                )
                logger.warning(
                    f"Withholding job pops: post-inference safety backlog {backlog} with engage cap "
                    f"{self._max_safe_safety_backlog()} (oldest waiting safety job {oldest:.0f}s). The safety "
                    f"stage is slower than inference; if this persists, {self._safety_backlog_advice()}.",
                )
            return

        # Warm-up rule: until the first job of the session has completed, don't queue
        # ahead (if we're doomed to fail with 1 job, we're doomed to fail with 2).
        if len(self._job_tracker.jobs_pending_inference) != 0 and self._job_tracker.total_num_completed_jobs == 0:
            self._note_pop_gate(PopGate.WARMUP_FIRST_JOB)
            return

        if not self._safety_pool_admits_intake():
            self._note_pop_gate(PopGate.NO_SAFETY_PROCESS)
            return

        if per_card_intake:
            if all(gate is not None for gate in card_gates.values()):
                self._note_pop_gate(PopGate.NO_INFERENCE_PROCESS)
                return
        elif not standby_due and self._process_map.get_first_available_inference_process() is None:
            self._note_pop_gate(PopGate.NO_INFERENCE_PROCESS)
            return

        advertised = self._advertised_capabilities()
        if not (advertised.models if advertised is not None else bridge_data.image_models_to_load):
            logger.error("No models are configured to be loaded, please check your config (models_to_load).")
            self._note_pop_gate(PopGate.NO_MODELS_CONFIGURED)
            await asyncio.sleep(3)
            return

        # The megapixelstep governor holds pops so large in-flight jobs can drain; an idle-fill job is small
        # by construction and fills a GPU the blocked head has left idle, so it must not be held behind the
        # very backlog it is meant to relieve.
        open_cards: set[int] | None = None
        if per_card_intake:
            card_gates = self._card_intake_gates(
                extra_allowance=idle_fill_allowance,
                megapixelstep_wait=not idle_fill_wanted,
                loads=card_loads,
                standby_cards=standby_cards,
            )
            open_cards = {card for card, gate in card_gates.items() if gate is None}
            if not open_cards:
                self._note_pop_gate(PopGate.MEGAPIXELSTEP_WAIT)
                return
        elif (
            not idle_fill_wanted
            and not standby_due
            and self._pop_throttler.should_wait_for_megapixelsteps(
                bridge_data,
            )
        ):
            self._note_pop_gate(PopGate.MEGAPIXELSTEP_WAIT)
            return

        if not urgent and self._pop_throttler.is_pop_too_soon(self._state.last_job_pop_time):
            self._note_pop_gate(PopGate.POP_FREQUENCY_GATE)
            return

        # Equivalent cards form one safe union. Heterogeneous cards cannot: the wire shape would combine
        # models/features/limits contributed by different cards into jobs no card necessarily serves.
        target_card: int | None = None
        advertised_card_runtimes = self._card_runtimes

        # Adaptive targeting: when the local queue is lopsided away from one card (most held work is servable
        # only by other cards), scope THIS pop to the under-fed card's capabilities. When no card is under-fed,
        # heterogeneous plans still rotate card-scoped offers; only equivalent profiles are safe to union.
        if advertised is not None:
            target_card = self._targeted_under_fed_card(bridge_data, eligible_sets, open_cards)
            target_reason = "queue imbalance"
            fresh = standby_cards - self._standby_prioritized
            if target_card is None and fresh:
                target_card = self._next_card_scoped_pop(set(fresh))
                target_reason = "a standby job"
            if target_card is None and requires_card_scoped_pops(self._card_runtimes):
                target_card = self._next_card_scoped_pop(open_cards)
                target_reason = "heterogeneous offer rotation"
            if target_card is not None:
                advertised_card_runtimes = {target_card: self._card_runtimes[target_card]}
                # A popped job is not pinned to the card whose offer fetched it and carries no NSFW marker, so
                # a card-scoped offer must still include the fleet-wide nsfw policy or an NSFW job could route
                # to a card configured SFW.
                advertised = dataclasses.replace(
                    advertised_capabilities(advertised_card_runtimes),
                    nsfw=advertised.nsfw,
                )
                logger.debug(
                    f"Card-scoped pop: selecting card {target_card} due to {target_reason}. The request includes "
                    "only combinations supported by that card.",
                )
                if target_card in standby_cards:
                    self._standby_prioritized.add(target_card)

        models = _select_models_for_pop(
            bridge_data,
            self._process_map,
            self._job_tracker,
            self._max_inference_processes,
            last_pop_had_no_jobs=self._state.last_pop_no_jobs_available,
            model_availability=self._model_availability,
            configured_models=set(advertised.models) if advertised is not None else None,
            card_runtimes=advertised_card_runtimes,
            multi_gpu_host=self._multi_gpu_advertise,
            model_metadata=self._model_metadata,
            admission_baseline_provider=self._admission_baseline_provider,
            serviceability_logged=self._serviceability_exclusion_logged,
            whole_card_seat_provider=self._whole_card_seat_provider,
            fixed_reserved_vram_provider=self._fixed_reserved_vram_provider,
        )
        if models is None:
            self._note_pop_gate(PopGate.NO_ELIGIBLE_MODELS)
            return

        # Stop advertising a model the lifecycle manager has taken out of rotation, so the horde stops sending
        # its jobs for the worker to fault. Floored so the offer never empties.
        models = self._apply_quarantine_model_exclusion(models)

        # Tame pathological mixed very-large-model queues: withhold a switched-to or just-drained large model
        # from this offer so the worker is not whipsawed into repeated whole-card teardowns and multi-GB
        # reloads. A no-op unless the operator configures a switch interval or re-entry cooldown.
        models = self._apply_large_model_pop_limits(models, bridge_data)
        if len(models) == 0:
            self._note_pop_gate(PopGate.LARGE_MODEL_LIMITS)
            return

        # Stop promising what the card cannot host: while every governed card is under VRAM pressure, the
        # whole-card models come off the offer. Floored so the offer never empties and skipped while the worker
        # is idle, since a whale-only worker that advertised nothing could never recover.
        models = self._apply_vram_pressure_model_narrowing(models)

        # Fixed-pool advertising lane: when the pool holds seats, route this pop through the fixed lane (the
        # seated models, so the horde returns work the card runs without a swap) or the free lane (the rest,
        # so cold demand still reaches the worker), interleaved by a weighted round-robin. A fixed-lane offer
        # is already the narrowing, so it must NOT then pass through the residency-bias floor (which could cut
        # a not-yet-resident seat from its own lane); the free lane and every pool-disabled pop keep the bias.
        pool_lane = self._apply_pool_lane(models, bridge_data, idle_fill_wanted=idle_fill_wanted)
        if pool_lane is not None:
            models = set(pool_lane.advertised)

        # Residency-biased advertising: while the worker is paying model swaps (a queued head needs a
        # non-resident model), narrow the offer toward the resident+staged set so the horde returns work the
        # card can run without a swap. Duty-cycled so the full set is periodically re-advertised, and skipped
        # entirely on an idle-fill pop, whose job is to grab the quickest available work regardless of model.
        on_fixed_lane = pool_lane is not None and pool_lane.lane is PopLane.FIXED
        self._residency_bias_pop_narrowed = False
        if not idle_fill_wanted and not on_fixed_lane:
            models = self._apply_residency_advertising_bias(models)

        pop_nsfw = advertised.nsfw if advertised is not None else bridge_data.nsfw
        pop_threads = advertised.threads if advertised is not None else self._max_concurrent_inference_processes
        pop_max_power = advertised.max_power if advertised is not None else bridge_data.max_power
        # A model whose smallest job fits the card but whose max_power job does not is still offered, on a pop
        # of its own with max_power lowered to the largest size that fits, so the horde never returns a job the
        # card cannot host while the other models keep the configured size (max_pixels is one figure for every
        # model in a pop, so a shared pop would cap them all).
        models, pop_max_power = self._shape_offer_for_serviceability(
            models,
            pop_max_power,
            advertised_card_runtimes,
            idle_fill_wanted=idle_fill_wanted,
            pinned_model=pop_claim.model if pop_claim is not None else None,
        )
        pop_max_batch = advertised.max_batch if advertised is not None else bridge_data.max_batch
        pop_allow_img2img = advertised.allow_img2img if advertised is not None else bridge_data.allow_img2img
        pop_allow_painting = advertised.allow_inpainting if advertised is not None else bridge_data.allow_inpainting
        pop_allow_post_processing = (
            advertised.allow_post_processing if advertised is not None else bridge_data.allow_post_processing
        )
        # The first condition that forces the offer off, in the order applied below; None while offered.
        post_processing_withheld_reason: str | None = None
        if not pop_allow_post_processing:
            post_processing_withheld_reason = (
                POST_PROCESSING_OFFER_REASON_CONFIG_OFF
                if not bridge_data.allow_post_processing
                else POST_PROCESSING_OFFER_REASON_CARD_OFF
            )
        else:
            post_processing_withheld_reason = self._post_processing_offer_withheld_reason()
            if post_processing_withheld_reason is not None:
                pop_allow_post_processing = False
        pop_allow_controlnet = advertised.allow_controlnet if advertised is not None else bridge_data.allow_controlnet
        pop_allow_sdxl_controlnet = (
            advertised.allow_sdxl_controlnet if advertised is not None else bridge_data.allow_sdxl_controlnet
        )
        # Union LoRA: any card opting in, still subject to the worker-wide LoRA disk guard.
        pop_allow_lora = (
            (advertised.allow_lora and self._lora_disk_permits)
            if advertised is not None
            else self._effective_allow_lora(bridge_data)
        )
        # Stop advertising LoRA support once the queue is already carrying its allowed share of LoRA jobs.
        # A LoRA job stays pending until its files finish prefetching, so capping the LoRA queue share keeps
        # non-LoRA work poppable while those jobs wait and the GPU is never starved by an all-LoRA queue.
        if pop_allow_lora and self._lora_queue_cap_reached():
            pop_allow_lora = False

        if idle_fill_wanted:
            # Idle-fill ladder: offer a no-LoRA, smallest-fastest-first slice of the models (small sd15 ->
            # large sd15 -> small sd15 and sdxl -> large sd15 and sdxl) so a card idled behind a download is
            # fed the quickest work the horde currently has, widening only when it has nothing lighter.
            models, pop_max_power = self._apply_idle_fill_ladder(models, pop_max_power, bridge_data)
            pop_allow_lora = False
        else:
            self._last_logged_idle_fill_offer = None

        # Whole-card pop claim: while a residency holds the card, ask for its model and nothing else, so the
        # horde stops sending work whose arrival would evict the weights the residency exists to keep resident.
        # Applied last. Idle fill is already off under a claim, since a card held by a residency is not free to
        # be filled with whatever is quickest, and a residency with no work of its own releases on its own
        # evidence instead.
        if pop_claim is not None:
            models = self._apply_whole_card_pop_claim(models, pop_claim)
            if len(models) == 0:
                self._note_pop_gate(PopGate.WHOLE_CARD_POP_CLAIM)
                return

        # Backstop floor over every narrowing stage above: an empty offer must never be sent. To the server
        # an empty models list is not "no preference"; it matches unconstrained requests and leaves the
        # match with no declared list to record a model from, so the job can come back with a blank model
        # name that this worker would then reject and fault. Skip the pop instead; whichever stage emptied
        # the offer has its own release beneath it.
        if len(models) == 0:
            if self._state.last_pop_gate != str(PopGate.EMPTY_OFFER):
                logger.warning(
                    "Every advertisable model was narrowed out of this pop's offer; skipping the pop rather "
                    "than sending an empty model list.",
                )
            self._note_pop_gate(PopGate.EMPTY_OFFER)
            return

        # The effective allow_lora is now settled for this pop; surface it (and, when withheld, why) so a
        # LoRA-download-backoff incident is verifiable from the logs. Edge-triggered, so steady state is quiet.
        self._log_lora_advertising(bridge_data, pop_allow_lora=pop_allow_lora, idle_fill=idle_fill_wanted)

        # First-class feature readiness: withhold a gated feature (ControlNet, SDXL-ControlNet,
        # post-processing) until its models/annotators are actually on disk, so the worker never
        # advertises a capability whose aux downloads are still in flight (a job for it would only fault).
        # While availability is unknown (no download process / no report yet) this is a no-op, preserving
        # the behaviour of workers that pre-download everything.
        if self._model_availability is not None:
            readiness = build_feature_readiness(
                {
                    GatedFeature.CONTROLNET: FeatureInputs(
                        enabled=pop_allow_controlnet,
                        present=self._model_availability.controlnet_present,
                        failed=self._model_availability.controlnet_failed,
                        failed_detail=CONTROLNET_ANNOTATOR_FAILED_DETAIL,
                    ),
                    GatedFeature.SDXL_CONTROLNET: FeatureInputs(
                        enabled=pop_allow_sdxl_controlnet,
                        present=self._model_availability.sdxl_controlnet_present,
                        failed=self._model_availability.controlnet_failed,
                        failed_detail=CONTROLNET_ANNOTATOR_FAILED_DETAIL,
                    ),
                    GatedFeature.POST_PROCESSING: FeatureInputs(
                        enabled=pop_allow_post_processing,
                        present=self._model_availability.post_processing_present,
                    ),
                },
            )
            pop_allow_controlnet = is_offered(readiness, GatedFeature.CONTROLNET)
            pop_allow_sdxl_controlnet = is_offered(readiness, GatedFeature.SDXL_CONTROLNET)
            pop_allow_post_processing = is_offered(readiness, GatedFeature.POST_PROCESSING)
            if not pop_allow_post_processing and post_processing_withheld_reason is None:
                post_processing_withheld_reason = POST_PROCESSING_OFFER_REASON_MODELS_NOT_ON_DISK

        if pop_allow_post_processing and self._should_withhold_post_processing_offer(bridge_data):
            pop_allow_post_processing = False
            post_processing_withheld_reason = (
                f"{_POST_PROCESSING_OFFER_COMMITMENT_LIMIT}{POST_PROCESSING_OFFER_REASON_JOBS_IN_HAND_SUFFIX}"
            )

        # Extended controlnet is a dynamic, per-pop opt-in: the operator flag AND live annotator readiness
        # AND proof that the connected server understands the field. It is additionally clamped to the
        # classic offer, since a worker offering extended must always also serve the classic set (extended
        # implies legacy). Every conjunct fails closed, so a fresh install (or one talking to a server that
        # predates the feature) advertises extended only once every gate is satisfied, no restart required.
        pop_allow_extended_controlnet = (
            bridge_data.extended_controlnet is True
            and pop_allow_controlnet
            and (advertised is None or advertised.allow_extended_controlnet)
            and self._extended_controlnet_ready_provider()
            and server_supports_extended_controlnet()
        )

        self._note_post_processing_offer(withheld_reason=post_processing_withheld_reason)

        # Past every gate: the offer is settled and the request is about to go out, so nothing is holding
        # pops back. Cleared before the request rather than after it, so a request that never returns leaves
        # no gate named; that pairing (no gate, no completed attempt) is what distinguishes a wedged request
        # from a held one.
        self._note_pop_gate(None)

        # The exact offer that goes out, so a later capture can tell an empty model name this worker advertised
        # apart from one the horde answered with. Without it the two are indistinguishable after the fact.
        # Edge-triggered on the offered set, since it is otherwise identical on nearly every pop.
        advertised_models_digest = hashlib.sha256("\n".join(sorted(models)).encode("utf-8")).hexdigest()
        if advertised_models_digest != self._last_logged_advertised_models_digest:
            logger.debug(f"Advertising models in pop request: {_describe_advertised_models(models)}")
            self._last_logged_advertised_models_digest = advertised_models_digest

        try:
            job_pop_request = ImageGenerateJobPopRequest(
                apikey=bridge_data.api_key,
                name=bridge_data.dreamer_worker_name,
                bridge_agent=f"AI Horde Worker reGen:{runtime_version()}:https://github.com/Haidra-Org/horde-worker-reGen",
                models=list(models),
                blacklist=bridge_data.blacklist,
                nsfw=pop_nsfw,
                threads=pop_threads,
                max_pixels=pop_max_power * 8 * 64 * 64,
                require_upfront_kudos=bridge_data.require_upfront_kudos,
                allow_img2img=pop_allow_img2img,
                allow_painting=pop_allow_painting,
                allow_unsafe_ipaddr=bridge_data.allow_unsafe_ip,
                allow_post_processing=pop_allow_post_processing,
                allow_controlnet=pop_allow_controlnet,
                allow_extended_controlnet=pop_allow_extended_controlnet,
                allow_sdxl_controlnet=pop_allow_sdxl_controlnet,
                extra_slow_worker=bridge_data.extra_slow_worker,
                limit_max_steps=bridge_data.limit_max_steps,
                allow_lora=pop_allow_lora,
                amount=pop_max_batch,
                sampler_execution_contract_version=_SUPPORTED_SAMPLER_EXECUTION_CONTRACT_VERSION,
            )
            if advertised is not None:
                job_pop_request = apply_image_worker_feature_flags_to_pop_request(
                    job_pop_request,
                    advertised.image_worker_features,
                )
            # Live readiness, storage pressure, server support and idle-fill policy may only narrow the static
            # canonical projection. Keeping these overrides at the final boundary makes that ordering explicit.
            job_pop_request = job_pop_request.model_copy(
                update={
                    "allow_img2img": pop_allow_img2img,
                    "allow_painting": pop_allow_painting,
                    "allow_post_processing": pop_allow_post_processing,
                    "allow_controlnet": pop_allow_controlnet,
                    "allow_extended_controlnet": pop_allow_extended_controlnet,
                    "allow_sdxl_controlnet": pop_allow_sdxl_controlnet,
                    "allow_lora": pop_allow_lora,
                },
            )

            # Stamped only here, as the request goes out. The deadlock detector clears its latches while this
            # stamp is recent, and an attempt that ended at a gate above did not reach the horde and did not
            # bring back a job. The pop frequency gate reads the same stamp, so it measures from the last sent
            # request.
            self._state.last_job_pop_time = self._clock()
            if target_card is not None and per_card_intake:
                self._pop_throttler.finish_card_pause(target_card)
            elif not per_card_intake:
                self._pop_throttler.finish_worker_pause()
            if standby_due or target_card in standby_cards:
                self._log_standby_pop(target_card if per_card_intake else None)

            if self._dry_run_skip_api:
                if self._canned_job_source is None:
                    raise RuntimeError("dry_run_skip_api is set but no canned job source is configured")

                job_pop_response = self._canned_job_source.next_pop_response(job_pop_request)
                if job_pop_response.id_ is not None:
                    queue_depth_counter.add(1)
            else:
                with span_job_pop(models=",".join(sorted(models))):
                    logger.debug(f"Sending image pop for card {target_card}.")
                    job_pop_response = await asyncio.wait_for(
                        self._api_sessions.require_horde_client_session().submit_request(
                            job_pop_request,
                            ImageGenerateJobPopResponse,
                        ),
                        timeout=POP_REQUEST_TIMEOUT_SECONDS,
                    )
                self._note_pop_round_trip(self._clock() - self._state.last_job_pop_time)

            self._process_api_messages(job_pop_response)

            if isinstance(job_pop_response, RequestErrorResponse):
                self._state.conclude_image_pop(self._clock())
                self._handle_pop_error_response(job_pop_response, pop_claim=pop_claim)
                return

        except Exception as e:
            # Name the exception type: several failure modes here (a timed-out request among them) carry an
            # empty str(), which would otherwise leave the operator with a bare, undiagnosable line.
            # A failed attempt still concluded, so it counts toward pop liveness: the popper is reaching the
            # network and hearing back, however badly. Only an attempt that never returns leaves this unset.
            self._state.conclude_image_pop(self._clock())
            failure = f"Failed to pop job (Unexpected Error): {type(e).__name__}: {e}"
            if self._pop_throttler.current_pop_frequency == self._pop_throttler._error_pop_frequency:
                logger.error(failure)
            else:
                logger.warning(failure)
            self._pop_throttler.on_pop_error()
            return

        completed_at = self._clock()
        if not self._state.pop_no_jobs_evidence_fresh(completed_at):
            self._pop_throttler.end_no_jobs_interval()
        self._state.conclude_image_pop(
            completed_at,
            empty=job_pop_response.id_ is None,
            card=target_card,
            cards=set(self._card_runtimes or {}),
        )
        self._pop_throttler.on_pop_success()

        info_string = "No job available. "
        if len(self._job_tracker.jobs_pending_inference) > 0:
            info_string += f"Current number of popped jobs: {len(self._job_tracker.jobs_pending_inference)}. "

        skipped_reasons = job_pop_response.skipped.model_dump(exclude_defaults=True)
        if job_pop_response.skipped.model_extra is not None:
            skipped_reasons.update(job_pop_response.skipped.model_extra)

        skipped_reasons = {k: v for k, v in skipped_reasons.items() if v != 0}

        info_string += f"(Skipped reasons: {skipped_reasons})"

        if job_pop_response.id_ is None:
            self._note_whole_card_pop_outcome(pop_claim, served=False)
            self._note_paced_pop_outcome(popped_model=None)
            if self._residency_bias_pop_narrowed:
                # A narrowed offer the horde had nothing for: the next pop opens the offer again.
                self._residency_bias_last_narrowed_pop_empty = True
            # A reduced-size pop asks for a different job range than the regular lane, so its skips are kept
            # apart: the operator reads why the constrained models find nothing without that answer
            # overwriting, or being overwritten by, the full-size lane's answer.
            if self._last_pop_reduced_max_power is not None:
                self._state.last_reduced_pop_skipped_reasons = skipped_reasons
                self._state.last_reduced_pop_max_power = self._last_pop_reduced_max_power
            else:
                self._state.last_pop_skipped_reasons = skipped_reasons
            if idle_fill_wanted:
                # The horde had nothing at this rung; climb one so the next fill tick offers the
                # next-heaviest quick-start work. Clamped; the shaping helper re-clamps per worker.
                self._state.idle_fill_rung = min(self._state.idle_fill_rung + 1, _MAX_IDLE_FILL_RUNG)
            logger.info(info_string)
            self._pop_throttler.on_no_jobs_available(
                completed_at,
                # Active alchemy work counts as the worker being busy, so an alchemy-only
                # stretch does not accrue "time without jobs".
                queue_empty=(
                    self._state.pop_no_jobs_evidence_fresh(completed_at)
                    and not self._job_tracker.jobs_pending_inference
                    and self._state.alchemy_forms_in_flight == 0
                ),
            )
            self._report_pool_pop_outcome(pool_lane, popped_model=None)
            return

        if target_card is not None and target_card in standby_cards:
            self._standby_requests[target_card] = str(job_pop_response.id_)
        self._note_whole_card_pop_outcome(pop_claim, served=True)
        self._note_paced_pop_outcome(popped_model=job_pop_response.model)
        if self._state.last_pop_maintenance_mode:
            logger.info("Clearing horde maintenance latch: a new job was popped successfully.")
            self._state.server_maintenance_cleared_by_job_pop = True
            # Inside the latch check, which is the only edge: the assignment below runs on every
            # successful pop and would otherwise report maintenance lifting once per job.
            if self._run_metrics is not None:
                self._run_metrics.record_event(
                    WorkerEventKind.MAINTENANCE_OFF,
                    workload=WorkloadKind.IMAGE_GENERATION,
                    detail="a job was popped successfully",
                )
        self._state.last_pop_maintenance_mode = False
        self._state.server_maintenance_latched_at = 0.0
        self._state.server_maintenance_forced_by_server = False
        self._state.server_maintenance_pop_rejections = 0
        self._replaced_due_to_maintenance = False
        self._state.last_pop_no_jobs_available = False
        if self._last_pop_reduced_max_power is not None:
            self._state.last_reduced_pop_skipped_reasons = {}
            self._state.last_reduced_pop_max_power = None
        else:
            self._state.last_pop_skipped_reasons = {}
        if idle_fill_wanted:
            # Fed at this rung; restart the ladder at the smallest, quickest rung for the next idle episode.
            self._state.idle_fill_rung = 0
        self._pop_throttler.end_no_jobs_interval()
        self._report_pool_pop_outcome(pool_lane, popped_model=job_pop_response.model)

        has_loras = job_pop_response.payload.loras is not None and len(job_pop_response.payload.loras) > 0
        has_post_processing = (
            job_pop_response.payload.post_processing is not None
            and len(
                job_pop_response.payload.post_processing,
            )
            > 0
        )
        # Log contract: analysis/log_signatures.py (popped_job).
        logger.opt(colors=True).info(
            "<fg #a200ff>"
            "Popped job {} "
            f"({get_single_job_magnitude(job_pop_response)} eMPS) "
            "(model: {}, "
            f"batch: {job_pop_response.payload.n_iter}, "
            f"loras: {has_loras}, post_processing: {has_post_processing})"
            "</>",
            job_pop_response.id_,
            job_pop_response.model,
        )
        self._state.num_jobs_popped += 1
        if self._run_metrics is not None:
            self._run_metrics.record_event(
                WorkerEventKind.JOB_POPPED,
                workload=WorkloadKind.IMAGE_GENERATION,
                model=job_pop_response.model,
                job_id=str(job_pop_response.id_) if job_pop_response.id_ is not None else None,
                count=job_pop_response.payload.n_iter,
            )

        # Checked before any preparation work: a job with no model identity can never be dispatched, so
        # downloading its source media (and prefetching its auxiliaries) would only spend the worker's time on
        # a job that is about to be handed straight back.
        if job_pop_response.id_ is not None and await self._reject_malformed_pop(job_pop_response):
            return

        job_pop_response = self._apply_sdk_workarounds(job_pop_response)
        try:
            job_pop_response = await asyncio.wait_for(
                self._source_image_downloader.download_source_images(job_pop_response),
                timeout=SOURCE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.error(
                f"Source image download for job {job_pop_response.id_} did not complete within "
                f"{SOURCE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS:.0f} seconds; continuing with whatever media arrived.",
            )
            await self._source_image_downloader.record_download_faults(job_pop_response)

        if job_pop_response.id_ is None:
            logger.error("Job has no id!")
            return

        await self._enqueue_popped_job(job_pop_response)

    async def run(self) -> None:
        """Run the API call loop for popping jobs.

        The loop normally polls at ``_api_call_loop_interval`` (~1s). When the worker is hungry
        (a GPU slot is free, the queue has room, and work is flowing; see :meth:`_is_hungry`),
        it instead pops back-to-back at ``_fast_pop_interval`` to refill the local queue, so a
        process that just finished a job does not sit idle waiting for the next poll tick. It
        reverts to the slow cadence the moment the queue is full or no work is available.
        """
        logger.debug("In JobPopper.run")

        # Seed the pop-liveness clock from here rather than the epoch, so a worker that never completes an
        # attempt measures its silence from when its intake loop started.
        self._state.last_pop_attempt_completed_at = self._clock()

        while True:
            urgent = self._is_hungry(self._runtime_config.bridge_data)
            with logger.catch():
                try:
                    await self.api_job_pop(urgent=urgent)
                except CancelledError as e:
                    self._shutdown_manager.shutdown()
                    logger.debug(f"CancelledError: {e}")

            # Checked outside the catch block so persistent errors cannot prevent shutdown.
            if self._shutdown_manager.is_time_for_shutdown() or self._state.shut_down:
                break

            still_hungry = self._is_hungry(self._runtime_config.bridge_data)
            await asyncio.sleep(self._fast_pop_interval if still_hungry else self._api_call_loop_interval)
