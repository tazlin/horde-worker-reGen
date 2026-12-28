from __future__ import annotations

import asyncio
import asyncio.exceptions
import collections
import contextlib
import dataclasses
import os
import ssl
import sys
import threading
import time
from asyncio import CancelledError
from collections.abc import Awaitable, Callable, Iterable, Mapping
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.context import BaseContext
from multiprocessing.synchronize import BoundedSemaphore as BoundedSemaphore_MultiProcessing
from multiprocessing.synchronize import Lock as Lock_MultiProcessing
from multiprocessing.synchronize import Semaphore
from pathlib import Path
from typing import TYPE_CHECKING

import aiohttp
import aiohttp.client_exceptions
import certifi
from aiohttp import ClientSession
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_model_reference.model_reference_manager import ModelReferenceManager
from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_model_reference.text_backend_names import TEXT_BACKENDS
from horde_sdk import RequestErrorResponse
from horde_sdk.ai_horde_api.ai_horde_clients import (
    AIHordeAPIAsyncClientSession,
    AIHordeAPISimpleClient,
)
from horde_sdk.ai_horde_api.apimodels import (
    FindUserRequest,
    ImageGenerateJobPopResponse,
    ModifyWorkerRequest,
    UserDetailsResponse,
    WorkerDetailItem,
)
from horde_sdk.ai_horde_api.apimodels.generate.text.pop import TextGenerateJobPopResponse
from horde_sdk.ai_horde_api.apimodels.status import (
    HordeStatusModelsAllRequest,
    HordeStatusModelsAllResponse,
)
from horde_sdk.generation_parameters.image.constraints import SAMPLER_CONSTRAINTS
from horde_sdk.generation_parameters.image.consts import KNOWN_IMAGE_SAMPLERS
from horde_sdk.generation_parameters.image.sampler_work import (
    AdaptiveSamplerWorkProfile,
    FixedRateSamplerWorkProfile,
)
from horde_sdk.utils.image_utils import base64_str_to_bytes
from horde_sdk.worker.dispatch.ai_horde.image.source_image import (
    job_requires_source_image_input,
    resolve_effective_source_processing,
)
from loguru import logger

from horde_worker_regen.alchemy_forms import DEFAULT_ALCHEMY_FORMS
from horde_worker_regen.app_state import AppStateStore, WorkerRunRecord, default_app_state_dir
from horde_worker_regen.bridge_data.beta_source import (
    BETA_MODELS_DIR_ENV_VAR,
    beta_aware_image_records,
    invalidate_merged_records,
    pending_publish_retry_seconds,
    share_pending_records_with_children,
)
from horde_worker_regen.bridge_data.data_model import ModelPoolConfig, reGenBridgeData
from horde_worker_regen.bridge_data.disagg_model_selection import compute_vae_cluster_sizes
from horde_worker_regen.bridge_data.gpu_config import (
    effective_image_models,
    fleet_image_models,
    resolve_all_effective_gpu_configs,
)
from horde_worker_regen.capabilities import (
    coerce_bridge_data_to_capabilities,
    enabled_workloads,
)
from horde_worker_regen.consts import (
    BRIDGE_CONFIG_FILENAME,
    EXTENDED_CONTROL_TYPES,
    TOTAL_LORA_DOWNLOAD_TIMEOUT,
)
from horde_worker_regen.process_management._internal._aliased_types import ProcessQueue
from horde_worker_regen.process_management._internal.util import throttled_log_level
from horde_worker_regen.process_management.config.bridge_data_reloader import BridgeDataReloader
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_identity import (
    enabled_worker_names_by_workload,
    lookup_registered_worker,
    lookup_worker_by_name,
)
from horde_worker_regen.process_management.config.worker_state import PopGate, PopPauseOwner, WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger, LedgerEventType
from horde_worker_regen.process_management.ipc.api_sessions import ApiSessions
from horde_worker_regen.process_management.ipc.inference_gate import InferenceGate, ResizableInferenceGate
from horde_worker_regen.process_management.ipc.message_dispatcher import MessageDispatcher
from horde_worker_regen.process_management.ipc.messages import (
    GENERATION_STATE,
    AlchemyFormSpec,
    HordeAlchemyResultMessage,
    HordeAnnotationResultMessage,
    HordeAnnotatorAvailabilityMessage,
    HordeDownloadAvailabilityMessage,
    HordeImageResult,
    HordeInferenceResultMessage,
    HordeProcessState,
    HordeStageModelMixin,
    HordeStartAnnotationControlMessage,
    HordeStartStripControlMessage,
    HordeStripResultMessage,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    ADHOC_PREFETCH_FEATURES,
    EARNING_ROWS_IN_SNAPSHOT,
    FEATURE_SAFETY,
    PENDING_JOBS_IN_SNAPSHOT,
    RECENT_JOBS_IN_SNAPSHOT,
    WORK_LEDGER_ENTRIES_IN_SNAPSHOT,
    CapacityChangeResult,
    CapacityWorkloadSettings,
    CardEarningCardRow,
    CardEarningRow,
    CardEarningSnapshot,
    CardEarningWindowRestart,
    CardIntakeSample,
    CardSnapshot,
    CardWorkloadSettings,
    DisaggStageRow,
    FeatureInfoRow,
    FeatureReadinessSummary,
    HordeWorkerDetailsSnapshot,
    JobFeatureSummary,
    JobQueueEntry,
    ModelPoolBenchRow,
    ModelPoolSeatReadiness,
    ModelPoolSeatRow,
    ModelPoolSnapshot,
    OrchestrationIntentSnapshot,
    PopGovernorsSnapshot,
    PopGovernorStatus,
    PopLivenessSnapshot,
    PreloadAdmissionSnapshot,
    ProcessSnapshot,
    RamGovernanceSnapshot,
    RecentJobRecord,
    SamplerSummary,
    SchedulingGovernanceSnapshot,
    StandingPopClaimSample,
    StartupContextReading,
    StartupContextRun,
    StatsSample,
    SupervisedProcessSnapshotSource,
    SupervisorChannel,
    SupervisorCommand,
    SupervisorControlMessage,
    SystemMemorySnapshot,
    TextBackendActivity,
    WholeCardResidencyStatus,
    WorkerConfigSummary,
    WorkerEventKind,
    WorkerStateSnapshot,
    WorkLedgerEntry,
    WorkLedgerProgressUnit,
    WorkLedgerStage,
    WorkloadTotalsSnapshot,
    capacity_workload_fingerprint,
)
from horde_worker_regen.process_management.jobs.alchemy_popper import (
    AlchemyCoordinator,
    AlchemyFormStatus,
)
from horde_worker_regen.process_management.jobs.image_coordinator import ImageGenerationCoordinator
from horde_worker_regen.process_management.jobs.job_popper import CardIntakeStatus, JobPopper
from horde_worker_regen.process_management.jobs.job_submitter import JobSubmitter
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker, PostProcessingFaultCause
from horde_worker_regen.process_management.jobs.text_generation_coordinator import (
    READY_SLOW_START_NOTICE_SECONDS,
    TextGenerationCoordinator,
    TextJobInFlightRow,
    build_text_backend,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.owned_process_registry import OwnedProcessRegistry
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    SOFT_RESET_POOL_END_GRACE_SECONDS,
    ModelIncidentKind,
    PauseOwner,
    ProcessLifecycleManager,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.lifecycle.process_temperature import classify_process_temperature
from horde_worker_regen.process_management.lifecycle.shutdown_manager import ShutdownManager
from horde_worker_regen.process_management.lifecycle.text_backend_supervisor import (
    TEXT_BACKEND_LOG_FILE_NAME,
    TextBackendSupervisor,
)
from horde_worker_regen.process_management.lifecycle.worker_recovery_coordinator import (
    RecoveryDisposition,
    WorkerRecoveryCoordinator,
)
from horde_worker_regen.process_management.models.aux_prefetch_coordinator import AuxPrefetchCoordinator
from horde_worker_regen.process_management.models.component_residency_map import ComponentResidencyMap
from horde_worker_regen.process_management.models.desired_state import DesiredState
from horde_worker_regen.process_management.models.download_coordinator import ModelDownloadCoordinator
from horde_worker_regen.process_management.models.feature_readiness import (
    CONTROLNET_ANNOTATOR_FAILED_DETAIL,
    FeatureInputs,
    GatedFeature,
    build_feature_readiness,
)
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.lora_disk_guard import (
    free_mb,
    is_lora_disk_exhausted,
    read_evictable_adhoc_mb,
)
from horde_worker_regen.process_management.models.lru_cache import LRUCache
from horde_worker_regen.process_management.models.model_availability import ModelAvailability
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.models.model_sizing import any_offered_model_wants_whole_card
from horde_worker_regen.process_management.resources.admission_identity import admission_noise_buffer_mb
from horde_worker_regen.process_management.resources.device_free_governor import (
    DeviceFreeGovernor,
    GovernorState,
)
from horde_worker_regen.process_management.resources.device_info import TorchDeviceInfo, TorchDeviceMap
from horde_worker_regen.process_management.resources.device_memory_source import (
    DeviceMemoryReading,
    DeviceMemorySourceKind,
    DeviceReadingShadow,
    ReadingProvenance,
    adapter_counter_reading,
    child_reported_reading,
    nvml_reading,
    select_device_reading,
    shadow_free_figures,
)
from horde_worker_regen.process_management.resources.duty_cycle import DutyCycleSummary, summarize_duty_cycle
from horde_worker_regen.process_management.resources.foreign_vram_floor import ManagedVramTenant
from horde_worker_regen.process_management.resources.model_serviceability import (
    ModelServiceabilityTier,
    max_power_to_pixels,
    model_serviceability_verdicts,
)
from horde_worker_regen.process_management.resources.nvml_process_memory import read_process_device_memory_mb
from horde_worker_regen.process_management.resources.reclaim_ladder import (
    ReclaimRungKind,
    VerifiedReclaimLadder,
    build_reclaim_ladder,
)
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    is_model_locally_unservable_for,
    models_held_for_offer,
)
from horde_worker_regen.process_management.resources.run_metrics import (
    DecisionKind,
    DecisionVerdict,
    FlatScalarMap,
    ResourceStateKind,
    RunMetricsSnapshot,
    WorkerRunMetrics,
    scenario_provenance_from_env,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    ActuatorCommandKind,
    VramArbiter,
    VramDisposition,
    VramVerdict,
)
from horde_worker_regen.process_management.resources.vram_attribution import (
    _REPORT_STALENESS_SECONDS,
    DriftObservation,
    VramAttributionReconciler,
)
from horde_worker_regen.process_management.resources.vram_footprints import (
    FOOTPRINT_STORE_FILENAME,
    LearnedFootprintStore,
    card_total_gb,
)
from horde_worker_regen.process_management.scheduling import pool_ranker
from horde_worker_regen.process_management.scheduling.card_earning import (
    CARD_EARNING_FILENAME,
    CARD_EARNING_READ_REUSE_SECONDS,
    CardEarningAccumulator,
    CardEarningRestart,
)
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    ClearanceController,
    ClearanceLeaseProxy,
    TailOverlapDenialReason,
    format_tail_overlap_tally,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    POP_CLAIM_VALUE_MIN_JOBS,
    WholeCardClaimPolicy,
    pop_claim_value_verdict,
    rate_95_band,
)
from horde_worker_regen.process_management.scheduling.inference_scheduler import (
    InferenceScheduler,
)
from horde_worker_regen.process_management.scheduling.ledgers.head_admission import format_staging_defer_tally
from horde_worker_regen.process_management.scheduling.model_demand_poller import DemandSnapshot, ModelDemandPoller
from horde_worker_regen.process_management.scheduling.model_pool import (
    ModelPool,
    RankedCandidate,
    SeatTransition,
    SeatView,
    TransitionKind,
)
from horde_worker_regen.process_management.scheduling.performance_model import (
    PERF_MODEL_FILENAME,
    PerformanceModel,
    load_seed_its_by_signature,
)
from horde_worker_regen.process_management.scheduling.pool_wiring import (
    build_expected_value_adapter,
    build_pool_params,
)
from horde_worker_regen.process_management.scheduling.pop_governor_registry import (
    PopGovernorReading,
    PopGovernorRegistry,
)
from horde_worker_regen.process_management.scheduling.pop_throttler import CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS
from horde_worker_regen.process_management.scheduling.slot_duty import SlotDutyAccumulator
from horde_worker_regen.process_management.scheduling.workload_flow import (
    FlowCoordinator,
    UtilitiesLaneOutlook,
    WorkloadKind,
    job_wants_pre_annotation,
)
from horde_worker_regen.process_management.simulation._canned_scenarios import (
    CannedAlchemySource,
    CannedJobSource,
    CannedTextSource,
)
from horde_worker_regen.process_management.worker_entry_points import ProcessEntryPoints
from horde_worker_regen.process_management.workers.disaggregation_orchestrator import (
    DisaggregatedFault,
    DisaggregationOrchestrator,
)
from horde_worker_regen.process_management.workers.download_process import DOWNLOAD_PROCESS_ID
from horde_worker_regen.process_management.workers.post_process_orchestrator import PostProcessOrchestrator
from horde_worker_regen.process_management.workers.safety_orchestrator import SafetyOrchestrator
from horde_worker_regen.reporting.kudos_logger import KudosLogger
from horde_worker_regen.reporting.maintenance_messenger import MaintenanceModeMessenger
from horde_worker_regen.reporting.status_reporter import StatusReporter
from horde_worker_regen.run_root import abort_sentinel_path, logs_dir
from horde_worker_regen.text_backends import (
    LOOPBACK_HOST,
    TextBackend,
    TextBackendLaunchSettings,
    TextBackendLaunchSpec,
    TextGenerationProgress,
    UnsupportedTextBackendError,
    build_launch_spec,
)
from horde_worker_regen.text_backends.launch_spec import choose_text_backend_device
from horde_worker_regen.text_backends.model_catalogue import resolve_text_model, text_model_records
from horde_worker_regen.text_backends.provision import (
    TextBackendProvisionError,
    effective_text_backend_accelerator,
    ensure_text_model_file,
    provision_executable,
)
from horde_worker_regen.utils.accelerator_probe import (
    ContextReadingVerdict,
    ProbedAccelerator,
    SelectedContextReading,
)
from horde_worker_regen.utils.config_coercion import config_number
from horde_worker_regen.utils.disk_monitor import DiskSpaceMonitor
from horde_worker_regen.utils.gpu_monitor import GpuUtilizationSamplers, mean_across_cards
from horde_worker_regen.utils.image_utils import UPLOAD_IMAGE_ENCODING
from horde_worker_regen.utils.kudos_calculator import KudosCalculator
from horde_worker_regen.utils.kudos_utils import generate_kudos_info_string as _generate_kudos_info_string
from horde_worker_regen.utils.wddm_paging_monitor import (
    GpuProcessMemorySample,
    WddmPagingMonitor,
    WorkerPagingAssessment,
    WorkerPagingFigures,
    adapter_dedicated_used_mb,
    assess_worker_paging,
)

if TYPE_CHECKING:
    from horde_worker_regen.process_management.ipc.messages import HordeJobMetricsMessage
    from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
    from horde_worker_regen.process_management.jobs.job_tracker import TrackedJob
    from horde_worker_regen.process_management.resources.system_memory import SystemMemorySummary


_CONTROLNET_ANNOTATION_RESOLUTION = 512
"""Resolution the image-utilities lane derives control maps at.

Matches hordelib's in-graph AIO preprocessor default so a pre-annotated map is the same size the in-graph
preprocessor would have produced; the ControlNet applies it at the generation resolution either way."""


def _control_type_name(control_type: object) -> str | None:
    """Return a job's control type as its canonical annotator-name string, or None when unset.

    ``KNOWN_IMAGE_CONTROLNETS`` is a string enum whose value is the annotator name (``canny``, ``depth``,
    ...); ``str()`` yields that name for both the enum and a plain string, which is exactly the key the
    servable-set snapshot and the annotators endpoint use.
    """
    if control_type is None:
        return None
    return str(control_type)


_UTILITIES_LANE_DEMAND_SUBJECT = "utilities_lane"
"""The decision subject that records the image-utilities lane held down for want of demand and started for it."""


def _resolve_source_image_bytes(job: ImageGenerateJobPopResponse) -> bytes | None:
    """Return the job's source image as encoded bytes for annotation, or None when unavailable.

    Mirrors the SDK converter's resolution: a URL source uses the downloaded base64 copy, an inline source
    is already base64. A missing or undecodable source yields None so the job falls through to in-graph
    annotation rather than faulting here.
    """
    source = job.source_image
    if source is None:
        return None
    base64_value = job.get_downloaded_source_image() if source.startswith("http") else source
    if base64_value is None:
        return None
    try:
        return base64_str_to_bytes(base64_value)
    except Exception:
        return None


@dataclasses.dataclass(frozen=True)
class SystemResources:
    """Hardware information detected at startup."""

    total_ram_bytes: int
    device_map: TorchDeviceMap
    per_process_overhead_mb: int = 0
    """Approx. VRAM (MB) the *first/sole* inference process consumes for its torch/CUDA context with no model
    loaded, measured by the accelerator probe as the device-wide change across its own context. The
    streaming forecast subtracts this from total VRAM to estimate the free achievable under sole residency.
    The worker-wide reduction over :attr:`per_process_overhead_mb_by_device` (the maximum, the conservative
    direction for an overhead charge), for the callers that have no card in hand. 0 when unmeasured."""
    marginal_process_overhead_mb: int = 0
    """Approx. VRAM (MB) each *additional* inference process's context costs, measured by the probe's
    second-context delta. A clean reading is close to :attr:`per_process_overhead_mb`. The forecast multiplies
    this by the sibling count for free-after-model-evict. The worker-wide maximum over
    :attr:`marginal_process_overhead_mb_by_device`. 0 when unmeasured, where the forecast falls back to a
    seeded per-context constant."""
    per_process_overhead_mb_by_device: dict[int, int] = dataclasses.field(default_factory=dict)
    """Each card's own first-context overhead (MB), keyed by device index; the probe measures every device
    separately. A card the probe could not measure is absent, and its forecasts fall back to the worker-wide
    figure above."""
    marginal_process_overhead_mb_by_device: dict[int, int] = dataclasses.field(default_factory=dict)
    """Each card's own per-additional-context marginal (MB), keyed by device index. A card the probe could
    not measure is absent, and its forecasts fall back to the worker-wide figure above."""
    context_readings: list[SelectedContextReading] = dataclasses.field(default_factory=list)
    """Each card's chosen startup reading with its verdict and the readings of every probe run, for the
    dashboard. Empty when the probe found no card or the resources were supplied without a probe."""

    @classmethod
    def detect(cls) -> SystemResources:
        """Detect system resources via psutil and hordelib's backend-agnostic accelerator inventory.

        Device discovery goes through the out-of-process accelerator probe rather than ``torch.cuda``
        directly, for two reasons. It stays backend-agnostic (every ComfyUI-supported backend (CUDA/ROCm,
        Intel XPU, Apple MPS, DirectML, CPU) populates the device map; a bare ``torch.cuda.device_count()``
        loop would yield no devices on non-CUDA backends). And it keeps this process torch-free: detect()
        runs in the long-lived orchestrator, enumerating accelerators loads torch (~500MB), so
        :func:`probe_session_accelerators` pays that cost in a short-lived subprocess that frees it on exit.
        The context figures are held for the session, so the probe is repeated when a card's two figures
        disagree, as they do when another program allocates on the card during the probe.
        """
        import psutil

        from horde_worker_regen.utils.accelerator_probe import probe_session_accelerators

        total_ram = psutil.virtual_memory().total

        # Pin CUDA enumeration to physical PCI-bus order so a device index maps to a fixed physical slot
        # across reboots/driver changes. With multi-GPU this is what makes gpu_device_indices/gpu_overrides
        # (and the per-card device pinning in the children, which inherit this env) refer to stable cards.
        # setdefault so a deliberate operator override still wins; the probe subprocess inherits it.
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

        session_probe = probe_session_accelerators()
        accelerators = session_probe.accelerators

        # Warn once if the declared compute backend (bin/backend) disagrees with what the hardware probe
        # actually found: a GPU install whose driver is broken (would run on CPU or fault), or a CPU
        # install on a box that does have a usable accelerator.
        from horde_worker_regen.compute_mode import log_compute_mode_reconciliation

        log_compute_mode_reconciliation([accelerator.kind for accelerator in accelerators])

        device_map = TorchDeviceMap(root={})
        for accelerator in accelerators:
            device_map.root[accelerator.index] = TorchDeviceInfo(
                device_name=accelerator.name,
                device_index=accelerator.index,
                total_memory=accelerator.total_vram_mb * 1024 * 1024,
                kind=accelerator.kind,
            )

        # The probe measures each card separately, so both figures are carried per device and every card-scoped
        # forecast prices its own card. The worker-wide fields remain as the maximum across the cards: they are
        # what a caller with no card in hand reads, and what an unmeasured card falls back to. The maximum is
        # the conservative direction for an overhead charge, and it is safe here only because the figures are
        # each context's *own* cost (a before/after delta, see ``accelerator_probe``), where cards differ by
        # tens of MB. It was not safe while the first-context figure was a device-wide used reading, in which
        # the busiest card's other tenants would set a worker-wide overhead a small card cannot afford.
        per_process_overhead_mb_by_device = {
            a.index: a.runtime_overhead_mb for a in accelerators if a.runtime_overhead_mb > 0
        }
        marginal_process_overhead_mb_by_device = {
            a.index: a.marginal_overhead_mb for a in accelerators if a.marginal_overhead_mb > 0
        }
        per_process_overhead_mb = max((a.runtime_overhead_mb for a in accelerators), default=0)
        marginal_process_overhead_mb = max((a.marginal_overhead_mb for a in accelerators), default=0)

        return cls(
            total_ram_bytes=total_ram,
            device_map=device_map,
            per_process_overhead_mb=per_process_overhead_mb,
            marginal_process_overhead_mb=marginal_process_overhead_mb,
            per_process_overhead_mb_by_device=per_process_overhead_mb_by_device,
            marginal_process_overhead_mb_by_device=marginal_process_overhead_mb_by_device,
            context_readings=session_probe.selections,
        )


def _startup_context_run(reading: ProbedAccelerator) -> StartupContextRun:
    """Return one probe run's reading of a card in the snapshot's form."""
    return StartupContextRun(
        first_context_mb=reading.runtime_overhead_mb,
        marginal_mb=reading.marginal_overhead_mb,
        baseline_mb=reading.device_baseline_mb,
        after_context_mb=reading.context_device_used_mb,
        after_holder_mb=reading.after_holder_device_used_mb,
    )


def startup_context_readings(
    selections: list[SelectedContextReading],
    *,
    first_context_override_mb: int | None,
) -> list[StartupContextReading]:
    """Return each card's startup context measurement for the supervisor snapshot, by device index ascending.

    Args:
        selections: Each card's chosen probe reading, with its verdict and the readings of every run.
        first_context_override_mb: The ``vram_per_process_overhead_mb`` value above 0, or None when it is 0.
    """
    readings: list[StartupContextReading] = []
    for selection in sorted(selections, key=lambda card_selection: card_selection.accelerator.index):
        is_inconsistent = selection.verdict is ContextReadingVerdict.INCONSISTENT
        readings.append(
            StartupContextReading(
                device_index=selection.accelerator.index,
                chosen=_startup_context_run(selection.accelerator),
                verdict=selection.verdict.value,
                probe_runs=len(selection.readings),
                chosen_run=selection.readings.index(selection.accelerator) + 1,
                first_context_override_mb=first_context_override_mb,
                runs=[_startup_context_run(reading) for reading in selection.readings] if is_inconsistent else [],
            ),
        )
    return readings


def _select_driven_devices(
    device_map: TorchDeviceMap,
    configured_indices: list[int] | None,
) -> TorchDeviceMap:
    """Filter the detected device map to the cards this worker should drive.

    ``configured_indices`` None means auto-detect: drive every detected accelerator. An explicit list opts
    the worker into a subset (e.g. a multi-GPU box pinned to one card); the indices are stable PCI-bus
    indices (see :meth:`SystemResources.detect`). Indices not present in the detected map are warned about
    and ignored, and a list that matches nothing falls back to all detected devices rather than leaving the
    worker with no cards. Returns the map unchanged when no accelerators were detected (CPU/dry-run/test
    paths) so those never break.
    """
    # Anything that is not an explicit list (None, or a partially-mocked bridge_data in tests) means
    # auto-detect: drive every detected device.
    if not device_map.root or not isinstance(configured_indices, list):
        return device_map
    requested = list(dict.fromkeys(configured_indices))  # de-dup, preserve operator order
    missing = [index for index in requested if index not in device_map.root]
    if missing:
        logger.warning(
            f"gpu_device_indices requested device(s) {missing} that are not present "
            f"(detected: {sorted(device_map.root)}); ignoring those.",
        )
    selected = {index: device_map.root[index] for index in requested if index in device_map.root}
    if not selected:
        logger.warning(
            f"gpu_device_indices {requested} matched no detected devices "
            f"(detected: {sorted(device_map.root)}); driving all detected devices instead.",
        )
        return device_map
    return TorchDeviceMap(root=selected)


def _exclude_text_backend_device(device_map: TorchDeviceMap, text_device_index: int | None) -> TorchDeviceMap:
    """Remove the card dedicated to a managed text backend from the image device map.

    A multi-GPU host that names a text card gets one card per workload: the text backend owns its card's
    VRAM outright and image admission never sees that card, so neither side prices around the other. A
    single-card host keeps the card shared whatever is configured, because removing the only card would
    leave image generation with nothing to drive; there the arbiter's foreign-floor reading absorbs the
    backend's footprint. A card that is not driven (absent or excluded by ``gpu_device_indices``) changes
    nothing here.
    """
    if text_device_index is None or text_device_index not in device_map.root or len(device_map.root) <= 1:
        return device_map
    remaining = {index: info for index, info in device_map.root.items() if index != text_device_index}
    logger.info(
        f"Device {text_device_index} is dedicated to the text backend; image generation drives {sorted(remaining)}.",
    )
    return TorchDeviceMap(root=remaining)


def _resolve_inference_concurrency(
    *,
    gpu_sampling_lease_enabled: bool,
    configured_lease_slots: int | None,
    max_concurrent_inference_processes: int,
    max_inference_processes: int,
) -> tuple[int, int]:
    """Resolve ``(inference_semaphore_size, gpu_sampling_lease_slots)`` for the IPC primitives.

    Without the lease the whole-job inference semaphore is the only GPU gate, so it stays at the
    concurrent-sampling count. With the lease the *lease* becomes the denoise gate and the
    inference semaphore opens up to every inference process, letting spare processes stage their
    next pipeline (model load, prompt encode) ahead instead of blocking at job start.

    When ``configured_lease_slots`` is ``None`` (the default) the slot count equals the
    concurrent-inference ceiling, so enabling the lease never serializes the denoise below the
    concurrency ``max_threads`` already admits. An explicit value may lower it, e.g. to pin a
    single denoise loop on time-slicing (no-MPS) hardware while still staging the next job ahead.
    It never raises it: ``max_threads`` is the job-admission gate, so a denoise loop beyond it would
    have no admitted job to run. The slot count is therefore clamped to
    ``[1, min(max_concurrent_inference_processes, max_inference_processes)]``.
    """
    desired_slots = max_concurrent_inference_processes if configured_lease_slots is None else configured_lease_slots
    lease_slots = min(
        max(1, desired_slots), max(1, max_concurrent_inference_processes), max(1, max_inference_processes)
    )
    if gpu_sampling_lease_enabled:
        return max_inference_processes, lease_slots
    return max_concurrent_inference_processes, lease_slots


def _card_intake_snapshot_fields(status: CardIntakeStatus | None) -> dict[str, bool | int | float | str | None]:
    """Return the ``CardSnapshot`` intake fields for one card, or an empty dict without per-card intake."""
    if status is None:
        return {}
    return {
        "intake_counted_per_card": True,
        "intake_gate": status.gate,
        "intake_standby_due": status.standby_due,
        "intake_jobs": status.jobs,
        "intake_job_budget": status.job_budget,
        "intake_megapixelsteps": status.megapixelsteps,
        "intake_megapixelstep_budget": status.megapixelstep_budget,
        "intake_pause_remaining_seconds": status.pause_remaining_seconds,
    }


def _card_intake_samples(status: dict[int, CardIntakeStatus]) -> list[CardIntakeSample]:
    """Return the stats sample's per-card intake entries, ordered by card."""
    return [
        CardIntakeSample(
            device_index=device_index,
            gate=card.gate,
            standby_due=card.standby_due,
            jobs=card.jobs,
            job_budget=card.job_budget,
            megapixelsteps=card.megapixelsteps,
            megapixelstep_budget=card.megapixelstep_budget,
        )
        for device_index, card in sorted(status.items())
    ]


def _performance_mode_megapixelsteps(config: reGenBridgeData) -> int:
    """Return one card's megapixelstep intake budget for its effective performance mode.

    The flat values predate multi-GPU: they were tuned as a whole worker's budget when the worker was one
    card, so per card they have the same meaning. High performance mode overrides moderate when both are set.
    """
    if config.high_performance_mode:
        return 80
    if config.moderate_performance_mode:
        return 60
    return 15


@dataclasses.dataclass(frozen=True)
class CardConcurrency:
    """Resolved concurrency sizes for one card, mirroring the pre-multi-GPU single-pool computation.

    On a single-GPU host this reproduces exactly the values the old global computation produced, so a
    one-card worker spawns the same process count with the same semaphore sizes as before.
    """

    target_process_count: int
    """How many inference processes this card runs (``queue_size`` + concurrency ceiling)."""
    max_concurrent_inference: int
    """This card's concurrent-sampling ceiling (the inference-semaphore size when the lease is disabled)."""
    inference_semaphore_size: int
    """Permits on this card's inference semaphore (opened up to the process count when the lease is on)."""
    vae_decode_semaphore_size: int
    """Permits on this card's VAE-decode semaphore (always 1 today)."""
    gpu_sampling_lease_slots: int
    """Concurrent denoise loops allowed on this card when the GPU sampling lease is enabled."""
    gpu_sampling_lease_tail_overlap: bool
    """Whether this card runs the tail-overlap handoff (lease enabled and the feature configured on).

    When true the sampling-lease semaphore carries one extra permit the parent holds, so the tail-overlap
    controller can hand it to a primed sibling for one handoff window; children still see
    ``gpu_sampling_lease_slots`` permits in steady state."""


def resolve_card_concurrency(
    *,
    max_threads: int,
    queue_size: int,
    num_models_to_load: int,
    gpu_sampling_lease_enabled: bool,
    gpu_sampling_lease_slots: int | None,
    gpu_sampling_lease_tail_overlap: bool = True,
    max_threads_ceiling: int,
    serves_image_generation: bool = True,
) -> CardConcurrency:
    """Resolve one card's concurrency sizes from its effective config (the per-card analogue of the globals).

    Mirrors the old single-pool computation: a ceiling of ``max(max_threads, max_threads_ceiling)``, a
    process count of ``queue_size + ceiling`` collapsed to 1 for the single-model/single-thread case, and
    the lease-aware inference-semaphore size from :func:`_resolve_inference_concurrency`. Passing one card's
    effective values reproduces today's globals exactly for a single-GPU host.

    When this worker does not serve image generation (``serves_image_generation`` is false: alchemy or
    text only, whether by CPU install or a deliberate ``dreamer: false`` opt-out) the inference-process
    count is zero, because no other workload runs on an inference process. The semaphores are still sized
    for one process so the primitives built from them stay valid.
    """
    ceiling = max(max_threads, max_threads_ceiling)
    max_concurrent = ceiling
    target_process_count = queue_size + ceiling
    if num_models_to_load == 1 and max_concurrent == 1:
        target_process_count = 1
    if not serves_image_generation:
        target_process_count = 0
    inference_semaphore_size, lease_slots = _resolve_inference_concurrency(
        gpu_sampling_lease_enabled=gpu_sampling_lease_enabled,
        configured_lease_slots=gpu_sampling_lease_slots,
        max_concurrent_inference_processes=max_concurrent,
        max_inference_processes=max(1, target_process_count),
    )
    # Tail overlap only applies when the lease itself gates denoise; without the lease there is no permit to
    # hand off. Compared against ``is True`` so a Mock/truthy config value never silently enables it.
    tail_overlap_active = gpu_sampling_lease_enabled and gpu_sampling_lease_tail_overlap is True
    return CardConcurrency(
        target_process_count=target_process_count,
        max_concurrent_inference=max_concurrent,
        inference_semaphore_size=inference_semaphore_size,
        vae_decode_semaphore_size=1,
        gpu_sampling_lease_slots=lease_slots,
        gpu_sampling_lease_tail_overlap=tail_overlap_active,
    )


class _EstimatedContextFootprint:
    """Conservative plan-time estimates (MB) of one resident inference context's memory cost.

    Used only to right-size the per-card process count before any model reference or runtime measurement
    exists (see :func:`cap_card_process_counts`). Deliberately coarse and conservative: the measured runtime
    budget refines the *live* count downward under real pressure, so a slightly-low plan self-corrects,
    whereas an over-provisioned plan is what drives the shared system RAM pool into an OS kill. Tunable.
    """

    SDXL_CONTEXT_VRAM_MB = 7000.0
    """Resident VRAM working set of one typical SDXL/SD context (weights plus the per-context CUDA overhead).

    The single working set the per-card spawn cap (see :func:`cap_card_processes_to_vram_fit`) charges once
    for the card, standing in for the dominant traffic a card actually samples between model switches."""
    HEAVY_CONTEXT_VRAM_MB = 13000.0
    """Resident VRAM working set of a very large family (Flux/Cascade) actively serving.

    Informational: not charged at spawn time. A very large model never co-samples, so the just-in-time
    whole-card residency machinery reserves for it at dispatch (tearing down or pausing sibling contexts),
    rather than the spawn cap paying its footprint continuously (see :func:`cap_card_processes_to_vram_fit`)."""
    IDLE_CONTEXT_VRAM_MB = 3835.0
    """VRAM an inference context holds resident with no model loaded: the CUDA/runtime context baseline alone.

    Separated from the working-set figures above because the per-card spawn cap (see
    :func:`cap_card_processes_to_vram_fit`) charges every planned context this idle baseline plus one copy of
    a single typical working set, rather than assuming every context simultaneously holds a resident model.
    That models the state the runtime governor steers toward (contexts idle-staged, spare contexts free to
    preload the next model) so the spawn bound is a viable-configuration ceiling, not a paranoid one. Measured
    on a consumer 24GB card; deliberately conservative and hardware-independent."""
    CONTEXT_RAM_MB = 9000.0
    """System RAM a resident context retains (CPU-side weights plus allocator retention freed only by a respawn)."""


# Coarse system-RAM a co-hosted worker role consumes beside the image inference contexts, reserved up front so
# the resident-context count is sized against what is actually left of the shared pool. An alchemist runs its
# own CLIP/BLIP/aesthetic models in-worker; a scribe is a separate text-generation server whose weights still
# sit in the same RAM. Both are deliberately conservative floors: under-reserving is what lets the summed
# footprint (contexts + co-tenants) drive an OS OOM kill, the failure this guards.
_ALCHEMIST_CO_TENANT_RAM_BYTES = 4 * 1024 * 1024 * 1024
_SCRIBE_CO_TENANT_RAM_BYTES = 4 * 1024 * 1024 * 1024


def co_tenant_ram_reserve_bytes(bridge_data: reGenBridgeData) -> int:
    """System RAM (bytes) to keep free for co-hosted worker roles (alchemist, scribe) beside image inference.

    Raised into ``target_ram_overhead_bytes`` so the per-card process-count cap sizes resident contexts against
    the RAM the co-tenants actually take, not the whole pool. Returns 0 for an image-only worker (byte-identical
    to prior sizing). An alchemist reserve is the larger of its configured per-form RAM headroom and a floor; a
    worker serving text generation adds a fixed floor (its text model's size is not known here, so a coarse
    guard is used). Both gates read the served-workload set, never a name field: the scribe name has a
    non-empty default, so keying on it reserved the floor in every worker. Never raises on a bad config value.
    """
    reserve = 0
    served = enabled_workloads(bridge_data)
    if WorkloadKind.ALCHEMY in served:
        alchemy_headroom_mb = config_number(bridge_data.alchemy_ram_headroom_mb) or 0.0
        reserve += max(_ALCHEMIST_CO_TENANT_RAM_BYTES, int(alchemy_headroom_mb * 1024 * 1024))
    if WorkloadKind.TEXT_GENERATION in served:
        reserve += _SCRIBE_CO_TENANT_RAM_BYTES
    return reserve


def cap_card_process_counts(
    *,
    per_card_target_processes: Mapping[int, int],
    total_ram_bytes: int,
    target_ram_overhead_bytes: int,
) -> dict[int, int]:
    """Right-size the worker-wide inference-process count to the shared system-RAM pool.

    Every resident inference context retains system RAM (CPU-side weights plus allocator retention) that no
    card's VRAM offsets: the RAM pool is shared across all cards, so a second card doubles VRAM but not RAM.
    Summed across cards the resolved per-card plan (``queue_size + ceiling``) can therefore ask the worker to
    hold more resident contexts than system RAM fits. This trims the most-provisioned cards first (their
    discretionary pipelining slots) until the worker-wide resident-context count fits, never below one context
    per card (a card must keep one to serve at all) and only ever below the resolved plan.

    It applies on a single-GPU host too: one card's plan can over-commit the shared RAM pool exactly as a pair
    can, and a runtime RAM over-commit is a fatal OS kill the worker cannot reclaim (unlike VRAM pressure,
    which is recoverable). Per-card VRAM fit is a separate, orthogonal bound (see
    :func:`cap_card_processes_to_vram_fit`); this cap reasons only about the shared RAM pool.

    Only the *resident* footprint is reserved here: the RAM a context's weights retain. The transient
    post-processing peak that lands after sampling is deliberately not pre-reserved. Unlike a resident context
    it is short-lived and reclaimable, so it is charged as an entry cost when the post-processing job is
    dispatched, where the scheduler evicts a sibling model, stops a sibling process, or defers the dispatch to
    host it (see ``PostProcessingReclaimAction``). Reserving that peak up front instead permanently halves a
    card's process count for a spike that only exists while a job post-processes.

    Args:
        per_card_target_processes: The resolved ``target_process_count`` per device index.
        total_ram_bytes: Total system RAM (the shared pool across all cards).
        target_ram_overhead_bytes: RAM the worker keeps free (subtracted before sizing the context count).

    Returns:
        The capped ``target_process_count`` per device index (each at most its input, at least 1).
    """
    capped = dict(per_card_target_processes)

    # Every resident context retains RAM that no card's VRAM offsets. Trim the most-provisioned cards first
    # (their discretionary pipelining slots), never below one context per card.
    usable_ram_mb = (total_ram_bytes - target_ram_overhead_bytes) / (1024 * 1024)
    max_total_contexts = max(len(capped), int(usable_ram_mb // _EstimatedContextFootprint.CONTEXT_RAM_MB))
    while sum(capped.values()) > max_total_contexts:
        trimmable_indices = [index for index, count in capped.items() if count > 1]
        if not trimmable_indices:
            break
        victim = max(trimmable_indices, key=lambda index: capped[index])
        capped[victim] -= 1

    return capped


def cap_card_processes_to_vram_fit(
    *,
    per_card_target_processes: Mapping[int, int],
    total_vram_mb_by_card: Mapping[int, float | None],
    idle_context_overhead_mb: float,
    working_set_footprint_mb: float,
) -> dict[int, int]:
    """Bound each card's spawned inference contexts to what its VRAM physically holds.

    A card must fit every planned context's idle CUDA/runtime baseline plus one copy of a single typical
    working set (one resident model actively serving), within the card total net of the proportional admission
    noise buffer (the same
    :func:`~horde_worker_regen.process_management.resources.admission_identity.admission_noise_buffer_mb` slack
    runtime admission keeps, scaling with card capacity). Solving
    ``contexts * idle_overhead + working_set <= total - noise`` for the context count yields the per-card
    ceiling: the idle baseline is charged once per planned context, the working set once for the card.

    The working set is a single *typical* (SDXL-class) model, not the largest model the worker may ever load.
    Very large models (Cascade, Flux, Qwen, Z-Image) never co-sample: the scheduler runs them through
    whole-card residency that tears down or pauses sibling contexts just-in-time when one dispatches, so their
    footprint is paid at their dispatch, not reserved at all times. Charging the largest offered model here
    instead would pay that cost continuously and delete the spare contexts a worker needs to preload the next
    model ahead of the dominant typical-model traffic, starving the card between model switches. Sizing to one
    typical working set keeps those preload-ahead contexts and leaves the just-in-time whole-card machinery to
    reclaim for a large model only when one actually runs.

    Unlike :func:`cap_card_process_counts` (the worker-wide shared-RAM cap, which reasons about the pool shared
    across cards) this applies to every card independently, single-GPU included: a single card can be
    over-configured to spawn more inference contexts than its VRAM fits just as easily as one card of a pair.
    It is a spawn-time upper bound only. The runtime device-free governor still down-regulates concurrency
    dynamically within it, so this must never fight that: it never reduces a card below one context (a card
    must keep one to serve at all) and only ever lowers a card below its resolved plan.

    Args:
        per_card_target_processes: The resolved ``target_process_count`` per device index.
        total_vram_mb_by_card: Each card's total VRAM in MB, or None where capacity is unknown (then this cap
            abstains for that card and only the runtime budget gates its loads).
        idle_context_overhead_mb: VRAM one context holds resident with no model loaded (the CUDA/runtime
            baseline), charged once per planned context.
        working_set_footprint_mb: Resident footprint of one typical model actively serving, charged once for
            the card (not once per context, and not the largest model that may ever load).

    Returns:
        The capped ``target_process_count`` per device index (each at most its input, at least 1).
    """
    capped = dict(per_card_target_processes)
    if idle_context_overhead_mb <= 0:
        return capped
    for device_index, total_vram_mb in total_vram_mb_by_card.items():
        if total_vram_mb is None or total_vram_mb <= 0 or device_index not in capped:
            continue
        usable_mb = total_vram_mb - admission_noise_buffer_mb(total_vram_mb) - working_set_footprint_mb
        max_contexts = max(1, int(usable_mb // idle_context_overhead_mb))
        capped[device_index] = min(capped[device_index], max_contexts)
    return capped


@dataclasses.dataclass
class MultiprocessingPrimitives:
    """Multiprocessing primitives created for IPC.

    The GPU-concurrency gates (inference / VAE-decode / sampling-lease semaphores) are held **per card**:
    each driven GPU gets its own so one card's sampling cannot block another's. On a single-GPU host each
    map has exactly one entry keyed by index 0, sized identically to the old single semaphores. The
    process message queue, disk lock, and download-bandwidth semaphore are genuinely shared across
    all cards and stay singular.
    """

    process_message_queue: ProcessQueue
    inference_semaphores: dict[int, InferenceGate]
    disk_lock: Lock_MultiProcessing
    vae_decode_semaphores: dict[int, Semaphore]
    download_bandwidth_semaphore: Semaphore
    """Held by the background download process while it is actively downloading, so the parent can
    coordinate pop policy around WAN-bandwidth contention. Shared (downloads are not per-card)."""
    child_facing_queues: list[ProcessQueue] = dataclasses.field(default_factory=list)
    """Every parent-created multiprocessing ``Queue`` that feeds toward a child, registered at creation.

    A parent-owned ``Queue`` spins up a ``QueueFeederThread`` in the parent; a feeder left mid-send toward a
    dead child reader blocks in ``_send_bytes`` forever, and multiprocessing's atexit join finalizer then
    hangs the whole interpreter exit on it. The parent neutralizes (``cancel_join_thread`` + ``close``) every
    queue in this registry at teardown so the exit stays bounded. Registering at creation keeps the
    neutralization complete no matter how many child-facing queues the worker grows."""

    @classmethod
    def create(
        cls,
        ctx: BaseContext,
        *,
        per_card: dict[int, CardConcurrency],
    ) -> MultiprocessingPrimitives:
        """Create real multiprocessing primitives from a context, one semaphore set per driven card.

        The GPU-concurrency gates are BoundedSemaphores, not plain Semaphores, for a reason that is
        load-bearing for crash recovery: a child acquires these inside its own process, so when it
        dies or hangs the parent must release on its behalf or the slot's concurrency is lost forever
        (a single orphaned inference permit at ``max_threads=1`` wedges the whole worker). The parent
        cannot always know whether the dead child actually held a permit, so it releases
        unconditionally. With a plain Semaphore an over-release would silently raise the ceiling and
        admit more concurrent sampling than configured (an eventual VRAM OOM); a BoundedSemaphore
        instead rejects the over-release with ``ValueError``, making the blind release a safe no-op
        when the child held nothing. The child's own acquire/release stay paired and idempotent, so
        the bound is never hit in normal operation.
        """
        # ctx.Queue(), NOT multiprocessing.Queue(): a Queue has an internal SemLock, and the children
        # are started from this (spawn) ctx. The global multiprocessing module defaults to fork on Linux, so
        # a global Queue() yields a fork-context SemLock that cannot be pickled into a spawn child ("A SemLock
        # created in a fork context is being shared with a process in a spawn context"). The worker happens to
        # dodge this only because _prepare_runtime forces the global start method to spawn; the benchmark
        # never does, so binding to ctx is the real fix.
        process_message_queue = ctx.Queue()
        return cls(
            process_message_queue=process_message_queue,
            # Register every parent-created child-facing queue for teardown neutralization (see the field's
            # doc). The status queue is the only one today; a future one is added here at its creation.
            child_facing_queues=[process_message_queue],
            inference_semaphores={
                index: ResizableInferenceGate(card.inference_semaphore_size, ctx=ctx)
                for index, card in per_card.items()
            },
            disk_lock=Lock_MultiProcessing(ctx=ctx),
            vae_decode_semaphores={
                index: BoundedSemaphore_MultiProcessing(card.vae_decode_semaphore_size, ctx=ctx)
                for index, card in per_card.items()
            },
            download_bandwidth_semaphore=BoundedSemaphore_MultiProcessing(1, ctx=ctx),
        )


sslcontext = ssl.create_default_context(cafile=certifi.where())


# As of 3.11, asyncio.TimeoutError is deprecated and is an alias for builtins.TimeoutError
_async_client_exceptions: tuple[type[Exception], ...] = (TimeoutError, aiohttp.client_exceptions.ClientError, OSError)

if sys.version_info[:2] == (3, 10):
    _async_client_exceptions = (asyncio.exceptions.TimeoutError, aiohttp.client_exceptions.ClientError, OSError)

_caught_signal = False

_DISAGGREGATION_V1_BASELINES: frozenset[str] = frozenset({"stable_diffusion_1", "stable_diffusion_xl"})
"""Baselines whose disaggregated pipeline is validated for v1: SD1.5 and SDXL only.

Resolved from the worker's loaded model reference (never guessed from the model name). Any other family
(SD2, Cascade, Flux, Qwen, Z-Image) stays on the monolithic path, whose whole-job VRAM charges apply."""

_ADAPTER_COUNTER_SAMPLE_SECONDS = 0.5
"""How often the Windows GPU counters are sampled while a card is priced from its adapter counter.

Enumerating the counters costs tens of milliseconds, so it stays on the monitor's thread and coarser than
the governor's tick. The source below it, a child's memory report, arrives every five seconds."""

_ADAPTER_COUNTER_MAX_AGE_INTERVALS = 4
"""How many of the monitor's intervals old a counter sample may be and still describe the card now."""

_DOWNLOAD_RESTART_WINDOW_SECONDS = 600.0
"""Sliding window over which the background download process's automatic restarts are counted."""
_DOWNLOAD_RESTART_MAX_IN_WINDOW = 3
"""How many times the parent auto-restarts a silently-dead download process within the window before giving
up. Past this bound the loss is reported once (edge-triggered) and LoRA/aux advertising is withheld until an
operator restart, so a crash-looping downloader cannot spin the parent forever."""

_STALE_DRIFT_SKIP_LOG_INTERVAL_SECONDS = 30.0
"""Seconds between DEBUG-level "drift skipped, ledger stale" lines per device; the rest go to TRACE.

Drift is evaluated every control-loop tick, so a contributor whose memory report stays stale for any
length of time restates the same skip several times a second. The condition is worth surfacing, its
per-tick repetition is not.
"""

_POOL_TRANSITION_LEDGER_EVENTS: Mapping[TransitionKind, LedgerEventType] = {
    TransitionKind.SEATED: LedgerEventType.MODEL_POOL_SEATED,
    TransitionKind.DEMOTED: LedgerEventType.MODEL_POOL_DEMOTED,
    TransitionKind.RESCUE_ENGAGED: LedgerEventType.MODEL_POOL_RESCUE_ENGAGED,
    TransitionKind.RESCUE_RELEASED: LedgerEventType.MODEL_POOL_RESCUE_RELEASED,
    TransitionKind.DOWNLOAD_PENDING: LedgerEventType.MODEL_POOL_DOWNLOAD_PENDING,
    TransitionKind.DOWNLOAD_READY: LedgerEventType.MODEL_POOL_DOWNLOAD_READY,
}
"""Maps each fixed-pool seat transition kind to the action-ledger event the manager records for it."""

_BYTES_PER_GIGABYTE = 1024**3
"""Bytes in one binary gigabyte, used to turn the pool's gigabyte-valued download budget into a byte budget."""

_POST_PROCESSING_PEAK_MB = 3100.0
"""The single representative post-processing chain cost (MB) the pop-time offer probe prices.

A measured lane peak (~3.1GB for a 4x ESRGAN pass at 1024px). At pop time the job is unknown, so the offer asks
the arbiter about this one figure. Dispatch prices each real chain through hordelib's estimate instead."""

TERMINAL_FAULT_BREAKER_THRESHOLD = 3
"""Terminal generation faults within the window that trip the worker's fault-rate breaker.

The horde force-sets maintenance on a worker that drops too many jobs, and it does so on its own count, with
no regard for whether the worker has noticed. The per-model quarantine catches storms attributable to one
checkpoint; this breaker is the generic backstop for the rest (and for the burst of non-retryable faults a
quarantine sweep itself emits), so the worker stops taking work on its own terms before the server does it
for the worker."""

TERMINAL_FAULT_BREAKER_WINDOW_SECONDS = 600.0
"""Sliding window the terminal faults are counted over.

Wide enough to catch a poison condition that surfaces once per job dispatch rather than in a tight burst,
narrow enough that a worker faulting the occasional job over an hour never accumulates a trip."""

TERMINAL_FAULT_BREAKER_COOLDOWN_SECONDS = 300.0
"""How long a first trip pauses new job pops.

Long enough for the accepted backlog to drain and for the horde to reissue the affected work elsewhere,
short enough that a worker recovering from a transient condition is back earning within one pop cycle."""

TERMINAL_FAULT_BREAKER_MAX_COOLDOWN_SECONDS = 1800.0
"""Ceiling on the escalated cooldown, so a persistent condition can never pause the worker indefinitely.

Every pause is bounded and lifts on time regardless of whether the condition cleared: the worker re-trips
if the faults continue, which is a diagnosable repeating signal, where an unbounded hold would be a silent
worker no operator can distinguish from a wedge."""

TERMINAL_FAULT_BREAKER_ESCALATION_DECAY_SECONDS = 3600.0
"""Quiet period after a trip that resets the cooldown escalation to its base.

A re-trip inside this period doubles the cooldown (a condition the first pause did not resolve deserves a
longer one); a worker that goes this long without tripping has demonstrated the condition passed, so the
next trip starts from the base cooldown rather than inheriting an old escalation."""

BUDGET_DEPENDENT_FLAGS: tuple[tuple[str, Callable[[reGenBridgeData], bool]], ...] = (
    ("whole_card_exclusive_residency", lambda bridge_data: bridge_data.whole_card_exclusive_residency),
    ("whole_card_residency_safety_off_gpu", lambda bridge_data: bridge_data.whole_card_residency_safety_off_gpu),
    ("overbudget_exclusive_mode", lambda bridge_data: bridge_data.overbudget_exclusive_mode),
)
"""Config flags whose behaviour exists only while the measured VRAM/RAM budget is active, each with its reader.

Each governs a placement decision the budget's arithmetic drives, so with ``enable_vram_budget`` false none of
them is ever consulted. Listed here so the startup disclosure can name the ones an operator explicitly turned
on, which is otherwise a silent no-op with no diagnosable symptom."""

SERVER_MAINTENANCE_CLEAR_BACKOFF_SECONDS = (600.0, 1800.0, 3600.0)
"""Delays between successive attempts to clear horde-forced maintenance, measured from when it engaged.

The first delay is long enough for the remedy that answered the drop storm (a model quarantine, a fault-rate
pause) to have taken effect and for the horde to have reissued the dropped work elsewhere, so the worker
rejoins with the cause already gone rather than immediately re-earning the pause. Successive delays widen
because a clear that did not stick is evidence the worker is not yet fit."""

SERVER_MAINTENANCE_CLEAR_MAX_INTERVAL_SECONDS = 21600.0
"""Ceiling on the interval between clear attempts, including escalation.

The schedule settles here instead of stopping: a worker that gives up on rejoining is a worker an operator
must notice and rescue by hand, which is the outcome this exists to prevent. Retrying every few hours costs
one API call and leaves the worker able to recover from a condition that clears long after it engaged."""

SERVER_MAINTENANCE_RETRIP_WINDOW_SECONDS = 1800.0
"""How soon after a successful auto-clear a re-forced maintenance counts as the same unresolved condition.

Inside this window the worker rejoined and was pushed straight back out, so the next episode's attempts are
spaced at double the interval rather than repeating a clear the horde has already reversed."""

SERVER_MAINTENANCE_ESCALATION_DECAY_SECONDS = 3600.0
"""Healthy stretch after an auto-clear that resets the interval escalation to its base.

A worker that popped jobs this long before the horde forced maintenance again has demonstrated the earlier
condition passed, so the new episode is treated as unrelated to the old one."""

SERVER_MAINTENANCE_MAX_CLEAR_ESCALATION = 8
"""Bound on the doubling exponent the re-trip escalation applies to the attempt interval.

The interval ceiling is reached long before this, so the bound exists only to keep the exponent finite
across a worker the horde re-forces many times over a long run."""

SERVER_MAINTENANCE_HEARTBEAT_INTERVAL_SECONDS = 600.0
"""How often the worker restates that it is in horde maintenance.

The pop rejection is logged once and the periodic status print is suppressed while maintenance holds, so
without this line an episode is indistinguishable in the log from a dead pop loop for as long as it lasts."""

SERVER_MAINTENANCE_FAULT_QUIET_SECONDS = 180.0
"""Quiet stretch since the last terminal job fault before the worker considers itself fit to rejoin.

Rejoining with a fault still in living memory offers the horde work the worker is still dropping, which
re-earns the pause. This is a remediation check rather than a timer: the cause is expected to have been
removed (quarantined model, breaker pause) and the quiet is the evidence."""


POP_LIVENESS_WARN_SECONDS = 60.0
"""How long the worker may go without a pop attempt reaching the horde before it says so.

Long enough that no ordinary gate (a full queue, the pop-frequency interval, a brief backlog) trips it, and
short enough that an operator watching a live worker learns of a silent intake path within a minute."""

POP_LIVENESS_ERROR_SECONDS = 300.0
"""Silence past which a held intake path is treated as a wedge rather than a slow patch.

At this point the worker has served nothing for minutes with no governor and no pause to account for it, so
the condition is escalated from a notice to an error."""

POP_LIVENESS_QUEUE_FULL_GATE = PopGate.QUEUE_FULL
"""The pop gate the popper records when the local queue is already at its configured depth."""

POP_LIVENESS_FROZEN_QUEUE_SECONDS = 120.0
"""How long a full local queue may go without dispatching or completing anything before it is a stall.

A full queue is the ordinary shape of a busy worker and explains why no pop reaches the horde, so on its own
it is not a condition worth reporting. What makes it one is the queue no longer moving: nothing dispatched
and nothing completed for the whole span while every slot sits idle. Two minutes is far longer than any
single job's turnaround, and comfortably ahead of the recovery escalation that acts on a held gate, so the
disclosure reaches the operator before the remedies start."""

POP_LIVENESS_NON_EXPLAINING_GOVERNORS: frozenset[str] = frozenset({"pop_error_backoff"})
"""Governor spells the pop-liveness sentinel must not accept as an explanation for absent pop attempts.

Error backoff slows pops to a few seconds per attempt and never stops them, so it cannot account for a
minute of silence; and its spell only closes when an attempt completes, so a failed pop followed by a
latched gate would otherwise hold it open and mute the sentinel for exactly the wedges it exists to
disclose."""


class HordeWorkerProcessManager:
    """Manages and controls processes to act as a horde worker."""

    _runtime_config: RuntimeConfig
    _api_sessions: ApiSessions
    _model_metadata: ModelMetadata

    @property
    def bridge_data(self) -> reGenBridgeData:
        """The bridge data for this worker."""
        return self._runtime_config.bridge_data

    @bridge_data.setter
    def bridge_data(self, value: reGenBridgeData) -> None:
        self._runtime_config.update(value)

    horde_model_reference_manager: ModelReferenceManager | None
    """The model reference manager for this worker. None only when a pre-loaded reference was injected."""

    max_inference_processes: int
    """The maximum number of inference processes that can be active. This is not the number of jobs that
    can run at once. Use `max_concurrent_inference_processes` to control that behavior."""

    _max_concurrent_inference_processes: int
    """The provisioned concurrency *ceiling* (the size the inference semaphore was created for). \
        The live effective cap is exposed by the ``max_concurrent_inference_processes`` property."""

    @property
    def max_concurrent_inference_processes(self) -> int:
        """The live concurrent-inference cap (effective ``max_threads``), adjustable at runtime."""
        return self._runtime_config.effective_max_threads

    max_safety_processes: int
    """The maximum number of safety processes that can run at once."""

    total_ram_bytes: int
    """The total amount of RAM on the system."""

    @property
    def total_ram_megabytes(self) -> int:
        """The total amount of RAM on the system in megabytes."""
        return self.total_ram_bytes // 1024 // 1024

    @property
    def total_ram_gigabytes(self) -> int:
        """The total amount of RAM on the system in gigabytes."""
        return self.total_ram_bytes // 1024 // 1024 // 1024

    target_ram_overhead_bytes: int
    """The target amount of RAM to keep free."""

    target_vram_overhead_bytes_map: Mapping[int, int] | None = None

    @property
    def max_queue_size(self) -> int:
        """The maximum number of jobs that can be queued."""
        return self.bridge_data.queue_size

    @property
    def current_queue_size(self) -> int:
        """The current number of jobs queued for inference."""
        return self._job_tracker.current_queue_size

    @property
    def target_ram_bytes_used(self) -> int:
        """The target amount of RAM to use."""
        return self.total_ram_bytes - self.target_ram_overhead_bytes

    def get_process_total_ram_usage(self) -> int:
        """Return the total amount of RAM used by all processes."""
        total = 0
        for process_info in self._process_map.values():
            total += process_info.ram_usage_bytes
        return total

    _job_tracker: JobTracker
    """Tracks all job collections, locks, and job lifecycle state."""

    _process_lifecycle: ProcessLifecycleManager
    """Manages process start, stop, replace, and hung-process detection."""

    @property
    def num_jobs_total(self) -> int:
        """The total number of jobs across all live stages."""
        return self._job_tracker.num_jobs_total

    session_start_time: float = 0
    """The time at which the session started in epoch time."""

    @property
    def stable_diffusion_reference(self) -> dict[str, ImageGenerationModelRecord] | None:
        """The class which contains the list of models from horde_model_reference."""
        return self._model_metadata.reference

    @stable_diffusion_reference.setter
    def stable_diffusion_reference(self, value: dict[str, ImageGenerationModelRecord] | None) -> None:
        self._model_metadata.set_reference(value)

    def get_model_baseline(self, model_name: str) -> KNOWN_IMAGE_GENERATION_BASELINE | str | None:
        """Return the baseline of the model."""
        return self._model_metadata.get_baseline(model_name)

    @property
    def horde_client_session(self) -> AIHordeAPIAsyncClientSession:
        """The context manager for the horde sdk client."""
        return self._api_sessions.require_horde_client_session()

    @horde_client_session.setter
    def horde_client_session(self, value: AIHordeAPIAsyncClientSession) -> None:
        self._api_sessions.set_horde_client_session(value)

    user_info: UserDetailsResponse | None = None
    """The user info for the user that this worker is logged in as."""

    _process_map: ProcessMap
    """Shared by reference with all sub-managers. Created once; never reassigned after __init__."""

    _horde_model_map: HordeModelMap

    _component_residency_map: ComponentResidencyMap
    """Per-process view of the components each child holds resident in its RAM component cache.

    Shared by reference: the message dispatcher updates it from memory reports, the process lifecycle expires
    a dead/recycled process's entry, and the popper reads the staged-checkpoint set from it."""

    _device_map: TorchDeviceMap
    """A mapping (dict) of device IDs to TorchDeviceInfo objects. Contains some helper methods."""

    _loop_interval: float = 0.10
    """The number of seconds to wait between each loop of the main process (inter process management) loop.

    A tick sleeps this interval twice plus a half, so a child's message waits up to two and a half intervals
    before the parent acts on it, and a sampler handoff crosses several such hops (result in, next dispatch,
    primed, cleared). The interval is the floor on that hop latency; the loop's own work is small beside it.
    """

    _CARD_EARNING_SNAPSHOT_REFRESH_SECONDS: float = CARD_EARNING_READ_REUSE_SECONDS
    """How long the snapshot's card earning figures are reused before they are read again.

    The read walks every retained bucket for every card and model, which takes several milliseconds on a full
    day of figures and tens of milliseconds on a worker that served many models on several cards. A snapshot is
    built up to twice a second while a job samples. The figures are sums over a day in 15-minute buckets, so a
    display that is ten seconds old shows the same picture. A window restart is shown at the next snapshot."""

    _ELIGIBLE_MAX_TICK_DT_SECONDS: float = 5.0
    """Upper bound on the wall-time a single control tick may credit to the eligible-seconds clock.

    Ticks run many times a second, so a gap far larger than this means the parent loop stalled; clamping
    keeps a stall from dumping a spurious burst of "productive" time into the kudos/hr denominator."""

    _sleep: Callable[[float], Awaitable[None]]
    """Pacing sleep used by the control loop. Defaults to asyncio.sleep; tests inject a no-op
    so the loop can be driven tick-by-tick without wall-clock delays."""
    _api_get_user_info_interval = 15
    """The number of seconds to wait between each fetch of the user info."""

    _last_get_user_info_time: float = 0
    """The time at which the user info was last fetched."""

    _process_message_queue: ProcessQueue
    """A queue of messages sent from child processes."""

    _card_runtimes: dict[int, CardRuntime]
    """Per-card runtime plan keyed by stable device index: each card's effective config, concurrency
    semaphores, and process count. A single-GPU host has one entry (index 0) sized as before."""

    _disk_lock: Lock_MultiProcessing
    """A lock to prevent multiple processes from accessing the disk at once."""

    _lru: LRUCache
    """A simple LRU cache. This is used to keep track of the most recently used models."""

    _amd_gpu: bool
    """Whether or not the GPU is an AMD GPU."""

    _directml: int | None
    """ID of the potential directml device."""

    def __init__(
        self,
        *,
        ctx: BaseContext,
        bridge_data: reGenBridgeData,
        horde_model_reference_manager: ModelReferenceManager | None,
        target_ram_overhead_bytes: int = 9 * 1024 * 1024 * 1024,
        target_vram_overhead_bytes_map: Mapping[int, int] | None = None,  # FIXME
        max_safety_processes: int = 1,
        amd_gpu: bool = False,
        directml: int | None = None,
        supervisor_connection: Connection | None = None,
        system_resources: SystemResources | None = None,
        mp_primitives: MultiprocessingPrimitives | None = None,
        skip_api_init: bool = False,
        stable_diffusion_reference: dict[str, ImageGenerationModelRecord] | None = None,
        process_entry_points: ProcessEntryPoints | None = None,
        canned_job_source: CannedJobSource | None = None,
        canned_alchemy_source: CannedAlchemySource | None = None,
        canned_text_source: CannedTextSource | None = None,
        enable_background_downloads: bool = False,
        max_threads_ceiling: int | None = None,
    ) -> None:
        """Initialise the process manager.

        Args:
            ctx: The multiprocessing context to use.
            bridge_data: The bridge data for this worker.
            horde_model_reference_manager: The model reference manager for this worker. May only be None \
                when a pre-loaded `stable_diffusion_reference` is provided (bridge data reloads from disk \
                are then disabled).
            target_ram_overhead_bytes: The target amount of RAM to keep free.
            target_vram_overhead_bytes_map: The target amount of VRAM to keep free.
            max_safety_processes: The maximum number of safety processes that can run at once.
            amd_gpu: Whether or not the GPU is an AMD GPU.
            directml: ID of the potential directml device.
            supervisor_connection: When launched by a supervising frontend (the TUI), the worker's \
                end of the duplex pipe. State snapshots are pushed and control commands drained over \
                it. None for the standard headless run.
            system_resources: Pre-detected system resources. If None, auto-detects via torch/psutil.
            mp_primitives: Pre-created multiprocessing primitives. If None, creates real ones from ctx.
            skip_api_init: If True, skip the remove_maintenance API call during init.
            stable_diffusion_reference: Pre-loaded model reference. If None, fetches from ModelReferenceManager.
            process_entry_points: Multiprocessing targets for child processes. If None, uses the real \
                (hordelib-backed) entry points. Test harnesses can inject fakes here.
            canned_job_source: Source of predetermined jobs used when `dry_run_skip_api` is set. \
                If None, an endlessly-cycling default scenario is used.
            canned_text_source: Source of predetermined text generations; when set, the text flow pops \
                from it and records submits locally instead of reaching the horde. \
            canned_alchemy_source: Source of predetermined alchemy forms; when set, the alchemy \
                coordinator pops from it and records submits locally instead of touching the API.
            enable_background_downloads: If True, start a background download process that reports \
                on-disk model availability and fetches missing models, gating pops and inference \
                startup on disk presence. Off by default (tests/harness pre-load everything).
            max_threads_ceiling: The largest concurrent-inference count this session may scale to. \
                The IPC semaphores are provisioned for this many slots, and runtime thread changes \
                (config reload, supervisor command) are clamped to it. Defaults to ``max_threads`` \
                (no runtime growth beyond the configured value); the benchmark raises it.
        """
        self.session_start_time = time.time()
        self._state = WorkerState()
        self._worker_details_by_workload = {}
        self._main_loop_finished = threading.Event()
        """Set only after the gathered asyncio main loop returns.

        ``WorkerState.shut_down`` proves child teardown, not process-level completion: a sibling coroutine can
        still be blocked in I/O. The shutdown backstop therefore keys off this stronger boundary.
        """
        # Recovery-triggered shutdown uses the ordinary bounded cleanup path. Its typed disposition is retained
        # here because the run record and outer entry point both consume the same process-exit contract; it is
        # deliberately not inferred from mutable shutdown flags shared by the worker's collaborators.
        self._recovery_disposition = RecoveryDisposition.CONTINUE_IN_PROCESS
        self._sleep = asyncio.sleep

        ceiling = max(bridge_data.max_threads, max_threads_ceiling if max_threads_ceiling is not None else 0)
        self._runtime_config = RuntimeConfig(initial=bridge_data, max_threads_ceiling=ceiling)
        self._capacity_change: CapacityChangeResult | None = None
        self._config_revision = 0
        self._api_sessions = ApiSessions()
        self._model_metadata = ModelMetadata()
        self._model_availability = ModelAvailability()
        self._desired_state = DesiredState()
        self._enable_background_downloads = enable_background_downloads
        # Liveness bookkeeping for the singleton background download process, which lives outside the process
        # map and so is not swept by the hung-process logic. Monotonic timestamps of the parent's automatic
        # restarts (windowed), an edge-trigger so a single death is reported once, and an edge-trigger so the
        # give-up notice past the crash-loop bound is not repeated every tick.
        self._download_restart_times: list[float] = []
        self._download_death_reported = False
        self._download_giveup_reported = False
        # Periodic, parent-owned reference refresh: subprocesses never download references, so the
        # parent re-downloads on this cadence and tells every subprocess to reload from disk. The same
        # reload also re-reads lora.json/ti.json, which is how cross-process LoRa/TI downloads become
        # visible without a restart.
        self._last_reference_refresh = time.time()
        self._reference_refresh_in_progress = False
        self._pending_reference_reload_broadcast = False
        # A publish of the beta records that left a category unwritten is retried on the pending provider's
        # cache cadence, so children are not left on empty beta categories until the next full refresh.
        self._pending_publish_incomplete = False
        self._last_pending_publish = 0.0
        logger.debug(f"Custom Models to load: {bridge_data.custom_models}")

        self.horde_model_reference_manager = horde_model_reference_manager

        self._bridge_data_reloader = BridgeDataReloader(
            state=self._state,
            bridge_data_provider=lambda: self.bridge_data,
            model_reference_manager_provider=lambda: self.horde_model_reference_manager,
            apply_bridge_data=self._apply_reloaded_bridge_data,
            enable_performance_mode=self.enable_performance_mode,
            shutdown_callback=self._shutdown,
        )

        self._process_map = ProcessMap({})
        self._horde_model_map = HordeModelMap(root={})
        self._component_residency_map = ComponentResidencyMap()

        self.max_safety_processes = max_safety_processes

        # This attribute is the provisioned concurrency *ceiling* (semaphore size). The live
        # effective cap is read via the max_concurrent_inference_processes property below.
        self._max_concurrent_inference_processes = ceiling

        self._amd_gpu = amd_gpu
        self._directml = directml

        self._job_tracker = JobTracker()

        self.target_vram_overhead_bytes_map = target_vram_overhead_bytes_map  # TODO

        # An injected inventory describes cards this host may not have (a simulated run states its own device
        # map and capacities), so this host's NVML readings do not describe them. The device-wide readers
        # consult this before reporting a figure; see ``_device_used_mb``.
        self._device_inventory_is_injected = system_resources is not None
        if system_resources is None:
            system_resources = SystemResources.detect()

        self.total_ram_bytes = system_resources.total_ram_bytes
        # Restrict to the cards this worker drives (all detected unless gpu_device_indices opts into a subset).
        self._device_map = _select_driven_devices(
            system_resources.device_map,
            self.bridge_data.gpu_device_indices,
        )
        # The startup context measurement of each driven card, published on the snapshot. A card the worker
        # does not drive is left out, because none of its work is checked against the figures.
        driven_card_indices = set(self._device_map.root)
        self._startup_context_selections: list[SelectedContextReading] = [
            selection
            for selection in system_resources.context_readings
            if selection.accelerator.index in driven_card_indices
        ]
        self._startup_context_readings_cache: list[StartupContextReading] | None = None
        self._startup_context_readings_override_mb: int | None = None
        if self._text_backend_is_managed():
            self._device_map = _exclude_text_backend_device(self._device_map, self.bridge_data.text_gpu_device_index)
        logger.debug(f"Driving device indices: {sorted(self._device_map.root)}")

        # System RAM the worker keeps free. Computed before the runtime plan so the per-card process-count
        # cap can size the resident-context count against the rest of the shared pool.
        self.target_ram_overhead_bytes = min(int(self.total_ram_bytes / 2), 9 * 1024 * 1024 * 1024)

        effective_configs = resolve_all_effective_gpu_configs(self.bridge_data, sorted(self._device_map.root) or [0])
        configured_models = fleet_image_models(effective_configs.values())
        logger.debug(f"Models to load: {configured_models}")
        if any_offered_model_wants_whole_card(configured_models):
            if self.total_ram_bytes < (24 * 1024 * 1024 * 1024):
                raise ValueError(
                    "A configured model requires the whole GPU (e.g. Flux, Stable Cascade), but total system RAM "
                    "is less than 24GB, which is not enough to run the worker with it. Remove it from your "
                    "`models_to_load` or add it to your `models_to_skip`.",
                )

            self.target_ram_overhead_bytes = min(self.target_ram_overhead_bytes, int(20 * 1024 * 1024 * 1024 / 2))

        # Reserve additional RAM for co-hosted worker roles (an alchemist's in-worker CLIP/BLIP, a scribe's text
        # model) so the per-card process-count cap does not size resident contexts as if the whole pool were
        # theirs. Clamped so the reserve never claims more than 75% of RAM (always leaving room for at least one
        # inference context): the summed image + co-tenant footprint over-committing the shared pool is what
        # drove the observed OS OOM kill on a box running a dreamer, an alchemist, and a scribe together.
        co_tenant_reserve = co_tenant_ram_reserve_bytes(self.bridge_data)
        if co_tenant_reserve > 0:
            self.target_ram_overhead_bytes = min(
                self.target_ram_overhead_bytes + co_tenant_reserve,
                int(self.total_ram_bytes * 0.75),
            )
            logger.debug(
                f"Reserving an additional {co_tenant_reserve / 1024 / 1024 / 1024:.1f} GB RAM for co-hosted "
                f"worker roles (alchemist/scribe); target RAM overhead now "
                f"{self.target_ram_overhead_bytes / 1024 / 1024 / 1024:.1f} GB.",
            )

        if self.target_ram_overhead_bytes > self.total_ram_bytes:
            raise ValueError(
                f"target_ram_overhead_bytes ({self.target_ram_overhead_bytes}) is greater than "
                f"total_ram_bytes ({self.total_ram_bytes})",
            )

        # Per-card GPU denoise clearance controllers, populated by :meth:`_build_card_runtimes` below only when
        # the clearance lease is enabled. Empty otherwise, so the per-tick advance is a no-op. Declared here
        # (before the build) so the attribute always exists.
        self._clearance_controllers: dict[int, ClearanceController] = {}
        # Cards whose clearance controller raised during a step and was disarmed, so the failure is reported
        # once (edge-triggered) rather than every tick. Cleared whenever the controllers are rebuilt.
        self._clearance_disarmed_devices: set[int] = set()

        # Build the per-card runtime plan (effective config + concurrency sizes + per-card semaphores) and,
        # unless a test injected them, the multiprocessing primitives sized for it. A single-GPU host yields
        # a one-entry map whose process count and semaphore sizes equal the old global computation, so the
        # total process count and LRU capacity stay identical for one card.
        self._card_runtimes, mp_primitives = self._build_card_runtimes(
            effective_configs=effective_configs,
            ctx=ctx,
            mp_primitives=mp_primitives,
            max_threads_ceiling=ceiling,
        )

        self.max_inference_processes = sum(card.target_process_count for card in self._card_runtimes.values())
        logger.debug(f"Max inference processes: {self.max_inference_processes}")

        self._lru = LRUCache(self.max_inference_processes)

        # Multi-GPU is auto-all by default, so a host that previously only used card 0 now drives every
        # card under this one identity. Warn prominently in that auto-detected case (not when the operator
        # explicitly chose the cards) so anyone still running a separate worker per card notices and opts out.
        if len(self._card_runtimes) > 1 and self.bridge_data.gpu_device_indices is None:
            logger.warning(
                f"Multi-GPU: auto-detected {len(self._card_runtimes)} GPUs (indices "
                f"{sorted(self._card_runtimes)}); this single worker identity now drives all of them under "
                "one name and one job queue. If you run a separate worker per card, set gpu_device_indices "
                "(or pass --gpu-device-indices) to pin this worker to specific card(s).",
            )

        # The legacy --directml=N flag is inherently a single-device selection, so it stays authoritative:
        # every inference process targets that one adapter. Multi-GPU DirectML is instead opted into via
        # gpu_device_indices *without* --directml, where each card derives its own --directml index. Warn so
        # an operator on a multi-adapter DirectML box is not surprised that the explicit flag pins them all.
        if self._directml is not None and len(self._card_runtimes) > 1:
            logger.warning(
                f"--directml={self._directml} selects a single DirectML adapter, so all "
                f"{len(self._card_runtimes)} driven cards' inference processes will target adapter "
                f"{self._directml}. For multi-GPU DirectML, omit --directml and set gpu_device_indices to "
                "the adapter indices instead.",
            )

        self._log_resource_budget_posture()

        self._status_message_frequency = bridge_data.stats_output_frequency

        logger.debug(f"Total RAM: {self.total_ram_bytes / 1024 / 1024 / 1024} GB")
        logger.debug(f"Target RAM overhead: {self.target_ram_overhead_bytes / 1024 / 1024 / 1024} GB")

        self.enable_performance_mode()

        if not skip_api_init and self.bridge_data.remove_maintenance_on_init:
            try:
                self.remove_maintenance()
            except Exception as e:
                logger.warning(e)
                logger.warning("Error trying to unset maintenance. Did this worker not exist yet?")

        # The per-card inference / VAE / sampling-lease semaphores live on self._card_runtimes (built
        # above); only the genuinely shared primitives are read out here.
        self._process_message_queue = mp_primitives.process_message_queue
        self._child_facing_queues = mp_primitives.child_facing_queues
        self._disk_lock = mp_primitives.disk_lock
        self._download_bandwidth_semaphore = mp_primitives.download_bandwidth_semaphore

        # Take ownership of child OS pids so a parent that died hard can have its orphaned children
        # reaped on the next startup. Disabled under test: it touches real OS processes and a shared
        # on-disk registry, neither of which belongs in CI. The registry itself is unit-tested directly.
        self._owned_registry: OwnedProcessRegistry | None = None
        if not os.environ.get("AI_HORDE_TESTING"):
            owned_registry = OwnedProcessRegistry()
            self._owned_registry = owned_registry
            reaped = owned_registry.reap_orphans_from_previous_run()
            if reaped:
                logger.warning(
                    f"Reaped {len(reaped)} orphaned child process(es) left by a previous run: {reaped}",
                )

        # Self-audited record of lifecycle actions, for post-mortems of a hang/crash. Always kept in
        # memory (so the timeout diagnostics dump works); mirrored to a JSONL file only outside tests.
        ledger_path = None if os.environ.get("AI_HORDE_TESTING") else (default_app_state_dir() / "action_ledger.jsonl")
        self._action_ledger = ActionLedger(path=ledger_path)
        # One committed-VRAM/RAM reserve ledger shared by every workload flow (image generation,
        # post-processing, and alchemy today; audio/video later), so they account for one another's
        # in-flight cost and cannot independently admit against the same free VRAM.
        self._reserve_ledger = CommittedReserveLedger()

        self._process_lifecycle = ProcessLifecycleManager(
            ctx=ctx,
            process_map=self._process_map,
            horde_model_map=self._horde_model_map,
            component_residency_map=self._component_residency_map,
            job_tracker=self._job_tracker,
            process_message_queue=self._process_message_queue,
            child_facing_queues=self._child_facing_queues,
            card_runtimes=self._card_runtimes,
            disk_lock=self._disk_lock,
            download_bandwidth_semaphore=self._download_bandwidth_semaphore,
            gpu_sampling_lease_enabled=self.bridge_data.gpu_sampling_lease_enabled,
            gpu_sampling_lease_two_phase=self.bridge_data.gpu_sampling_lease_two_phase is True,
            runtime_config=self._runtime_config,
            max_safety_processes=self.max_safety_processes,
            amd_gpu=self._amd_gpu,
            directml=self._directml,
            # The lifecycle manager owns the hard timeout of an already-started shutdown. That cleanup must be
            # unconditional; it is distinct from SOS recovery's restart-gated terminal rung below.
            abort_callback=lambda: self._abort(),
            state=self._state,
            entry_points=process_entry_points,
            owned_registry=self._owned_registry,
            action_ledger=self._action_ledger,
            # Lazy: the scheduler is constructed after this manager, so bind through self at call time.
            wddm_paging_victims_provider=lambda max_age: self._inference_scheduler.wddm_paging_victim_shared_mb_by_pid(
                max_age,
            ),
            # The last-rung kill's device-level gates: how long a card has been continuously SATURATED and
            # whether the verified reclaim ladder has exhausted itself on it. Bound lazily through self.
            device_saturation_duration_provider=lambda device_index: self._device_saturation_duration_seconds(
                device_index,
            ),
            saturation_unresolved_provider=lambda device_index: self._reclaim_ladder.is_saturation_unresolved(
                device_index,
            ),
            device_reading_provider=lambda device_index: self.latest_device_reading(device_index),
            device_governor_state_provider=lambda device_index: self._governor_states_by_device.get(
                device_index,
                GovernorState.HEALTHY,
            ),
            gpu_start_context_mb_provider=lambda: self._inference_scheduler.resolved_context_constant_mb(),
            # Bound lazily through self: the clearance controllers are built after this manager. The registrar
            # hands each freshly spawned child's clearance proxy to its card's controller; the replaced
            # notifier discards a dead child's grant state.
            clearance_proxy_registrar=self._register_clearance_proxy,
            clearance_child_replaced_notifier=self._note_clearance_child_replaced,
            clearance_held_seconds_provider=lambda process_id: (
                self._inference_scheduler.clearance_held_seconds_for_process(
                    process_id,
                )
            ),
        )

        # What each model earns per card second. The manager owns it and saves it at shutdown. The scheduler
        # feeds its card time each tick and the run metrics credit its kudos as records fold. It persists beside
        # the performance model. Under test it stays in memory, as the performance model does.
        self._card_earning = CardEarningAccumulator(
            max_tick_seconds=self._ELIGIBLE_MAX_TICK_DT_SECONDS,
            settings=self._capacity_workload_settings(),
            path=None if os.environ.get("AI_HORDE_TESTING") else default_app_state_dir() / CARD_EARNING_FILENAME,
        )
        self._card_earning_snapshot_cache: CardEarningSnapshot | None = None
        self._card_earning_snapshot_built_at: float = 0.0
        self._card_earning_snapshot_restart: CardEarningRestart | None = None

        # Built before the collaborators that record on its event ring, and before the stats-export and
        # session-start calls below that need the rest of the manager's configuration.
        self._run_metrics = WorkerRunMetrics(
            baseline_resolver=self._safe_model_baseline,
            card_earning=self._card_earning,
        )

        self._download_coordinator = ModelDownloadCoordinator(
            state=self._state,
            process_map=self._process_map,
            process_lifecycle=self._process_lifecycle,
            model_availability=self._model_availability,
            desired_state=self._desired_state,
            bridge_data_provider=lambda: self.bridge_data,
            stable_diffusion_reference_provider=lambda: self.stable_diffusion_reference,
            enable_background_downloads=self._enable_background_downloads,
            configured_models_provider=self._fleet_image_models,
            pool_pending_models_provider=lambda: self._model_pool.pending_download_models(),
            on_event=self._run_metrics.record_event,
        )

        self._aux_prefetch_coordinator = AuxPrefetchCoordinator(
            job_tracker=self._job_tracker,
            state=self._state,
            prefetch_sender=self._process_lifecycle.request_aux_prefetch,
            download_timeout_provider=self._aux_prefetch_download_timeout,
            pin_sender=self._process_lifecycle.request_aux_pin_update,
            in_flight_provider=self._aux_prefetch_in_flight_downloads,
        )

        self._message_dispatcher = MessageDispatcher(
            process_map=self._process_map,
            horde_model_map=self._horde_model_map,
            job_tracker=self._job_tracker,
            process_message_queue=self._process_message_queue,
            runtime_config=self._runtime_config,
            model_metadata=self._model_metadata,
            action_ledger=self._action_ledger,
            reserve_ledger=self._reserve_ledger,
            on_unload_vram=self.unload_models_from_vram,
            state=self._state,
            aux_hold_provider=self._aux_prefetch_coordinator.job_ids_with_live_deadlines,
        )
        # The deadlock diagnostics argue about how full the card is, so they read the same device-level
        # figure admission does rather than the children's paging-inflated view of it.
        self._message_dispatcher.set_device_reading_provider(
            lambda device_index: self.latest_device_reading(device_index)
        )
        # A shared child-to-parent channel that has wedged a physical read (a torn frame, a stalled writer
        # lock) is unrecoverable in place because every child inherits the same queue; the only correct
        # terminal is a loud abort and restart onto a fresh channel.
        self._message_dispatcher.set_channel_corruption_handler(self._restart_after_message_channel_corruption)
        # An end path holds the control loop while it waits on a child, so it asks the reader to keep draining
        # the channel: a child that cannot write what it queued cannot exit, and is then killed mid-frame.
        self._process_lifecycle.set_channel_drain_requester(self._message_dispatcher.request_channel_drain)
        # The dispatcher decodes each memory report's component-residency snapshot into this shared map.
        self._message_dispatcher.set_component_residency_map(self._component_residency_map)

        # Persistent opt-in: begin session-scoped stats export for the whole run without a dashboard toggle.
        # The runtime SET_STATS_EXPORT command still overrides this for the session either way. Strict-bool
        # so a Mock bridge_data under test (whose every attribute is truthy) does not spuriously enable it;
        # the real config field is a plain bool, so this is identical for a live worker.
        if self.bridge_data.stats_export_enabled is True:
            import horde_worker_regen

            self._run_metrics.set_stats_export(True, worker_version=horde_worker_regen.__version__)
            self._run_metrics.record_session_start(config=self._stats_config_snapshot())
        self._session_end_recorded = False
        self._session_end_reason: str | None = None

        # Measure real GPU core uptime (the duty cycle) for the whole worker session, not just the
        # benchmark. One sampler per driven card, because a worker driving several cards has one duty
        # cycle per card; the worker-wide figures are reductions over those. A coarse 1s poll is plenty
        # for the rolling-window trend and threshold logs and is far cheaper than the benchmark's 0.1s
        # sampler. It no-ops on CPU/fake/non-NVIDIA backends (no telemetry -> no thread), so creating it
        # here is always safe.
        self._gpu_sampler = GpuUtilizationSamplers(sorted(self._card_runtimes) or [0], interval_seconds=1.0)
        # Direct WDDM demand-paging telemetry: per-process GPU shared-segment usage, the signal the
        # driver cannot fake when the card is over-subscribed (measured free VRAM and core utilization
        # both read healthy in that regime). No-ops on non-Windows hosts and on any PDH failure (no
        # thread, latest() stays None), so creating it here is always safe on every backend.
        self._wddm_paging_monitor = WddmPagingMonitor()
        self._last_wddm_sample_timestamp = 0.0
        self._wddm_elevated_streak = 0
        self._wddm_paging_active = False
        # The device-free governor: a debounced read of NVML device-level free VRAM per card, the only
        # truthful proximity-to-cliff signal under WDDM (per-process reads lie once the driver demotes an
        # allocator to system memory). PRESSURE holds new VRAM growth; SATURATED runs reclaim. Sampled on
        # the same monitor tick that drives the WDDM paging verdict. No-ops on hosts without NVML (the free
        # read returns None, so no card is ever governed).
        self._device_free_governor = DeviceFreeGovernor()
        self._governor_states_by_device: dict[int, GovernorState] = {}
        self._last_device_reading_by_device: dict[int, DeviceMemoryReading] = {}
        self._nvml_answered_devices: set[int] = set()
        self._reading_sources_announced: dict[int, set[DeviceMemorySourceKind]] = {}

        # The control types each image-utilities lane process can currently annotate, keyed by its process
        # id, learned from the lane's availability snapshots. The pre-annotation scan keys on the union of
        # these; an entry is pruned when its process leaves the map so a dead lane never appears servable.
        self._annotator_servable_types: dict[int, frozenset[str]] = {}
        # The control types each lane process reported as still priming in its latest snapshot. A lane accepts
        # requests before its detectors are primed, so an early snapshot's servable set is a subset of the final one.
        self._annotator_warming_types: dict[int, frozenset[str]] = {}
        # The servable set the lane reported on its last run, kept after the lane leaves the map so the alchemy
        # annotation offer can stand while the lane is down by policy. None until a lane reports this session, and
        # dropped back to None by a crash replacement or a disabled lane. The replacement count is the lifecycle's
        # unintended-replacement count when the set was recorded.
        self._kept_servable_control_types: frozenset[str] | None = None
        self._kept_servable_replacement_count = 0
        # Whether each extended control type's annotator weights are on disk, probed once per type and cleared when
        # the download process reports a change in ControlNet or post-processor presence.
        self._extended_annotator_presence: dict[str, bool] = {}
        self._last_feature_presence: tuple[object, ...] | None = None
        # The single-owner verified reclaim ladder: when the governor calls a card SATURATED it issues one
        # pressure-relief rung per tick (newest idle model -> idle allocator caches -> older idle models ->
        # lane pauses -> safety off GPU), then verifies the realized NVML device-free gain against the rung's
        # promise before escalating. All process actions run through the scheduler (which owns lifecycle); this
        # holds only the cross-tick verification state.
        self._reclaim_ladder = VerifiedReclaimLadder()
        # Monotonic time each card most recently entered continuous SATURATION (device-free below the hard
        # floor), or absent when the card is not currently saturated. The last-rung kill reads its duration.
        self._saturated_since_by_device: dict[int, float] = {}
        # Monotonic time each card most recently returned (and has stayed) HEALTHY, or absent when it is not
        # currently HEALTHY. The stranded-lane self-heal backstop reads its duration: a reclaim-ladder lane
        # pause with no live claimant is only restored once the card has been debounced-HEALTHY this long.
        self._healthy_since_by_device: dict[int, float] = {}
        # Monotonic time each card first held an unwound-nowhere live-context reduction while no longer
        # SATURATED, or absent when there is none. The stranded-reduction backstop reads its duration: a pool a
        # reclaim reduction shrank is only regrown from outside the episode once that has held this long.
        self._context_reduction_stranded_since_by_device: dict[int, float] = {}
        # Silence-breaker for disaggregation routing: the monotonic instant disaggregation last became
        # continuously unavailable (roles not live) while enabled, and whether that outage has already been
        # warned. The edge-latched warning fires once per outage and re-arms when routing returns.
        self._disaggregation_unavailable_since: float | None = None
        self._disaggregation_unavailable_logged: bool = False
        # The per-step floor: a fast crawl detector. On INFERENCE_STEP heartbeats the parent compares each
        # slot's observed per-step time to its expected per-step time; two consecutive steps each at or above
        # the floor multiple, while the card is at PRESSURE or SATURATED, force the reclaim ladder to run this
        # cycle without waiting for the whole-job elapsed-ratio rungs. Count of such triggers (run metrics)
        # and the per-card force latch the governor tick consumes.
        self._per_step_floor_triggers = 0
        self._per_step_floor_latch_by_device: dict[int, bool] = {}
        # Observational per-device VRAM attribution: reconcile the committed-VRAM ledger (each live GPU
        # process's context + reserved) against the parent-side NVML device-total-used reading and a captured
        # baseline. On WDDM this ledger arithmetic is the only early overcommit/paging signal (the driver
        # silently spills to host RAM without failing an allocation or showing pressure). Strictly
        # measurement + visibility here; it feeds no admission decision. Per-card so a multi-GPU host tracks
        # each device independently.
        self._vram_attribution_reconcilers: dict[int, VramAttributionReconciler] = {}
        self._last_vram_attribution_time = 0.0
        self._last_committed_vram_mb_by_device: dict[int, float] = {}
        self._last_vram_drift_mb_by_device: dict[int, float | None] = {}
        # The reconciler's captured shared-device baseline per card, exposed for the ledger-driven admission
        # identity (capacity = total - baseline - noise). Populated alongside the committed/drift figures.
        self._last_baseline_estimate_mb_by_device: dict[int, float | None] = {}
        # Count of under-pressure idle-model unloads the physical-overcommit trigger has issued per card, for
        # calibration visibility (run metrics). Not read by scheduling.
        self._measured_unloads_issued_by_device: dict[int, int] = {}
        self._last_duty_cycle_log_time = 0.0
        self._last_no_jobs_seconds_at_duty_log = 0.0
        # Anchor for the periodic slot-duty attribution line: the scheduler's cumulative slot-second
        # totals at the previous duty-cycle log, so each line reports only its own window's breakdown.
        self._last_slot_duty_totals_at_duty_log: dict[str, float] = {}
        self._first_inference_started_at: float | None = None
        """Epoch second the worker's first-ever inference began sampling, cached once. The duty cycle
        excludes everything before it: cold-boot model loading is one-time warm-up, not inter-job
        inefficiency, so counting it only depresses the headline with noise."""

        # Expected-time-to-complete model: seeds from the last benchmark's per-tier reference it/s and
        # self-calibrates from this worker's own jobs, so a "slow" job becomes measurable rather than
        # guessed. Disabled-to-memory under test (no app-state read, no benchmark import, no perf file);
        # the model is unit-tested directly.
        self._performance_model = self._build_performance_model()

        # Learned VRAM footprints: the parent observes measured device-memory peaks per (baseline,
        # resolution, platform, card size, stage) so admission has a measured prior instead of a static seed
        # alone. Populated from memory reports and from the backend's per-job footprint, and persisted beside the
        # performance model so a restart keeps its calibration rather than re-learning it from live traffic.
        # In memory only under test, on the same terms as the performance model. A file written before keys
        # included a card size is re-keyed only when the worker drives one card, the card that measured it.
        self._learned_footprint_store = LearnedFootprintStore(
            path=None if os.environ.get("AI_HORDE_TESTING") else default_app_state_dir() / FOOTPRINT_STORE_FILENAME,
            driven_card_totals_gb=[card_total_gb(card.total_vram_mb) for card in self._card_runtimes.values()],
        )
        self._message_dispatcher.set_footprint_store(self._learned_footprint_store)

        self._message_dispatcher.set_metrics_handlers(
            on_job_metrics=self._on_job_metrics,
            on_download_metrics=self._run_metrics.on_download_metrics,
        )
        self._message_dispatcher.set_event_sink(self._run_metrics.record_event)
        self._message_dispatcher.set_download_availability_handler(self._on_download_availability)
        self._message_dispatcher.set_aux_prefetch_result_handler(self._aux_prefetch_coordinator.on_prefetch_result)
        self._message_dispatcher.set_model_load_failure_handler(self._on_model_load_failure)
        self._message_dispatcher.set_inference_lane_outcome_handler(
            self._process_lifecycle.record_inference_lane_outcome,
        )
        self._message_dispatcher.set_inference_step_observer(self._observe_inference_step)
        self._job_tracker.set_finalize_observer(self._on_job_finalized)
        self._process_lifecycle.set_process_recovery_observer(self._record_process_crash)
        self._process_lifecycle.set_event_sink(self._run_metrics.record_event)
        self._process_lifecycle.set_model_quarantine_handler(self._on_model_quarantined)

        # Terminal-generation-fault history for the fault-rate breaker, as (time, model) pairs pruned to the
        # breaker's window. Fed by the tracker's fault decision rather than the submit-time faulted counter,
        # which only moves once a faulted result is delivered. The escalation state survives each pause so a
        # condition the first cooldown did not resolve earns a longer second one.
        self._terminal_fault_history: list[tuple[float, str | None]] = []
        self._terminal_fault_breaker_last_trip_at = 0.0
        self._terminal_fault_breaker_escalation = 0

        # Ids of canned-scenario jobs that finalized in a faulted state, handed to each installed
        # benchmark scenario so a job the worker has already refused is not offered back to it. Only a
        # canned source ever reads it; live pops are unaffected because the horde never re-serves an id.
        self._canned_terminal_fault_ids: set[str] = set()
        self._job_tracker.set_terminal_fault_observer(self._on_terminal_job_fault)

        # Horde-maintenance episode bookkeeping. The episode marker is the latch timestamp the popper writes,
        # so a new episode is detected by the marker changing rather than by any flag this side owns. The
        # escalation and last-clear time deliberately outlive an episode: they are what makes a worker the
        # horde keeps pushing back out back off, instead of retrying the same clear forever.
        self._server_maintenance_episode_marker = 0.0
        self._server_maintenance_clear_attempts = 0
        self._server_maintenance_next_clear_at = 0.0
        self._server_maintenance_last_clear_at = 0.0
        self._server_maintenance_clear_escalation = 0
        self._server_maintenance_next_heartbeat_at = 0.0

        self._disk_monitor = DiskSpaceMonitor(self._disk_paths_to_monitor())
        self._last_disk_sample_time = 0.0
        self._lora_paths = self._resolve_lora_paths()

        self._supervisor = SupervisorChannel(supervisor_connection) if supervisor_connection is not None else None
        self._last_supervisor_publish_time = 0.0
        self._last_supervisor_signature: tuple[object, ...] | None = None

        self._safety_orchestrator = SafetyOrchestrator(
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            process_lifecycle=self._process_lifecycle,
            runtime_config=self._runtime_config,
            state=self._state,
            model_metadata=self._model_metadata,
            safety_check_window=lambda job_id: self._inference_scheduler.safety_check_window(job_id),
        )

        self._shutdown_manager = ShutdownManager(
            state=self._state,
            job_tracker=self._job_tracker,
            process_map=self._process_map,
            process_lifecycle=self._process_lifecycle,
            main_loop_finished=self._main_loop_finished,
        )

        # The single VRAM arbiter is constructed before the scheduler and orchestrators so the same instance
        # can be injected into each. It prices every device-memory request beside the live decision and records
        # divergence; no live decision consults it and it issues no actuation.
        self._vram_arbiter = VramArbiter()

        self._inference_scheduler = InferenceScheduler(
            state=self._state,
            process_map=self._process_map,
            horde_model_map=self._horde_model_map,
            component_residency_map=self._component_residency_map,
            job_tracker=self._job_tracker,
            process_lifecycle=self._process_lifecycle,
            runtime_config=self._runtime_config,
            model_metadata=self._model_metadata,
            card_runtimes=self._card_runtimes,
            max_concurrent_inference_processes=self._max_concurrent_inference_processes,
            max_inference_processes=self.max_inference_processes,
            lru=self._lru,
            performance_model=self._performance_model,
            card_earning=self._card_earning,
            reserve_ledger=self._reserve_ledger,
            post_processing_lane_commitments_provider=lambda: getattr(
                getattr(self, "_alchemy_coordinator", None),
                "num_graph_forms_waiting_or_running",
                0,
            ),
            decision_sink=self._run_metrics.record_decision,
            resource_state_sink=self._run_metrics.record_resource_state,
        )
        # Feed the startup-measured per-process VRAM overhead to the scheduler's streaming forecast, so it
        # can estimate the free VRAM achievable under sole residency (total - one process's context) and,
        # from the probe's second-context delta, the marginal cost of each additional sibling context.
        # Fed per card as well as worker-wide: a card-scoped forecast prices its own card's context, while a
        # card the probe could not measure (and every worker-wide caller) falls back to the maxima.
        self._inference_scheduler.set_measured_per_process_overhead_mb(system_resources.per_process_overhead_mb)
        self._inference_scheduler.set_measured_marginal_overhead_mb(system_resources.marginal_process_overhead_mb)
        for device_index, overhead_mb in system_resources.per_process_overhead_mb_by_device.items():
            self._inference_scheduler.set_measured_per_process_overhead_mb(overhead_mb, device_index=device_index)
        for device_index, device_marginal_mb in system_resources.marginal_process_overhead_mb_by_device.items():
            self._inference_scheduler.set_measured_marginal_overhead_mb(
                device_marginal_mb,
                device_index=device_index,
            )
        # Attribute between-jobs reload/respawn churn (model swaps, VRAM evictions, process cycles) into
        # the run metrics so the periodic duty-cycle line can name it alongside the per-job phase gaps.
        self._inference_scheduler.set_churn_observer(self._run_metrics.record_churn)
        self._inference_scheduler.set_event_sink(self._run_metrics.record_event)
        # The sampling-headroom arithmetic's baseline term is the reconciler's measured shared-device
        # baseline, captured in the drift cadence on the manager. Feed it to the scheduler so the
        # concurrent-sampling gate sizes real capacity per card.
        self._inference_scheduler.set_admission_baseline_provider(self.latest_baseline_estimate_mb)
        self._inference_scheduler.set_vram_arbiter(self._vram_arbiter)
        # The single ladder engine records the restore obligation for every context reduction the scheduler
        # actuates, so the pool regrows on debounced HEALTHY through the same LIFO unwind as lane pauses.
        # Without this wiring a reduction would shrink the pool and nothing would ever grow it back.
        self._inference_scheduler.set_reclaim_ladder(self._reclaim_ladder)
        # The measured-truth identity's primary input for any snapshot the scheduler self-primes outside the
        # manager-driven cycle; the per-tick cycle passes the same readings map explicitly.
        self._inference_scheduler.set_device_reading_provider(self._last_device_reading_by_device.get)
        # The overlap rule's running set is the lanes that hold a sampling slot, read from the same clearance
        # query the post-processing co-residency check reads.
        self._inference_scheduler.set_sampling_slot_provider(self._lane_holds_clearance)
        # The managed text backend is a known tenant of its card: its measured launch footprint is a standing
        # floor there from the moment it serves, before the learned foreign floor has observed it.
        self._inference_scheduler.set_managed_tenant_provider(self._managed_text_backend_tenant)
        # Share the single learned-footprint store (the dispatcher observes into it, the scheduler prices
        # admission sampling peaks from it) so every observed peak and every priced estimate reference the same
        # watermarks.
        self._inference_scheduler.set_footprint_store(self._learned_footprint_store)

        self._post_process_orchestrator = PostProcessOrchestrator(
            footprint_store=self._learned_footprint_store,
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            process_lifecycle=self._process_lifecycle,
            runtime_config=self._runtime_config,
            state=self._state,
            model_metadata=self._model_metadata,
            reserve_ledger=self._reserve_ledger,
            request_vram_reclaim=lambda process_info, device_index: self._inference_scheduler.unload_models_from_vram(
                process_info,
                under_pressure=True,
                device_index=device_index,
            ),
            reclaim_ladder=self._reclaim_ladder,
            vram_actuator=self._inference_scheduler,
            sampling_coresidency_check=(
                lambda pp_reserve_mb: self._inference_scheduler.pp_sampling_coresidency_affordable(
                    sampling_peak_mb=self._inference_scheduler.max_in_progress_sampling_peak_mb(
                        lane_holds_clearance=self._lane_holds_clearance,
                    ),
                    pp_reserve_mb=pp_reserve_mb,
                )
            ),
            lane_yields_turn=lambda device_index: self._inference_scheduler.post_processing_lane_yields_turn(
                device_index=device_index,
            ),
            whole_card_residency_active=self._inference_scheduler.is_whole_card_residency_active,
            decision_sink=self._run_metrics.record_decision,
        )
        self._post_process_orchestrator.set_vram_arbiter(self._vram_arbiter)
        self._post_process_orchestrator.set_idle_resident_probe(self._inference_scheduler.has_evictable_idle_resident)

        # Disaggregated jobs whose decode completed; drained each loop into the safety pipeline (the
        # orchestrator's completion callback is sync, but safety routing is async).
        self._disaggregated_completions: list[
            tuple[HordeJobInfo, list[HordeImageResult], GENERATION_STATE, DisaggregatedFault | None, float | None]
        ] = []
        self._disaggregation_orchestrator = DisaggregationOrchestrator(
            find_encode_service=self._process_map.get_component_process,
            find_sampler=self._process_map.get_process_by_horde_model_name,
            find_image_lane=self._process_map.get_first_available_vae_lane_process,
            loader_identity=self._disaggregation_loader_identity,
            on_images_ready=self._on_disaggregated_images_ready,
            find_process_by_id=self._process_map.get,
            reserve_sampler_process=self._process_map.reserve_for_disaggregation,
            release_sampler_process=self._process_map.release_disaggregation_reservation,
            find_reserved_sampler=lambda model: self._process_map.get_process_by_horde_model_name(
                model,
                include_reserved=True,
            ),
            on_sampler_bound=self._on_disaggregated_sampler_bound,
            on_sampling_complete=self._on_disaggregation_sampling_complete,
            reroute_monolithic=self._reroute_disaggregated_job_monolithic,
            encode_lane_paused=lambda: self._process_lifecycle.is_component_gpu_paused,
            image_lane_paused=lambda: self._process_lifecycle.is_vae_lane_gpu_paused,
            image_lane_pause_owner=lambda: self._process_lifecycle.vae_lane_pause_owner,
            estimate_sampling_peak_mb=self._inference_scheduler.estimate_disaggregated_sampling_peak_mb,
            estimate_decode_spike_mb=self._inference_scheduler.estimate_disaggregated_decode_spike_mb,
            observe_sampling_peak=self._inference_scheduler.observe_disaggregated_sampling_peak,
            measured_device_free_mb=self._inference_scheduler.measured_device_free_mb,
        )
        self._disaggregation_orchestrator.set_vram_arbiter(self._vram_arbiter)
        self._message_dispatcher.set_stage_result_handler(self._disaggregation_orchestrator.handle_stage_result)
        # Between stages a disaggregated job leaves every inference slot idle by design, so the deadlock
        # detector must not read that as a wedge.
        self._message_dispatcher.set_disagg_hold_provider(self._disaggregation_orchestrator.held_job_ids)
        # A job held for the image-utilities lane does not take a slot until the lane serves its control type.
        self._message_dispatcher.set_utilities_lane_hold_provider(
            self._inference_scheduler.utilities_lane_held_job_ids
        )
        # Crash-path inference failures resolve in the tracker without touching the orchestrator; releasing the
        # job's held pipeline state there keeps the retry single-flight (no parallel held-state re-dispatch)
        # and purges the registration on a terminal fault (no zombie sampling of a job the tracker dropped).
        self._job_tracker.set_inference_failure_release_observer(self._disaggregation_orchestrator.release_job)
        self._inference_scheduler.set_disaggregation_hooks(
            is_disaggregatable=self._is_disaggregatable_sdk_job,
            is_disaggregation_class_eligible=self._disaggregation_class_eligible,
            register_disaggregated=self._register_disaggregated_job,
            pin_owner=self._disaggregation_orchestrator.pinned_job_id_for_process,
            sampling_peaks=self._disaggregation_orchestrator.active_sampling_peaks_snapshot,
            vae_decode_pending_count=self._disaggregation_orchestrator.pending_vae_decode_count,
            vae_lane_bound_job_count=self._disaggregation_orchestrator.jobs_bound_for_vae_decode_count,
        )

        self._recovery_coordinator = WorkerRecoveryCoordinator(
            state=self._state,
            runtime_config=self._runtime_config,
            job_tracker=self._job_tracker,
            process_map=self._process_map,
            process_lifecycle=self._process_lifecycle,
            message_dispatcher=self._message_dispatcher,
            inference_scheduler=self._inference_scheduler,
            action_ledger=self._action_ledger,
            reserve_ledger=self._reserve_ledger,
            bridge_data_provider=lambda: self.bridge_data,
            max_inference_processes_provider=lambda: self.max_inference_processes,
            terminal_recovery_callback=self._request_terminal_recovery,
            release_disaggregated_job=self._disaggregation_orchestrator.release_job,
            unbound_disaggregated_job_ids=self._disaggregation_orchestrator.unbound_job_ids,
            head_aux_prefetch_in_flight=self._head_aux_prefetch_in_flight,
            head_block_reason=self._head_block_reason,
            provisioning_download_advancing=lambda: self._model_availability.download_advancing(
                opaque_grace_seconds=WorkerRecoveryCoordinator.POP_GATE_HELD_WEDGE_SECONDS,
            ),
        )

        self._job_submitter = JobSubmitter(
            state=self._state,
            job_tracker=self._job_tracker,
            shutdown_manager=self._shutdown_manager,
            runtime_config=self._runtime_config,
            api_sessions=self._api_sessions,
            model_metadata=self._model_metadata,
            dry_run_skip_api=bridge_data.dry_run_skip_api,
        )

        # Fixed model pool: the seat/bench/decay engine, the demand poller feeding its ranker, and the
        # per-tick throttle stamp. All three are built regardless of the enabled flag (so a mid-session
        # config enable needs no reconstruction); the poller task and pool tick gate on the live flag, and the
        # popper's lane routing is inert while the pool holds no seats, keeping a disabled pool byte-identical.
        self._model_pool = ModelPool(
            build_pool_params(
                bridge_data.model_pool,
                self.max_inference_processes,
                eligible_models=frozenset(self._fleet_image_models()),
            ),
        )
        self._model_pool_ineligible_pins_warned: frozenset[str] = frozenset()
        self._model_demand_poller = ModelDemandPoller(
            self._submit_status_models_request,
            interval_seconds=bridge_data.model_pool.demand_poll_seconds,
            time_source=time.monotonic,
        )
        self._model_pool_expected_value = build_expected_value_adapter(
            expected_its=self._performance_model.expected_its,
            baseline_resolver=self._safe_model_baseline,
        )
        self._model_pool_tick_last_at = 0.0
        self._model_pool_cluster_sizes: dict[str, int] | None = None
        # Cumulative bytes the pool has committed to downloading this session, charged when a seat's download is
        # requested (never refunded on failure). This session admission charge gates whether a further off-disk
        # candidate fits the operator's configured pool allowance.
        self._model_pool_download_bytes_charged = 0

        self._job_popper = JobPopper(
            state=self._state,
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            shutdown_manager=self._shutdown_manager,
            runtime_config=self._runtime_config,
            api_sessions=self._api_sessions,
            max_inference_processes=self.max_inference_processes,
            max_concurrent_inference_processes=self._max_concurrent_inference_processes,
            dry_run_skip_api=bridge_data.dry_run_skip_api,
            canned_job_source=canned_job_source,
            model_availability=self._model_availability,
            card_runtimes=self._card_runtimes,
            model_metadata=self._model_metadata,
            whole_card_residency_active=self._inference_scheduler.is_whole_card_residency_active,
            released_teardown_copies=self._inference_scheduler.released_teardown_copies,
            whole_card_pop_claim=self._inference_scheduler.whole_card_pop_claim,
            whole_card_pop_outcome=self._inference_scheduler.note_whole_card_pop_outcome,
            withheld_pop_claim_model=self._inference_scheduler.withheld_pop_claim_model,
            pop_claim_pacing_exempt=self._inference_scheduler.pop_claim_pacing_exempt,
            admission_baseline_provider=self._inference_scheduler.serviceability_baseline_mb,
            whole_card_seat_provider=self._inference_scheduler.whole_card_seat,
            fixed_reserved_vram_provider=self._inference_scheduler.fixed_reserved_vram_mb_by_card,
            lane_free_estimate=self._inference_scheduler.soonest_lane_free_seconds,
            extended_controlnet_ready_provider=self._extended_controlnet_ready,
            post_processing_lane_paused_provider=lambda: self._process_lifecycle.is_post_process_gpu_paused,
            safety_off_gpu_provider=lambda: self._process_lifecycle.is_safety_gpu_paused,
            deliberate_safety_rebuild_provider=lambda: self._process_lifecycle.safety_rebuild_is_deliberate,
            vram_pressure_provider=self._all_governed_cards_under_vram_pressure,
            staged_models_provider=self._staged_checkpoint_models,
            action_ledger=self._action_ledger,
            post_processing_lane_commitments_provider=lambda: getattr(
                getattr(self, "_alchemy_coordinator", None),
                "num_graph_forms_waiting_or_running",
                0,
            ),
            on_job_popped=(
                self._aux_prefetch_coordinator.on_job_popped
                if self._enable_background_downloads
                else self._fault_aux_job_without_downloader
            ),
            background_downloads_enabled=self._enable_background_downloads,
            pool_active_seats_provider=self._model_pool.active_seat_models,
            pool_pop_outcome_sink=self._model_pool.on_pop_outcome,
            quarantined_models_provider=self._process_lifecycle.quarantined_models,
            run_metrics=self._run_metrics,
        )

        # Every cached copy of the worker-wide inference ceiling follows the lifecycle's per-card targets through
        # this one path, so a retired or restored slot and the CPU-only cap reach the scheduler and the popper
        # together.
        self._process_lifecycle.set_max_inference_processes_listener(self._on_max_inference_processes_changed)

        # Tracks the live spell and session totals of every pop/scheduling governor, fed once per control-loop
        # tick by _update_pop_governors so its ENTER/EXIT log lines fire regardless of whether a TUI is attached.
        self._pop_governor_registry = PopGovernorRegistry()

        # Edge state for the pop-liveness sentinel: the attempt stamp each edge was armed against, so a
        # completed attempt re-arms both, and the times the notice and the escalation last fired.
        self._pop_liveness_attempt_seen = 0.0
        self._pop_liveness_warned_at = 0.0
        self._pop_liveness_errored_at = 0.0
        # The full-queue hold currently being judged for movement: the ``last_pop_gate_since`` stamp it is
        # keyed on, plus the completed-job and inference-start counts as they stood when movement was last
        # seen. None while pops are not held at the full-queue gate. Keying on the stamp means a new hold
        # gets its own baseline with no explicit reset.
        self._pop_liveness_frozen_baseline: tuple[float, int, int] | None = None
        # When the queue was last observed to move (or the hold to begin), which is what the frozen span is
        # measured from, and when the frozen escalation was last emitted (its repeat clock).
        self._pop_liveness_frozen_since = 0.0
        self._pop_liveness_frozen_errored_at = 0.0

        self._alchemy_coordinator = AlchemyCoordinator(
            state=self._state,
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            shutdown_manager=self._shutdown_manager,
            runtime_config=self._runtime_config,
            api_sessions=self._api_sessions,
            reserve_ledger=self._reserve_ledger,
            canned_alchemy_source=canned_alchemy_source,
            run_metrics=self._run_metrics,
            annotation_types_provider=self._alchemy_annotation_types,
            model_availability=self._model_availability,
            utilities_lane_outlook_provider=self._utilities_lane_outlook,
            safety_replacement_armed_provider=lambda: self._process_lifecycle.safety_replacement_armed,
        )
        self._message_dispatcher.set_alchemy_result_handler(self._on_alchemy_result)
        self._message_dispatcher.set_annotation_result_handler(self._on_annotation_result)
        self._message_dispatcher.set_annotator_availability_handler(self._on_annotator_availability)
        self._message_dispatcher.set_strip_result_handler(self._on_strip_result)
        self._process_lifecycle.set_utilities_alchemy_form_demand_provider(
            self._alchemy_coordinator.utilities_form_demand,
        )
        self._process_lifecycle.set_in_flight_form_ages_provider(self._alchemy_coordinator.in_flight_form_ages)

        self._image_coordinator = ImageGenerationCoordinator(
            state=self._state,
            job_popper=self._job_popper,
            job_submitter=self._job_submitter,
            job_tracker=self._job_tracker,
            subtask_done_callback=self._handle_exception,
        )
        # One WorkloadKind-keyed registry of every workload flow this worker runs. The image and alchemy
        # flows are always present and self-gate (the image popper does not pop without models; the
        # alchemy coordinator does not pop unless alchemist is set), so the registry mirrors today's
        # always-running loops while giving the snapshot and TUI a uniform per-workload surface. Which
        # workloads the worker is *for* (process sizing, the dashboard's mode identity) is a separate,
        # declarative question answered by capabilities.enabled_workloads.
        self._flows: dict[WorkloadKind, FlowCoordinator] = {
            WorkloadKind.IMAGE_GENERATION: self._image_coordinator,
            WorkloadKind.ALCHEMY: self._alchemy_coordinator,
        }

        self._text_backend_driver: TextBackend | None = None
        self._text_backend_supervisor: TextBackendSupervisor | None = None
        self._text_model_canonical_name: str | None = None
        """The advertised spelling of the managed backend's model, known once the model file is resolved."""
        # Registered on every worker and self-gating like the two flows above: the coordinator re-reads
        # `scribe` each cycle and does nothing at all while the role is off (no backend built, nothing
        # polled, nothing popped), so enabling the role by hot reload starts text work without a restart.
        self._text_coordinator = TextGenerationCoordinator(
            state=self._state,
            shutdown_manager=self._shutdown_manager,
            runtime_config=self._runtime_config,
            api_sessions=self._api_sessions,
            # Built when the flow starts, not here: the driver borrows the shared aiohttp session,
            # which the main loop only populates once it is running. The same driver object is handed
            # to the backend supervisor when the worker launches the backend itself, so the flow and
            # the supervisor agree on one address and one readiness view.
            backend_factory=self._text_backend_for,
            text_backend_kind=bridge_data.text_backend_kind,
            run_metrics=self._run_metrics,
            canned_text_source=canned_text_source,
            # Read through a callable rather than handed the supervisor: the supervisor is built
            # once the loop is running, long after this, and the flow needs only the count. A
            # backend the operator runs has no launch the worker can count, so it gets nothing.
            launch_count_provider=(
                self._managed_text_backend_launch_count if bridge_data.text_backend_managed else None
            ),
            # Read through the same callable the driver's own address comes from, so the flow's
            # messages and the driver's requests cannot name different backends, and a hot-reloaded
            # `kai_url` reaches both.
            backend_address_provider=self._text_backend_address,
            # The managed model's advertised spelling is known only once its file is resolved, which
            # happens in the supervisor's provisioning step, so the flow reads it at readiness.
            canonical_name_provider=self._managed_text_model_canonical_name,
            # Through a callable for the same reason as the launch count. A backend the operator runs is
            # not the worker's to restart, so a wedge there holds the flow and is reported instead.
            relaunch_backend=(
                self._request_managed_text_backend_relaunch if bridge_data.text_backend_managed else None
            ),
        )
        self._flows[WorkloadKind.TEXT_GENERATION] = self._text_coordinator

        if stable_diffusion_reference is not None:
            self.stable_diffusion_reference = stable_diffusion_reference
        else:
            if horde_model_reference_manager is None:
                raise ValueError(
                    "horde_model_reference_manager may only be None when stable_diffusion_reference is provided",
                )
            self.stable_diffusion_reference = None
            self._init_model_reference()
        self._merge_custom_model_records()

    def _merge_custom_model_records(self) -> None:
        """Add ready worker-local records to the parent's scheduling/reference view."""
        reference = self.stable_diffusion_reference
        if reference is None:
            raise RuntimeError("cannot merge custom models before the image model reference is initialized")
        custom_records = self.bridge_data.custom_model_records
        if not custom_records:
            return
        merged = dict(reference)
        merged.update(custom_records)
        self.stable_diffusion_reference = merged
        logger.info(f"Activated {len(custom_records)} custom model record(s) for scheduling and dispatch.")

    def _build_card_runtimes(
        self,
        *,
        effective_configs: dict[int, reGenBridgeData],
        ctx: BaseContext,
        mp_primitives: MultiprocessingPrimitives | None,
        max_threads_ceiling: int,
    ) -> tuple[dict[int, CardRuntime], MultiprocessingPrimitives]:
        """Build the per-card runtime plan and, unless injected, the multiprocessing primitives for it.

        Resolves each driven card's effective config and concurrency sizes, creates (or reuses an injected)
        :class:`MultiprocessingPrimitives` sized per card, and assembles one :class:`CardRuntime` per card.
        Masking is enabled only when there is a real choice to make: more than one card, or an explicit
        ``gpu_device_indices`` selection, so a default single-GPU host stays unmasked and byte-identical.
        A host with no detected accelerator (CPU/dry-run) yields a single notional card 0.

        Args:
            effective_configs: The same driven card configs used for startup RAM sizing.
            ctx: The multiprocessing context (used only when primitives must be created).
            mp_primitives: Pre-created primitives (injected by tests), or None to create real ones.
            max_threads_ceiling: The session-wide concurrency ceiling applied to each card.

        Returns:
            A 2-tuple of the per-card runtime map (keyed by stable device index) and the primitives used.
        """
        bridge_data = self.bridge_data
        device_indices = sorted(effective_configs)
        # The dreamer/alchemist roles are worker-wide (not per-card overrides), so whether image
        # generation is served is decided once for the whole worker. A worker that does not serve it
        # plans no inference process on any card: no alchemy form and no text job runs on one.
        serves_image_generation = WorkloadKind.IMAGE_GENERATION in enabled_workloads(bridge_data)
        per_card_concurrency = {
            index: resolve_card_concurrency(
                max_threads=effective_configs[index].max_threads,
                queue_size=effective_configs[index].queue_size,
                num_models_to_load=len(effective_configs[index].image_models_to_load),
                gpu_sampling_lease_enabled=effective_configs[index].gpu_sampling_lease_enabled,
                gpu_sampling_lease_slots=effective_configs[index].gpu_sampling_lease_slots,
                gpu_sampling_lease_tail_overlap=effective_configs[index].gpu_sampling_lease_tail_overlap is True,
                max_threads_ceiling=max_threads_ceiling,
                serves_image_generation=serves_image_generation,
            )
            for index in device_indices
        }
        # Log contract: analysis/log_signatures.py (per_card_concurrency, per_card_concurrency_entry).
        logger.debug(f"Resolved per-card concurrency: {per_card_concurrency}")

        if mp_primitives is None:
            mp_primitives = MultiprocessingPrimitives.create(ctx=ctx, per_card=per_card_concurrency)

        # Right-size the resolved per-card plan to the hardware. Two independent caps compose here, each only
        # ever lowering a card's spawned-process count and never below one per card; the concurrency ceiling and
        # semaphore sizes are untouched, so only how many processes spawn is reduced.
        target_process_counts = {index: per_card_concurrency[index].target_process_count for index in device_indices}
        total_vram_mb_by_card = {
            index: (info.total_memory / (1024 * 1024))
            if (info := self._device_map.root.get(index)) is not None
            else None
            for index in device_indices
        }

        # The benchmark deliberately over-provisions max_threads_ceiling above the configured max_threads to
        # probe higher concurrency than steady-state operation keeps, so it is exempt from both caps below:
        # capping its spawn count would forbid the very concurrency levels it exists to measure. The runtime
        # governor still enforces real residency dynamically during the run.
        configured_max_threads = max((cfg.max_threads for cfg in effective_configs.values()), default=1)
        benchmark_ceiling_provisioning = max_threads_ceiling > configured_max_threads
        if not benchmark_ceiling_provisioning:
            # Per-card VRAM-fit cap: no card may spawn more inference contexts than its VRAM holds (each
            # context's idle baseline plus one typical working set, net of the noise buffer). Applies to every
            # card, single-GPU included, since one card is as over-configurable as one of a pair. Large models
            # do not raise this bound: they never co-sample and their footprint is paid just-in-time by the
            # whole-card residency machinery at dispatch, not reserved at all times (see the function).
            vram_fit_counts = cap_card_processes_to_vram_fit(
                per_card_target_processes=target_process_counts,
                total_vram_mb_by_card=total_vram_mb_by_card,
                idle_context_overhead_mb=_EstimatedContextFootprint.IDLE_CONTEXT_VRAM_MB,
                working_set_footprint_mb=_EstimatedContextFootprint.SDXL_CONTEXT_VRAM_MB,
            )
            for index in device_indices:
                if vram_fit_counts[index] < target_process_counts[index]:
                    total_mb = total_vram_mb_by_card[index]
                    logger.warning(
                        f"VRAM-fit sizing device {index} to {vram_fit_counts[index]} inference process(es) "
                        f"(configured plan was {per_card_concurrency[index].target_process_count}): card total "
                        f"{total_mb:.0f} MB net of the {admission_noise_buffer_mb(total_mb):.0f} MB noise buffer "
                        f"holds {vram_fit_counts[index]} idle context(s) of "
                        f"~{_EstimatedContextFootprint.IDLE_CONTEXT_VRAM_MB:.0f} MB each plus one typical working "
                        f"set (~{_EstimatedContextFootprint.SDXL_CONTEXT_VRAM_MB:.0f} MB). A large model's "
                        f"footprint is not reserved here; it is claimed at dispatch by whole-card residency. The "
                        f"runtime governor still adjusts concurrency within this bound; lower "
                        f"max_threads/queue_size to change it.",
                    )
            target_process_counts = vram_fit_counts

            # Worker-wide shared-RAM cap: every resident context retains system RAM that no card's VRAM offsets,
            # and the RAM pool is shared across cards. Summed, the plan can over-commit it (a second card
            # doubles VRAM, not RAM), and a single card can over-commit it alone, so this applies to every host.
            pre_ram_cap_counts = dict(target_process_counts)
            target_process_counts = cap_card_process_counts(
                per_card_target_processes=target_process_counts,
                total_ram_bytes=self.total_ram_bytes,
                target_ram_overhead_bytes=self.target_ram_overhead_bytes,
            )
            for index in device_indices:
                if target_process_counts[index] < pre_ram_cap_counts[index]:
                    logger.warning(
                        f"RAM-fit sizing device {index} to {target_process_counts[index]} inference process(es) "
                        f"(plan was {pre_ram_cap_counts[index]}): the shared system RAM pool cannot hold the full "
                        f"plan's resident contexts (~{_EstimatedContextFootprint.CONTEXT_RAM_MB:.0f} MB each). "
                        f"The post-processing peak is handled at dispatch, not reserved here. "
                        f"Lower max_threads/queue_size to raise it intentionally.",
                    )

        should_mask = len(device_indices) > 1 or bridge_data.gpu_device_indices is not None
        card_runtimes: dict[int, CardRuntime] = {}
        for index in device_indices:
            device_info = self._device_map.root.get(index)
            kind = device_info.kind if device_info is not None else "cuda"
            concurrency = per_card_concurrency[index]
            card_runtimes[index] = CardRuntime(
                device_index=index,
                kind=kind,
                config=effective_configs[index],
                # Total VRAM for the heterogeneous weight-fit check; None when capacity is unknown
                # (a notional CPU/dry-run card 0 has no device_info), where the eligibility check abstains.
                total_vram_mb=total_vram_mb_by_card[index],
                inference_semaphore=mp_primitives.inference_semaphores[index],
                vae_decode_semaphore=mp_primitives.vae_decode_semaphores[index],
                target_process_count=target_process_counts[index],
                max_concurrent_inference=concurrency.max_concurrent_inference,
                mask_kind=(kind if should_mask else None),
            )

        if len(card_runtimes) > 1:
            # Multi-GPU intake is sized per card: max_threads/queue_size (and the performance modes) apply
            # to EACH driven card, every card runs its own inference process pool, and the worker-wide
            # intake budget is the per-card sum. Stated once at plan time so an operator reading the log can
            # see how their per-card figures compose into the whole worker's appetite.
            per_card_summary = ", ".join(
                f"card {index}: {target_process_counts[index]} process(es), "
                f"intake {effective_configs[index].queue_size + effective_configs[index].max_threads}"
                for index in device_indices
            )
            total_intake = sum(
                effective_configs[index].queue_size + effective_configs[index].max_threads for index in device_indices
            )
            # Log contract: analysis/log_signatures.py (driving_cards, per_card_intake).
            logger.info(
                f"Driving {len(card_runtimes)} cards, each with its own inference process pool; "
                f"max_threads/queue_size apply per card. Worker-wide intake budget: {total_intake} job(s) "
                f"held at once ({per_card_summary}).",
            )

        # Build a GPU denoise clearance controller for each card whose lease is enabled. It holds no shared
        # permit (each inference child owns its own clearance proxy, created and registered at spawn), so it is
        # constructed here before any process spawns and populated as children register. The controller's
        # steady-state grant cap is the configured sampling-lease slot count; tail overlap adds one handoff
        # grant when configured. Cards without the lease get no controller, so the per-tick advance is a no-op.
        self._clearance_controllers = {
            index: ClearanceController(
                device_index=index,
                slot_cap=per_card_concurrency[index].gpu_sampling_lease_slots,
                tail_overlap=per_card_concurrency[index].gpu_sampling_lease_tail_overlap,
                # Resolve the current runtime at grant time, since reload and resize replace entries.
                live_cap=lambda index=index: self._inference_scheduler.card_thread_limit(card_runtimes[index]),
            )
            for index in device_indices
            if self.bridge_data.gpu_sampling_lease_enabled
        }
        # A rebuilt controller set is a fresh session for the edge-triggered disarm latch.
        self._clearance_disarmed_devices = set()

        return card_runtimes, mp_primitives

    def _init_model_reference(self) -> None:
        """Fetch the stable diffusion model reference, retrying on failure, and publish the beta records.

        The pending (beta) read happens in the parent. It drops any inherited file-backed beta directory before its
        first read so its provider is the network one, then writes the pending records for the children it
        spawns later and points them at the files.
        """
        os.environ.pop(BETA_MODELS_DIR_ENV_VAR, None)
        while self.stable_diffusion_reference is None:
            try:
                horde_model_reference_manager = ModelReferenceManager.get_instance()

                # The orchestrator builds its own copy of the image reference, separate from the inference
                # subprocesses; beta_aware_image_records keeps the two in agreement when beta (pending-queue)
                # models are opted into (see bridge_data.beta_source).
                records = beta_aware_image_records(horde_model_reference_manager)
                if not records:
                    raise RuntimeError(
                        "horde_model_reference returned no image_generation models; the reference may have "
                        "failed to download; cannot continue with an empty reference.",
                    )

                self.stable_diffusion_reference = records
            except Exception as e:
                logger.error(e)
                time.sleep(5)
        self._record_pending_publish(share_pending_records_with_children(ModelReferenceManager.get_instance()))

    def _record_pending_publish(self, complete: bool) -> None:  # noqa: FBT001 - one outcome flag
        """Store the outcome of a beta-record publish, which arms the retry in the reference tick when incomplete."""
        self._pending_publish_incomplete = not complete
        self._last_pending_publish = time.time()

    def _apply_self_maintenance_throttle(self) -> None:
        """Lapse an elapsed pop pause, then let each fault backstop arm one.

        Two backstops share this site. The resource/OOM one counts the faults a card cannot serve; the
        fault-rate breaker counts terminal generation faults of any cause, so a drop stream not attributable
        to one model or to VRAM still stops before the horde force-sets maintenance for "dropping too many
        jobs". Both pause new pops only: in-flight jobs finish, and the pause auto-resumes on its deadline.
        """
        now = time.time()
        # The reset is unified across every arming backstop: whichever owner set the standing deadline, the
        # pause lapses here once it elapses, and the resume log/ledger name that owner. Nothing but the
        # deadline gates the lift, so a condition that keeps faulting cannot hold the worker paused.
        if self._state.self_throttle_paused:
            if now >= self._state.self_throttle_paused_until:
                owner = self._state.self_throttle_pause_owner
                lapsed_reason = self._state.self_throttle_pause_reason
                owner_label = owner.value if owner is not None else "self_throttle"
                self._state.self_throttle_paused = False
                self._state.self_throttle_paused_until = 0.0
                self._state.self_throttle_pause_owner = None
                self._state.self_throttle_pause_reason = ""
                self._action_ledger.record(
                    LedgerEventType.POP_PAUSE_LAPSED,
                    reason=lapsed_reason,
                    detail={"owner": owner_label},
                )
                logger.info(f"Self-throttle cooldown elapsed ({owner_label}); resuming job pops.")
            return

        if self._arm_resource_fault_throttle(now):
            return
        self._arm_terminal_fault_breaker(now)

    def _arm_resource_fault_throttle(self, now: float) -> bool:
        """Pause pops when terminal resource/OOM faults accumulate fast enough; return whether it armed.

        A model the device genuinely cannot run faults every attempt no matter how it is isolated, so
        without this the worker keeps popping and dropping its jobs until the horde forces it into
        maintenance.
        """
        threshold = self.bridge_data.self_maintenance_fault_threshold
        if threshold <= 0:
            return False
        window = self.bridge_data.self_maintenance_window_seconds
        recent = self._job_tracker.count_recent_resource_faults(window, now=now)
        if recent < threshold:
            return False
        cooldown = self.bridge_data.self_maintenance_cooldown_seconds
        pause_reason = f"{recent} resource/OOM faults in the last {window:.0f}s (threshold {threshold})"
        self._state.self_throttle_paused = True
        self._state.self_throttle_paused_until = now + cooldown
        self._state.self_throttle_pause_owner = PopPauseOwner.FAULT_THROTTLE
        self._state.self_throttle_pause_reason = pause_reason
        self._action_ledger.record(
            LedgerEventType.POP_PAUSE_ARMED,
            reason=pause_reason,
            detail={
                "owner": PopPauseOwner.FAULT_THROTTLE.value,
                "duration_seconds": round(cooldown, 1),
                "recent_faults": recent,
                "threshold": threshold,
            },
        )
        logger.warning(
            f"Self-throttle engaged: {pause_reason}; pausing job pops locally for {cooldown:.0f}s so the "
            "horde does not force the worker into maintenance. In-flight jobs will finish.",
        )
        return True

    def _on_terminal_job_fault(self, model: str | None) -> None:
        """Record one terminally faulted generation against the fault-rate breaker's window and the pop claim.

        Shutdown is excluded: the drain deliberately faults the remaining backlog so the horde reissues it
        promptly, and pausing intake on a worker that is already leaving accepts nothing either way. A claim
        held for the faulted model releases, so the offer stops narrowing to work that fails on the card.
        """
        if self._state.shutting_down:
            return
        self._inference_scheduler.note_terminal_job_fault(model)
        now = time.time()
        self._terminal_fault_history.append((now, model))
        cutoff = now - TERMINAL_FAULT_BREAKER_WINDOW_SECONDS
        self._terminal_fault_history = [entry for entry in self._terminal_fault_history if entry[0] >= cutoff]

    def _arm_terminal_fault_breaker(self, now: float) -> None:
        """Pause pops when terminal generation faults of any cause spike, escalating on a repeat trip.

        The horde counts dropped jobs regardless of what caused them, so this breaker does too: a fault
        class tied to no single model, and the burst of non-retryable faults a model quarantine's backlog
        sweep emits, both trip it. A quarantine with a deep backlog therefore pauses intake immediately,
        which is the intent; the backlog drains, the horde reissues that work elsewhere, and the worker
        rejoins with the poison model already out of rotation.
        """
        cutoff = now - TERMINAL_FAULT_BREAKER_WINDOW_SECONDS
        recent = [entry for entry in self._terminal_fault_history if entry[0] >= cutoff]
        if len(recent) < TERMINAL_FAULT_BREAKER_THRESHOLD:
            return

        escalating = (
            self._terminal_fault_breaker_last_trip_at > 0.0
            and now - self._terminal_fault_breaker_last_trip_at <= TERMINAL_FAULT_BREAKER_ESCALATION_DECAY_SECONDS
        )
        self._terminal_fault_breaker_escalation = self._terminal_fault_breaker_escalation + 1 if escalating else 0
        cooldown = min(
            TERMINAL_FAULT_BREAKER_COOLDOWN_SECONDS * (2**self._terminal_fault_breaker_escalation),
            TERMINAL_FAULT_BREAKER_MAX_COOLDOWN_SECONDS,
        )
        self._terminal_fault_breaker_last_trip_at = now
        # The pause is this evidence's answer, so the same faults must not re-trip the breaker the instant
        # the cooldown lifts: only faults occurring after the resume count towards the next trip.
        self._terminal_fault_history = []

        models = sorted({model for _when, model in recent if model is not None})
        models_label = ", ".join(models)
        pause_reason = (
            f"{len(recent)} terminal job faults in the last {TERMINAL_FAULT_BREAKER_WINDOW_SECONDS:.0f}s "
            f"(threshold {TERMINAL_FAULT_BREAKER_THRESHOLD})"
        )
        self._state.self_throttle_paused = True
        self._state.self_throttle_paused_until = now + cooldown
        self._state.self_throttle_pause_owner = PopPauseOwner.FAULT_THROTTLE
        self._state.self_throttle_pause_reason = pause_reason
        self._action_ledger.record(
            LedgerEventType.POP_PAUSE_ARMED,
            reason=pause_reason,
            detail={
                "owner": PopPauseOwner.FAULT_THROTTLE.value,
                "duration_seconds": round(cooldown, 1),
                "terminal_faults": len(recent),
                "threshold": TERMINAL_FAULT_BREAKER_THRESHOLD,
                "escalation": self._terminal_fault_breaker_escalation,
                "models": models_label,
            },
        )
        across = f" across {models_label}" if models_label else ""
        logger.warning(
            f"Fault-rate breaker engaged: {pause_reason}{across}; pausing job pops locally for "
            f"{cooldown:.0f}s so the horde does not force the worker into maintenance for dropping too many "
            "jobs. In-flight jobs will finish.",
        )

    def _drive_server_maintenance_recovery(self) -> None:
        """Keep a horde-maintenance episode audible and, when the worker is fit again, ask the horde to end it.

        Horde-forced maintenance has no expiry and no horde-side release: the worker is rejected on every pop
        until something clears the flag. The rejection is logged once and the periodic status print is muted
        while it holds, so an episode is otherwise silent for however long it lasts. This drives both halves
        of the answer: a heartbeat that keeps the episode in the log, and a bounded, remediation-gated
        sequence of attempts to clear the flag so the worker rejoins on its own once its local remedies have
        removed the cause.
        """
        if not self._state.last_pop_maintenance_mode:
            self._close_server_maintenance_episode()
            return
        now = time.time()
        # The popper stamps the latch; stamp it here for a latch set by anything that did not, so the episode
        # keeps one stable anchor. Deriving a fresh fallback every tick would re-open the episode each pass
        # and push the attempt and heartbeat deadlines forever forward.
        if not self._state.server_maintenance_latched_at:
            self._state.server_maintenance_latched_at = now
        latched_at = self._state.server_maintenance_latched_at
        if self._server_maintenance_episode_marker != latched_at:
            self._open_server_maintenance_episode(latched_at, now=now)
        self._maybe_attempt_server_maintenance_clear(now)
        self._maybe_log_server_maintenance_heartbeat(now, latched_at=latched_at)

    def _open_server_maintenance_episode(self, latched_at: float, *, now: float) -> None:
        """Start the attempt schedule for a newly observed maintenance episode.

        A new episode that follows soon after the worker cleared the previous one is the horde reversing that
        clear, so the interval doubles: the worker was not as fit as its local checks believed, and repeating
        the same clear at the same cadence would only repeat that. A long healthy stretch between the two
        instead says the conditions are unrelated and the schedule starts over.
        """
        self._server_maintenance_episode_marker = latched_at
        self._server_maintenance_clear_attempts = 0
        if self._server_maintenance_last_clear_at > 0.0:
            since_clear = now - self._server_maintenance_last_clear_at
            if since_clear <= SERVER_MAINTENANCE_RETRIP_WINDOW_SECONDS:
                self._server_maintenance_clear_escalation = min(
                    self._server_maintenance_clear_escalation + 1,
                    SERVER_MAINTENANCE_MAX_CLEAR_ESCALATION,
                )
            elif since_clear >= SERVER_MAINTENANCE_ESCALATION_DECAY_SECONDS:
                self._server_maintenance_clear_escalation = 0
        self._server_maintenance_next_clear_at = latched_at + self._server_maintenance_clear_interval(0)
        self._server_maintenance_next_heartbeat_at = latched_at + SERVER_MAINTENANCE_HEARTBEAT_INTERVAL_SECONDS

    def _close_server_maintenance_episode(self) -> None:
        """Retire the episode bookkeeping once the worker is out of maintenance.

        An episode the worker made attempts in and then left is the evidence that one of those attempts
        worked, since only a successful pop clears the latch. That timestamp is what a later episode measures
        its re-trip escalation against; the escalation itself deliberately survives, so a worker the horde
        keeps pushing back out widens its interval across episodes rather than resetting each time.
        """
        if self._server_maintenance_episode_marker == 0.0:
            return
        if self._server_maintenance_clear_attempts > 0:
            self._server_maintenance_last_clear_at = time.time()
        self._server_maintenance_episode_marker = 0.0
        self._server_maintenance_clear_attempts = 0
        self._server_maintenance_next_clear_at = 0.0
        self._server_maintenance_next_heartbeat_at = 0.0

    def _server_maintenance_clear_interval(self, attempts_made: int) -> float:
        """Return the delay before the attempt that follows ``attempts_made`` already-made attempts."""
        index = min(attempts_made, len(SERVER_MAINTENANCE_CLEAR_BACKOFF_SECONDS) - 1)
        base = SERVER_MAINTENANCE_CLEAR_BACKOFF_SECONDS[index]
        return min(
            base * (2**self._server_maintenance_clear_escalation), SERVER_MAINTENANCE_CLEAR_MAX_INTERVAL_SECONDS
        )

    def _server_maintenance_clear_disallowed_reason(self) -> str | None:
        """Return why auto-clear may not run for this episode at all, or None when it is allowed.

        These are properties of the episode rather than of the moment: none of them can change while the
        episode lasts, so a disallowed episode simply never attempts a clear.
        """
        if not self.bridge_data.auto_clear_server_maintenance:
            return "auto_clear_server_maintenance is off"
        if self._state.server_maintenance_locally_intended:
            return "this worker's maintenance was set deliberately from the dashboard or a supervisor"
        if not self._state.server_maintenance_forced_by_server:
            return "the horde's maintenance reason is not one it imposed on this worker"
        return None

    def _server_maintenance_unfit_reason(self, now: float) -> str | None:
        """Return why the worker is not currently fit to rejoin the horde, or None when it is.

        Clearing maintenance while the worker still cannot serve hands the horde jobs it will drop, which
        re-earns the pause and teaches the horde the worker is worse than it is. The three checks are the
        remediation evidence: a slot free to take work, no pop pause standing over the worker, and a quiet
        stretch since the last terminal fault (the quarantine or breaker that answered the storm has by then
        removed its cause).
        """
        if not self.is_free_inference_process_available():
            return "no inference process is free to take a job"
        if self._state.self_throttle_paused:
            reason = self._state.self_throttle_pause_reason or "a local pop pause is in force"
            return f"job pops are paused locally ({reason})"
        if self._state.supervisor_paused:
            return "job pops are paused by the operator"
        cutoff = now - SERVER_MAINTENANCE_FAULT_QUIET_SECONDS
        recent_faults = sum(1 for when, _model in self._terminal_fault_history if when >= cutoff)
        if recent_faults:
            return f"{recent_faults} job(s) faulted in the last {SERVER_MAINTENANCE_FAULT_QUIET_SECONDS:.0f}s"
        return None

    def _maybe_attempt_server_maintenance_clear(self, now: float) -> None:
        """Ask the horde to clear this worker's maintenance when the schedule and the worker's health allow.

        An unfit worker defers without consuming the attempt, so the clear happens as soon as the pool
        recovers rather than waiting out another interval. The local latch is deliberately left alone: only a
        successful pop proves the horde is sending work again, so that remains the single signal that ends
        the episode.
        """
        if self._server_maintenance_clear_disallowed_reason() is not None:
            return
        if now < self._server_maintenance_next_clear_at:
            return
        unfit_reason = self._server_maintenance_unfit_reason(now)
        if unfit_reason is not None:
            logger.debug(f"Holding the horde-maintenance clear attempt: {unfit_reason}.")
            return

        self._server_maintenance_clear_attempts += 1
        attempt = self._server_maintenance_clear_attempts
        next_interval = self._server_maintenance_clear_interval(attempt)
        self._server_maintenance_next_clear_at = now + next_interval
        logger.warning(
            f"Asking the horde to clear this worker's forced maintenance (attempt {attempt}); the pool is "
            f"healthy and the condition that earned it is no longer producing faults. Retrying in "
            f"{next_interval:.0f}s if the horde keeps rejecting pops.",
        )
        # The horde API call is blocking; run it off the control loop so a slow or unreachable horde can
        # never stall the worker's tick. Only the image worker is cleared: the episode is its pop latch, and
        # another role an operator holds deliberately must stay held.
        threading.Thread(
            target=self._set_server_maintenance_safe,
            args=(False, (WorkloadKind.IMAGE_GENERATION,)),
            name="auto-clear-maintenance",
            daemon=True,
        ).start()

    def _maybe_log_server_maintenance_heartbeat(self, now: float, *, latched_at: float) -> None:
        """Restate an ongoing maintenance episode on the heartbeat interval."""
        if now < self._server_maintenance_next_heartbeat_at:
            return
        self._server_maintenance_next_heartbeat_at = now + SERVER_MAINTENANCE_HEARTBEAT_INTERVAL_SECONDS
        elapsed_minutes = (now - latched_at) / 60
        rejections = self._state.server_maintenance_pop_rejections
        disallowed = self._server_maintenance_clear_disallowed_reason()
        if disallowed is not None:
            outlook = f"The worker will not clear it itself: {disallowed}."
        else:
            unfit_reason = self._server_maintenance_unfit_reason(now)
            if unfit_reason is not None:
                outlook = (
                    f"Auto-clear attempt {self._server_maintenance_clear_attempts + 1} is waiting for the "
                    f"worker to be fit to serve: {unfit_reason}."
                )
            else:
                wait = max(0.0, self._server_maintenance_next_clear_at - now)
                outlook = f"Auto-clear attempt {self._server_maintenance_clear_attempts + 1} in {wait:.0f}s."
        logger.warning(
            f"The horde still has this worker in maintenance ({elapsed_minutes:.0f} minutes so far): "
            f"{rejections} job pops have been rejected since it engaged and no work is being taken. "
            f"{outlook}",
        )

    def _apply_post_processing_fault_breaker(self) -> None:
        """Trip or auto-recover the reactive post-processing over-commit breaker.

        A post-processing peak that cannot be hosted (a single-process worker on a tiny card, or a card a job
        over-commits) faults the job; the horde reissues it, but a worker that keeps faulting trips the horde's
        forced-maintenance, the very spiral this guards against. When such faults (the
        :attr:`PostProcessingFaultCause.VRAM_OVERCOMMIT` cause, the only one the tracker counts) exceed the
        configured threshold within the window, stop advertising post-processing so the worker is no longer handed
        upscale/face-fix jobs it cannot host. Making room for a chain is the dispatch-side reclaim ladder's job,
        so a fault here only counts. Once latched, the fault-count breaker auto-recovers on a quiet window and
        the offer probe (see :meth:`_maybe_reenable_post_processing_after_breaker`).
        """
        if not self.bridge_data.post_processing_fault_breaker_enabled:
            return
        window = self.bridge_data.post_processing_fault_window_seconds
        now = time.time()
        recent_faults = self._job_tracker.count_recent_post_processing_faults(window, now=now)

        if self._state.post_processing_disabled_by_breaker:
            self._maybe_reenable_post_processing_after_breaker(recent_faults=recent_faults)
            return

        if recent_faults <= 0:
            return

        threshold = self.bridge_data.post_processing_fault_threshold
        if recent_faults <= threshold:
            return

        self._state.post_processing_disabled_by_breaker = True
        self._state.post_processing_breaker_auto_recoverable = True
        self._state.post_processing_breaker_tripped_at = now
        self._state.post_processing_disabled_reason = (
            f"{recent_faults} post-processing over-commit faults in {window:.0f}s; suppressed until the fault "
            "window passes with no further faults, or on restart."
        )
        logger.warning(
            f"Post-processing fault breaker tripped: {recent_faults} post-processing over-commit fault(s) in the "
            f"last {window:.0f}s (threshold {threshold}). Disabling post-processing advertising so the worker "
            "stops being handed upscale/face-fix jobs it cannot host (which keep faulting and risk the horde "
            "forcing maintenance). It re-enables automatically once the fault window passes with no further "
            "over-commit faults and a driven card can host the post-processing peak.",
        )

    def _maybe_reenable_post_processing_after_breaker(self, *, recent_faults: int) -> None:
        """Re-enable post-processing once the fault window is quiet and the offer probe finds a card for it.

        Only a latch carrying the auto-recoverable marker recovers here; one set without it holds to restart.
        Re-enable needs no over-commit fault within the window and the same probe the offer
        gate uses (:meth:`_post_processing_offer_denial`), so the breaker never re-opens what the offer would
        refuse. A host with no device reading has no card the probe can rule out and re-enables on the window
        alone. Edge-triggered: it runs only while the latch is set and clears it, so the log fires once.
        """
        if not self._state.post_processing_breaker_auto_recoverable:
            return
        if recent_faults > 0:
            return
        if self._post_processing_offer_denial() is not None:
            return
        self._state.post_processing_disabled_by_breaker = False
        self._state.post_processing_breaker_auto_recoverable = False
        self._state.post_processing_breaker_tripped_at = 0.0
        self._state.post_processing_disabled_reason = ""
        logger.info(
            "Post-processing fault breaker cleared: the fault window elapsed with no further over-commit faults "
            "and a driven card can host the post-processing peak. Re-enabling post-processing advertising.",
        )

    def _post_processing_offer_denial(self) -> VramVerdict | None:
        """Return the first card's DENY when every driven card denies the post-processing peak, else None.

        The offer is a derived verdict of the one VRAM arbiter, asked the same PP_JOB question dispatch asks.
        Only DENY counts against it. DENY is the arbiter's structural ``candidate > total - noise - foreign
        floor``, which a free-VRAM dip cannot produce, while a DEFER means the dispatch-side ladder can make
        room. A card with no cycle state answers a relaxed FITS, and a host with no driven-card reading has no
        card to deny on, so both keep the offer open as every gate does on missing telemetry.
        """
        first_denial: VramVerdict | None = None
        for device_index in sorted(self._last_device_reading_by_device):
            verdict = self._vram_arbiter.evaluate(
                self._post_process_orchestrator.build_offer_request(
                    device_index=device_index,
                    candidate_delta_mb=_POST_PROCESSING_PEAK_MB,
                ),
            )
            if verdict.disposition is not VramDisposition.DENY:
                return None
            if first_denial is None:
                first_denial = verdict
        return first_denial

    def _apply_post_processing_headroom_gate(self) -> None:
        """Withhold post-processing advertising while no driven card could ever host the post-processing peak.

        Reads :meth:`_post_processing_offer_denial` every tick with no sustain window. The DENY it closes on is
        structural and so stable by construction, and a transient shortage is the dispatch ladder's to
        resolve. Shares the fault breaker's master switch. Edge-triggered logs on both transitions.
        """
        if not self.bridge_data.post_processing_fault_breaker_enabled:
            # An operator who turned the self-protection off has opted out of the worker second-guessing its
            # own post-processing advertising.
            self._state.post_processing_withheld_for_headroom = False
            return

        denial = self._post_processing_offer_denial()
        if denial is not None:
            if not self._state.post_processing_withheld_for_headroom:
                self._state.post_processing_withheld_for_headroom = True
                logger.warning(
                    "Withholding post-processing advertising: the VRAM arbiter rules out the post-processing "
                    f"lane's ~{_POST_PROCESSING_PEAK_MB / 1024:.1f}GB peak on every driven card, so a "
                    f"post-processing job could only fault. {denial.stated}.",
                )
            return

        if self._state.post_processing_withheld_for_headroom:
            self._state.post_processing_withheld_for_headroom = False
            logger.info(
                "Re-advertising post-processing: the VRAM arbiter no longer rules out the post-processing "
                f"lane's ~{_POST_PROCESSING_PEAK_MB / 1024:.1f}GB peak on every driven card.",
            )

    def _all_governed_cards_under_vram_pressure(self) -> bool:
        """Whether every governed card sits below the device-free governor's soft floor.

        The popper's whole-card-model offer narrowing reads this: a model that requires the whole card has nowhere
        to go while no card is HEALTHY, so it comes off the offer. The question is worker-wide because the offer
        is (the worker routes a popped job to whichever card can serve it), so one healthy card answers no. A
        host with no governed card (no NVML reading yet) also answers no, keeping the offer unnarrowed while
        pressure is unmeasurable.
        """
        if not self._governor_states_by_device:
            return False
        return all(state is not GovernorState.HEALTHY for state in self._governor_states_by_device.values())

    def set_maintenance(self, enabled: bool, workloads: Iterable[WorkloadKind] | None = None) -> None:
        """Set the *server-side* maintenance flag of this worker's logical workers via the horde API (blocking).

        ``enabled=True`` puts a worker into maintenance on the horde (it stops being sent jobs);
        ``enabled=False`` clears it. This is the true horde-side "maintenance mode" the job-pop response
        signals, distinct from the local pop-pause (:attr:`WorkerState.supervisor_paused`). Each enabled role
        is its own worker on the horde, so ``workloads`` names which of them to change by the workload each
        role serves; None means every enabled role. A workload whose role is off has no worker to change and
        is skipped. Runs a blocking API call, so live callers from the control loop must invoke it off-loop
        (see :meth:`_apply_supervisor_command`).
        """
        simple_client = AIHordeAPISimpleClient()
        verb = "placed into" if enabled else "removed from"
        names_by_workload = enabled_worker_names_by_workload(self.bridge_data)
        chosen = names_by_workload.keys() if workloads is None else [w for w in workloads if w in names_by_workload]
        for workload in chosen:
            worker_name = names_by_workload[workload]
            worker_details = lookup_worker_by_name(simple_client, worker_name)
            if worker_details is None:
                # The list lookup sees active workers only. A worker that was stopped while in maintenance
                # is idle on the horde at the next start, and it is exactly the one the startup clear is for,
                # so the idle-aware by-name endpoint is asked before the name is declared unregistered.
                worker_details = lookup_registered_worker(worker_name, self.bridge_data.api_key)
            if worker_details is None:
                logger.debug(
                    f"Worker with name {worker_name} is not registered yet (the horde creates it on first "
                    f"pop); nothing to set maintenance={enabled} on.",
                )
                continue
            simple_client.worker_modify(
                ModifyWorkerRequest(
                    apikey=self.bridge_data.api_key,
                    worker_id=worker_details.id_,
                    maintenance=enabled,
                ),
            )
            logger.debug(f"Ensured worker with name {worker_name} ({worker_details.id_}) is {verb} maintenance.")

    def remove_maintenance(self) -> None:
        """Remove the server-side maintenance from the named worker.

        Thin convenience wrapper over :meth:`set_maintenance` (``set_maintenance(False)``).
        """
        self.set_maintenance(False)

    def _note_deliberate_server_maintenance(self, enabled: bool, workloads: Iterable[WorkloadKind] | None) -> None:
        """Record which of this worker's logical workers a local surface asked to hold, so recovery honours it.

        Recorded where the decision is made rather than where the API call happens: the intent stands even if
        the call is slow or fails, and the worker's own maintenance recovery uses the same helper to reach
        the horde without that being mistaken for somebody asking for the pause. None addresses every enabled
        role, as the command does.
        """
        addressed = set(enabled_worker_names_by_workload(self.bridge_data)) if workloads is None else set(workloads)
        intended = self._state.server_maintenance_locally_intended_workloads
        if enabled:
            intended |= addressed
        else:
            intended -= addressed

    def _set_server_maintenance_safe(self, enabled: bool, workloads: Iterable[WorkloadKind] | None = None) -> None:
        """Best-effort off-loop ``set_maintenance`` for the supervisor toggle; never raises into the thread."""
        try:
            self.set_maintenance(enabled, workloads)
        except Exception as e:
            logger.warning(f"Failed to set server-side maintenance={enabled}: {type(e).__name__} {e}")

    def enable_performance_mode(self) -> None:
        """Enable performance mode."""
        # Re-applied here (init + every config reload) so a live change to max_inference_attempts takes
        # effect without a restart, alongside the other performance-related thresholds.
        self._job_tracker.set_retry_policy(self.bridge_data.max_inference_attempts)

        # The megapixelstep budget bounds how much work-in-magnitude the worker holds at once, so it must
        # scale with how many cards are chewing on it: a flat budget sized for one card pauses intake on an
        # N-card worker while N-1 cards idle. Each driven card contributes the budget its own effective
        # (per-card override applied) performance mode names; one card with no overrides reproduces the
        # original flat value exactly. Each card's effective config is ``CardRuntime.config``.
        # ``_apply_reloaded_bridge_data`` refreshes it, and the file-watch reload then calls this method.
        card_budgets: dict[int, int] = {}
        if self._card_runtimes:
            card_budgets = {
                index: _performance_mode_megapixelsteps(card.config)
                for index, card in sorted(self._card_runtimes.items())
            }
            threshold = sum(card_budgets.values())
        else:
            threshold = _performance_mode_megapixelsteps(self.bridge_data)
        self._job_tracker.set_performance_mode_thresholds(threshold, card_budgets)

        if self.bridge_data.high_performance_mode:
            logger.info("High performance mode enabled")
            if not self.bridge_data.safety_on_gpu:
                logger.warning(
                    "If you have a high-end GPU, you should enable safety on GPU (safety_on_gpu in the config).",
                )
        elif self.bridge_data.moderate_performance_mode:
            logger.info("Moderate performance mode enabled")
        else:
            logger.info("Normal performance mode enabled")
        if len(card_budgets) > 1:
            per_card = ", ".join(f"card {index}: {budget}" for index, budget in sorted(card_budgets.items()))
            logger.info(f"Megapixelstep intake budget across {len(card_budgets)} cards: {threshold} ({per_card})")

        if self.bridge_data.high_performance_mode and self.bridge_data.moderate_performance_mode:
            logger.warning("Both high and moderate performance modes are enabled. Using high performance mode.")

    def is_time_for_shutdown(self) -> bool:
        """Return true if it is time to shut down."""
        return self._shutdown_manager.is_time_for_shutdown()

    def is_free_inference_process_available(self) -> bool:
        """Return true if there is an inference process available which can accept a job."""
        return self._process_map.num_available_inference_processes() > 0

    def is_any_model_preloaded(self) -> bool:
        """Return true if any model is preloaded."""
        return self._process_map.num_preloaded_processes() > 0

    def has_queued_jobs(self) -> bool:
        """Return true if there are any jobs not already in progress but are popped."""
        return any(job not in self._job_tracker.jobs_in_progress for job in self._job_tracker.jobs_pending_inference)

    def get_expected_ram_usage(self, horde_model_name: str) -> int:  # TODO: Use or rework this
        """Return the expected RAM usage of the given model, in bytes."""
        if self.stable_diffusion_reference is None:
            raise ValueError("stable_diffusion_reference is None")

        horde_model_record = self.stable_diffusion_reference[horde_model_name]

        if horde_model_record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1:
            return int(3 * 1024 * 1024 * 1024)
        if horde_model_record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_512:
            return 4 * 1024 * 1024 * 1024
        if horde_model_record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_768:
            return 5 * 1024 * 1024 * 1024
        if horde_model_record.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl:
            return int(5.75 * 1024 * 1024 * 1024)

        raise ValueError(f"Model {horde_model_name} has an unknown baseline {horde_model_record.baseline}")

    async def receive_and_handle_process_messages(self) -> None:
        """Receive and handle any messages from the child processes.

        Delegates to MessageDispatcher.
        """
        await self._message_dispatcher.receive_and_handle_process_messages()

    def _log_resource_budget_posture(self) -> None:
        """Log, once at startup, whether the VRAM/RAM budget is active and how it will behave.

        This is the "warn loudly" half of the auto-throttle: the operator is told up front that the budget
        gates preloads and concurrent dispatch on measured free VRAM/RAM and evicts idle resident models
        under measured pressure (so any eviction churn they see later is expected and the remedy is to reduce
        the model set). The runtime budget is the actual enforcement; this only surfaces the posture.
        """
        if not self.bridge_data.enable_vram_budget:
            logger.warning(
                "VRAM/RAM budget is disabled (enable_vram_budget=false): the worker will not guard "
                "against multiple inference processes over-committing the GPU. Not recommended on a "
                "shared or consumer GPU.",
            )
            self._log_inert_budget_dependent_flags()
            return

        primary_device = self._device_map.root.get(0)
        total_vram_mb = round(primary_device.total_memory / (1024 * 1024)) if primary_device is not None else None
        total_vram_note = f"{total_vram_mb} MB VRAM" if total_vram_mb is not None else "an unknown amount of VRAM"

        logger.info(
            f"VRAM/RAM budget active (reserve {self.bridge_data.vram_reserve_mb} MB VRAM / "
            f"{self.bridge_data.ram_reserve_mb} MB RAM on {total_vram_note}): preloads and concurrent "
            "dispatch are gated on measured free VRAM/RAM, and idle resident models are evicted under "
            "pressure to prevent out-of-memory crashes.",
        )

    def _log_inert_budget_dependent_flags(self) -> None:
        """Name the features an operator switched on that the disabled budget silently makes inert.

        Every one of these is gated on the measured VRAM/RAM budget being active, so with the budget off they
        do nothing at all. An operator who deliberately enabled one and sees no sign of it would otherwise have
        no way to connect the two settings; the remedy (turn the budget back on) is only obvious once the
        dependency is stated. Only flags the operator set explicitly are named, so a default-on flag nobody
        asked for does not produce a warning about a feature they never wanted.
        """
        inert = [
            name
            for name, read in BUDGET_DEPENDENT_FLAGS
            if read(self.bridge_data) is True and self._is_config_field_explicit(name)
        ]
        if not inert:
            return
        logger.warning(
            f"These settings are inert while enable_vram_budget is false: {', '.join(inert)}. Each is gated on "
            "the measured VRAM/RAM budget, so it has no effect until the budget is enabled.",
        )

    def _is_config_field_explicit(self, field_name: str) -> bool:
        """Whether the operator set this config field themselves rather than inheriting its default.

        An unreadable set means nothing can be shown to be explicit, so nothing is disclosed.
        """
        fields_set = self.bridge_data.model_fields_set
        if not isinstance(fields_set, (set, frozenset)):
            return False
        return field_name in fields_set

    async def unload_models_from_vram(
        self,
        process_with_model: HordeProcessInfo,
    ) -> None:
        """Unload models from VRAM from processes that are not running a job."""
        self._inference_scheduler.unload_models_from_vram(process_with_model)

    async def start_evaluate_safety(self) -> None:
        """Start evaluating the safety of the next job pending a safety check, if any.

        The arbiter's device picture is refreshed first, because the check's room on the card is priced
        against it.
        """
        self._begin_vram_arbiter_cycle()
        await self._safety_orchestrator.start_evaluate_safety()

    async def start_post_processing(self) -> None:
        """Dispatch the next job pending post-processing to the dedicated lane, if any."""
        await self._post_process_orchestrator.start_post_processing()

    async def _start_post_processing_with_fresh_vram_snapshot(self) -> None:
        """Refresh the arbiter's device picture, then drive the post-processing drain."""
        self._begin_vram_arbiter_cycle()
        await self.start_post_processing()

    def _disaggregation_loader_identity(self, job_info: HordeJobInfo) -> HordeStageModelMixin:
        """Build the model-identity fields a disaggregated stage loads a subset of, from a job."""
        sdk_job = job_info.sdk_api_job_info
        loras = sdk_job.payload.loras
        return HordeStageModelMixin(
            horde_model_name=sdk_job.model or "",
            will_load_loras=bool(loras),
            seamless_tiling_enabled=bool(sdk_job.payload.tiling),
        )

    def _on_disaggregated_images_ready(
        self,
        job_info: HordeJobInfo,
        images: list[HordeImageResult],
        state: GENERATION_STATE,
        fault: DisaggregatedFault | None,
        time_elapsed: float | None,
    ) -> None:
        """Queue a completed disaggregated job's images for routing into the safety pipeline.

        Called synchronously from the orchestrator; the async safety hand-off runs in the control loop
        (:meth:`drive_disaggregation`) so decode completion never blocks the orchestrator. ``fault`` carries
        the reason and faulting process id when the job faulted (None on success), so the synthetic result
        the parent builds is not blank and does not misattribute the process. ``time_elapsed`` is the job's
        end-to-end generation span (None when the orchestrator recorded no registration timestamp), carried
        onto the synthetic result so a disaggregated completion reports a real duration for submit accounting.
        """
        self._disaggregated_completions.append((job_info, images, state, fault, time_elapsed))

    def _on_disaggregation_sampling_complete(self, job_info: HordeJobInfo) -> None:
        """Free the sampler slot the instant a disaggregated job's sampling finishes.

        Moves the job out of the inference concurrency cap into the decoding stage (it stays in-flight
        through the image lane's decode), so the scheduler can admit the next job onto the released sampler.
        """
        self._job_tracker.mark_disaggregation_decoding(job_info.sdk_api_job_info)

    def _reroute_disaggregated_job_monolithic(self, job_info: HordeJobInfo, reason: str) -> None:
        """Return a disaggregated job to the monolithic inference path (the orchestrator has released it).

        Called synchronously by the orchestrator when a stage kept failing resource-class (device
        out-of-memory) past its defer window, or when the stage's role lane is deliberately paused off-GPU: the
        job is still owned/tracked, so it is moved back to the pending-inference queue (latched so the re-claim
        runs monolithic) rather than being faulted. The scheduler then preloads and dispatches it via
        START_INFERENCE on the next cycle. ``reason`` is the orchestrator's own phrase for which of those
        happened, carried into the operator-facing line so a paused lane is not reported as device pressure.
        """
        sdk_job = job_info.sdk_api_job_info
        if not self._job_tracker.requeue_disaggregated_for_monolithic(sdk_job):
            logger.error(
                f"Disaggregation re-route could not return job {sdk_job.id_} to the monolithic queue; it is not "
                "in a re-routable stage (it may have already completed or faulted).",
            )
            return
        logger.opt(colors=True).warning(
            "<fg #f0beff>Job {} re-routed to the monolithic inference path: {}.</>",
            str(sdk_job.id_)[:8],
            reason,
        )

    def _disaggregation_class_eligible(self, sdk_job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``sdk_job`` belongs to the class of jobs that run disaggregated (stable, no liveness).

        Class membership is a property of the job and the worker config alone: pipeline disaggregation is
        enabled; the job's effective (post-fallback) source processing is txt2img/img2img/remix with no
        control_type and no transparency (the layerdiffuse decode graph is not identity-validated on the
        staged path); its model is not an inpainting-variant checkpoint (whose UNet takes the masked-image
        input channels the txt2img sample graph does not supply, so the staged sampler would fault); its
        model's baseline is an SD1.5 or SDXL family (the only v1-validated families, resolved from the loaded
        model reference, never guessed from the name); and the job has not been re-routed out of the pipeline.
        Effective source processing is the SDK's single-truth resolution: a source-requiring
        mode (img2img/inpainting/outpainting/remix) whose source image is unusable resolves to txt2img, so
        such a pop is class-eligible as the txt2img job it will actually run. It deliberately does not
        consult live role processes or transient residency state, so residency forecasting charges a job that
        will run disaggregated its sampler-only footprint even during a whole-card window when the lane is
        paused: were this coupled to liveness, the forecast would flip to the monolithic footprint mid-window
        and re-demand whole-card residency, a self-reinforcing loop that starves the encode lane.
        """
        if not self.bridge_data.enable_pipeline_disaggregation:
            return False
        if resolve_effective_source_processing(sdk_job) not in ("txt2img", "img2img", "remix"):
            return False
        if sdk_job.payload.control_type:
            return False
        if sdk_job.payload.transparent:
            return False
        if sdk_job.model is None:
            return False
        # An inpainting-variant checkpoint's UNet takes the masked-image-plus-mask input; the txt2img sample
        # graph the staged path builds does not supply it, so the sampler faults on the first slice. Route
        # such a model whole, where its graph construction accommodates the inpainting input.
        if self._model_metadata.is_inpainting(sdk_job.model):
            return False
        # A job re-routed to the monolithic path (its disaggregated stage kept failing resource-class past the
        # defer window) is monolithic in every respect from then on: charged its full footprint and never
        # re-claimed into the pipeline.
        if self._job_tracker.is_disaggregation_declined(sdk_job):
            return False
        baseline = self._model_metadata.get_baseline(sdk_job.model)
        return baseline is not None and str(baseline) in _DISAGGREGATION_V1_BASELINES

    def _disaggregation_roles_live(self) -> bool:
        """Whether both role processes the disaggregated pipeline needs are live and healthy.

        Requires the encode-service (component) process and the VAE lane (the image lane). Liveness, not
        idle-availability: a lane busy decoding the previous job is exactly the pipelined state, and the
        orchestrator queues this job's decode until the lane frees. Requiring the lane idle here would demote
        every job to monolithic the moment the pipeline started overlapping, defeating disaggregation. The
        dedicated post-processing lane is NOT required: VAE stages run on the VAE lane, not on it.
        """
        if self._process_map.num_loaded_component_processes() < 1:
            return False
        return self._process_map.num_loaded_vae_lane_processes() >= 1

    _DISAGGREGATION_UNAVAILABLE_WARN_SECONDS = 60.0
    """How long disaggregation routing stays continuously unavailable before the silence-breaker warns once.

    Brief unavailability is normal (a lane cycling, a whole-card residency holding the card), so the warning is
    withheld until the outage has persisted past this window, then emitted once. Without it a lane that fails to
    return leaves every job silently routing monolithic with no signal that the advertised disaggregation is
    dead."""

    def _note_disaggregation_availability(self) -> None:
        """Emit one edge-latched WARNING when enabled disaggregation routing stays unavailable too long.

        When pipeline disaggregation is enabled but its role processes are not live (a lane paused off the GPU
        or absent), every job silently routes monolithic. This surfaces that: once the outage has persisted for
        :attr:`_DISAGGREGATION_UNAVAILABLE_WARN_SECONDS` a single WARNING names which role is down and why (pause
        owner or process absence). The latch clears when routing returns, re-arming the warning for the next
        outage, so a flapping lane does not spam the log.
        """
        if not self.bridge_data.enable_pipeline_disaggregation:
            self._disaggregation_unavailable_since = None
            self._disaggregation_unavailable_logged = False
            return
        if self._disaggregation_roles_live():
            self._disaggregation_unavailable_since = None
            self._disaggregation_unavailable_logged = False
            return

        now = time.monotonic()
        if self._disaggregation_unavailable_since is None:
            self._disaggregation_unavailable_since = now
            return
        if self._disaggregation_unavailable_logged:
            return
        elapsed = now - self._disaggregation_unavailable_since
        if elapsed < self._DISAGGREGATION_UNAVAILABLE_WARN_SECONDS:
            return

        self._disaggregation_unavailable_logged = True
        logger.warning(
            f"Pipeline disaggregation has been unavailable for {elapsed:.0f}s: all jobs are routing monolithic. "
            f"component lane: {self._service_lane_availability_note(HordeProcessType.COMPONENT)}; "
            f"VAE lane: {self._service_lane_availability_note(HordeProcessType.VAE_LANE)}.",
        )

    def _service_lane_availability_note(self, process_type: HordeProcessType) -> str:
        """Describe why a disaggregation role lane is or is not live, for the silence-breaker warning."""
        lifecycle = self._process_lifecycle
        if process_type is HordeProcessType.COMPONENT:
            live = self._process_map.num_loaded_component_processes() >= 1
            paused = lifecycle.is_component_gpu_paused
            owner = lifecycle.component_pause_owner
        else:
            live = self._process_map.num_loaded_vae_lane_processes() >= 1
            paused = lifecycle.is_vae_lane_gpu_paused
            owner = lifecycle.vae_lane_pause_owner
        if live:
            return "live"
        if paused:
            return f"down (paused off-GPU by {owner.value if owner is not None else 'unknown'})"
        return "down (no live process)"

    def _is_disaggregatable_sdk_job(self, sdk_job: ImageGenerateJobPopResponse) -> bool:
        """Whether ``sdk_job`` should be dispatched down the disaggregated pipeline right now.

        The dispatch-time predicate: the job is class-eligible AND both role processes are live AND no card is
        currently holding a whole-card residency. Any failure leaves the job monolithic (its full-footprint
        charges then apply automatically because it takes the normal path); that is the fallback, so there is
        no re-queue-on-stall. A role dying after a job is claimed is backstopped by the orchestrator's
        per-stage patience, not here. While a genuinely-heavy model holds a whole-card residency, new jobs
        route monolithic rather than dispatching encodes into a card reserved for that model.
        """
        if not self._disaggregation_class_eligible(sdk_job):
            return False
        if not self._disaggregation_roles_live():
            return False
        return not self._inference_scheduler.is_whole_card_residency_active()

    async def _register_disaggregated_job(
        self,
        sdk_job: ImageGenerateJobPopResponse,
        sampler_process: HordeProcessInfo | None,
    ) -> bool:
        """Register a scheduled job with the orchestrator, pinned to the process chosen as its sampler.

        Called from the scheduler at the dispatch seam in place of START_INFERENCE. Returns False when the
        job's result-carrying info is not available (so the scheduler falls back to a monolithic dispatch).

        ``sampler_process`` is None for a job staged ahead of a pin: its model's only copy is on a lane pinned
        to the job in front of it, so it is admitted with the sampler unresolved, runs its encode stages on the
        component lanes, and binds that lane when the pin releases.
        """
        job_info = await self._job_tracker.get_job_info(sdk_job)
        if job_info is None:
            return False
        if self._disaggregation_orchestrator.has_job(job_info):
            return True
        self._disaggregation_orchestrator.register(
            job_info,
            needs_source_latent=job_requires_source_image_input(sdk_job),
            pinned_sampler_process_id=sampler_process.process_id if sampler_process is not None else None,
            pinned_sampler_launch_identifier=(
                sampler_process.process_launch_identifier if sampler_process is not None else 0
            ),
        )
        return True

    def _on_disaggregated_sampler_bound(self, job_info: HordeJobInfo, sampler_process: HordeProcessInfo) -> None:
        """Apply the scheduler's dispatch bookkeeping to the sampler a staged-ahead job has just bound."""
        self._inference_scheduler.note_disaggregated_sampler_bound(job_info.sdk_api_job_info, sampler_process)

    async def drive_disaggregation(self) -> None:
        """Advance the disaggregated pipeline: (re)dispatch stages and route completions.

        Jobs enter the pipeline through the scheduler's dispatch seam (:meth:`_register_disaggregated_job`),
        not here, so this only advances already-claimed jobs. The orchestrator's ``tick`` dispatches each
        job's next stage to an available role process (and re-dispatches stages orphaned by a retired
        process); completed jobs are routed into the safety pipeline the same way a monolithic inference
        result is, so the downstream flow is unchanged.
        """
        # A crashed stage process is reaped from the map by the lifecycle recovery but never sends its
        # result; an id-reusing replacement occupies the same slot id under a new launch. Reconcile against the
        # live (id, launch) pairs so the orchestrator re-dispatches the orphaned stage from held state and
        # detects a replacement as a retirement rather than mistaking it for the live process.
        alive_launches = {
            (process_id, process_info.process_launch_identifier)
            for process_id, process_info in self._process_map.items()
        }
        self._disaggregation_orchestrator.reconcile_retired_processes(alive_launches)
        self._disaggregation_orchestrator.tick()
        if not self._disaggregated_completions:
            return
        completions = self._disaggregated_completions
        self._disaggregated_completions = []
        lane = self._process_map.get_first_available_vae_lane_process()
        lane_pid = lane.process_id if lane is not None else 0
        for job_info, images, state, fault, time_elapsed in completions:
            if fault is None:
                info = ""
                process_id = lane_pid
            else:
                info = self._format_disaggregated_fault_info(job_info, fault.reason)
                # The orchestrator names the faulting child (or the pinned sampler for a parent-side fault);
                # fall back to the image lane only when it could not, never to a wrong default like safety.
                process_id = fault.faulted_process_id if fault.faulted_process_id is not None else lane_pid
            result = HordeInferenceResultMessage(
                process_id=process_id,
                process_launch_identifier=0,
                info=info,
                state=state,
                time_elapsed=time_elapsed,
                job_image_results=images if images else None,
                sdk_api_job_info=job_info.sdk_api_job_info,
            )
            await self._message_dispatcher.handle_synthetic_inference_result(result)

    @staticmethod
    def _format_disaggregated_fault_info(job_info: HordeJobInfo, reason: str) -> str:
        """Format a faulted disaggregated job's ``info`` in the monolithic ``Model: ... Error: ...`` shape.

        The synthetic result's ``info`` is the parent's only fault signal: the resource-failure classifier
        reads it for the out-of-memory markers and the log-analysis detectors read the model name off the
        ``Model: <name>. Error: <reason>`` shape a real inference fault uses. Matching that shape here keeps a
        disaggregated stage fault visible to both, where a blank ``info`` was invisible.
        """
        model = job_info.sdk_api_job_info.model or ""
        return f"Disaggregated pipeline faulted. Model: {model}. Error: {reason}"

    _user_info_failed = False
    """Whether the API request to fetch user info failed."""
    _user_info_failed_reason: str | None = None
    """The reason the API request to fetch user info failed."""

    _worker_details_maintenance: bool = False
    """Whether the horde reports this worker in maintenance (from the worker-details API, polled)."""
    _worker_details_paused: bool = False
    """Whether the horde reports this worker paused (from the worker-details API, polled)."""
    _worker_details_by_workload: dict[WorkloadKind, HordeWorkerDetailsSnapshot]
    """The polled flags per logical worker, keyed by the workload its role serves; the aggregates are "any" of it."""

    def calculate_kudos_info(self) -> None:
        """Calculate and log information about the kudos generated in the current session."""
        # Use KudosCalculator to compute all metrics
        (
            eligible_seconds_total,
            kudos_per_hour_session,
            kudos_total_past_hour,
            cleaned_events,
        ) = KudosCalculator.calculate_all_metrics(
            self._state.kudos_generated_this_session,
            self._state.eligible_seconds_total,
            self._state.kudos_events,
        )

        # Update the events deque with cleaned version
        self._state.kudos_events = cleaned_events

        kudos_info_string = self.generate_kudos_info_string(
            eligible_seconds_total,
            kudos_per_hour_session,
            kudos_total_past_hour,
        )

        self.log_kudos_info(kudos_info_string)

    def calculate_kudos_totals(self) -> float:
        """Calculate the total kudos generated in the past hour.

        Returns:
            float: The total kudos generated in the past hour.
        """
        # Delegate to KudosCalculator
        kudos_total_past_hour, cleaned_events = KudosCalculator.calculate_kudos_totals_past_hour(
            self._state.kudos_events,
        )
        self._state.kudos_events = cleaned_events
        return kudos_total_past_hour

    def generate_kudos_info_string(
        self,
        eligible_seconds_total: float,
        kudos_per_hour_session: float | None,
        kudos_total_past_hour: float,
    ) -> str:
        """Generate a string with information about the kudos generated in the current session.

        Args:
            eligible_seconds_total: Productive seconds since the first submit (the rate's denominator).
            kudos_per_hour_session: The kudos per hour over productive time, or None while warming up.
            kudos_total_past_hour: The total kudos generated in the past hour.

        Returns:
            A string with information about the kudos generated in the current session.
        """
        return _generate_kudos_info_string(
            kudos_generated_this_session=self._state.kudos_generated_this_session,
            eligible_seconds_total=eligible_seconds_total,
            kudos_per_hour_session=kudos_per_hour_session,
            kudos_total_past_hour=kudos_total_past_hour,
        )

    def log_kudos_info(self, kudos_info_string: str) -> None:
        """Log the kudos information string.

        Args:
            kudos_info_string: The kudos information string to log.
        """
        logger.debug(f"len(kudos_events): {len(self._state.kudos_events)}")
        KudosLogger.log_kudos_info(
            kudos_info_string=kudos_info_string,
            kudos_generated_this_session=self._state.kudos_generated_this_session,
            user_info=self.user_info,
            limited_console_messages=self.bridge_data.limited_console_messages,
        )

    async def api_get_user_info(self) -> None:
        """Get the information associated with this API key from the API."""
        if self._state.shutting_down or self._state.last_pop_maintenance_mode:
            return

        if self.bridge_data.dry_run_skip_api:
            return

        request = FindUserRequest(apikey=self.bridge_data.api_key)
        try:
            response = await self.horde_client_session.submit_request(request, UserDetailsResponse)
            if isinstance(response, RequestErrorResponse):
                logger.error(f"Failed to get user info (API Error): {response}")
                self._user_info_failed = True
                return
            # if self.user_info is None:
            # logger.info(f"Got user info: {response}")  # FIXME

            self.user_info = response
            self._user_info_failed = False
            self._user_info_failed_reason = None

            if self.user_info.kudos_details is not None:
                self.calculate_kudos_info()

        except _async_client_exceptions as e:
            self._user_info_failed = True
            self._user_info_failed_reason = f"HTTP error (({type(e).__name__}) {e})"

        except Exception as e:
            self._user_info_failed = True
            self._user_info_failed_reason = f"Unexpected error (({type(e).__name__}) {e})"

        finally:
            if self._user_info_failed:
                logger.debug(f"Failed to get user info: {self._user_info_failed_reason}")
                logger.error("The server failed to respond. Is the horde or your internet down?")
            await logger.complete()

    def _fetch_worker_details(self, worker_name: str) -> WorkerDetailItem | None:
        """Synchronous worker-details lookup (run in a thread); mirrors :meth:`remove_maintenance`.

        Returns None for a name that is not yet registered (the normal first-run state, since the horde
        registers a worker on its first pop) instead of raising and logging at ERROR. See
        :func:`lookup_worker_by_name`.
        """
        simple_client = AIHordeAPISimpleClient()
        return lookup_worker_by_name(simple_client, worker_name)

    async def api_get_worker_details(self) -> None:
        """Best-effort refresh of this worker's maintenance/paused flags from the worker-details API.

        These flags can be toggled remotely (web UI or another tool), so polling them lets the
        dashboard show a worker the horde has placed in maintenance even when the local pop loop is not
        the cause. Deliberately not gated on ``last_pop_maintenance_mode`` (unlike user-info) so the
        worker keeps observing when maintenance is lifted. Any failure is swallowed: this is advisory
        context, never load-bearing.
        """
        if self._state.shutting_down or self.bridge_data.dry_run_skip_api:
            return
        # Every enabled role is a worker of its own on the horde, so the flags are read for each and kept per
        # worker; the whole-worker view shows maintenance or a pause when any of them is held.
        found: list[WorkerDetailItem] = []
        by_workload: dict[WorkloadKind, HordeWorkerDetailsSnapshot] = {}
        for workload, worker_name in enabled_worker_names_by_workload(self.bridge_data).items():
            if not worker_name:
                continue
            try:
                worker_details = await asyncio.to_thread(self._fetch_worker_details, worker_name)
            except Exception as e:  # noqa: BLE001 - advisory poll must never disturb the worker
                logger.trace(f"Worker-details refresh failed: {type(e).__name__} {e}")
                return
            if worker_details is None:
                by_workload[workload] = HordeWorkerDetailsSnapshot(worker_name=worker_name)
                continue
            found.append(worker_details)
            by_workload[workload] = HordeWorkerDetailsSnapshot(
                worker_name=worker_name,
                registered=True,
                maintenance=bool(worker_details.maintenance_mode),
                paused=bool(worker_details.paused),
            )
        self._worker_details_by_workload = by_workload
        if not found:
            return
        polled_maintenance = any(bool(details.maintenance_mode) for details in found)
        if not polled_maintenance:
            self._state.server_maintenance_cleared_by_job_pop = False
        self._worker_details_maintenance = polled_maintenance and not self._state.server_maintenance_cleared_by_job_pop
        self._worker_details_paused = any(bool(details.paused) for details in found)

    async def _api_get_user_info_loop(self) -> None:
        """Run the API get user info loop."""
        logger.debug("In _api_get_user_info_loop")
        while True:
            with logger.catch():
                try:
                    if time.time() - self._last_get_user_info_time >= self._api_get_user_info_interval:
                        self._last_get_user_info_time = time.time()
                        await self.api_get_user_info()
                        await self.api_get_worker_details()
                except CancelledError as e:
                    self._shutdown()
                    logger.debug(f"CancelledError: {e}")

            # Checked outside the catch block so persistent errors cannot prevent shutdown.
            if self.is_time_for_shutdown() or self._state.shut_down:
                break

            # Sleep briefly (not the full user info interval) so shutdown is detected promptly.
            await asyncio.sleep(1)

    _UPDATE_CHECK_SHUTDOWN_POLL_SECONDS = 1.0
    """How often the update-check loop wakes to notice an in-flight shutdown while waiting out its
    30-minute interval. The interval itself is long, but waiting it out in one ``asyncio.sleep`` would
    keep this task (and so the ``asyncio.gather`` over every loop, and so the whole process) alive until
    the next wake-up after a shutdown was requested. With the control loop already done, nothing would
    stamp liveness during that gap and the TUI would age the worker into a false UNRESPONSIVE long after
    it had really stopped. Polling on this cadence instead lets the loop exit within a second of shutdown,
    matching the other background loops."""

    async def _periodic_update_check_loop(self) -> None:
        """Re-check for a newer worker release every 30 minutes and surface in logs.

        The initial check runs from ``_start_release_update_check`` at startup; this loop keeps
        the verdict current for long-running workers so a release published mid-session is noticed.
        The result is recorded via :func:`horde_worker_regen.update_check.apply_update_check_result`
        so the periodic status report picks it up without further plumbing.

        The long interval is waited out in short slices (not a single sleep) so a shutdown requested
        mid-interval is honoured promptly rather than pinning the process open until the next wake-up;
        see :attr:`_UPDATE_CHECK_SHUTDOWN_POLL_SECONDS`.
        """
        from horde_worker_regen.update_check import (
            UPDATE_CHECK_INTERVAL_SECONDS,
            apply_update_check_result,
            check_for_update,
            current_version,
            update_check_disabled,
        )
        from horde_worker_regen.utils import get_system_appropriate_updater

        # This is one of the worker's main-loop tasks, which the loop's done-callback expects to run for the
        # worker's whole lifetime: a task returning while the worker is live is treated as a fatal anomaly and
        # triggers a graceful shutdown. So when update checks are disabled there is simply nothing to do each
        # tick; the loop still idles until shutdown rather than returning early and tripping that path (which
        # would otherwise shut the worker down at startup whenever checks are disabled, e.g. under the test
        # env or an operator's opt-out).
        checks_enabled = not update_check_disabled()
        next_check_at = time.monotonic() + UPDATE_CHECK_INTERVAL_SECONDS
        while True:
            await asyncio.sleep(self._UPDATE_CHECK_SHUTDOWN_POLL_SECONDS)
            if self.is_time_for_shutdown() or self._state.shut_down:
                break
            if not checks_enabled or time.monotonic() < next_check_at:
                continue
            next_check_at = time.monotonic() + UPDATE_CHECK_INTERVAL_SECONDS
            try:
                info = check_for_update()
            except Exception:  # noqa: BLE001 - an update check must never affect the worker
                continue
            apply_update_check_result(info)
            if info is None:
                logger.info(f"Worker v{current_version()} is up to date.")
            else:
                logger.warning(
                    f"Update available: v{current_version()} -> v{info.latest_version}. Update with "
                    f"'{get_system_appropriate_updater()}', or by re-running the installer.",
                )

    _SERVER_CAPABILITIES_POLL_SECONDS = 5.0
    """How often the server-capability loop wakes. The probe self-throttles on its own TTL, so this only
    bounds how promptly a shutdown is noticed and how soon the first probe runs after startup; the actual
    swagger fetch cadence is governed by :mod:`horde_worker_regen.server_capabilities`."""

    async def _periodic_server_capabilities_loop(self) -> None:
        """Keep the server-capability probe fresh, off any job hot path.

        Some worker features (a newly-added interrogation form, the aesthetic-score ``gen_metadata``
        attachment) must be withheld until the server advertises support, or the server rejects the
        whole pop/submit. The probe reads the server's Swagger document and gates those features
        fail-closed. It is refreshed here, on its own task, rather than inside the pop loops: a slow or
        hung swagger fetch must never delay job popping, and the single owner keeps one fetch serving
        both the image and alchemy flows. The probe self-throttles on its TTL, so calling it each tick
        is cheap once primed.
        """
        from horde_worker_regen.server_capabilities import refresh_server_capabilities

        while True:
            with logger.catch():
                try:
                    await refresh_server_capabilities()
                except CancelledError as e:
                    self._shutdown()
                    logger.debug(f"CancelledError: {e}")

            if self.is_time_for_shutdown() or self._state.shut_down:
                break

            await asyncio.sleep(self._SERVER_CAPABILITIES_POLL_SECONDS)

    _status_message_frequency = 20.0
    """The rate in seconds at which to print status messages with details about the current state of the worker."""
    _last_status_message_time = 0.0
    """The epoch time of the last status message."""

    _WDDM_PAGING_SHARED_THRESHOLD_MB = 256.0
    """Per-process shared (system-backed) GPU usage at or above which a worker child is judged for paging.

    A compute process normally maps only tens of MB of the shared segment (runtime bookkeeping). More than a
    quarter GB is either allocations demoted out of dedicated VRAM or host memory registered with the driver by the
    process. :func:`assess_worker_paging` separates the two by the card's free dedicated memory."""

    _WDDM_PAGING_CONSECUTIVE_SAMPLES = 2
    """Fresh elevated readings required before the paging verdict fires, so a single transient demotion
    spike (e.g. during a model load) does not trigger reclaim."""

    _WDDM_PAGING_SAMPLE_LOG_INTERVAL_SECONDS = 30.0
    """The least time between two ``DEBUG`` sample lines while every worker process is under the shared threshold."""

    def _evaluate_wddm_paging(self) -> None:
        """Judge the latest per-process GPU shared-usage reading and feed the verdict to the scheduler.

        Attribution is the point: only the worker's own child PIDs count toward the verdict, so a game or
        browser claiming VRAM shows up as external pressure (unchanged budget behavior) rather than
        tripping worker-side reclaim. A no-op on hosts without the telemetry (non-Windows, PDH failure):
        ``latest()`` stays None there.

        A process over the shared threshold counts only while its card's free dedicated memory is at or under the
        card's admission margin (:func:`assess_worker_paging`). The card's figure is the device-wide reading
        taken on the previous control loop tick.

        Each sample is logged in one line with every worker process's shared and local usage and its card's free
        and total. A sample with a process over the threshold logs at DEBUG, and the line states whether that
        process counted. Other samples are time-boxed.
        """
        sample = self._wddm_paging_monitor.latest()
        if sample is None or sample.timestamp <= self._last_wddm_sample_timestamp:
            return
        self._last_wddm_sample_timestamp = sample.timestamp

        figures_by_pid = self._worker_paging_figures(sample)
        assessment = assess_worker_paging(
            figures_by_pid,
            shared_threshold_mb=self._WDDM_PAGING_SHARED_THRESHOLD_MB,
            margin_mb_by_device={
                figures.device_index: self._inference_scheduler.card_admission_margin_mb(
                    figures.device_index,
                    figures.device_total_mb,
                )
                for figures in figures_by_pid.values()
                if figures.device_index is not None and figures.device_total_mb is not None
            },
        )
        elevated = assessment.elevated_shared_mb_by_pid
        if elevated:
            self._wddm_elevated_streak += 1
        else:
            self._wddm_elevated_streak = 0

        if figures_by_pid:
            self._log_wddm_paging_sample(sample, figures_by_pid, assessment)

        active = self._wddm_elevated_streak >= self._WDDM_PAGING_CONSECUTIVE_SAMPLES
        self._inference_scheduler.note_wddm_paging(elevated, active=active, figures_by_pid=figures_by_pid)

        # Edge-triggered: record only when the debounced paging verdict flips, so this is naturally low
        # frequency rather than one record per monitor sample.
        if active != self._wddm_paging_active:
            self._wddm_paging_active = active
            inputs: FlatScalarMap = {"elevated_streak": self._wddm_elevated_streak, "elevated_pids": len(elevated)}
            if figures_by_pid:
                # A flat row holds one process's figures. The process with the most shared usage is over the
                # threshold on the rising edge, and the clearing sample shows its fall.
                most_shared = max(figures_by_pid.values(), key=lambda figures: figures.shared_mb)
                inputs.update(most_shared.as_inputs())
            self._run_metrics.record_resource_state(
                state_kind=ResourceStateKind.WDDM_PAGING,
                state="active" if active else "cleared",
                reason="wddm_shared_segment_paging",
                inputs=inputs,
            )

    def _log_wddm_paging_sample(
        self,
        sample: GpuProcessMemorySample,
        figures_by_pid: Mapping[int, WorkerPagingFigures],
        assessment: WorkerPagingAssessment,
    ) -> None:
        """Log one paging sample's figures in one line, with the verdict on each process over the threshold.

        A sample with a process over the threshold always logs at DEBUG, so a bundle keeps every sample that could
        move the verdict. The line marks each such process as counted or not counted, with the reason.
        """
        level = (
            "DEBUG"
            if assessment.verdict_by_pid
            else throttled_log_level(
                "process_manager.wddm_paging_sample", self._WDDM_PAGING_SAMPLE_LOG_INTERVAL_SECONDS
            )
        )
        described: list[str] = []
        for pid, figures in sorted(figures_by_pid.items()):
            verdict = assessment.verdict_by_pid.get(pid)
            described.append(figures.describe() if verdict is None else f"{figures.describe()} ({verdict.value})")
        logger.log(
            level,
            f"WDDM paging sample (age {time.time() - sample.timestamp:.2f}s, elevated streak "
            f"{self._wddm_elevated_streak}): " + "; ".join(described),
        )

    def _worker_paging_figures(self, sample: GpuProcessMemorySample) -> dict[int, WorkerPagingFigures]:
        """Return each worker process's figures in ``sample``, keyed by OS pid, beside its card's last reading.

        The card's free and total come from the device-free governor's reading on the previous control loop tick,
        so the paging sample does not add a device read. Only a device-wide reading is used. A process report
        counts a sibling's memory as free, and a host-memory reading is system RAM, so these readings cannot show
        that the card's dedicated memory is short.

        A reading older than the monitor's sample interval is left out too, and its age is recorded. A missed
        NVML read leaves the previous reading in place. A reading that stopped updating must not suppress the
        verdict, since a suppressed verdict looks the same as a healthy card.
        """
        now = time.monotonic()
        figures_by_pid: dict[int, WorkerPagingFigures] = {}
        for process_info in self._process_map.values():
            pid = process_info.os_pid
            if pid is None or (pid not in sample.shared_mb_by_pid and pid not in sample.local_mb_by_pid):
                continue
            reading = self._last_device_reading_by_device.get(process_info.device_index)
            if reading is not None and not reading.is_device_wide:
                reading = None
            stale_age_seconds: float | None = None
            if reading is not None and now - reading.measured_at > self._wddm_paging_monitor.interval:
                stale_age_seconds = now - reading.measured_at
                reading = None
            figures_by_pid[pid] = WorkerPagingFigures(
                pid=pid,
                shared_mb=sample.shared_mb_by_pid.get(pid, 0.0),
                local_mb=sample.local_mb_by_pid.get(pid),
                adapter_dedicated_used_mb=adapter_dedicated_used_mb(sample, {pid}),
                device_index=process_info.device_index,
                device_free_mb=None if reading is None else reading.free_mb,
                device_total_mb=None if reading is None else reading.total_mb,
                stale_device_reading_age_seconds=stale_age_seconds,
            )
        return figures_by_pid

    def _read_device_memory(self, device_index: int) -> DeviceMemoryReading | None:
        """Return device ``index``'s memory reading, torch-free, or None when nothing has reported.

        Read from the parent (outside any CUDA workload) via NVML directly (never torch), so the figure is the
        device-wide truth and the orchestrator stays torch-free. On Windows/WDDM the device-level free figure
        is the only signal that does not lie once the driver demotes an over-commit to system memory.

        A card NVML has never answered for (a ROCm, XPU or MPS card, or an NVIDIA card whose NVML cannot
        initialise) is read from its processes' reports instead, so admission, the governor and the
        reclaim ladder have a reading on every backend. A card NVML has answered for keeps NVML as its only
        source. A missed sample there returns None and the next sample fills the gap.

        When the device inventory was injected, the host's NVML reading describes different hardware. Use the
        child protocol's reported free/total pair instead; a simulation can therefore provide truthful device
        telemetry without importing a GPU runtime, while a real worker retains the stronger NVML source.
        """
        if self._device_inventory_is_injected:
            free_mb = self._process_map.get_free_vram_mb(device_index=device_index)
            total_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
            if free_mb is None or total_mb is None:
                return None
            return DeviceMemoryReading(
                free_mb=free_mb,
                total_mb=total_mb,
                source=DeviceMemorySourceKind.CHILD_REPORT,
                provenance=ReadingProvenance.DEVICE_WIDE,
            )
        from_nvml = self._read_nvml_memory(device_index)
        if from_nvml is not None:
            self._nvml_answered_devices.add(device_index)
        nvml_has_answered = device_index in self._nvml_answered_devices
        host_memory = self._card_reports_host_memory(device_index)
        reported_total_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
        reading = select_device_reading(
            from_nvml=from_nvml,
            nvml_has_answered=nvml_has_answered,
            from_adapter_counter=(
                None
                if nvml_has_answered or host_memory
                else adapter_counter_reading(
                    dedicated_used_mb=self._adapter_dedicated_used_mb(device_index),
                    total_mb=reported_total_mb,
                )
            ),
            from_child_reports=child_reported_reading(
                reported_free_mb=self._process_map.get_free_vram_mb(device_index=device_index),
                reported_total_mb=reported_total_mb,
                committed_mb=self._process_map.committed_vram_mb(
                    context_constant_mb=self._inference_scheduler.resolved_context_constant_mb(),
                    device_index=device_index,
                ),
                host_memory=host_memory,
            ),
        )
        if reading is not None and reading.source is not DeviceMemorySourceKind.NVML:
            self._note_reading_without_nvml(device_index, reading)
        return reading

    def _note_reading_without_nvml(self, device_index: int, reading: DeviceMemoryReading) -> None:
        """Log once for each source a card without NVML is read from, and keep the adapter counter fresh.

        The counter monitor samples slowly because its only other reader is the paging verdict. A card priced
        from the adapter counter needs it at the governor's pace, so the monitor is asked for that.
        """
        if reading.source is DeviceMemorySourceKind.ADAPTER_COUNTER:
            self._wddm_paging_monitor.set_interval(_ADAPTER_COUNTER_SAMPLE_SECONDS)
        announced = self._reading_sources_announced.setdefault(device_index, set())
        if reading.source in announced:
            return
        announced.add(reading.source)
        logger.warning(
            f"Device {device_index} has no NVML memory reading. VRAM admission is reading it from "
            f"{reading.source.value} ({reading.provenance.value}).",
        )

    def _adapter_dedicated_used_mb(self, device_index: int) -> float | None:
        """Return the dedicated memory Windows counts on the card's adapter, or None without a fresh figure.

        The adapter is found from the worker processes pinned to the card. A sample older than a few of the
        monitor's intervals says nothing about the card now, so it is not used.
        """
        counters = self._wddm_paging_monitor.latest()
        if counters is None:
            return None
        if time.time() - counters.timestamp > _ADAPTER_COUNTER_MAX_AGE_INTERVALS * self._wddm_paging_monitor.interval:
            return None
        worker_pids = {
            process_info.os_pid
            for process_info in self._process_map.values()
            if process_info.device_index == device_index and process_info.os_pid is not None
        }
        return adapter_dedicated_used_mb(counters, worker_pids)

    def _card_reports_host_memory(self, device_index: int) -> bool:
        """Whether the card's backend reports system RAM as its memory (a unified-memory or CPU device)."""
        device_info = self._device_map.root.get(device_index)
        if device_info is None:
            return False
        from hordelib.utils.torch_memory import AcceleratorKind

        return device_info.kind in (AcceleratorKind.mps.value, AcceleratorKind.cpu.value)

    def _read_nvml_memory(self, device_index: int) -> DeviceMemoryReading | None:
        """Return device ``index``'s reading via NVML, or None when NVML does not answer.

        The per-process usage is read beside the free figure so the foreign reading can subtract what the
        worker's processes measurably hold. It is None where the driver does not report it (WDDM).
        """
        try:
            from hordelib.utils.nvml import get_device_memory_mb
        except Exception as e:  # noqa: BLE001 - "no NVML" is an expected environment, not a crash
            logger.debug(f"NVML device-free read unavailable (import failed): {e}")
            return None
        memory = get_device_memory_mb(device_index)
        if memory is None:
            return None
        return nvml_reading(
            free_mb=float(memory.free_mb),
            total_mb=float(memory.total_mb),
            used_mb=float(memory.used_mb),
            process_used_mb=read_process_device_memory_mb(device_index),
        )

    def _evaluate_device_free_governor(self) -> None:
        """Sample NVML device free/total per driven card, debounce the governor, and act on its state.

        This is the device-free governor's tick, sharing the monitor cadence that drives the WDDM paging
        verdict. For each card the parent already drives, it reads the truthful device-level free VRAM, folds
        it through the per-device debounced state machine, and records the state for the arbiter snapshot and
        the run metrics. On a card at PRESSURE it holds new VRAM growth in the scheduler (no new model brought
        to VRAM on a process that does not already hold it, no safety GPU restore, no paused-lane restart);
        in-flight sampling is untouched. On a card at SATURATED it clears the hold's precedence and drives one
        reclaim pass so the card gets room back on the same tick it crossed the cliff. HEALTHY lifts the hold.
        A card with no reading is left ungoverned (the read returns None). A card whose reading is host
        memory is recorded for admission and left ungoverned too: its figure is system RAM, which the RAM
        governor already governs, and a second governor on the same pool would act on it twice.
        """
        device_indices = {process_info.device_index for process_info in self._process_map.values()}
        for device_index in sorted(device_indices):
            reading = self._read_device_memory(device_index)
            if reading is None:
                continue
            self._last_device_reading_by_device[device_index] = reading
            if reading.provenance is ReadingProvenance.HOST_MEMORY:
                continue
            device_free_mb, total_mb = reading.free_mb, reading.total_mb
            sample = self._device_free_governor.observe(
                device_index,
                device_free_mb=device_free_mb,
                total_vram_mb=total_mb if total_mb > 0 else None,
            )
            self._governor_states_by_device[device_index] = sample.state

            if sample.transitioned:
                logger.warning(
                    f"Device-free governor on device {device_index}: {sample.previous_state.value} -> "
                    f"{sample.state.value} (free {device_free_mb:.0f}MB; soft floor {sample.soft_floor_mb:.0f}MB, "
                    f"hard floor {sample.hard_floor_mb:.0f}MB of total {total_mb:.0f}MB)",
                )
                self._run_metrics.record_resource_state(
                    state_kind=ResourceStateKind.GOVERNOR,
                    state=sample.state.value,
                    device_index=device_index,
                    reason="device_free_governor_transition",
                    inputs={
                        "previous_state": sample.previous_state.value,
                        "device_free_mb": round(device_free_mb, 1),
                        "soft_floor_mb": round(sample.soft_floor_mb, 1),
                        "hard_floor_mb": round(sample.hard_floor_mb, 1),
                        "total_vram_mb": round(total_mb, 1),
                    },
                )

            hold_growth = sample.state in (GovernorState.PRESSURE, GovernorState.SATURATED)
            self._inference_scheduler.set_vram_growth_hold(device_index, hold_growth)
            self._inference_scheduler.set_governor_state(device_index, sample.state)

            # Track continuous SATURATION so the last-rung kill can require it has held for a bounded time.
            if sample.state == GovernorState.SATURATED:
                self._saturated_since_by_device.setdefault(device_index, time.monotonic())
            else:
                self._saturated_since_by_device.pop(device_index, None)

            # Track continuous HEALTHY so the stranded-lane backstop only reclaims an orphaned reclaim-ladder
            # pause once the card has been debounced-HEALTHY for a bounded interval.
            if sample.state == GovernorState.HEALTHY:
                self._healthy_since_by_device.setdefault(device_index, time.monotonic())
            else:
                self._healthy_since_by_device.pop(device_index, None)

            # The per-step floor forces the ladder to run even under PRESSURE (before full saturation) when a
            # slot is crawling: the latch is set on the crawling heartbeat and consumed here. It clears when the
            # card recovers to HEALTHY, so the ladder returns to being SATURATED-driven.
            if sample.state == GovernorState.HEALTHY:
                self._per_step_floor_latch_by_device.pop(device_index, None)
            forced_by_per_step_floor = self._per_step_floor_latch_by_device.get(device_index, False) and (
                sample.state in (GovernorState.PRESSURE, GovernorState.SATURATED)
            )

            # Drive the single-owner verified reclaim ladder every governed tick: while SATURATED (or forced by
            # the per-step floor) it issues and verifies one rung per sample; once the card recovers the call
            # clears the episode. The ladder is scoped to the card the governor sampled.
            saturated = sample.state == GovernorState.SATURATED or forced_by_per_step_floor
            self._reclaim_ladder.on_tick(
                device_index,
                saturated=saturated,
                healthy=sample.state == GovernorState.HEALTHY,
                device_free_mb=device_free_mb,
                actuator=self._inference_scheduler,
                ladder_builder=lambda dev=device_index: build_reclaim_ladder(
                    self._inference_scheduler.build_reclaim_ladder_candidates(dev),
                ),
                context_restore_ready=self._context_restore_ready(device_index),
                # A lane paused to admit a parked head comes back only once no head is parked: restarting it
                # underneath the head re-adds the context the pause removed, and the next cycle pauses it again.
                lane_restore_ready=not self._inference_scheduler.head_of_queue_is_parked(),
                # A lane paused for a staged clearance waiter stays down until that job starts or leaves: the
                # waiter counts as inference in progress, so the parked-head reading above cannot see it. A lane
                # paused for a post-processing chain stays down until that chain has left the lane.
                beneficiary_waiting=self._beneficiary_waiting,
            )

            # Defence in depth: restore a reclaim-ladder service-lane pause that has lost its restore owner (no
            # live saturation episode, no PP-borrow receipt) once the card has been HEALTHY long enough that
            # holding the lane off can no longer be justified by pressure.
            self._reclaim_stranded_service_lane_pauses(device_index)

            # The same defence for the other restore obligation an episode can hold: regrow an inference pool a
            # reclaim reduction shrank when the card left saturation without ever returning HEALTHY, which is
            # the one path on which the episode's own unwind never runs.
            self._restore_stranded_context_reductions(device_index, saturated=saturated)

            # The reclaim episode as a coalesced decision: while a card is saturated the recorder emits one
            # opening record plus bounded heartbeats, and one resolving record when the card recovers, rather
            # than one per governed tick. NO_OP on a card that was never saturated is dropped by the recorder.
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.RECLAIM_RUNG,
                subject=f"device:{device_index}",
                verdict=DecisionVerdict.DEFER if saturated else DecisionVerdict.NO_OP,
                reason="saturated" if saturated else "recovered",
                inputs={
                    "device_index": device_index,
                    "device_free_mb": round(device_free_mb, 1),
                    "total_vram_mb": round(total_mb, 1),
                    "governor_state": sample.state.value,
                    "forced_by_per_step_floor": forced_by_per_step_floor,
                    "saturation_unresolved": self._reclaim_ladder.is_saturation_unresolved(device_index),
                },
            )

    _STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS = 60.0
    """How long a card must be HEALTHY, and a post-processing pause held, before the backstop reclaims it.

    The self-heal backstop is a last resort behind the two responsible restore owners (a live saturation
    episode's LIFO unwind and the post-processing drain's borrow receipt). Requiring a debounced-HEALTHY card
    keeps it from racing those owners or lifting a lane while the card is still tight: only a pause that has
    outlived both owners on a card that no longer needs the memory is reclaimed. The post-processing lane's
    debounce is also measured from its pause: a card that has been healthy for an hour would otherwise reverse
    a pause the ladder took this tick."""

    _CONTEXT_RESTORE_DWELL_SECONDS = 60.0
    """How long a card must have been continuously HEALTHY before a live-context reduction is regrown.

    A reduction frees the per-context VRAM the driver retains, which is what returns the card to HEALTHY, so
    the first healthy sample after one is not evidence that the pressure has passed: it is evidence that the
    reduction worked. Regrowing on it costs a full process cold start and re-creates the footprint that bought
    the reduction, and the head that motivated it then asks again. The dwell makes the recovery prove itself
    for a bounded interval first, and matches the debounce the stranded-reduction backstop already applies."""

    def _context_restore_ready(self, device_index: int) -> bool:
        """Whether a reclaim episode may regrow the inference pool a context reduction shrank.

        Two facts must hold: the card has been continuously HEALTHY for
        :attr:`_CONTEXT_RESTORE_DWELL_SECONDS`, and no head of queue is still parked. A parked head is the
        demand the reduction was made for; regrowing the pool underneath it re-adds the context whose
        footprint is part of why the head cannot be admitted, so the pair oscillates at one cold start per
        cycle while the queue is served by nobody.
        """
        healthy_since = self._healthy_since_by_device.get(device_index)
        if healthy_since is None:
            return False
        if (time.monotonic() - healthy_since) < self._CONTEXT_RESTORE_DWELL_SECONDS:
            return False
        return not self._inference_scheduler.head_of_queue_is_parked()

    def _reclaim_stranded_service_lane_pauses(self, device_index: int) -> None:
        """Restore a reclaim-ladder service-lane pause on ``device_index`` that has lost its restore owner.

        A service-lane off-GPU pause owned by the reclaim ladder has exactly one responsible restore path: the
        saturation episode's LIFO unwind when the card returns HEALTHY, or (for a lane the post-processing drain
        borrowed) that drain's receipt-based release. If both are gone while the pause is still held, the lane
        is stranded off the GPU with no one to bring it back, silently disabling the disaggregation it serves.

        This backstop reclaims exactly that orphan: for each service lane paused by
        :attr:`PauseOwner.RECLAIM_LADDER` with no live saturation episode holding a lane pause and no
        post-processing borrow receipt, once the card has been HEALTHY for
        :attr:`_STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS`, it restores the lane through the same owner-guarded
        actuator and logs a WARNING naming what was stranded. A whole-card residency pause (a different owner)
        and a pause a live claimant still holds are never touched. A live episode is read for the card and for
        the worker-wide scope, where the per-cycle admission path books its pauses on a single-GPU host. The
        post-processing lane must also have been paused for the debounce, so a pause taken on a card that has
        long been HEALTHY is left to its owner instead of being reversed on the next tick.

        A save-our-ship remedy's pause is held by the recovery coordinator's receipt only while the job it was
        issued for is tracked (:meth:`WorkerRecoveryCoordinator.holds_lane_pause`). A restore that acts on a pause
        the receipt no longer holds releases that receipt, so the episode close does not restore a later pause of
        the same lane.
        """
        if device_index != self._process_lifecycle.vae_lane_card_index():
            return
        healthy_since = self._healthy_since_by_device.get(device_index)
        if healthy_since is None:
            return
        now = time.monotonic()
        if (now - healthy_since) < self._STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS:
            return
        if self._reclaim_ladder.episode_holds_paused_lane(device_index):
            # A live saturation episode owns its own lane pauses; its LIFO unwind is the responsible restore.
            return

        lifecycle = self._process_lifecycle
        scheduler = self._inference_scheduler
        orchestrator = self._post_process_orchestrator
        recovery = self._recovery_coordinator

        if (
            lifecycle.is_vae_lane_gpu_paused
            and lifecycle.vae_lane_pause_owner is PauseOwner.RECLAIM_LADDER
            and not orchestrator.is_service_lane_borrowed(ActuatorCommandKind.PAUSE_VAE_LANE)
            and not recovery.holds_lane_pause(ReclaimRungKind.PAUSE_VAE_LANE)
        ):
            logger.warning(
                f"Restoring a stranded VAE lane on device {device_index}: the reclaim ladder paused it, but no "
                "saturation episode or post-processing borrow still claims it and the card has been healthy. "
                "Disaggregation was disabled for as long as it stayed paused.",
            )
            if scheduler.restore_vae_lane(device_index):
                recovery.release_lane_pause(ReclaimRungKind.PAUSE_VAE_LANE)

        if (
            lifecycle.is_component_gpu_paused
            and lifecycle.component_pause_owner is PauseOwner.RECLAIM_LADDER
            and not orchestrator.is_service_lane_borrowed(ActuatorCommandKind.PAUSE_COMPONENT_LANE)
            and not recovery.holds_lane_pause(ReclaimRungKind.PAUSE_COMPONENT_LANE)
        ):
            logger.warning(
                f"Restoring a stranded component lane on device {device_index}: the reclaim ladder paused it, "
                "but no saturation episode or post-processing borrow still claims it and the card has been "
                "healthy. Disaggregation was disabled for as long as it stayed paused.",
            )
            if scheduler.restore_component_lane(device_index):
                recovery.release_lane_pause(ReclaimRungKind.PAUSE_COMPONENT_LANE)

        post_process_paused_at = lifecycle.post_process_paused_at
        post_process_pause_outlived_debounce = (
            post_process_paused_at is not None
            and (now - post_process_paused_at) >= self._STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS
        )
        if (
            post_process_pause_outlived_debounce
            and lifecycle.post_process_pause_owner is PauseOwner.RECLAIM_LADDER
            and not recovery.holds_lane_pause(ReclaimRungKind.PAUSE_PP_LANE)
            # The restore stands down while a whole-card teardown is held and nothing waits for post-processing.
            # The receipt is then kept and the gates above still hold, so a later tick retries. The line below is
            # logged only when the restore acts, since a refused restore repeats on every tick.
            and scheduler.restore_post_process_lane(device_index)
        ):
            logger.warning(
                f"Restored a stranded post-processing lane on device {device_index}: the reclaim ladder paused "
                "it, but no saturation episode still claims it and the card has been healthy.",
            )
            recovery.release_lane_pause(ReclaimRungKind.PAUSE_PP_LANE)

    def _utilities_pause_stranded(self) -> bool:
        """Whether a reclaim-ladder pause on the image-utilities lane has outlived every owner that could restore it.

        The owners are a saturation episode holding a lane pause on the lane's card (or worker-wide), a
        post-processing borrow receipt for the lane, and a recovery remedy holding the pause. The pause must also
        have been held for :attr:`_STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS`, so a pause the ladder has just taken
        and is about to book is not read as an orphan.
        """
        lifecycle = self._process_lifecycle
        paused_at = lifecycle.utilities_paused_at
        if paused_at is None or lifecycle.utilities_pause_owner is not PauseOwner.RECLAIM_LADDER:
            return False
        if (time.monotonic() - paused_at) < self._STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS:
            return False
        if self._reclaim_ladder.episode_holds_paused_lane(lifecycle.utilities_lane_card_index()):
            return False
        if self._post_process_orchestrator.is_service_lane_borrowed(ActuatorCommandKind.PAUSE_UTILITIES_LANE):
            return False
        return not self._recovery_coordinator.holds_lane_pause(ReclaimRungKind.PAUSE_UTILITIES_LANE)

    def _reconcile_utilities_demand(self) -> None:
        """Bring the image-utilities lane up when a job needs it, and record why it started or stays down.

        Waits for the boot bring-up, which starts the lanes once their models can be on disk, so the lane is never
        started ahead of the pool it serves. The decision record opens while the lane is held down for want of
        demand and resolves with the demand that started it.

        The kept servable set is checked first on every tick, so a lane disabled and enabled again between two
        alchemy pops still drops the set from before.
        """
        self._kept_servable_set()
        if not self._download_coordinator.inference_processes_started:
            return
        pause_stranded = self._utilities_pause_stranded()
        outcome = self._process_lifecycle.reconcile_utilities_demand(pause_stranded=pause_stranded)
        if pause_stranded and self._process_lifecycle.utilities_pause_owner is None:
            self._recovery_coordinator.release_lane_pause(ReclaimRungKind.PAUSE_UTILITIES_LANE)
        if outcome.started_for is not None:
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=_UTILITIES_LANE_DEMAND_SUBJECT,
                verdict=DecisionVerdict.ADMIT,
                reason=outcome.started_for.value,
            )
        elif outcome.held_down:
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=_UTILITIES_LANE_DEMAND_SUBJECT,
                verdict=DecisionVerdict.WITHHOLD,
                reason="no_demand",
            )

    def _restore_stranded_context_reductions(self, device_index: int, *, saturated: bool) -> None:
        """Regrow an inference pool a reclaim reduction shrank once its restore owner can no longer run.

        A live-context reduction is booked as a reclaim-episode restore obligation whose single responsible
        unwind is that episode's LIFO restore when the governor calls the card HEALTHY. A card that leaves
        saturation but settles below the soft floor never reaches that unwind, so the pool stays at emergency
        depth for the rest of the session and the worker serves at reduced concurrency long after the pressure
        that bought the reduction is gone.

        This closes that gap on the stranded-lane backstop's terms. It arms only while the card is no longer
        SATURATED, since a card the ladder is still working keeps the contexts it reclaimed, and acts once that
        has held for :attr:`_STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS`, so a card that dips and re-saturates never
        regrows underneath the ladder. Like the episode's own unwind, it holds while a head of queue is still
        parked: the parked head is the demand the reduction was made for, and regrowing underneath it re-adds
        the context whose footprint is part of why the head cannot be admitted, so acting then would discharge
        an obligation the dwell-gated unwind is deliberately retaining and restart the oscillation the dwell
        exists to break. Regrowth goes through the same actuator the unwind uses, which stands
        down while a whole-card residency owns the pool, and the obligation is discharged only when that
        actuator reports it acted, so a stood-down card is retried on later ticks rather than left shrunk.

        Args:
            device_index: The card this governor tick is for.
            saturated: Whether the ladder still counts the card as saturated this tick.
        """
        keys: tuple[int | None, ...] = (device_index, None)
        outstanding = [key for key in keys if self._reclaim_ladder.has_context_reduction(key)]
        if saturated or not outstanding:
            self._context_reduction_stranded_since_by_device.pop(device_index, None)
            return

        stranded_since = self._context_reduction_stranded_since_by_device.setdefault(device_index, time.monotonic())
        if (time.monotonic() - stranded_since) < self._STRANDED_LANE_RESTORE_DEBOUNCE_SECONDS:
            return

        # A parked head is the demand the reduction was made for. The episode's own unwind is holding this
        # same obligation on that evidence, so discharging it here would bypass that gate: the regrowth
        # re-inflates the footprint the head cannot be admitted over, and the head buys the next reduction.
        # The clock is left armed so the regrowth runs as soon as the queue moves.
        if self._inference_scheduler.head_of_queue_is_parked():
            return

        for key in outstanding:
            if not self._inference_scheduler.restore_live_contexts(key):
                continue
            self._reclaim_ladder.discharge_context_reduction(key)
            logger.warning(
                f"Regrew the inference pool a reclaim reduction shrank on device {device_index}: the card left "
                "saturation without returning healthy, so the reclaim episode's own restore never ran. The "
                "worker served at reduced concurrency for as long as the pool stayed shrunk.",
            )

    def latest_device_reading(self, device_index: int = 0) -> DeviceMemoryReading | None:
        """Return the last device memory reading the governor tick took for a card, or None before the first."""
        return self._last_device_reading_by_device.get(device_index)

    def _latest_device_free_mb_for_metrics(self) -> float | None:
        """Return card 0's last free figure for the stats sample, whatever its provenance."""
        reading = self.latest_device_reading()
        return None if reading is None else reading.free_mb

    def device_reading_shadow(self, device_index: int = 0) -> DeviceReadingShadow:
        """Return what each other source reads as a card's free memory now, for comparison with the reading.

        The stats sample records these beside the reading in use. Where NVML is the reading, the differences
        are how far a card without NVML would be from its device figure under the same traffic.
        """
        worker_pids = {
            process_info.os_pid
            for process_info in self._process_map.values()
            if process_info.device_index == device_index and process_info.os_pid is not None
        }
        counters = self._wddm_paging_monitor.latest()
        return shadow_free_figures(
            reported_free_mb=self._process_map.get_free_vram_mb(device_index=device_index),
            reported_total_mb=self._process_map.get_reported_total_vram_mb(device_index=device_index),
            committed_mb=self._process_map.committed_vram_mb(
                context_constant_mb=self._inference_scheduler.resolved_context_constant_mb(),
                device_index=device_index,
            ),
            adapter_dedicated_used_mb=None if counters is None else adapter_dedicated_used_mb(counters, worker_pids),
        )

    def _device_saturation_duration_seconds(self, device_index: int) -> float:
        """Return how long a card has been continuously SATURATED (seconds), or 0.0 when it is not.

        The last-rung kill's clock: the governor tick stamps the monotonic instant a card enters continuous
        SATURATION and clears it the moment the card leaves that state, so a card that briefly dipped and
        recovered never accrues time toward the kill horizon.
        """
        since = self._saturated_since_by_device.get(device_index)
        return (time.monotonic() - since) if since is not None else 0.0

    _PER_STEP_FLOOR_RATIO = 3.0
    """Multiple of a slot's expected per-step time at or above which one sampling step counts as crawling.

    A demand-paged step runs at system-memory bandwidth, measured at 3x-13x its healthy pace with nothing
    between on the reference card; a legitimately heavy job crawls uniformly near its own expected pace. Three
    times expected cleanly separates the two: a genuinely slow-but-honest job sits below it, a paged one well
    above."""

    _PER_STEP_FLOOR_CONSECUTIVE_STEPS = 2
    """Consecutive steps each at or above the floor multiple before the slot is judged crawling.

    Two consecutive slow steps rule out a lone stalled iteration (a transient the job samples through) while
    still detecting a genuine crawl within seconds, far sooner than the whole-job elapsed-ratio grade."""

    def _observe_inference_step(self, process_id: int) -> None:
        """Fold one INFERENCE_STEP heartbeat into the per-step floor crawl detector (parent side).

        Compares the slot's observed per-step time (the interval since its previous beat) against its expected
        per-step time (the performance model's expected sampling seconds divided by the job's payload steps).
        The first step of a job is skipped: its inter-beat gap includes the one-time cold load/encode work.
        Guards every division and returns without guessing when any term is unavailable (no expected time on a
        cold start, no payload steps). Two consecutive steps at or above the floor multiple mark the slot
        crawling; when the card is also at PRESSURE or SATURATED that forces the reclaim ladder to run this
        cycle (via a per-card latch the governor tick consumes) and counts a trigger. A step back under the
        floor clears the crawl, so a slot that recovers in place (the squatter freed) is no longer a kill
        candidate.

        A job's first step also hands the performance model the seconds since its dispatch, which it files
        under the job's signature at finalization.
        """
        process_info = self._process_map.get(process_id)
        if process_info is None or process_info.process_type != HordeProcessType.INFERENCE:
            return
        if process_info.heartbeats_inference_steps <= 1:
            # The step counter restarts after any non-step beat, so this can run again within one attempt. Both
            # stamps are fixed per attempt, so a repeat caches the same figure.
            inference_job = process_info.current_inference_job()
            dispatched_at = process_info.current_inference_started_at
            first_step_at = process_info.current_first_step_at
            if (
                inference_job is not None
                and inference_job.id_ is not None
                and dispatched_at is not None
                and first_step_at is not None
            ):
                self._performance_model.note_first_step(
                    str(inference_job.id_),
                    overhead_seconds=first_step_at - dispatched_at,
                )
        ownership = process_info.inference_ownership
        job = ownership.job if ownership is not None else None
        expected_total = process_info.current_job_expected_sampling_seconds
        if job is None or expected_total is None or expected_total <= 0:
            return
        steps = job.payload.ddim_steps
        if not isinstance(steps, int) or steps <= 0:
            return
        # Skip the first sampling step of the job (its inter-beat gap includes cold load/encode work).
        if process_info.heartbeats_inference_steps <= 1:
            process_info.consecutive_slow_per_steps = 0
            return
        expected_per_step_seconds = expected_total / steps
        observed_per_step_seconds = process_info.last_heartbeat_delta
        if expected_per_step_seconds <= 0 or observed_per_step_seconds <= 0:
            return

        if observed_per_step_seconds >= self._PER_STEP_FLOOR_RATIO * expected_per_step_seconds:
            process_info.consecutive_slow_per_steps += 1
        else:
            # A step back at healthy pace: the slot recovered in place, so clear the crawl signal.
            process_info.consecutive_slow_per_steps = 0
            process_info.current_job_per_step_floor_tripped = False
            return

        if process_info.consecutive_slow_per_steps < self._PER_STEP_FLOOR_CONSECUTIVE_STEPS:
            return

        newly_tripped = not process_info.current_job_per_step_floor_tripped
        process_info.current_job_per_step_floor_tripped = True

        device_index = process_info.device_index
        governor_state = self._governor_states_by_device.get(device_index, GovernorState.HEALTHY)
        if governor_state not in (GovernorState.PRESSURE, GovernorState.SATURATED):
            return

        self._per_step_floor_latch_by_device[device_index] = True
        if newly_tripped:
            self._per_step_floor_triggers += 1
            logger.warning(
                f"Per-step floor tripped on process {process_id} (device {device_index}, "
                f"{governor_state.value}): {process_info.consecutive_slow_per_steps} consecutive steps at "
                f">= {self._PER_STEP_FLOOR_RATIO:.0f}x expected per-step time "
                f"(~{observed_per_step_seconds:.1f}s vs ~{expected_per_step_seconds:.1f}s); forcing reclaim.",
            )

    _VRAM_ATTRIBUTION_INTERVAL_SECONDS = 5.0
    """Seconds between committed-VRAM ledger reconciliations (coarse: this is drift telemetry, not a gate)."""

    def _device_used_mb(self, device_index: int) -> float | None:
        """Return the memory in use on a card across every process, from its latest reading, or None.

        The figure is the one the governor's tick took with the card's free and total, so the device is
        read once per tick. Only a device-wide reading that measures usage answers: process reports do
        not measure it, and an injected inventory carries none, so a simulated card's capacity is never
        charged for what the host running the suite has on screen. The reconciliation then degrades as
        it does with no reading.
        """
        reading = self._last_device_reading_by_device.get(device_index)
        if reading is None or not reading.is_device_wide:
            return None
        return reading.used_mb

    def _evaluate_vram_attribution_drift(self) -> None:
        """Reconcile the committed-VRAM ledger against device-used VRAM per card, warning on persistent drift.

        Observational only: sums each live GPU process's ``context_constant + process_reserved_mb +
        process_aimdo_mb`` (the two memory terms disjoint: torch allocator plus the engine's direct-IO pool,
        which is inert and 0 in the current embedding) into the committed ledger, captures the device baseline
        at quiet moments, and reconciles both against the
        parent-side NVML device-used reading. A persistent positive drift means the device holds VRAM the
        worker's own ledger plus baseline cannot account for, which on WDDM is the only early
        overcommit/paging signal that exists (the driver spills silently to host RAM). Rate-limited to one
        warning per card per interval. When any ledger contributor's memory report has aged past the staleness
        bound the ledger is incomparable to the device anchor, so reconciliation is skipped for that card
        (logged at debug): staleness-aware reconciliation prevents both false drift alarms and false
        confidence. Degrades to recording committed-vs-capacity when no device-used source exists on this
        host; never feeds admission.
        """
        now = time.time()
        if now - self._last_vram_attribution_time < self._VRAM_ATTRIBUTION_INTERVAL_SECONDS:
            return
        self._last_vram_attribution_time = now

        context_constant_mb = self._inference_scheduler.resolved_context_constant_mb()
        device_indices = {process_info.device_index for process_info in self._process_map.values()}
        for device_index in sorted(device_indices):
            reconciler = self._vram_attribution_reconcilers.setdefault(device_index, VramAttributionReconciler())
            committed_mb = self._process_map.committed_vram_mb(
                context_constant_mb=context_constant_mb,
                device_index=device_index,
            )
            oldest_report_age = self._process_map.oldest_committed_report_age_seconds(
                now=now,
                device_index=device_index,
            )
            committed_is_stale = oldest_report_age is not None and oldest_report_age > _REPORT_STALENESS_SECONDS
            device_used_mb = self._device_used_mb(device_index)
            any_model_resident = any(
                process_info.device_index == device_index and process_info.loaded_horde_model_name is not None
                for process_info in self._process_map.values()
            )
            reconciler.note_baseline(device_used_mb, any_model_resident=any_model_resident)
            observation = reconciler.observe(
                device_used_mb=device_used_mb,
                committed_vram_mb=committed_mb,
                committed_is_stale=committed_is_stale,
            )

            self._last_committed_vram_mb_by_device[device_index] = committed_mb
            self._last_vram_drift_mb_by_device[device_index] = observation.drift_mb
            self._last_baseline_estimate_mb_by_device[device_index] = reconciler.baseline_estimate_mb

            # Feed the truthful bare-context readings to the per-context overhead model: device-used truth
            # minus the reconciled baseline minus the tenants' byte-exact reservations is the only honest
            # source for the per-context marginal (per-child views are per-process artefacts under WDDM).
            baseline_estimate_mb = reconciler.baseline_estimate_mb
            if device_used_mb is not None and baseline_estimate_mb is not None:
                self._inference_scheduler.capture_idle_context_residency(
                    device_used_mb=device_used_mb,
                    baseline_mb=baseline_estimate_mb,
                    device_index=device_index,
                )
                self._inference_scheduler.invalidate_idle_context_floor(
                    device_used_mb=device_used_mb,
                    baseline_mb=baseline_estimate_mb,
                    device_index=device_index,
                )

            # Pressure-driven unload: when the worker's own committed footprint plus the shared baseline
            # physically over-commits the card (streak-confirmed on fresh reports), reclaim one idle resident
            # model. Keyed on the PHYSICAL ceiling, not the admission ceiling: legitimate transient sampling
            # peaks routinely exceed the admission ceiling and must not evict anything, so only a genuine
            # over-subscription of device VRAM (the leading edge of a WDDM host-RAM spill) reclaims.
            total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
            pressure = reconciler.observe_physical_pressure(
                committed_vram_mb=committed_mb,
                total_vram_mb=total_vram_mb,
                device_used_mb=device_used_mb,
                committed_is_stale=committed_is_stale,
            )
            if pressure.should_recalibrate:
                # A phantom over-commit: the committed ledger reads far above the device-used truth, so no
                # eviction can relieve it. Recalibrate by having the idle lanes return their allocator cache and
                # re-report, driving committed back to reality. Never suppresses, so admission cannot wedge on a
                # bookkeeping figure the card does not actually hold.
                lanes_asked = self._inference_scheduler.recalibrate_committed_ledger(device_index=device_index)
                overcount = committed_mb - (device_used_mb if device_used_mb is not None else 0.0)
                tenant_count = len(self._process_map.committed_ledger_processes(device_index))
                logger.warning(
                    f"VRAM committed-ledger phantom on device {device_index}: committed {committed_mb:.0f}MB "
                    f"over-counts device-used {device_used_mb:.0f}MB by ~{overcount:.0f}MB "
                    f"(baseline {reconciler.baseline_estimate_mb:.0f}MB, total {total_vram_mb:.0f}MB, context "
                    f"charge {context_constant_mb:.0f}MB x {tenant_count} tenant(s)); the over-count is "
                    f"bookkeeping the device does not corroborate (a stale allocator reservation, or an "
                    f"inflated per-context charge). Asked {lanes_asked} idle lane(s) to release their "
                    f"allocator cache and re-report; if committed does not converge, the over-count is "
                    f"structural and admission prices against device truth instead.",
                )
            elif pressure.should_unload:
                reclaimed = self._inference_scheduler.reclaim_one_idle_model_under_pressure(
                    device_index=device_index,
                )
                if reclaimed:
                    self._measured_unloads_issued_by_device[device_index] = (
                        self._measured_unloads_issued_by_device.get(device_index, 0) + 1
                    )
                logger.warning(
                    f"VRAM physical overcommit on device {device_index}: committed {committed_mb:.0f}MB + "
                    f"baseline {reconciler.baseline_estimate_mb:.0f}MB exceeds total {total_vram_mb:.0f}MB "
                    f"({pressure.consecutive_over_ceiling} consecutive). "
                    f"{'Reclaimed an idle resident model.' if reclaimed else 'No idle resident model to reclaim.'}",
                )

            if committed_is_stale:
                logger.log(
                    throttled_log_level(
                        f"process_manager.stale_drift_skip:{device_index}",
                        _STALE_DRIFT_SKIP_LOG_INTERVAL_SECONDS,
                    ),
                    f"Skipping VRAM attribution drift on device {device_index}: a ledger contributor's memory "
                    f"report is stale ({oldest_report_age:.0f}s > {_REPORT_STALENESS_SECONDS:.0f}s), so the "
                    f"committed ledger is incomparable to the device anchor.",
                )
            elif observation.should_warn:
                logger.warning(
                    f"VRAM attribution drift on device {device_index}: "
                    f"{self._format_vram_attribution_snapshot(device_index, observation, context_constant_mb, now)}",
                )

    def _format_vram_attribution_snapshot(
        self,
        device_index: int,
        observation: DriftObservation,
        context_constant_mb: float,
        now: float,
    ) -> str:
        """Build the full attribution snapshot for a drift warning: per-process charges plus device figures.

        Each process's memory-report age (how long since it last sampled) is surfaced alongside its charge so
        a warning that fires just under the staleness bound shows how fresh the ledger it was computed from is.
        """
        parts: list[str] = []
        for process_id, process_info in sorted(self._process_map.items()):
            if process_info.device_index != device_index or process_info.process_reserved_mb is None:
                continue
            peak = process_info.process_peak_reserved_mb if process_info.process_peak_reserved_mb is not None else 0
            aimdo = process_info.process_aimdo_mb if process_info.process_aimdo_mb is not None else 0
            age = f"{now - process_info.report_sampled_at:.0f}s" if process_info.report_sampled_at is not None else "?"
            parts.append(
                f"#{process_id}({process_info.process_type.name.lower()}): "
                f"reserved={process_info.process_reserved_mb}MB aimdo={aimdo}MB peak={peak}MB "
                f"ctx={context_constant_mb:.0f}MB age={age}",
            )
        anchor = f"{observation.baseline_estimate_mb:.0f}" if observation.baseline_estimate_mb is not None else "?"
        used = f"{observation.device_used_mb:.0f}" if observation.device_used_mb is not None else "?"
        drift = f"{observation.drift_mb:.0f}" if observation.drift_mb is not None else "?"
        return (
            f"processes=[{', '.join(parts) if parts else 'none'}] baseline_anchor={anchor}MB "
            f"committed={observation.committed_vram_mb:.0f}MB device_used={used}MB drift={drift}MB "
            f"(WDDM: ledger drift is the only early overcommit/paging signal)"
        )

    def _begin_vram_arbiter_cycle(self) -> None:
        """Freeze the cycle's device VRAM measurement into the single arbiter before governance runs.

        Assembled once per control-loop iteration from figures the parent already holds (the scheduler's
        ledger-and-headroom terms plus the disaggregation orchestrator's in-flight sampling peaks), so the
        arbiter prices every gated and advisory consult this cycle against one coherent picture without a
        fresh NVML read.
        """
        active_sampling_peaks_total_mb = self._disaggregation_orchestrator.active_sampling_peaks_total_mb()
        reclaim_unresolved_by_device = {
            device_index: self._reclaim_ladder.is_saturation_unresolved(device_index)
            for device_index in self._governor_states_by_device
        }
        snapshot = self._inference_scheduler.build_vram_arbiter_snapshot(
            active_sampling_peaks_total_mb=active_sampling_peaks_total_mb,
            governor_states=self._governor_states_by_device,
            device_readings=self._last_device_reading_by_device,
            reclaim_unresolved_by_device=reclaim_unresolved_by_device,
        )
        self._vram_arbiter.begin_cycle(snapshot)

    def _advance_clearance(self) -> None:
        """Step every card's GPU denoise clearance controller once per control-loop iteration.

        Each controller reads the scheduler's per-tick snapshot of staged waiters and active samplers plus the
        measured free/reserve/paging truth, retires completed windows, and clears the best staged waiters whose
        full materialisation fits measured device truth (the scheduler's injected admit function runs the
        fit-or-evict and upgrades the reservation on a grant). With ``gpu_sampling_lease_two_phase`` set the
        scheduler's stage admission is passed too, so a waiter's weights can be staged beside a running sampler;
        the controller then runs no tail-overlap handoff. No-op when the clearance lease is disabled (the
        controllers map is empty).

        Clearance is a throughput mechanism layered over the child's own bounded lease-acquire timeout, never a
        correctness dependency of the control loop: any exception from a controller's step is caught, reported
        once for that card, and the controller is disarmed (dropped from the map) so the card degrades to
        children sampling through their lease-acquire timeout instead of a defect killing the whole loop.
        """
        # Compared against ``is True`` so a Mock/truthy config value never silently enables it.
        stage_admit_fn = (
            self._inference_scheduler.clearance_stage_admit_process
            if self.bridge_data.gpu_sampling_lease_two_phase is True
            else None
        )
        for device_index, controller in list(self._clearance_controllers.items()):
            try:
                inputs = self._inference_scheduler.build_clearance_inputs(device_index=device_index)
                controller.step(
                    inputs,
                    admit_fn=self._inference_scheduler.clearance_admit_process,
                    stage_admit_fn=stage_admit_fn,
                )
            except Exception:
                if device_index not in self._clearance_disarmed_devices:
                    self._clearance_disarmed_devices.add(device_index)
                    logger.exception(
                        f"Clearance controller on device {device_index} raised; disarming it for this session. "
                        f"The card's children sample through their own lease-acquire timeout instead.",
                    )
                self._clearance_controllers.pop(device_index, None)

    def _register_clearance_proxy(self, device_index: int, process_id: int, proxy: ClearanceLeaseProxy) -> None:
        """Register a freshly spawned inference child's clearance proxy with its card's controller.

        Called from the lifecycle at spawn (the parent side of the per-child clearance handshake) so the
        controller can grant that child's clearance and drain its done signal. A no-op when the card has no
        controller (the lease is disabled, or the controller was disarmed).
        """
        controller = self._clearance_controllers.get(device_index)
        if controller is not None:
            controller.register(process_id, proxy)

    def _beneficiary_waiting(self, job_id: str, kind: ReclaimRungKind | None) -> bool:
        """Whether the job a reclaim obligation was booked for still needs the room it bought.

        An inference beneficiary waits until its sample ends, and a post-processing beneficiary until its chain
        leaves the lane. One reading covers both bookers, since the ladder records a job id without its role. A
        job waiting for the post-processing lane cannot be the reason to keep that lane paused. Held for it, the
        lane never drains the chain and the post-processing age-out faults the job.

        Args:
            job_id: The booked beneficiary.
            kind: The paused lane's rung kind, or ``None`` for a context reduction.
        """
        if self._inference_scheduler.job_awaits_admission(job_id):
            return True
        return kind is not ReclaimRungKind.PAUSE_PP_LANE and self._job_tracker.job_awaits_post_processing(job_id)

    def _lane_holds_clearance(self, process_info: HordeProcessInfo) -> bool:
        """Whether an inference lane has been cleared to materialise its job, or is sampling it.

        A child registered with the card's clearance controller holds a sampling slot from clearance through its
        denoise loop. A staged child (two-phase clearance) holds none even with its weights on the card, because
        its sample grant waits on any pending post-processing chain and counting it would hold that chain behind a
        sample that cannot start until the chain drains. A card with no controller (the lease disabled or
        disarmed) materialises at dispatch, so every dispatched lane holds the card there.
        """
        controller = self._clearance_controllers.get(process_info.device_index)
        if controller is None:
            return True
        return controller.holds_sampling_slot(process_info.process_id)

    def _note_clearance_child_replaced(self, device_index: int, process_id: int) -> None:
        """Notify a card's clearance controller that an inference child was replaced or died.

        The controller discards that child's grant state; its per-child clearance/done semaphores die with the
        process, so there is no shared permit to release on its behalf (a replacement child registers fresh).
        A no-op when the card has no controller.
        """
        controller = self._clearance_controllers.get(device_index)
        if controller is not None:
            controller.note_child_replaced(process_id)

    def latest_committed_vram_mb(self, device_index: int = 0) -> float | None:
        """Return the last observed committed-VRAM ledger sum (MB) for a card, or None if not yet reconciled.

        Visibility accessor for the session harness's VRAM trace / calibration; not consumed by scheduling.
        """
        return self._last_committed_vram_mb_by_device.get(device_index)

    def latest_vram_attribution_drift_mb(self, device_index: int = 0) -> float | None:
        """Return the last observed attribution drift (MB) for a card, or None when uncomputed/not reconciled.

        Visibility accessor for the session harness's VRAM trace / calibration; not consumed by scheduling.
        """
        return self._last_vram_drift_mb_by_device.get(device_index)

    def latest_baseline_estimate_mb(self, device_index: int | None = 0) -> float | None:
        """Return the reconciler's last captured shared-device baseline (MB) for a card, or None if uncaptured.

        The baseline (OS/desktop/other apps' VRAM the worker attributes to no process) the ledger-driven
        admission identity subtracts from the device total to form real capacity. Mirrors
        :meth:`latest_committed_vram_mb`; provided to the scheduler as its admission baseline source. A None
        device index (the scheduler's single-GPU / worker-wide key) maps to the lowest card (index 0), where
        the single-GPU drift cadence stores its baseline.
        """
        return self._last_baseline_estimate_mb_by_device.get(device_index if device_index is not None else 0)

    def latest_admission_denials(self, device_index: int = 0) -> int:
        """Return the count of measured-floor admission denials for a card this run (calibration visibility)."""
        return self._inference_scheduler.head_admission.admission_denials(device_index)

    def latest_measured_unloads_issued(self, device_index: int = 0) -> int:
        """Return the count of physical-overcommit pressure unloads issued for a card this run."""
        return self._measured_unloads_issued_by_device.get(device_index, 0)

    def latest_admission_headroom_mb(self, device_index: int = 0) -> float | None:
        """Return the last observed measured-floor admission headroom (MB) for a card, or None when unapplied."""
        return self._inference_scheduler.head_admission.admission_headroom_mb(device_index)

    async def _control_loop_tick(self) -> bool:
        """Run a single iteration of the process control loop.

        Pacing sleeps go through ``self._sleep`` so tests can drive ticks with a
        no-op sleep and assert effects deterministically.

        Returns:
            True if the loop should keep running, False when it is time to shut down.
        """
        if self.stable_diffusion_reference is None:
            raise ValueError("stable_diffusion_reference is None; cannot run the control loop")

        if self._supervisor is not None:
            self._supervisor.note_alive()

        with logger.catch(reraise=True):
            await self._sleep(self._loop_interval)

            await self.receive_and_handle_process_messages()
            self._evaluate_wddm_paging()
            self._evaluate_device_free_governor()
            self._evaluate_vram_attribution_drift()
            self._maybe_tick_model_pool()
            self._download_coordinator.maybe_start_safety_processes()
            self._download_coordinator.maybe_start_inference_processes()
            # A child may have just reported a CPU-only torch build (image generation disabled); collapse the
            # fleet to one inference process per card so a sentinel-less CPU install matches the startup sizing.
            self._enforce_alchemist_only_scale_down()
            self._apply_self_maintenance_throttle()
            self._drive_server_maintenance_recovery()
            self._apply_post_processing_fault_breaker()
            if self._state.server_maintenance_cleared_by_job_pop and self._worker_details_maintenance:
                logger.info("Clearing cached worker-details maintenance: a new job was popped successfully.")
                self._worker_details_maintenance = False
            self.detect_deadlock()
            self._check_pop_liveness(time.time())
            # A drain read wedged past its threshold with backlog present is a corrupt shared channel: the
            # dispatcher logs it and escalates to a terminal restart, since no in-place recovery can clear it.
            self._message_dispatcher.check_message_channel_health()

            if len(self._job_tracker.jobs_pending_safety_check) > 0:
                await self.start_evaluate_safety()

            if len(self._job_tracker.jobs_pending_post_processing) > 0:
                await self._start_post_processing_with_fresh_vram_snapshot()

            self._note_disaggregation_availability()

            if self.bridge_data.enable_pipeline_disaggregation:
                await self.drive_disaggregation()

            free_process_or_model_loaded = self.is_free_inference_process_available() or self.is_any_model_preloaded()

            # Only maintenance the horde imposed reloads the pool. Under owner-set maintenance the owner's
            # requests keep arriving and the latch re-engages each time the queue drains, so a reload there
            # would discard loaded models between jobs.
            if (
                self._state.last_pop_maintenance_mode
                and self._state.server_maintenance_forced_by_server
                and self.num_jobs_total == 0
                and not self._job_popper._replaced_due_to_maintenance
            ):
                logger.warning("Reloading all process due to maintenance mode")
                # Snapshot the inference slots before replacing any: ``_replace_inference_process`` respawns
                # the slot, mutating the process map, so iterating the live map view would raise
                # "dictionary changed size during iteration" and take the control loop (and the worker) down.
                inference_processes = [
                    process_info
                    for process_info in self._process_map.values()
                    if process_info.process_type == HordeProcessType.INFERENCE
                ]
                # Nudge every slot toward exit first, then reap the batch against one shared deadline, the
                # same shape the soft-reset pool rebuild uses. Replacing them one at a time pays a full
                # per-slot grace each, so the reload of a wide pool takes minutes during which the worker
                # serves nothing; under one budget the slots exit in parallel and the whole reload is bounded.
                for process_info in inference_processes:
                    self._process_lifecycle._broadcast_inference_end_request(process_info)
                end_deadline = time.monotonic() + SOFT_RESET_POOL_END_GRACE_SECONDS
                for process_info in inference_processes:
                    # This is a deliberate, operational reload of healthy slots, not a crash recovery:
                    # flag it so each replacement is not mislabelled "crashed or hung" in the recovery
                    # diagnostics nor counted as a process recovery (which would otherwise make a routine
                    # maintenance episode look like a crash storm to the recovery diagnostics).
                    self._process_lifecycle._replace_inference_process(
                        process_info,
                        intentional_reason="maintenance-mode pool reload",
                        end_join_deadline=end_deadline,
                    )
                self._job_popper._replaced_due_to_maintenance = True
                MaintenanceModeMessenger.print_maintenance_mode_messages()

            # Drive resource governance every iteration, independent of queue depth. The governor tick is the
            # only thing that clears the soft RAM pop hold and restores shed contexts once RAM recovers;
            # gating it on a non-empty inference queue would let a pop hold that drained the queue latch
            # forever (the hold keeps the queue empty, and an empty queue would keep the tick from ever
            # running). Placed after the housekeeping above so the governor snapshots the same process-map
            # and pause state a scheduling cycle would.
            self._begin_vram_arbiter_cycle()
            # The offer probe prices against the cycle just frozen, so it reads the same cards and readings the
            # governance tick below acts on.
            self._apply_post_processing_headroom_gate()
            self._inference_scheduler.run_governance_tick()
            # Every iteration for the same reason as the governance tick: the idle-fill breaker narrows the pop
            # offer, and the scheduling cycle that would disarm it runs only while the queue holds work.
            self._inference_scheduler.reconcile_head_starvation()
            # Every iteration: a lane owning an attempt accepts no job, and a job ended by a fault or timeout
            # that sent no result leaves its ownership behind with nothing else to retire it.
            for process_id, job_id in self._process_map.retire_ownership_of_ended_jobs(
                {job.id_ for job in self._job_tracker.jobs_in_progress if job.id_ is not None},
            ):
                logger.info(
                    f"Released process {process_id}'s ownership of job {job_id}: "
                    "the job ended without a result from that lane.",
                )

            # Drive the GPU denoise clearance controllers every tick, independent of queue depth: they must be
            # able to clear a staged child into its load-and-sample window as a slot frees and to retire a
            # completed window, regardless of whether new work is pending. No-op unless the lease is enabled.
            self._advance_clearance()
            # A grant made in the step above is booked after the arbiter's cycle was frozen. The dispatch pass
            # below prices against that cycle, so its reservation terms are brought up to date first.
            self._inference_scheduler.refresh_vram_arbiter_reservations()

            # Hold a queued extended-controlnet job while the image-utilities lane comes up to serve its control
            # type, and reissue one the worker cannot serve (hostile or stale-race input) before it can reach
            # annotation or in-graph preprocessing. Runs before the annotation pass and the scheduling cycle, so a
            # released job is parked for annotation and a held one is skipped by selection in the same tick.
            self._fault_unready_extended_controlnet_jobs()

            # Fault any pending job whose ad-hoc LoRA/TI prefetch never resolved by its deadline, so a job is
            # never left pending forever waiting on an auxiliary download that stalled or was lost. Then
            # reconcile (re-request any aux-bearing pending job left without an in-flight request, healing a
            # retryable requeue, a lost result, or a restarted downloader) and refresh the eviction-pin set so
            # a completed job's files stop being pinned without waiting for the next pop.
            if self._enable_background_downloads:
                # Watch the out-of-map download process for a silent death first: a restart here resets the
                # aux coordinator, so the reconcile below re-requests pending aux jobs against the fresh
                # downloader in the same tick rather than deferring them against a corpse.
                self._sweep_download_process_liveness()
                self._aux_prefetch_coordinator.scan_deadlines()
                self._aux_prefetch_coordinator.reconcile_and_refresh_pins()
                # An aux-held job leaves the queue non-empty with every process idle, which is indistinguishable
                # from a stall unless the hold says so. Named once per job past its threshold.
                self._aux_prefetch_coordinator.announce_slow_holds()

            # Pre-annotate controlnet jobs off-GPU before scheduling: parks eligible jobs (removing them
            # from the inference-eligible set until their control map arrives) and releases resolved,
            # aged-out, or lane-orphaned parks back to inference so a freed job can be dispatched this tick.
            self._advance_pending_annotations()

            # Drive the background-strip tail (the last post-processing transform, run off the main venv):
            # dispatch waiting strips to an idle lane and fault (reissue) any whose lane died or aged out.
            await self._advance_pending_strips()

            if free_process_or_model_loaded and len(self._job_tracker.jobs_pending_inference) > 0:
                await self._inference_scheduler.run_scheduling_cycle(self.stable_diffusion_reference)
            # Slot duty is observed every tick because the cycle above is skipped while no lane can take a job,
            # and every lane is busy then. Observing after the dispatch pass prices a head that pass dispatched as
            # in progress, and reads the declines it recorded.
            self._inference_scheduler.record_slot_duty(self.stable_diffusion_reference)

            await self._sleep(self._loop_interval)
            await self.receive_and_handle_process_messages()
            self._handle_supervisor_commands()
            if self._process_lifecycle.replace_hung_processes():
                await self._sleep(self._loop_interval / 2)
                await self._sleep(self._loop_interval / 2)
            self._process_lifecycle._replace_all_safety_process()
            self._process_lifecycle._replace_all_post_process_process()
            self._process_lifecycle._replace_all_component_process()
            self._process_lifecycle._replace_all_vae_lane_process()
            self._process_lifecycle._replace_all_utilities_process()
            self._reconcile_utilities_demand()

            # Backstop the per-slot recovery: punt any job left in-progress with no owning live slot
            # before it can wedge the head of the queue.
            self._recovery_coordinator.reconcile_orphaned_in_progress_jobs()

            # The safety-stage analogue: recover any job stranded in SAFETY_CHECKING whose verdict was lost
            # (re-check it, or fault it with no image if safety is pathological) before the backlog wedges
            # the pipeline.
            await self._recovery_coordinator.reconcile_orphaned_safety_jobs()

            # The post-processing analogue: re-attempt (bounded) any job stranded in POST_PROCESSING, then
            # report a no-image fault so the horde reissues work whose advertised post-processing could not run.
            await self._recovery_coordinator.reconcile_orphaned_post_process_jobs()

            # Save-our-ship: above the per-slot recovery, escalate a worker that is wedged as a whole
            # (no live process for pending work) to a soft reset and finally to giving up cleanly.
            self._recovery_coordinator.run_recovery_supervisor()

            # During graceful shutdown, keep the inference processes up until the queue the worker
            # already accepted has drained, so those jobs get a chance to finish (the popper has
            # already stopped accepting new work). Only wind the processes down once no inference job
            # remains pending or in progress. Once the safety queue is also drained, wind down the safety
            # pool too; otherwise an idle or still-starting safety child can outlive the control loop and
            # only be killed by the timed-shutdown backstop.
            if (
                self._state.shutting_down
                and not self._state.last_pop_recently()
                and not self._state.capacity_pops_in_flight
                and len(self._job_tracker.jobs_pending_inference) == 0
                and len(self._job_tracker.jobs_in_progress) == 0
                # A disaggregated job that has released its sampler is still in flight: the VAE lane holds the
                # only copy of its images until the decode result arrives. That stage is excluded from
                # jobs_in_progress (which sizes the concurrency cap), so it has to be counted separately here
                # or the drain tears down the lane mid-decode and the job is never safety-checked or submitted.
                and len(self._job_tracker.jobs_disaggregation_decoding) == 0
                # A parked annotation job resolves back into inference, so keep the inference pool up until
                # none remain, or a released controlnet job would find no process to run on.
                and len(self._job_tracker.jobs_pending_annotation) == 0
            ):
                self._process_lifecycle.end_inference_processes()
                if (
                    self._job_tracker.safety_backlog_depth == 0
                    and self._job_tracker.post_processing_backlog_depth == 0
                    # A pending background strip runs on the utilities lane, so keep it up until strips drain.
                    and len(self._job_tracker.jobs_pending_strip) == 0
                    and self._alchemy_coordinator.num_forms_pending == 0
                    and self._alchemy_coordinator.num_forms_in_flight == 0
                    and self._alchemy_coordinator.num_forms_awaiting_submit == 0
                ):
                    self._process_lifecycle.end_safety_processes()
                    self._process_lifecycle.end_post_process_processes()
                    self._process_lifecycle.end_component_processes()
                    self._process_lifecycle.end_vae_lane_processes()
                    self._process_lifecycle.end_utilities_processes()

            if self.is_time_for_shutdown():
                # Publish the terminal drain state before leaving the loop. Without this frame an idle
                # shutdown returns before the normal publication below, leaving the TUI to age its last
                # RUNNING snapshot into a false UNRESPONSIVE state while interpreter teardown completes.
                self._publish_supervisor_snapshot()
                return False

        self._job_tracker.release_recovered_ceiling_holds()
        self._maybe_refresh_references()
        self.print_status_method()
        self._maybe_log_duty_cycle()
        self._sample_disk_space()
        self._update_pop_governors()
        self._state.tick_eligible_seconds(
            time.time(),
            has_pipeline_work=self._has_pipeline_work(),
            max_dt=self._ELIGIBLE_MAX_TICK_DT_SECONDS,
        )
        self._restart_card_earning_window_if_changed()
        self._publish_supervisor_snapshot()

        await self._sleep(self._loop_interval / 2)
        return True

    _PENDING_ANNOTATION_TIMEOUT_SECONDS = 180.0
    """How long a job may sit in ``PENDING_ANNOTATION`` before it is released to in-graph annotation.

    Exceeds the adapter's per-request annotate timeout so the parent never ages out a job whose result is
    still legitimately in flight, while bounding how long one job is held out of inference if the lane
    answers health yet silently drops a specific annotation. A dead or unresponsive lane is caught sooner:
    the orphan reconcile releases parked jobs the instant that lane process leaves the map."""

    def _servable_control_types(self) -> frozenset[str]:
        """Return the union of control types every live image-utilities lane can currently annotate.

        Prunes snapshots from processes no longer in the map so a dead lane cannot keep a control type
        looking servable, then unions what remains (there is normally one lane, so this is that lane's set).
        """
        live_ids = {
            info.process_id for info in self._process_map.values() if info.process_type == HordeProcessType.UTILITIES
        }
        for stale_id in [pid for pid in self._annotator_servable_types if pid not in live_ids]:
            del self._annotator_servable_types[stale_id]
            self._annotator_warming_types.pop(stale_id, None)
        servable: set[str] = set()
        for types in self._annotator_servable_types.values():
            servable |= types
        return frozenset(servable)

    def _kept_servable_set(self) -> frozenset[str] | None:
        """Return the servable set kept from the lane's last run, or None when none is kept.

        The set is dropped when the lane is disabled or was replaced after a crash or a hang since the set was
        recorded, so a lane that comes back after either reports its set afresh before annotation is offered from it.
        """
        lifecycle = self._process_lifecycle
        lane_lost = (
            not lifecycle.utilities_process_enabled()
            or lifecycle.utilities_unintended_replacements != self._kept_servable_replacement_count
        )
        if lane_lost:
            self._kept_servable_control_types = None
        return self._kept_servable_control_types

    def _alchemy_annotation_types(self) -> frozenset[str] | None:
        """Return the control types the alchemy annotation offer may carry now, or None when no set is available.

        A live lane that has reported supplies its set. Without one, the set kept from the lane's last run
        stands while the lane will serve (:meth:`ProcessLifecycleManager.utilities_lane_will_serve`), since a
        popped annotation form starts the lane and waits for it. A lane that will not serve gives an empty set.
        None means no lane has reported a set since the session began or the kept set was dropped, which the
        alchemy flow reports as lane demand so the lane starts once to report it.
        """
        kept = self._kept_servable_set()
        live = self._servable_control_types()
        if self._annotator_servable_types:
            return live
        if kept is None:
            return None
        if self._process_lifecycle.utilities_lane_will_serve():
            return kept
        return frozenset()

    def _utilities_lane_outlook(self) -> UtilitiesLaneOutlook:
        """Return whether a lane-bound alchemy form may wait for the image-utilities lane."""
        lifecycle = self._process_lifecycle
        if lifecycle.utilities_lane_will_serve():
            return UtilitiesLaneOutlook.WILL_SERVE
        if lifecycle.utilities_lane_start_deferred():
            return UtilitiesLaneOutlook.START_DEFERRED
        if lifecycle.utilities_process_enabled() and lifecycle.utilities_pause_owner is not None:
            return UtilitiesLaneOutlook.PAUSED
        return UtilitiesLaneOutlook.UNAVAILABLE

    def _extended_controlnet_ready(self) -> bool:
        """Return whether every extended controlnet type can be served now or once the lane is up (fail-closed).

        Re-evaluated on each pop so the offer can flip from withheld to offered once the annotators land,
        with no restart. With the image-utilities lane enabled, the offer stands while the live servable set
        covers the whole extended control-type surface, or while the lane is up, coming up or down by policy
        (:meth:`ProcessLifecycleManager.utilities_lane_will_serve`) and the extended annotator weights are on disk.
        An extended job is the lane's demand, so a lane that is down starts when one arrives, and dispatch holds
        the job until the lane serves its type. A crashed lane, a paused one or one whose start was refused
        withdraws the offer. With the lane disabled (in-graph annotation), readiness is the weights on disk.
        """
        if self.bridge_data.enable_image_utilities is True:
            if self._servable_control_types() >= EXTENDED_CONTROL_TYPES:
                return True
            if not self._process_lifecycle.utilities_lane_will_serve():
                return False
        return self._extended_annotators_on_disk(EXTENDED_CONTROL_TYPES)

    def _extended_annotators_on_disk(self, control_types: Iterable[str]) -> bool:
        """Return whether the annotator weights for ``control_types`` are on disk (torch-free, fail-closed).

        Resolved through horde_model_reference's on-disk layout, the same authority the lane's child environment
        is pointed at. Each type is probed once and its result cached until the download process reports a change in
        presence (:meth:`_on_download_availability`), since the pop offer and every held job read this each tick.
        A resolution failure returns False and does not cache a result, so the next read probes again.
        """
        wanted = tuple(control_types)
        unprobed = [control_type for control_type in wanted if control_type not in self._extended_annotator_presence]
        if unprobed:
            try:
                from horde_model_reference.on_disk_layout import (
                    annotators_present_for_control_types,
                    resolve_weights_root,
                )

                root = resolve_weights_root()
                for control_type in unprobed:
                    self._extended_annotator_presence[control_type] = annotators_present_for_control_types(
                        [control_type],
                        root,
                    )
            except Exception as e:  # noqa: BLE001 - readiness is best-effort; a resolution failure must fail closed.
                logger.debug(f"Extended controlnet readiness probe failed: {type(e).__name__}: {e}")
                return False
        return all(self._extended_annotator_presence[control_type] for control_type in wanted)

    def _on_download_availability(self, message: HordeDownloadAvailabilityMessage) -> None:
        """Record the download process's availability report and clear the annotator cache when presence changes.

        The download process recomputes ControlNet and post-processor presence after its disk scan and after each
        download, so a change in those fields is the point at which an annotator may have landed on disk.
        """
        presence = (
            message.controlnet_present,
            message.sdxl_controlnet_present,
            None if message.post_processors_present is None else frozenset(message.post_processors_present),
        )
        if presence != self._last_feature_presence:
            self._last_feature_presence = presence
            self._extended_annotator_presence.clear()
        self._download_coordinator.on_download_availability(message)

    def _staged_checkpoint_models(self) -> frozenset[str]:
        """Return the checkpoints staged in RAM on live, healthy inference processes eligible to sample.

        Feeds the popper's residency-bias floor: a checkpoint held in a live inference process's RAM cache can
        be started cheaply (no fresh download/stage), so a narrowed pop may safely offer it. Restricted to the
        inference processes that are alive (the narrowest liveness predicate the process map exposes), so a
        checkpoint stranded in a dying slot never widens the offer toward work the card cannot actually run.
        """
        live_inference_ids = [
            info.process_id for info in self._process_map.get_inference_processes() if info.is_process_alive()
        ]
        return self._component_residency_map.checkpoint_models_held_on(live_inference_ids)

    def _head_aux_prefetch_in_flight(self) -> bool:
        """Whether the head-of-queue pending job is auxiliary-gated with its prefetch still in flight.

        Read by the recovery coordinator so save-our-ship give-up defers to a head whose LoRAs/TIs are still
        being placed on disk (bounded by that job's prefetch deadline). False when background downloads are
        off (there is no prefetch pipeline), when the head carries no auxiliary files, when it is already
        prepared, or when no live deadline is tracked for it.
        """
        if not self._enable_background_downloads:
            return False
        in_progress = set(self._job_tracker.jobs_in_progress)
        head = next((job for job in self._job_tracker.jobs_pending_inference if job not in in_progress), None)
        if head is None or head.id_ is None:
            return False
        if not (head.payload.loras or head.payload.tis):
            return False
        if self._job_tracker.are_job_aux_models_prepared(head):
            return False
        return self._aux_prefetch_coordinator.has_live_deadline(head.id_)

    def _pending_head_job(self) -> ImageGenerateJobPopResponse | None:
        """Return the head of the pending inference queue: the first accepted job not yet dispatched."""
        in_progress = set(self._job_tracker.jobs_in_progress)
        return next((job for job in self._job_tracker.jobs_pending_inference if job not in in_progress), None)

    def _head_block_reason(self) -> str | None:
        """Return the constraint the scheduler last named as holding the head of queue back, if any.

        The scheduler publishes this as its dispatch-stall attribution. Recovery reads it to judge whether a
        resource-freeing remedy has any bearing on the block it is being issued against, and the work ledger
        surfaces it to the operator. None means the scheduler names nothing, which is the ordinary state of a
        worker that is dispatching.
        """
        return self._inference_scheduler.head_dispatch_block_reason

    def _aux_prefetch_in_flight_downloads(self) -> dict[str, tuple[int, int]]:
        """The ad-hoc LoRA/TI prefetch downloads the downloader shows in flight, as name -> (downloaded, total).

        Built from the latest download-status snapshot, filtered to the job-driven prefetch features, so the
        aux coordinator can defer a per-job deadline whose file is still being placed on disk rather than
        faulting an alive-but-slow transfer. Empty when no snapshot has arrived or nothing prefetch-related
        is downloading.

        A dead (or absent) download process yields an empty mapping regardless of what its last snapshot
        reported: a process that has exited cannot be advancing any transfer, so its frozen final snapshot
        must never let the coordinator defer a job's deadline against a corpse. The deadline then faults on
        its first budget instead of extending against a download that can never complete.
        """
        info = self._process_lifecycle.download_process_info
        if info is None or not info.mp_process.is_alive():
            return {}
        status = self._model_availability.status
        if status is None:
            return {}
        in_flight = status.active or ([status.current] if status.current is not None else [])
        return {
            download.model_name: (download.downloaded_bytes, download.total_bytes)
            for download in in_flight
            if download.feature in ADHOC_PREFETCH_FEATURES
        }

    def _aux_prefetch_download_timeout(self) -> float:
        """The per-job aux-prefetch deadline budget (seconds), read from the configured download timeout.

        Falls back to a conservative default when the value is not a real number (a mocked bridge in tests),
        so the coordinator never derives a deadline from a non-numeric attribute.
        """
        configured = self.bridge_data.download_timeout
        if isinstance(configured, (int, float)):
            return float(configured)
        return float(TOTAL_LORA_DOWNLOAD_TIMEOUT + 1)

    def _sweep_download_process_liveness(self) -> None:
        """Detect a silently-dead background download process and restart it within a crash-loop bound.

        The download process lives outside the process map, so the hung-process sweep never touches it: a hard
        termination mid-download leaves nothing to notice its exit, and its frozen final status keeps reporting
        a transfer that will never complete (deferring a job's aux deadline against a corpse). This closes that
        gap. On the first tick that finds the owned process no longer alive it reports the loss once (with the
        exit code), forgets the corpse (so the in-flight provider yields nothing and LoRA advertising stops
        offering work no downloader can serve), and, while within the restart bound, restarts the process and
        resets the aux coordinator so each pending aux job is re-requested against the fresh downloader within a
        single download-timeout budget. Restarts are windowed: past the bound the loss is reported once and the
        process is left down, LoRA/auxiliary advertising withheld, until an operator restart.

        A no-op when background downloads are disabled (no downloader exists to watch), or when the owned
        process is alive (the common case), or when none is owned right now (not yet started, or intentionally
        left down past the bound).
        """
        if not self._enable_background_downloads:
            return
        info = self._process_lifecycle.download_process_info
        if info is None:
            return
        if info.mp_process.is_alive():
            self._download_death_reported = False
            return

        exitcode = info.mp_process.exitcode
        if not self._download_death_reported:
            logger.error(f"Download process died unexpectedly (exitcode {exitcode}).")
            self._download_death_reported = True

        # Forget the corpse first so the in-flight provider yields nothing and LoRA advertising reflects the
        # loss immediately, whether or not the restart below happens.
        self._process_lifecycle.end_download_process()
        self._model_availability.mark_downloader_lost()

        now = time.monotonic()
        self._download_restart_times = [
            stamp for stamp in self._download_restart_times if now - stamp < _DOWNLOAD_RESTART_WINDOW_SECONDS
        ]
        if len(self._download_restart_times) >= _DOWNLOAD_RESTART_MAX_IN_WINDOW:
            if not self._download_giveup_reported:
                logger.error(
                    "Download process died and its restart bound is exhausted; leaving it down. LoRA and "
                    "auxiliary features are withheld until an operator restarts it.",
                )
                self._download_giveup_reported = True
            return

        self._download_restart_times.append(now)
        self._download_giveup_reported = False
        logger.warning("Restarting the background download process after an unexpected exit.")
        self._process_lifecycle.restart_download_process()
        # A fresh process serves none of the dead one's transfers: drop every deadline tracked against the
        # corpse so the next reconcile re-requests each pending aux job against the new downloader within one
        # budget rather than deferring against a process that can no longer progress.
        self._aux_prefetch_coordinator.on_downloader_reset()
        self._model_availability.note_downloader_present()
        self._download_death_reported = False

    def _fault_aux_job_without_downloader(self, job: ImageGenerateJobPopResponse) -> None:
        """Fault a just-popped auxiliary-bearing job when no downloader exists to prepare it.

        With background downloads disabled there is no download process, no prefetch coordinator, and
        therefore nothing that could ever prepare (or deadline-fault) a job carrying LoRAs or TIs: left
        alone it would sit invisible to dispatch forever and starve the queue head into recovery churn.
        Production always runs with the downloader enabled and suppresses LoRA advertising without one,
        so this guards injected job sources (harness scenarios, tests) that bypass pop advertising. A job
        with no auxiliary references is untouched.
        """
        if not (job.payload.loras or job.payload.tis):
            return
        logger.error(
            f"Job {str(job.id_)[:8]} requires auxiliary models but background downloads are disabled; "
            "faulting it immediately (nothing can ever prepare it).",
        )
        self._job_tracker.handle_job_fault_now(
            job,
            retryable=False,
            fault_reason="auxiliary models required but background downloads are disabled",
        )

    def _on_annotator_availability(self, message: HordeAnnotatorAvailabilityMessage) -> None:
        """Cache the control types the reporting image-utilities lane can annotate or is priming, and keep the set."""
        self._annotator_servable_types[message.process_id] = frozenset(message.servable_control_types)
        self._annotator_warming_types[message.process_id] = frozenset(message.warming_control_types)
        # A report sent while the lane primes its detectors lists a subset as servable. The types still priming
        # are kept too, so a lane taken down before priming ends does not leave the kept set short.
        self._kept_servable_control_types = self._servable_control_types().union(
            *self._annotator_warming_types.values(),
        )
        self._kept_servable_replacement_count = self._process_lifecycle.utilities_unintended_replacements

    def _on_alchemy_result(self, message: HordeAlchemyResultMessage) -> None:
        """Free the reporting image-utilities lane for its next unit of work, then hand the result to alchemy.

        The lane is freed before the result reaches the coordinator, since the coordinator discards a result for a
        form it has abandoned or does not track, and the lane is reading the pipe again either way.
        """
        self._process_map.on_utilities_work_result(message.process_id)
        self._alchemy_coordinator.on_alchemy_result(message)

    def _on_annotation_result(self, message: HordeAnnotationResultMessage) -> None:
        """Release a parked job on an annotation result.

        On success the routing forks on the job's requested output: a ``return_control_map`` job's map *is*
        the deliverable, so it goes straight to safety in place of inference; every other controlnet job
        passes the map back to inference as its premade control map. On any fault both forms fall through
        to in-graph annotation (a ``return_control_map`` job's in-graph path still produces the map). The lane is
        free for its next unit of work whatever happens to the result.
        """
        self._process_map.on_utilities_work_result(message.process_id)
        subject = f"job:{str(message.job_id)[:8]}"
        tracked = self._job_tracker.get_tracked_job(message.job_id)
        map_bytes = message.control_map_bytes
        succeeded = message.state == GENERATION_STATE.ok and map_bytes is not None
        wants_delivery = tracked is not None and bool(tracked.sdk_api_job_info.payload.return_control_map)

        if succeeded and wants_delivery and map_bytes is not None:
            if self._job_tracker.route_annotation_deliverable_to_safety(message.job_id, map_bytes):
                self._run_metrics.record_decision(
                    decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                    subject=subject,
                    verdict=DecisionVerdict.ADMIT,
                    reason="control_map_delivered",
                )
            return

        control_map_bytes = map_bytes if succeeded else None
        if not self._job_tracker.resolve_annotation(message.job_id, control_map_bytes):
            # The job already left PENDING_ANNOTATION (an orphan reconcile released it when its lane died, or
            # this is a duplicate/late result); nothing to do.
            return
        if succeeded:
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=subject,
                verdict=DecisionVerdict.ADMIT,
                reason="annotated",
            )
        else:
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=subject,
                verdict=DecisionVerdict.NO_OP,
                reason="in_graph_fallthrough",
                inputs={"cause": "annotation_faulted", "fault_reason": message.fault_reason or ""},
            )

    def _fault_unready_extended_controlnet_jobs(self) -> None:
        """Hold or reissue each queued extended-controlnet job the worker cannot serve right now.

        A job whose control type the image-utilities lane serves, or that already includes its derived control
        map, passes to pre-annotation or inference. A job that needs pre-annotation of a type the lane cannot serve
        yet is held at dispatch while the lane is coming up or is still priming that type's detector
        (:meth:`ProcessLifecycleManager.utilities_lane_will_serve`), or while its start waits for VRAM headroom
        (:meth:`ProcessLifecycleManager.utilities_lane_start_deferred`), and the type's annotator weights are on disk.
        The job is the lane's demand, so a lane that is down starts on the next tick, and the hold lasts until the
        lane reports the type servable or the job's deadline runs out
        (:meth:`InferenceScheduler.reconcile_utilities_lane_holds`). Every other queued extended job is hostile
        input or a stale race against a withdrawn offer (:meth:`_extended_controlnet_ready`). It is faulted
        non-retryably, so the horde reissues it to a capable worker before it reaches in-graph preprocessing, where
        a missing annotator would fault it far later or produce a garbage map. The probes run only while an
        extended-type job is queued.
        """
        extended_jobs: list[tuple[ImageGenerateJobPopResponse, str]] = [
            (job, control_type)
            for job in list(self._job_tracker.jobs_pending_inference)
            if job not in self._job_tracker.jobs_in_progress
            and (control_type := _control_type_name(job.payload.control_type)) is not None
            and control_type in EXTENDED_CONTROL_TYPES
        ]
        held: list[tuple[ImageGenerateJobPopResponse, str]] = []
        unready: list[ImageGenerateJobPopResponse] = []
        if extended_jobs and self.bridge_data.extended_controlnet is not True:
            unready = [job for job, _control_type in extended_jobs]
        elif extended_jobs and self.bridge_data.enable_image_utilities is not True:
            if not self._extended_controlnet_ready():
                unready = [job for job, _control_type in extended_jobs]
        elif extended_jobs:
            servable = self._servable_control_types()
            # A live lane that has reported has listed everything it can annotate or is still priming, so a type
            # missing from both sets is not held for. The pruning in _servable_control_types leaves only live lanes.
            lane_reported = bool(self._annotator_servable_types)
            warming = frozenset().union(*self._annotator_warming_types.values())
            lane_will_serve = (
                self._process_lifecycle.utilities_lane_will_serve()
                or self._process_lifecycle.utilities_lane_start_deferred()
            )
            for job, control_type in extended_jobs:
                tracked = self._job_tracker.get_tracked_job(job.id_) if job.id_ is not None else None
                if control_type in servable or (tracked is not None and tracked.premade_control_map_bytes is not None):
                    continue
                if not job_wants_pre_annotation(job):
                    # A job that brings its own control map needs the extended-ControlNet feature (checked above)
                    # and that map. It does not need an annotator or a lane, since hordelib runs the preprocessor as
                    # "none", so the lane's state, whatever it is, does not withdraw the offer it was popped under.
                    continue
                if (
                    lane_will_serve
                    and (not lane_reported or control_type in warming)
                    and tracked is not None
                    and not tracked.annotation_attempted
                    and self._extended_annotators_on_disk((control_type,))
                ):
                    held.append((job, control_type))
                else:
                    unready.append(job)
        # Called every tick, so a hold whose job left the queue by any path is released.
        unready.extend(self._inference_scheduler.reconcile_utilities_lane_holds(held))
        if not unready:
            return
        for job in unready:
            self._job_tracker.handle_job_fault_now(
                job,
                retryable=False,
                fault_reason="extended_controlnet_not_offered",
            )
        logger.warning(
            f"Faulted {len(unready)} queued extended-controlnet job(s) for reissue: the worker is not "
            "currently offering the extended control types.",
        )

    def _advance_pending_annotations(self) -> None:
        """Reconcile, age out, and dispatch the image-utilities pre-annotation stage for controlnet jobs.

        Runs once per control-loop tick before the scheduling cycle. Order matters: parks whose lane is gone
        and aged-out parks are released back to inference first so a freed job can be dispatched this same
        tick, then fresh eligible jobs are offered to an idle lane. The whole pass is a no-op unless the
        operator explicitly enabled the lane, so a default (mock-truthy) config never activates it.
        """
        if self.bridge_data.enable_image_utilities is not True:
            return
        self._reconcile_orphaned_annotation_jobs()
        self._age_out_pending_annotations()
        self._dispatch_pending_annotations()

    def _reconcile_orphaned_annotation_jobs(self) -> None:
        """Release any parked job whose owning image-utilities lane process is gone (died or replaced)."""
        live_ids = {
            info.process_id
            for info in self._process_map.values()
            if info.process_type == HordeProcessType.UTILITIES and info.is_process_alive()
        }
        for tracked in self._job_tracker.jobs_pending_annotation:
            if tracked.annotation_process_id in live_ids:
                continue
            if self._job_tracker.resolve_annotation(tracked.job_id, None):
                logger.warning(
                    f"Releasing job {str(tracked.job_id)[:8]} to in-graph annotation: its image-utilities "
                    "lane is no longer available.",
                )
                self._run_metrics.record_decision(
                    decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                    subject=f"job:{str(tracked.job_id)[:8]}",
                    verdict=DecisionVerdict.NO_OP,
                    reason="in_graph_fallthrough",
                    inputs={"cause": "lane_gone"},
                )

    def _age_out_pending_annotations(self) -> None:
        """Release any job that has sat in ``PENDING_ANNOTATION`` past the bounded timeout, in-graph."""
        now = time.time()
        for tracked in self._job_tracker.jobs_pending_annotation:
            age = now - tracked.current_stage_since if tracked.current_stage_since else 0.0
            if age < self._PENDING_ANNOTATION_TIMEOUT_SECONDS:
                continue
            if self._job_tracker.resolve_annotation(tracked.job_id, None):
                logger.warning(
                    f"Releasing job {str(tracked.job_id)[:8]} to in-graph annotation: pre-annotation timed "
                    f"out after {age:.0f}s.",
                )
                self._run_metrics.record_decision(
                    decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                    subject=f"job:{str(tracked.job_id)[:8]}",
                    verdict=DecisionVerdict.NO_OP,
                    reason="in_graph_fallthrough",
                    inputs={"cause": "age_out", "age_seconds": round(age, 1)},
                )

    def _dispatch_pending_annotations(self) -> None:
        """Park eligible controlnet jobs and dispatch their annotation to an idle image-utilities lane.

        A job is eligible when it is a controlnet generation with a source image (not already a control map,
        not a ``return_control_map`` request), has not already been offered to the lane (the anti-ping-pong
        latch), and its control type is in the lane's servable set. A lane takes one unit of work at a time
        from any sender, so an annotation goes only to a lane that is not holding one, and inference keeps being
        fed the rest of the queue rather than every controlnet job being parked at once.
        """
        servable = self._servable_control_types()
        if not servable:
            return
        for job in self._job_tracker.jobs_pending_inference:
            if job.id_ is None:
                continue
            tracked = self._job_tracker.get_tracked_job(job.id_)
            if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE or tracked.annotation_attempted:
                continue
            if not job_wants_pre_annotation(job):
                continue
            control_type = _control_type_name(job.payload.control_type)
            if control_type is None or control_type not in servable:
                continue
            process_info = self._first_available_utilities_process()
            if process_info is None:
                return
            source_image_bytes = _resolve_source_image_bytes(job)
            if source_image_bytes is None:
                continue
            if not self._job_tracker.move_to_pending_annotation(job.id_, process_id=process_info.process_id):
                continue
            sent = process_info.safe_send_message(
                HordeStartAnnotationControlMessage(
                    job_id=job.id_,
                    control_type=control_type,
                    source_image_bytes=source_image_bytes,
                    resolution=_CONTROLNET_ANNOTATION_RESOLUTION,
                ),
            )
            if not sent:
                # The lane went away between selection and send; release the job straight back to in-graph
                # rather than leaving it parked with no annotation coming.
                self._job_tracker.resolve_annotation(job.id_, None)
                continue
            process_info.note_utilities_work_sent()
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=f"job:{str(job.id_)[:8]}",
                verdict=DecisionVerdict.DEFER,
                reason="pre_annotate",
                inputs={"control_type": control_type, "process_id": process_info.process_id},
            )

    def _first_available_utilities_process(self) -> HordeProcessInfo | None:
        """Return a live, idle image-utilities lane process that is not holding a unit of work, or None.

        Liveness is checked as well as readiness: a lane that has died still includes its last reported state,
        so readiness alone would hand work to a process that is on its way out of the map, which for a
        re-queued strip means feeding it straight back to the lane it was just rescued from. Readiness
        (:meth:`HordeProcessInfo.can_accept_job`) excludes a lane any sender has already given work to.
        """
        for info in self._process_map.values():
            if info.process_type != HordeProcessType.UTILITIES:
                continue
            if info.can_accept_job() and info.is_process_alive():
                return info
        return None

    _PENDING_STRIP_TIMEOUT_SECONDS = 180.0
    """How long one dispatched background strip may run, and how long the head of the strip queue may wait.

    A dispatched strip is measured from the moment it is handed to a lane, never from stage entry. The lane
    runs strips one at a time, so a job's wait for its turn is unrelated to how long its own pass may take. A
    queued strip is clocked only once it reaches the head of the queue (the first queued strip with no
    dispatched strip ahead of it), and the head gets this same budget to be handed a lane. Time spent behind a
    running pass is bounded by :meth:`_strip_stage_cap_seconds` instead. A dead or unresponsive lane is caught
    sooner by the orphan reconcile. On expiry the job is a no-image fault (reissued), because background
    removal does not have an in-graph fallback. The post-processing lane also faults a job whose requested
    post-processing could not run."""

    _MAX_STRIP_DISPATCH_ATTEMPTS = 2
    """How many lanes a single job's background strip may be handed to before it is written off.

    A strip whose lane goes away is re-queued for the replacement rather than faulted, since the images are
    still held and the pass is still runnable. This bounds that: a job whose images take the lane down with
    them cannot walk through replacement after replacement."""

    def _strip_stage_cap_seconds(self) -> float:
        """Return the longest a job may spend in the background-strip stage, queue wait and run together.

        One execution budget for each job the worker admits to intake at once, plus the job's own pass. A
        queue deeper than the worker's intake is not one its lane can work through in time, and a job held
        past it has waited longer than the worker could have planned for when it popped the job. The intake budget
        is the job popper's, per card and summed across cards, so the cap follows ``queue_size`` and
        ``max_threads`` and does not encode one machine. A queued strip is faulted once a fresh pass could
        no longer finish inside the cap, so a strip dispatched before then always gets its full execution
        budget.
        """
        admitted_depth = self._job_popper._intake_budget(self.bridge_data)
        return self._PENDING_STRIP_TIMEOUT_SECONDS * (admitted_depth + 1)

    async def _on_strip_result(self, message: HordeStripResultMessage) -> None:
        """Adopt a background-strip result: on success move the job to safety, on a fault reissue it.

        Background removal is the job's advertised post-processing, so a failed strip is a no-image fault
        (the horde reissues the job) rather than a silent submit of un-stripped images, exactly as the
        post-processing lane treats a failed pass. A result for a job that has already left the stage is
        routed to :meth:`_adopt_late_strip_result`, which decides whether the finished work can still be used.
        The lane is free for its next unit of work whatever happens to the result.
        """
        self._process_map.on_utilities_work_result(message.process_id)
        tracked = self._job_tracker.get_tracked_job(message.job_id)
        if tracked is None or tracked.job_info is None:
            # The job is no longer tracked at all (finalized, or a duplicate result); nothing to do.
            return
        if tracked.stage != JobStage.PENDING_STRIP:
            await self._adopt_late_strip_result(tracked, message)
            return
        subject = f"job:{str(message.job_id)[:8]}"
        job_info = tracked.job_info
        tracked.strip_process_id = None
        tracked.strip_dispatched_at = None
        if message.state == GENERATION_STATE.ok and message.images_bytes:
            job_info.job_image_results = [HordeImageResult(image_bytes=image) for image in message.images_bytes]
            job_info.state = GENERATION_STATE.ok
            await self._job_tracker.queue_for_safety_post_processed(job_info)
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=subject,
                verdict=DecisionVerdict.ADMIT,
                reason="background_stripped",
            )
            return
        reason = message.fault_reason or "background removal failed"
        logger.error(f"Faulting job {str(message.job_id)[:8]} without images: its background strip failed: {reason}.")
        self._job_tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.STRIP_SERVICE_FAILURE)
        await self._job_tracker.fault_post_inference_job(job_info, reason=reason)
        self._run_metrics.record_decision(
            decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
            subject=subject,
            verdict=DecisionVerdict.DENY,
            reason="strip_faulted_no_images",
            inputs={"fault_reason": reason},
        )

    async def _adopt_late_strip_result(self, tracked: TrackedJob, message: HordeStripResultMessage) -> None:
        """Use a background-strip result that arrived after its job left the strip stage, where that is still possible.

        The worker writes a strip off when it stops waiting on the lane, but the lane can still finish the
        pass afterwards. Finished images serve the requester and earn the job's kudos, where the write-off
        only asks the horde to have the work done again, so a successful late result is adopted for any job
        whose delivery has not yet begun. Anything past that point (its submit in flight, or the job already
        finalized) is unusable and is discarded with the reason recorded.
        """
        subject = f"job:{str(message.job_id)[:8]}"
        if tracked.job_info is None:
            return
        if message.state != GENERATION_STATE.ok or not message.images_bytes:
            logger.debug(
                f"Discarding a faulted background strip for {subject}: the job left the strip stage at "
                f"{tracked.stage.name} before the result arrived.",
            )
            return

        adopted = await self._job_tracker.readopt_post_inference_result(
            tracked.job_info,
            job_image_results=[
                HordeImageResult(image_bytes=image, image_encoding=UPLOAD_IMAGE_ENCODING)
                for image in message.images_bytes
            ],
        )
        if not adopted:
            logger.warning(
                f"Discarding a completed background strip for {subject}: the job is at {tracked.stage.name} "
                f"and its outcome is already being reported to the horde, so the images cannot be used.",
            )
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=subject,
                verdict=DecisionVerdict.DENY,
                reason="late_strip_result_unusable",
                inputs={"stage": tracked.stage.name},
            )
            return

        tracked.strip_process_id = None
        tracked.strip_dispatched_at = None
        logger.info(
            f"Adopted a background strip for {subject} that finished after the job had been written off; "
            f"the job continues to safety with its stripped images instead of being reissued.",
        )
        self._run_metrics.record_decision(
            decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
            subject=subject,
            verdict=DecisionVerdict.ADMIT,
            reason="late_strip_result_adopted",
        )

    async def _advance_pending_strips(self) -> None:
        """Reconcile, dispatch, and age out the image-utilities background-strip stage for generation jobs.

        Runs once per control-loop tick. Orphaned strips (their lane gone) are re-queued or faulted first,
        then each idle lane is handed the next eligible strip, then strips past their budgets are faulted
        without images (the reissue policy background removal shares with the post-processing lane). The
        dispatch runs before the age-out, so a waiter is never faulted in the tick a lane frees for it. A
        no-op unless the operator enabled the lane, so a default (mock-truthy) config never activates it.
        """
        if self.bridge_data.enable_image_utilities is not True:
            return
        await self._reconcile_orphaned_strip_jobs()
        self._dispatch_pending_strips()
        await self._age_out_pending_strips()

    async def _reconcile_orphaned_strip_jobs(self) -> None:
        """Re-queue (or, past the attempt cap, fault) any strip job whose owning lane process is gone.

        The lane going away does not spoil the job: its images are still held by the tracker and the pass is
        still runnable, so the strip is handed back to the queue for the replacement lane. Only a job that
        has already burned its dispatch attempts is written off, which keeps a lane that dies on one job's
        images from being replaced forever on its behalf.
        """
        live_ids = {
            info.process_id
            for info in self._process_map.values()
            if info.process_type == HordeProcessType.UTILITIES and info.is_process_alive()
        }
        for tracked in self._job_tracker.jobs_pending_strip:
            if tracked.strip_process_id is None or tracked.strip_process_id in live_ids:
                continue
            if tracked.strip_dispatch_attempts >= self._MAX_STRIP_DISPATCH_ATTEMPTS or not (
                tracked.job_info is not None and tracked.job_info.images_bytes
            ):
                await self._fault_strip_job(
                    tracked,
                    cause=PostProcessingFaultCause.STRIP_LANE_GONE,
                    detail="its image-utilities lane is gone",
                )
                continue
            if self._job_tracker.requeue_strip_for_dispatch(tracked.job_id):
                logger.info(
                    f"Re-queueing the background strip for job {str(tracked.job_id)[:8]}: its image-utilities "
                    f"lane is gone, so the pass is handed to the replacement lane rather than written off.",
                )
                self._run_metrics.record_decision(
                    decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                    subject=f"job:{str(tracked.job_id)[:8]}",
                    verdict=DecisionVerdict.DEFER,
                    reason="strip_requeued_lane_gone",
                    inputs={"attempts": tracked.strip_dispatch_attempts},
                )

    async def _age_out_pending_strips(self) -> None:
        """Fault (no images) any strip job that has outlived its execution budget, its head wait or the stage cap.

        A dispatched strip is timed by how long it has been running on its lane. A queued strip at the head
        of the queue (no dispatched strip ahead of it) is timed by how long it has waited there for a lane,
        against one execution budget. A queued strip behind a running pass does not have a clock of its own, since
        the lane serves strips one at a time and that wait is the lane's time. Every queued strip is also
        faulted once its time in the stage no longer leaves room for a pass inside :meth:`_strip_stage_cap_seconds`.
        Runs after the tick's dispatch, so a strip handed a lane this tick is timed as dispatched.
        """
        now = time.time()
        execution_budget = self._PENDING_STRIP_TIMEOUT_SECONDS
        stage_cap = self._strip_stage_cap_seconds()
        dispatched_strip_ahead = False
        head_found = False
        for tracked in self._job_tracker.jobs_pending_strip:
            if tracked.strip_dispatched_at is not None:
                dispatched_strip_ahead = True
                run_seconds = now - tracked.strip_dispatched_at
                if run_seconds >= execution_budget:
                    await self._fault_strip_job(
                        tracked,
                        cause=PostProcessingFaultCause.STRIP_LATENCY,
                        detail=f"its background strip ran {run_seconds:.0f}s on the lane without a result",
                    )
                continue

            at_head = not dispatched_strip_ahead and not head_found
            head_found = True
            if not at_head:
                tracked.strip_head_since = None
            elif tracked.strip_head_since is None:
                tracked.strip_head_since = now

            stage_seconds = now - (tracked.current_stage_since or now)
            if stage_seconds + execution_budget > stage_cap:
                await self._fault_strip_job(
                    tracked,
                    cause=PostProcessingFaultCause.STRIP_LATENCY,
                    detail=(
                        f"its background strip was still queued after {stage_seconds:.0f}s in the strip stage, "
                        f"leaving no room for a pass inside the {stage_cap:.0f}s strip stage cap"
                    ),
                )
                continue
            if tracked.strip_head_since is None:
                continue
            head_wait_seconds = now - tracked.strip_head_since
            if head_wait_seconds >= execution_budget:
                await self._fault_strip_job(
                    tracked,
                    cause=PostProcessingFaultCause.STRIP_LATENCY,
                    detail=(
                        f"its background strip waited {head_wait_seconds:.0f}s at the head of the strip queue "
                        "without a free image-utilities lane"
                    ),
                )

    async def _fault_strip_job(self, tracked: TrackedJob, *, cause: PostProcessingFaultCause, detail: str) -> None:
        """Report a no-image fault for a strip job that cannot complete, so the horde reissues it."""
        if tracked.job_info is None:
            return
        logger.error(f"Faulting job {str(tracked.job_id)[:8]} without images: {detail}.")
        self._job_tracker.note_post_processing_overcommit_fault(cause)
        await self._job_tracker.fault_post_inference_job(tracked.job_info, reason=detail)
        self._run_metrics.record_decision(
            decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
            subject=f"job:{str(tracked.job_id)[:8]}",
            verdict=DecisionVerdict.DENY,
            reason="strip_faulted_no_images",
            inputs={"cause": cause.value},
        )

    def _dispatch_pending_strips(self) -> None:
        """Dispatch each waiting job's background strip to an idle image-utilities lane not holding a unit of work.

        A lane takes one unit of work at a time from any sender, so the single serial lane is never flooded
        while the rest of the pipeline keeps moving.
        """
        for tracked in self._job_tracker.jobs_pending_strip:
            if tracked.strip_process_id is not None or tracked.job_info is None:
                continue
            images_bytes = tracked.job_info.images_bytes
            if not images_bytes:
                continue
            process_info = self._first_available_utilities_process()
            if process_info is None:
                return
            sent = process_info.safe_send_message(
                HordeStartStripControlMessage(job_id=tracked.job_id, images_bytes=images_bytes),
            )
            if not sent:
                continue
            process_info.note_utilities_work_sent()
            self._job_tracker.mark_strip_dispatched(tracked.job_id, process_id=process_info.process_id)
            self._run_metrics.record_decision(
                decision_kind=DecisionKind.IMAGE_UTILITIES_ROUTING,
                subject=f"job:{str(tracked.job_id)[:8]}",
                verdict=DecisionVerdict.DEFER,
                reason="background_strip",
                inputs={"process_id": process_info.process_id},
            )

    _REFERENCE_REFRESH_INTERVAL_SECONDS = 1800.0
    """How often the parent re-downloads the model reference and tells subprocesses to reload from
    disk. References change rarely, so this is intentionally infrequent; it also refreshes
    cross-process LoRa/TI visibility (subprocesses re-read lora.json/ti.json on the same reload)."""

    def _maybe_refresh_references(self) -> None:
        """Periodically re-download references in the parent and broadcast a reload to subprocesses.

        Subprocesses never download references themselves: the parent owns it. The network
        re-download runs off the event loop in a daemon thread (writing fresh JSON to disk); once it
        finishes, the next tick broadcasts a reload so every subprocess re-reads the files.

        A successful refresh also drops the merged canonical-plus-beta view, so the next parent read reads
        the current pending queue, and republishes the pending records before the broadcast, so the reloading
        subprocesses read the same beta set from the parent's files. ``stable_diffusion_reference`` keeps the
        set it was built with. Between refreshes, an incomplete publish is retried by
        :meth:`_maybe_retry_pending_publish`.
        """
        if self._pending_reference_reload_broadcast:
            self._pending_reference_reload_broadcast = False
            self._process_lifecycle.broadcast_reload_model_database()

        if self._reference_refresh_in_progress:
            return
        manager = self.horde_model_reference_manager
        if manager is None:
            return
        if (time.time() - self._last_reference_refresh) < self._REFERENCE_REFRESH_INTERVAL_SECONDS:
            self._maybe_retry_pending_publish(manager)
            return

        self._last_reference_refresh = time.time()
        self._reference_refresh_in_progress = True

        def _refresh() -> None:
            try:
                manager.get_all_model_references_or_none(overwrite_existing=True)
                invalidate_merged_records()
                self._record_pending_publish(share_pending_records_with_children(manager))
                logger.info("Refreshed model reference from source; broadcasting reload to subprocesses")
                self._pending_reference_reload_broadcast = True
            except Exception as e:  # noqa: BLE001 - a refresh failure must not crash the worker
                logger.warning(f"Periodic model reference refresh failed: {type(e).__name__}: {e}")
            finally:
                self._reference_refresh_in_progress = False

        threading.Thread(target=_refresh, name="reference-refresh", daemon=True).start()

    def _maybe_retry_pending_publish(self, manager: ModelReferenceManager) -> None:
        """Republish the beta records off the event loop while the last publish left a category unwritten.

        The retry runs no more often than the registered pending provider's cache TTL, since the provider does
        not refetch sooner than that. With no provider registered, beta is unconfigured and only the full
        refresh tries again. A retry that completes sets the reload broadcast so the children re-read the files.
        """
        if not self._pending_publish_incomplete:
            return
        retry_seconds = pending_publish_retry_seconds(manager)
        if retry_seconds is None or (time.time() - self._last_pending_publish) < retry_seconds:
            return

        self._last_pending_publish = time.time()
        self._reference_refresh_in_progress = True

        def _retry() -> None:
            try:
                complete = share_pending_records_with_children(manager)
                self._record_pending_publish(complete)
                if complete:
                    logger.info("Published the beta records on retry. Broadcasting reload to subprocesses")
                    self._pending_reference_reload_broadcast = True
            finally:
                self._reference_refresh_in_progress = False

        threading.Thread(target=_retry, name="pending-publish-retry", daemon=True).start()

    def _on_model_load_failure(self, process_id: int, model_name: str) -> None:
        """Handle a child's report that it failed to load ``model_name`` (the poison-model path).

        Records the failure against the model (not the slot), naming the reporting slot so the imminent
        replacement is labelled a model-load failure rather than a slot crash. Crossing the threshold trips
        the quarantine, whose downstream runs in :meth:`_on_model_quarantined`.
        """
        self._process_lifecycle.record_model_incident(
            model_name,
            ModelIncidentKind.LOAD_FAILURE,
            reported_by_process_id=process_id,
        )

    def _on_model_quarantined(self, model_name: str) -> None:
        """Take a newly quarantined model out of rotation across the whole worker.

        Every queued job for the model is faulted non-retryably so the horde reissues them elsewhere instead
        of the worker re-dispatching a model that kills the slot it lands on. The scheduler separately
        refuses to preload a quarantined model and the popper stops advertising it, which is what stops the
        horde assigning more of its jobs (a steady drop stream is what trips the "dropping too many jobs"
        maintenance guard). The job the failing process itself held is faulted by the slot-replacement path;
        this sweeps the *rest* of the backlog for that model.
        """
        faulted = 0
        for job in list(self._job_tracker.jobs_pending_inference):
            if job.model == model_name and job not in self._job_tracker.jobs_in_progress:
                self._job_tracker.handle_job_fault_now(job, retryable=False)
                faulted += 1
        if faulted:
            logger.warning(
                f"Quarantined model {model_name}: faulted {faulted} queued job(s) for reissue to the horde.",
            )

    async def _process_control_loop(self) -> None:
        self._download_coordinator.download_wait_started = time.time()
        self._gpu_sampler.start()
        self._wddm_paging_monitor.start()
        if self._enable_background_downloads:
            self._process_lifecycle.start_download_process()
            # Both the safety and inference processes are started lazily once their required models are on
            # disk; the download coordinator checks model availability from the handler and each tick.
            # Starting the safety process up front would make it
            # download the ~2.3GB safety models synchronously (and invisibly) in its constructor.
        else:
            # Without a download process there is nothing to defer to: start everything up front and let
            # the safety process fetch its own models (the legacy behaviour for tests/harness/dry-run).
            self._process_lifecycle.start_safety_processes()
            self._download_coordinator.safety_processes_started = True
            self._process_lifecycle.start_inference_processes()
            self._download_coordinator.inference_processes_started = True

        while True:
            try:
                if self.stable_diffusion_reference is None:
                    return
                # Watch for an externally-created abort sentinel as a signal-less
                # abort trigger (e.g. for process managers that cannot send signals).
                abort_sentinel = abort_sentinel_path()
                if abort_sentinel.exists():
                    logger.warning(f"Found {abort_sentinel.name} file; aborting immediately")
                    self._abort()
                    break
                if not await self._control_loop_tick():
                    self._start_timed_shutdown()
                    break
            except CancelledError as e:
                self._shutdown()
                logger.debug(f"CancelledError: {e}")
            except Exception as e:
                # A failure in a control tick must not abandon in-flight work by killing the loop:
                # log, initiate a graceful shutdown, and fall through to the orderly teardown below
                # (the timed-shutdown backstop bounds it).
                logger.error(f"Unexpected error in control loop; shutting down gracefully: {e}")
                logger.exception(e)
                self._shutdown()
                self._start_timed_shutdown()
                break

        while len(self._job_tracker.jobs_pending_inference) > 0:
            await asyncio.sleep(0.2)
            await self.receive_and_handle_process_messages()
            self.detect_deadlock()
            self._process_lifecycle.replace_hung_processes()
            await asyncio.sleep(0.2)

        while self._has_post_inference_image_work() and not self._state.shut_down:
            await asyncio.sleep(0.2)
            await self.receive_and_handle_process_messages()
            if len(self._job_tracker.jobs_pending_safety_check) > 0:
                await self.start_evaluate_safety()
            if len(self._job_tracker.jobs_pending_post_processing) > 0:
                await self._start_post_processing_with_fresh_vram_snapshot()
            await self._job_submitter.api_submit_job()
            self._process_lifecycle.replace_hung_processes()
            self._process_lifecycle._replace_all_safety_process()
            self._process_lifecycle._replace_all_post_process_process()
            await self._recovery_coordinator.reconcile_orphaned_safety_jobs()
            await self._recovery_coordinator.reconcile_orphaned_post_process_jobs()
            await asyncio.sleep(0.2)

        self._gpu_sampler.stop()
        self._wddm_paging_monitor.stop()
        self._process_lifecycle.end_inference_processes(force=True)
        self._process_lifecycle.end_safety_processes()
        self._process_lifecycle.end_post_process_processes()
        self._process_lifecycle.end_component_processes()
        self._process_lifecycle.end_vae_lane_processes()
        self._process_lifecycle.end_utilities_processes()

        logger.info("Shutting down process manager")
        # Python waits without a timeout for live non-daemon multiprocessing children during interpreter
        # finalization. Prove every lane (plus the out-of-map downloader) dead before setting shut_down, so
        # the frontend never has to wait for its outer punt timeout after this loop has already returned.
        all_children_reaped = self._process_lifecycle.reap_all_processes_for_shutdown()
        if all_children_reaped:
            self._state.shut_down = True
        else:
            # Keep the timed-shutdown backstop armed. Other loops remain alive until it retries the hard
            # kill and force-exits; declaring a clean shutdown here would cancel that only remaining remedy.
            logger.critical("Child teardown remained incomplete; waiting for the timed-shutdown backstop.")

        await asyncio.sleep(0.2)

        return

    def detect_deadlock(self) -> None:
        """Detect if there are jobs in the queue but no processes doing anything."""
        self._message_dispatcher.detect_deadlock()

    def _pop_liveness_line(self, now: float, silent_seconds: float) -> str:
        """Compose the disclosure for a pop loop that has not reached the horde for ``silent_seconds``."""
        held_since = self._state.pop_gate_held_since()
        if held_since is None:
            return (
                f"Pop liveness: no pop attempt has reached the horde for {silent_seconds:.0f}s, and no gate is "
                "holding pops back, so a pop request is still outstanding or the pop loop is no longer running. "
                "Restart the worker if this does not clear on its own."
            )
        return (
            f"Pop liveness: no pop attempt has reached the horde for {silent_seconds:.0f}s; pops are held at "
            f"gate '{self._state.last_pop_gate}' (held {now - held_since:.0f}s). The worker is serving nothing "
            "while that gate stands, "
            "so check whatever it waits on (the inference pool, the local queue, or the downstream stages)."
        )

    def _reportable_pop_silence(self, now: float) -> float | None:
        """Return the seconds since the last pop attempt concluded, or None while that silence is accounted for.

        Silence under the warn bound is ordinary pop cadence. Intake held worker-wide is the operator's own
        doing. A worker that does not serve image generation has an image intake that is silent by choice, and
        the other flows (alchemy, text) account for their own liveness. A zero attempt stamp is the field default:
        the popper seeds it when its loop starts, and before that there is no silence to measure.
        """
        if self._state.last_pop_attempt_completed_at == 0.0:
            return None
        silent_seconds = now - self._state.last_pop_attempt_completed_at
        if silent_seconds < POP_LIVENESS_WARN_SECONDS:
            return None
        if self._state.workload_intake_paused:
            return None
        if self._state.last_pop_gate == str(PopGate.IMAGE_GENERATION_NOT_SERVED):
            return None
        return silent_seconds

    def _pop_liveness_verdict(self, now: float) -> PopLivenessSnapshot:
        """Return the pop-liveness sentinel's verdict on the image intake at ``now``.

        The sentinel logs from this value and the supervisor snapshot publishes it, so the log and the
        dashboard's pop-intake check read one judgement. Pure: the log cadence and the full-queue baseline stay
        with :meth:`_check_pop_liveness`.
        """
        silent_seconds = self._reportable_pop_silence(now)
        if silent_seconds is None:
            return PopLivenessSnapshot()
        # The error-backoff spell must not excuse the silence: it only stretches the pop cadence to a few
        # seconds and it can only close when an attempt completes, so treating it as an explanation would
        # let one failed pop followed by a latched gate mute this sentinel forever.
        if self._pop_governor_registry.any_active(ignore=POP_LIVENESS_NON_EXPLAINING_GOVERNORS):
            return PopLivenessSnapshot()
        return PopLivenessSnapshot(
            level="error" if silent_seconds >= POP_LIVENESS_ERROR_SECONDS else "warn",
            silent_seconds=silent_seconds,
            detail=self._pop_liveness_line(now, silent_seconds),
        )

    def _check_pop_liveness(self, now: float) -> None:
        """Disclose an intake path that has gone silent, naming the gate that is holding it.

        Every early return in the pop coroutine is silent by itself, so a worker held at one of them is
        indistinguishable in the log from a worker the horde has no work for. This turns that silence into a
        line an operator can act on. It stays quiet whenever the silence is already accounted for: intake
        held worker-wide is the operator's own doing, and a governor with an open spell logs its own
        boundaries. Disclosure only; the remedies live with the watchdogs that own each condition.
        """
        last_attempt = self._state.last_pop_attempt_completed_at
        if last_attempt != self._pop_liveness_attempt_seen:
            # An attempt concluded, so this episode of silence is over; re-arm for the next one.
            self._pop_liveness_attempt_seen = last_attempt
            self._pop_liveness_warned_at = 0.0
            self._pop_liveness_errored_at = 0.0

        if (now - last_attempt) >= POP_LIVENESS_WARN_SECONDS and self._state.workload_intake_paused:
            self._pop_liveness_frozen_baseline = None
            self._pop_liveness_frozen_errored_at = 0.0
        if self._reportable_pop_silence(now) is None:
            return
        # Judged ahead of the verdict's governor exemption: a governor explains why pops are not being
        # attempted, but nothing explains a queue of accepted work that neither dispatches nor completes.
        self._check_full_queue_liveness(now)

        verdict = self._pop_liveness_verdict(now)
        if verdict.level is None or verdict.detail is None:
            return
        if verdict.level == "error":
            if self._pop_liveness_errored_at == 0.0 or (now - self._pop_liveness_errored_at) >= (
                POP_LIVENESS_ERROR_SECONDS
            ):
                self._pop_liveness_errored_at = now
                logger.error(verdict.detail)
            return

        if self._pop_liveness_warned_at == 0.0:
            self._pop_liveness_warned_at = now
            logger.warning(verdict.detail)

    def _full_queue_frozen_line(self, frozen_seconds: float) -> str:
        """Compose the disclosure for a local queue that has been full and motionless for ``frozen_seconds``."""
        head = self._pending_head_job()
        head_model = str(head.model) if head is not None and head.model is not None else "unknown"
        blocker = self._head_block_reason()
        blocker_text = f" The scheduler names the block as: {blocker}." if blocker else ""
        return (
            f"Pop liveness: the local job queue has been full and not draining for {frozen_seconds:.0f}s "
            f"({len(self._job_tracker.jobs_pending_inference)} accepted job(s) waiting, head model "
            f"'{head_model}'), with nothing dispatched and nothing completed in that time. A full queue holds "
            f"pops back legitimately only while it moves, so the worker is serving nothing.{blocker_text}"
        )

    def _check_full_queue_liveness(self, now: float) -> None:
        """Escalate a local queue that is full and has stopped moving.

        The full-queue gate accounts for the absence of pop attempts, and treating it as the whole story
        leaves the worker's most complete stall indistinguishable from a worker at its configured depth doing
        its job. The two are separated by movement, not by the gate: work dispatched or completed since the
        hold began proves the depth is being managed, and its absence over a long span proves it is not.

        Disclosure only, on a repeat clock rather than per tick. The remedy for a held gate belongs to the
        recovery coordinator's pop-gate wedge, which acts on the same hold over a longer horizon.
        """
        if self._state.last_pop_gate != POP_LIVENESS_QUEUE_FULL_GATE:
            self._pop_liveness_frozen_baseline = None
            self._pop_liveness_frozen_errored_at = 0.0
            return

        held_since = self._state.last_pop_gate_since
        movement = (self._job_tracker.total_num_completed_jobs, self._job_tracker.total_num_inference_starts)
        baseline = self._pop_liveness_frozen_baseline
        if baseline is None or baseline[0] != held_since or movement != baseline[1:]:
            # Either a fresh hold, or the queue moved: re-anchor and let the span start over.
            self._pop_liveness_frozen_baseline = (held_since, *movement)
            self._pop_liveness_frozen_errored_at = 0.0
            self._pop_liveness_frozen_since = now
            return

        frozen_seconds = now - self._pop_liveness_frozen_since
        if frozen_seconds < POP_LIVENESS_FROZEN_QUEUE_SECONDS:
            return
        if (
            self._pop_liveness_frozen_errored_at != 0.0
            and (now - self._pop_liveness_frozen_errored_at) < POP_LIVENESS_FROZEN_QUEUE_SECONDS
        ):
            return
        self._pop_liveness_frozen_errored_at = now
        logger.error(self._full_queue_frozen_line(frozen_seconds))

    def _has_post_inference_image_work(self) -> bool:
        """Return whether accepted image work remains after the inference stage."""
        return bool(
            self._job_tracker.jobs_pending_safety_check
            or self._job_tracker.jobs_being_safety_checked
            or self._job_tracker.jobs_pending_post_processing
            or self._job_tracker.jobs_being_post_processed
            or self._job_tracker.jobs_pending_submit
        )

    _DISK_SAMPLE_INTERVAL_SECONDS = 30.0

    @staticmethod
    def _disk_paths_to_monitor() -> list[Path]:
        """Return the disk paths whose free space matters to the worker."""
        paths = [Path.cwd()]
        cache_home = os.getenv("AIWORKER_CACHE_HOME")
        if cache_home:
            paths.append(Path(cache_home))
        return paths

    @staticmethod
    def _resolve_lora_paths() -> tuple[Path, Path] | None:
        """Return ``(lora_reference_json, lora_volume_dir)`` for disk-floor checks, or ``None``.

        Resolved from ``horde_model_reference`` (torch-free), so the main process can read the
        persisted ad-hoc cache size and sample the cache volume without importing the inference stack.
        """
        try:
            from horde_model_reference import horde_model_reference_paths

            legacy_path = Path(horde_model_reference_paths.legacy_path)
        except Exception as resolve_error:  # noqa: BLE001 - the disk floor is best-effort
            logger.warning(f"Could not resolve LoRA reference path for disk-floor checks: {resolve_error}")
            return None
        return legacy_path / "lora.json", legacy_path

    def _sample_disk_space(self) -> None:
        """Sample disk free space at most every `_DISK_SAMPLE_INTERVAL_SECONDS`."""
        if time.time() - self._last_disk_sample_time < self._DISK_SAMPLE_INTERVAL_SECONDS:
            return
        self._last_disk_sample_time = time.time()
        self._disk_monitor.sample()
        self._evaluate_lora_disk_exhaustion()

    def _evaluate_lora_disk_exhaustion(self) -> None:
        """Update ``lora_disk_exhausted`` from free space vs. the floor and the evictable ad-hoc cache.

        LoRAs are disabled only when the volume is below its floor *and* evicting every ad-hoc LoRA
        still would not clear it, so a recoverable shortfall is left to the inference-side eviction
        (which runs per LoRA job) rather than latching the worker out of LoRA work. Transitions are
        logged prominently because, left unaddressed, this stops the worker serving any LoRA jobs.
        """
        floor_mb = self.bridge_data.min_lora_disk_free_gb * 1024
        if self._lora_paths is None or not self.bridge_data.allow_lora or floor_mb <= 0:
            self._state.lora_disk_exhausted = False
            return

        reference_path, volume_dir = self._lora_paths
        free_mb_value = free_mb(volume_dir)
        if free_mb_value is None:
            return  # Keep the prior verdict when the volume can't be sampled.

        evictable_mb = read_evictable_adhoc_mb(reference_path)
        exhausted = is_lora_disk_exhausted(
            free_mb_value=free_mb_value,
            floor_mb=floor_mb,
            evictable_adhoc_mb=evictable_mb,
        )
        if exhausted and not self._state.lora_disk_exhausted:
            logger.warning(
                f"LoRA cache volume is critically low ({free_mb_value / 1024:.1f} GB free, floor "
                f"{floor_mb / 1024:.1f} GB) and evicting all ad-hoc LoRAs ({evictable_mb / 1024:.1f} GB) "
                "cannot clear it. Suppressing LoRA support until disk space is freed.",
            )
        elif not exhausted and self._state.lora_disk_exhausted:
            logger.success("LoRA cache volume recovered above its free-space floor; resuming LoRA support.")
        self._state.lora_disk_exhausted = exhausted

    async def _submit_status_models_request(
        self,
        api_request: HordeStatusModelsAllRequest,
        expected_response_type: type[HordeStatusModelsAllResponse],
        /,
    ) -> HordeStatusModelsAllResponse | RequestErrorResponse:
        """Submit a status-models request on the live horde session for the demand poller.

        Structurally matches ``AIHordeAPIAsyncClientSession.submit_request`` so the poller depends on this
        bound method rather than reaching into the manager's session, resolving the session at call time (it
        exists once ``_main_loop`` has opened it before the poller task starts).
        """
        return await self.horde_client_session.submit_request(api_request, expected_response_type)

    async def _model_demand_poller_loop(self) -> None:
        """Drive the model-demand poller while the pool is enabled, keeping its snapshot fresh for the tick.

        Follows the live config on the 1s shutdown-poll cadence the other background loops use: the poller
        task starts when ``model_pool.enabled`` turns on (including a mid-session hot-reload enable) and stops
        when it turns off, so an operator never needs a restart for the ranker to gain its demand signal. Owns
        the stop event the poller watches and drains the poller task on the way out so cancellation shuts the
        loop down cleanly.
        """
        stop_event: asyncio.Event | None = None
        poller_task: asyncio.Task[None] | None = None

        async def _stop_poller() -> None:
            nonlocal stop_event, poller_task
            if poller_task is None or stop_event is None:
                return
            stop_event.set()
            with contextlib.suppress(CancelledError):
                await poller_task
            stop_event = None
            poller_task = None

        try:
            while not (self.is_time_for_shutdown() or self._state.shut_down):
                pool_enabled = self.bridge_data.model_pool.enabled
                if pool_enabled and poller_task is None:
                    stop_event = asyncio.Event()
                    poller_task = asyncio.create_task(self._model_demand_poller.run(stop_event))
                elif not pool_enabled and poller_task is not None:
                    await _stop_poller()
                await asyncio.sleep(1)
        finally:
            await _stop_poller()

    _MODEL_POOL_TICK_INTERVAL_SECONDS = 5.0
    """Minimum spacing between fixed-pool ticks. The engine's dynamics are minute-scaled, so a five-second
    cadence advances seats promptly without spending work on a demand signal that shifts far more slowly."""

    def _maybe_tick_model_pool(self) -> None:
        """Advance the fixed pool once against fresh demand, throttled, when it is enabled.

        A disabled pool is skipped entirely. When enabled, a config change since the last tick is reconciled
        into the engine before the tick, then a freshly-ranked candidate set (with rescue merged in when
        rescue is enabled) drives one :meth:`ModelPool.tick`; every returned seat transition is logged and
        ledgered. All times handed to the engine are monotonic.
        """
        pool_config = self.bridge_data.model_pool
        if not pool_config.enabled:
            return

        now = time.monotonic()
        if now - self._model_pool_tick_last_at < self._MODEL_POOL_TICK_INTERVAL_SECONDS:
            return
        self._model_pool_tick_last_at = now

        eligible_models = frozenset(self._fleet_image_models())
        self._warn_ineligible_pool_pins(pool_config, eligible_models)
        desired_params = build_pool_params(
            pool_config,
            self.max_inference_processes,
            eligible_models=eligible_models,
        )
        if desired_params != self._model_pool.params():
            for transition in self._model_pool.replace_params(desired_params, now):
                self._emit_pool_transition(transition)

        self._observe_pool_downloads(now)

        snapshot = self._model_demand_poller.latest()
        ranked_candidates = self._build_pool_ranked_candidates(snapshot, pool_config)
        demand_is_stale = snapshot is None or snapshot.is_stale(now)
        for transition in self._model_pool.tick(now, ranked=ranked_candidates, demand_is_stale=demand_is_stale):
            self._emit_pool_transition(transition)

    def _fleet_image_models(self) -> list[str]:
        """Read the current shared inventory, including overrides applied on reload."""
        return fleet_image_models(card.config for card in self._card_runtimes.values())

    def _warn_ineligible_pool_pins(
        self,
        pool_config: ModelPoolConfig,
        eligible_models: frozenset[str],
    ) -> None:
        """Warn once per changed set of pins that load/skip rules make impossible to advertise."""
        configured = frozenset(entry.name for entry in pool_config.pinned)
        ineligible = configured.difference(eligible_models)
        if ineligible == self._model_pool_ineligible_pins_warned:
            return
        if ineligible:
            logger.warning(
                "Ignoring model-pool pin(s) excluded by the resolved models_to_load/models_to_skip rules: "
                f"{sorted(ineligible)}. Add them to models_to_load and remove them from models_to_skip before "
                "they can hold a seat.",
            )
        elif self._model_pool_ineligible_pins_warned:
            logger.info("All configured model-pool pins are eligible again; they may compete for seats.")
        self._model_pool_ineligible_pins_warned = ineligible

    def _build_pool_ranked_candidates(
        self,
        snapshot: DemandSnapshot | None,
        pool_config: ModelPoolConfig,
    ) -> list[RankedCandidate] | None:
        """Rank the configured image models for the pool this tick, or None when there is no demand snapshot.

        Candidates are the configured image models minus the operator skip list and minus any model the pop
        gauntlet is currently holding back as locally unservable (repeated over-budget faults, or a conditional
        VRAM-ceiling hold), so the pool never seats a model the worker would refuse to advertise. Each card
        applies its own skips. On-disk membership comes from the availability report, cluster sizes from
        the shared-VAE grouping (computed once and cached), and expected speed from the performance-model
        adapter. When rescue is enabled the most-starved eligible candidate is merged in so a seat can be lent to
        it. A final download-budget pass drops off-disk candidates the operator's budget cannot afford, so a
        model that would need a download the pool is not allowed to fund never reaches the engine as seatable.
        """
        if snapshot is None:
            return None

        candidates = set(self._fleet_image_models())
        candidates -= models_held_for_offer(self.bridge_data, self._job_tracker, candidates, self._card_runtimes)
        on_disk = frozenset(self._model_availability.filter_present(candidates)) | (
            self.bridge_data.custom_model_ready_names & candidates
        )

        ranked_models = pool_ranker.rank_candidates(
            snapshot=snapshot,
            candidates=candidates,
            on_disk=on_disk,
            expected_value=self._model_pool_expected_value,
            cluster_sizes=self._pool_vae_cluster_sizes(),
            excluded=frozenset(),
        )
        ranked_candidates = [
            RankedCandidate(
                name=ranked.name,
                score=ranked.score,
                on_disk=ranked.on_disk,
                eta_seconds=ranked.eta_seconds,
                queued_per_worker=snapshot.queued_per_worker(ranked.name),
            )
            for ranked in ranked_models
        ]

        if pool_config.rescue_enabled:
            already_ranked = {candidate.name for candidate in ranked_candidates}
            rescue_pick = pool_ranker.select_rescue_candidate(
                snapshot=snapshot,
                candidates=candidates,
                on_disk=on_disk,
                excluded=frozenset(),
                eta_threshold_seconds=pool_config.rescue_eta_seconds,
            )
            if rescue_pick is not None and rescue_pick.name not in already_ranked:
                ranked_candidates.append(
                    RankedCandidate(
                        name=rescue_pick.name,
                        score=rescue_pick.score,
                        on_disk=rescue_pick.on_disk,
                        eta_seconds=rescue_pick.eta_seconds,
                        queued_per_worker=snapshot.queued_per_worker(rescue_pick.name),
                    ),
                )

        return self._apply_pool_download_budget(ranked_candidates, pool_config)

    def _apply_pool_download_budget(
        self,
        candidates: list[RankedCandidate],
        pool_config: ModelPoolConfig,
    ) -> list[RankedCandidate]:
        """Return the candidates the pool download budget can afford, dropping off-disk ones it cannot fund.

        On-disk candidates and models a seat is already downloading (already charged) always pass through. When
        the budget is zero every other off-disk candidate is dropped, so a zero-budget pool only ever seats
        models already present. When the budget is positive, off-disk candidates are admitted in the order the
        ranker offered them while their sizes plus the bytes already charged this session still fit the budget; a
        candidate whose reference record declares no size is dropped, since its cost cannot be honestly charged.
        """
        budget_bytes = int(pool_config.download_budget_gb * _BYTES_PER_GIGABYTE)
        already_pending = self._model_pool.pending_download_models()

        if budget_bytes <= 0:
            return [candidate for candidate in candidates if candidate.on_disk or candidate.name in already_pending]

        admitted: list[RankedCandidate] = []
        projected_bytes = self._model_pool_download_bytes_charged
        for candidate in candidates:
            if candidate.on_disk or candidate.name in already_pending:
                admitted.append(candidate)
                continue
            size_bytes = self._pool_model_size_bytes(candidate.name)
            if size_bytes is None or projected_bytes + size_bytes > budget_bytes:
                continue
            projected_bytes += size_bytes
            admitted.append(candidate)
        return admitted

    def _pool_model_size_bytes(self, model_name: str) -> int | None:
        """Return a model's declared total download size in bytes, or None when the reference cannot size it."""
        reference = self.stable_diffusion_reference
        if reference is None:
            return None
        record = reference.get(model_name)
        if record is None:
            return None
        return record.declared_total_size_bytes

    def _observe_pool_downloads(self, now: float) -> None:
        """Reconcile the pool against the download report, resolving the seats whose downloads landed or failed.

        Consults on-disk presence and the failed set only for the models a seat is actually pending on, so an
        unrelated config-driven download never pokes the engine. A pending model now present resolves as ready
        (presence wins over a stale failed entry); one in the failed set with no presence resolves as failed.
        """
        pending_models = self._model_pool.pending_download_models()
        if not pending_models:
            return
        present = self._model_availability.present
        failed = set(self._model_availability.failed)
        for model_name in pending_models:
            if present is not None and model_name in present:
                for transition in self._model_pool.on_download_ready(model_name, now):
                    self._emit_pool_transition(transition)
            elif model_name in failed:
                for transition in self._model_pool.on_download_failed(model_name, now):
                    self._emit_pool_transition(transition)

    def _pool_vae_cluster_sizes(self) -> dict[str, int]:
        """Return the shared-VAE cluster size per configured model, computing it once and caching the result.

        Derived from the reference records the manager already holds (record-declared component hashes only, no
        on-disk sidecar merge at this layer), so a model sharing a VAE with others ranks ahead of an isolated
        one. An empty mapping when no reference is loaded yet, which the ranker treats as every model
        unclustered.
        """
        if self._model_pool_cluster_sizes is not None:
            return self._model_pool_cluster_sizes
        if self.stable_diffusion_reference is None:
            return {}
        cluster_sizes, _hash_data_available = compute_vae_cluster_sizes(self.stable_diffusion_reference, None)
        self._model_pool_cluster_sizes = cluster_sizes
        return cluster_sizes

    def _emit_pool_transition(self, transition: SeatTransition) -> None:
        """Log and ledger one fixed-pool seat transition, edge-triggered by nature (transitions fire on change).

        A pending-download transition additionally commands the fetch and charges its size against the session's
        pool download budget, so a seat's chosen off-disk model is actually downloaded and the spend is counted
        at request time.
        """
        event_type = _POOL_TRANSITION_LEDGER_EVENTS[transition.kind]
        reason = transition.reason.value if transition.reason is not None else ""
        source = transition.source.value if transition.source is not None else None
        logger.info(
            f"Fixed model pool: {transition.kind.value} '{transition.model}'"
            + (f" (source {source})" if source is not None else "")
            + (f" ({reason})" if reason else ""),
        )
        if self._action_ledger is not None:
            self._action_ledger.record(
                event_type,
                reason=reason,
                detail={"model": transition.model, "source": source},
            )
        if transition.kind is TransitionKind.DOWNLOAD_PENDING:
            self._request_pool_download(transition.model)

    def _request_pool_download(self, model_name: str) -> None:
        """Charge a newly-pending pool model against the admission budget and command its background download.

        The charge is booked at request time (not on completion) and is never refunded on failure because the
        configured allowance counts admitted declared size rather than successful delivery. The charge is not
        measured disk occupancy or transferred bandwidth. A model whose reference declares no size is commanded
        but charges nothing this session.
        """
        size_bytes = self._pool_model_size_bytes(model_name)
        if size_bytes is not None:
            self._model_pool_download_bytes_charged += size_bytes
        self._download_coordinator.request_pool_model_download(model_name)

    def _build_performance_model(self) -> PerformanceModel:
        """Construct the performance model, seeding from the last benchmark report when one exists.

        Under test the model is purely in-memory: no app-state read, no benchmark import chain, and no
        perf file, so CI never touches the working directory or a prior benchmark. The model is unit
        tested directly. A missing or unreadable benchmark report yields an empty seed (the model then
        relies on self-calibration alone), never an error.
        """

        def resolve_baseline(model_name: str) -> str | None:
            baseline = self._model_metadata.get_baseline(model_name)
            return str(baseline) if baseline is not None else None

        if os.environ.get("AI_HORDE_TESTING"):
            return PerformanceModel(baseline_resolver=resolve_baseline)

        seed: dict[str, float] = {}
        last_benchmark = AppStateStore().load().last_benchmark
        if last_benchmark is not None:
            seed = load_seed_its_by_signature(last_benchmark.results_dir)
            if seed:
                logger.info(f"Seeded performance model with {len(seed)} tier baseline(s) from the last benchmark.")

        return PerformanceModel(
            seed_its_by_signature=seed,
            path=default_app_state_dir() / PERF_MODEL_FILENAME,
            baseline_resolver=resolve_baseline,
        )

    def _on_job_metrics(self, message: HordeJobMetricsMessage) -> None:
        """Fan a child's per-job metrics message out to the run metrics and the performance model."""
        process = self._process_map.get(message.process_id)
        self._run_metrics.on_job_metrics(message, device_index=process.device_index if process is not None else None)
        self._performance_model.on_job_metrics(message)

    def _on_job_finalized(self, tracked: TrackedJob, completed_job_info: HordeJobInfo) -> None:
        """Fan a finalized job out to the run metrics (stage latencies) and the performance model (calibration).

        Also releases the job's dispatch VRAM reservation explicitly, tightening the latency between completion
        and the reservation clearing; reconcile-by-omission is still the correctness guarantee. The recovery
        coordinator receives the outcome too, because the tracker deletes the job here and a recovery baseline
        job that submitted is progress.
        """
        self._run_metrics.on_job_finalized(tracked, completed_job_info)
        self._performance_model.on_job_finalized(tracked, completed_job_info)
        self._recovery_coordinator.on_job_finalized(tracked, completed_job_info)
        self._inference_scheduler.release_dispatch_reservation(tracked.sdk_api_job_info)
        # Finalization is the end of the line: a job that arrives here faulted has exhausted its retries
        # (or was never retryable), so its id is recorded for the canned sources to skip.
        if completed_job_info.state == GENERATION_STATE.faulted:
            self._canned_terminal_fault_ids.add(str(tracked.job_id))

    def _record_process_crash(self, process_info: HordeProcessInfo, reason: str) -> None:
        """Forward a process recovery event to the run-metrics aggregator."""
        self._run_metrics.record_process_crash(
            process_id=process_info.process_id,
            process_launch_identifier=process_info.process_launch_identifier,
            last_state=process_info.last_process_state.name,
            reason=reason,
        )

    def _stats_config_snapshot(self) -> dict[str, str | int | float | bool | None]:
        """Return a flat snapshot of the throughput-relevant resolved config for the session_start marker.

        A curated, one-level-deep view of the bridge_data fields that shape throughput and resource
        behaviour. It is the anchor a later analysis uses to attribute an observed change to the
        configuration it ran under; kept flat and scalar so any downstream reader consumes it directly.

        A harness or benchmark session also includes the workload identity
        (``scenario_id``/``scenario_revision``, from the environment), which is what lets records gathered
        on different machines be paired by workload rather than only by configuration. Those keys are
        absent for a production run, which has no scenario.
        """
        bridge = self.bridge_data
        image_models = self._fleet_image_models()
        return {
            **scenario_provenance_from_env(),
            "max_power": bridge.max_power,
            "max_threads": bridge.max_threads,
            "queue_size": bridge.queue_size,
            "high_performance_mode": bridge.high_performance_mode,
            "safety_on_gpu": bridge.safety_on_gpu,
            "unload_models_from_vram_often": bridge.unload_models_from_vram_often,
            "whole_card_exclusive_residency": bridge.whole_card_exclusive_residency,
            "gpu_sampling_lease_enabled": bridge.gpu_sampling_lease_enabled,
            "dedicated_post_processing": bridge.dedicated_post_processing,
            "post_processing_lane_enabled": bridge.post_processing_lane_enabled,
            "allow_post_processing": bridge.allow_post_processing,
            "enable_pipeline_disaggregation": bridge.enable_pipeline_disaggregation,
            "dreamer": bridge.dreamer,
            "alchemist": bridge.alchemist,
            "num_models": len(image_models) if image_models is not None else 0,
            "gpu_device_indices": str(bridge.gpu_device_indices) if bridge.gpu_device_indices is not None else None,
        }

    def get_run_metrics_snapshot(self) -> RunMetricsSnapshot:
        """Return the run-wide metrics snapshot (stage latencies, downloads, high-waters, crashes)."""
        phase, process_state_summary = self.describe_run_phase()
        return self._run_metrics.snapshot(
            num_process_recoveries=self._process_lifecycle._num_process_recoveries,
            num_job_slowdowns=self._job_submitter.num_job_slowdowns,
            job_slowdown_events=self._process_lifecycle._num_slowdown_events,
            paging_victim_replacements=self._process_lifecycle._paging_victim_replacements,
            time_spent_no_jobs_available=self._job_popper.time_spent_no_jobs_available,
            disk_min_free_bytes=self._disk_monitor.min_free_bytes,
            phase=phase,
            process_state_summary=process_state_summary,
            committed_vram_mb=self.latest_committed_vram_mb(),
            vram_attribution_drift_mb=self.latest_vram_attribution_drift_mb(),
            admission_denials=self.latest_admission_denials(),
            measured_unloads_issued=self.latest_measured_unloads_issued(),
            admission_headroom_mb=self.latest_admission_headroom_mb(),
            admission_foreign_pressure_defers=self._vram_arbiter.admission_foreign_pressure_defers,
            starvation_diagnostics=self._vram_arbiter.starvation_diagnostics,
            device_free_mb=self._latest_device_free_mb_for_metrics(),
            governor_pressure_events=self._device_free_governor.total_pressure_events(),
            governor_saturation_events=self._device_free_governor.total_saturation_events(),
            ladder_rungs_issued=self._reclaim_ladder.rungs_issued,
            ladder_verified_frees_mb=self._reclaim_ladder.verified_frees_mb,
            ladder_verification_shortfalls=self._reclaim_ladder.verification_shortfalls,
            safety_rungs_refused=self._reclaim_ladder.safety_rungs_refused,
            retention_grants_issued=self._inference_scheduler.retention.grants_issued,
            retention_grant_denials={
                reason.value: count for reason, count in self._inference_scheduler.retention.grant_denials.items()
            },
            retention_reuses=self._inference_scheduler.retention.reuses,
            retention_evicted_unused=self._inference_scheduler.retention.evicted_unused,
            retention_revokes=self._inference_scheduler.retention.revokes,
            per_step_floor_triggers=self._per_step_floor_triggers,
            dispatch_reconciliation_holds=self._inference_scheduler.dispatch_holds.holds,
            dispatch_reconciliation_conflicts=self._inference_scheduler.dispatch_holds.conflicts,
            dispatch_reconciliation_hold_seconds=self._inference_scheduler.dispatch_holds.hold_seconds,
            dispatch_reconciliation_released_by_reclaim=self._inference_scheduler.dispatch_holds.released_by_reclaim,
            dispatch_reconciliation_released_by_natural_free=(
                self._inference_scheduler.dispatch_holds.released_by_natural_free
            ),
            dispatch_reconciliation_released_by_reroute=self._inference_scheduler.dispatch_holds.released_by_reroute,
            safety_placement_demotions=self._inference_scheduler.safety_placement.demotions,
            safety_placement_promotions=self._inference_scheduler.safety_placement.promotions,
            safety_placement_card=self._inference_scheduler.latest_safety_placement_card(),
        )

    def describe_run_phase(self) -> tuple[str, str]:
        """Describe what the worker is doing right now as ``(phase, per-process summary)``.

        Gives benchmark live progress a human-readable sense of motion through the long, otherwise
        silent cold start (process spawn, hordelib/GPU init, model load, first job), so a slow level
        reads as "still working" rather than "hung". Cheap and side-effect-free; safe to call often.
        """
        inference = [p for p in self._process_map.values() if p.process_type == HordeProcessType.INFERENCE]
        safety = [p for p in self._process_map.values() if p.process_type == HordeProcessType.SAFETY]

        # Lead each slot with its temperature so a primed slot reads as primed, not idle: a resident model a
        # queued job will use (next) is distinct from a resident model nothing needs yet (warm) and from an
        # empty slot (cold), though all three report WAITING_FOR_JOB. The raw state is kept after the colon so
        # existing log greps on state names still match.
        pending_models = frozenset(
            job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None
        )

        def _slot(prefix: str, process_info: HordeProcessInfo) -> str:
            temperature = classify_process_temperature(
                state=process_info.last_process_state.name,
                loaded_model=process_info.loaded_horde_model_name,
                pending_models=pending_models,
            )
            return f"{prefix}#{process_info.process_id}={temperature.value}:{process_info.last_process_state.name}"

        summary_parts = [_slot("inf", p) for p in inference]
        summary_parts += [_slot("safety", p) for p in safety]
        process_summary = " ".join(summary_parts)

        if self._state.shutting_down:
            return "draining in-flight work", process_summary

        jobs_in_progress = len(self._job_tracker.jobs_in_progress)
        if jobs_in_progress > 0:
            return f"running inference ({jobs_in_progress} in progress)", process_summary
        if self._job_tracker.total_num_completed_jobs > 0:
            return "waiting for next job", process_summary
        if any(p.can_accept_job() for p in inference):
            return "ready; waiting for first job", process_summary
        if any(p.last_process_state == HordeProcessState.PROCESS_STARTING for p in inference):
            return "initializing inference process (loading GPU/model stack; first start is slow)", process_summary
        if self._enable_background_downloads and not self._download_coordinator.inference_processes_started:
            return "waiting for model download / disk scan", process_summary
        return "starting worker processes", process_summary

    _DUTY_CYCLE_SNAPSHOT_WINDOW_SECONDS = 60.0
    """Rolling window for the duty-cycle figure published to the TUI/insights (recent, lightly smoothed)."""

    _DUTY_CYCLE_REPORT_INTERVAL_SECONDS = 180.0
    """How often the duty-cycle health line is logged, and the window each report covers, so the NVML
    mean, the per-job attribution, and the no-jobs share all describe the same elapsed period."""

    _DUTY_CYCLE_TARGET_PERCENT = 90.0
    """The duty cycle the worker drives toward on a reference machine; below it leaves uptime on the table."""

    _DUTY_CYCLE_WARN_PERCENT = 75.0
    """At or above this (but below target) the shortfall is noted at INFO; below it escalates to WARNING."""

    def _maybe_log_duty_cycle(self) -> None:
        """Periodically log GPU duty cycle and, when it is low, where the wall-clock went.

        The number is the same one the TUI shows; the value added here is the *attribution* on the same
        line (per-job queue/safety/submit/model-load gaps plus a demand-vs-efficiency split), so an
        operator grepping ``GPU duty cycle`` across many workers' logs can see *why* uptime dropped with
        no tracing backend. Throttled, and quiet (DEBUG) when the worker is healthy; a worker the horde
        simply left idle is reported as demand-limited, never as a worker fault.
        """
        now = time.time()

        # Seed the baseline on the first call so the first real report measures a known interval.
        if self._last_duty_cycle_log_time == 0.0:
            self._last_duty_cycle_log_time = now
            self._last_no_jobs_seconds_at_duty_log = self._job_popper.time_spent_no_jobs_available
            return

        window_seconds = now - self._last_duty_cycle_log_time
        if window_seconds < self._DUTY_CYCLE_REPORT_INTERVAL_SECONDS:
            return

        metrics = self.get_run_metrics_snapshot()

        # Cache the first-ever inference start (monotonically the minimum across all retained jobs) so the
        # duty cycle measures only from when the GPU started doing job work, never the cold-boot warm-up.
        if self._first_inference_started_at is None:
            inference_starts = [
                started
                for job in metrics.jobs
                if (started := job.stage_timestamps.get("INFERENCE_IN_PROGRESS")) is not None
            ]
            if inference_starts:
                self._first_inference_started_at = min(inference_starts)

        nvml_mean_per_card = self._gpu_sampler.mean_percent_per_card(
            window_seconds=window_seconds,
            not_before=self._first_inference_started_at,
        )
        nvml_busy_per_card = self._gpu_sampler.busy_fraction_per_card(
            window_seconds=window_seconds,
            not_before=self._first_inference_started_at,
        )
        nvml_mean = mean_across_cards(nvml_mean_per_card.values())
        nvml_busy = mean_across_cards(nvml_busy_per_card.values())

        window_start = self._last_duty_cycle_log_time
        jobs_in_window = [
            job for job in metrics.jobs if (job.stage_timestamps.get("FINALIZED") or 0.0) >= window_start
        ]

        no_jobs_total = self._job_popper.time_spent_no_jobs_available
        no_jobs_in_window = max(0.0, no_jobs_total - self._last_no_jobs_seconds_at_duty_log)

        churn_counts: dict[str, int] = {
            kind: sum(1 for stamp in times if stamp >= window_start)
            for kind, times in metrics.churn_event_times.items()
        }

        # Advance the window before logging so a quiet report never widens the next one's denominator.
        self._last_duty_cycle_log_time = now
        self._last_no_jobs_seconds_at_duty_log = no_jobs_total

        summary = summarize_duty_cycle(
            jobs_in_window,
            window_seconds=window_seconds,
            time_spent_no_jobs_available=no_jobs_in_window,
            nvml_mean_percent=nvml_mean,
            nvml_busy_fraction=nvml_busy,
            churn_counts=churn_counts,
        )
        self._log_duty_cycle_summary(summary, metrics.process_state_summary, nvml_mean_per_card)

    def _log_duty_cycle_summary(
        self,
        summary: DutyCycleSummary,
        process_state_summary: str,
        duty_per_card: dict[int, float] | None = None,
    ) -> None:
        """Emit one structured ``GPU duty cycle`` line for ``summary`` at a severity matched to the cause.

        ``duty_per_card`` adds a per-card breakdown beside the worker-wide headline when more than one card
        was measured; the headline itself is a reduction over those cards and would otherwise hide a busy
        card sitting beside an idle one. A single-card worker's line carries no breakdown.
        """
        duty = summary.effective_duty_percent()
        if duty is None:
            return  # Nothing measured this window (no GPU telemetry and no completed jobs to attribute).

        # A worker the horde left without work is not inefficient; never alarm for demand-limited idle.
        demand_limited = summary.completed_jobs == 0 and summary.is_demand_limited()

        busy_str = f"{summary.nvml_busy_fraction:.0%}" if summary.nvml_busy_fraction is not None else "n/a"
        per_card = ""
        if duty_per_card is not None and len(duty_per_card) > 1:
            breakdown = ", ".join(f"card {index}: {value:.0f}%" for index, value in sorted(duty_per_card.items()))
            per_card = f" ({breakdown})"
        head = (
            f"GPU duty cycle {duty:.0f}%{per_card} over last {summary.window_seconds:.0f}s "
            f"(target {self._DUTY_CYCLE_TARGET_PERCENT:.0f}%, source={summary.headline_source()}, busy={busy_str})"
        )

        explanation_parts: list[str] = []
        if summary.no_jobs_available_fraction:
            explanation_parts.append(
                f"{summary.no_jobs_available_fraction:.0%} of the window had no jobs available "
                "(horde demand, not the worker)",
            )
        gaps = summary.format_gap_summary()
        if gaps:
            explanation_parts.append(f"biggest worker-side gaps: {gaps}")
        churn = summary.format_churn_summary()
        if churn:
            explanation_parts.append(f"reload churn: {churn}")
        slot_attribution = self._format_slot_duty_window()
        if slot_attribution:
            explanation_parts.append(slot_attribution)
        tail_overlap = self._format_tail_overlap_tally()
        if tail_overlap:
            explanation_parts.append(tail_overlap)
        staging_defers = format_staging_defer_tally(self._inference_scheduler.head_admission.staging_defers)
        if staging_defers:
            explanation_parts.append(staging_defers)
        # Reported beside the churn figures because it is the same quantity from the other side: each reorder is
        # a job served on weights that were already on the card, where the queue's own order would have evicted
        # them. One per job seated, so it reads against the window's completions.
        affinity_reorders = self._inference_scheduler.retention.affinity_reorders
        if affinity_reorders:
            explanation_parts.append(f"retained-copy reorders: {affinity_reorders}")
        retention_tally = self._format_retention_tally()
        if retention_tally:
            explanation_parts.append(retention_tally)
        explanation = "; ".join(explanation_parts) if explanation_parts else "no per-job attribution yet"

        context = (
            f"jobs: {summary.completed_jobs} done | {len(self._job_tracker.jobs_pending_inference)} pending | "
            f"{len(self._job_tracker.jobs_in_progress)} in-flight; processes: {process_state_summary or 'n/a'}"
        )
        message = f"{head}. {explanation}. {context}"

        if demand_limited:
            logger.info(message)
        elif duty >= self._DUTY_CYCLE_TARGET_PERCENT:
            logger.debug(message)
        elif duty >= self._DUTY_CYCLE_WARN_PERCENT:
            logger.info(message)
        else:
            logger.warning(message)

    def _format_retention_tally(self) -> str | None:
        """The session's VRAM retention outcome for the duty-cycle line, or None before any grant was decided.

        Session-cumulative like the reorder figure beside it, and stated as what the grants were worth rather
        than how many were issued: a count of holds says nothing without the reuses that justify them and the
        unused evictions that are their cost. The leading denial reason is carried too, because on a worker
        granting little that is the whole explanation, and it distinguishes traffic retention cannot help from
        a card that will not carry what it could.
        """
        scheduler = self._inference_scheduler
        denials = scheduler.retention.grant_denials
        issued = scheduler.retention.grants_issued
        if not issued and not denials:
            return None
        parts = [
            f"{issued} granted",
            f"{scheduler.retention.reuses} reused",
            f"{scheduler.retention.evicted_unused} unused",
        ]
        if scheduler.retention.revokes:
            parts.append(f"{scheduler.retention.revokes} revoked under pressure")
        if denials:
            reason, count = max(denials.items(), key=lambda item: item[1])
            parts.append(f"{sum(denials.values())} denied (mostly {reason.value}: {count})")
        return "retention: " + ", ".join(parts)

    def _format_slot_duty_window(self) -> str | None:
        """The slot-duty attribution for the window since the previous duty-cycle log line, or None.

        Differences the scheduler's cumulative slot-second totals against the anchor taken at the last
        emit, so each duty line includes its own window's capacity-normalized active/idle/gated breakdown
        beside the device-utilization figure. Advances the anchor, so call at most once per emit.
        """
        totals, capacity, _hold = self._inference_scheduler.slot_duty_snapshot()
        previous = self._last_slot_duty_totals_at_duty_log
        self._last_slot_duty_totals_at_duty_log = totals
        window = {k: v - previous.get(k, 0.0) for k, v in totals.items() if v - previous.get(k, 0.0) > 0.0}
        return SlotDutyAccumulator.format_window(window, capacity=capacity)

    def _format_tail_overlap_tally(self) -> str | None:
        """The clearance handoff's session tally for the duty-cycle line, or None when it never applied.

        Session-cumulative rather than windowed: the handoff fires rarely by construction, so a per-window
        count would read as zero on most lines while the denial shares are what identify the clause holding
        it shut. Summed across cards, since the tally names clauses rather than devices. The stage grants and
        refusals of two-phase clearance share the line.
        """
        if not self._clearance_controllers:
            return None
        granted = 0
        denials: collections.Counter[TailOverlapDenialReason] = collections.Counter()
        stage_grants_issued = 0
        stage_refusals = 0
        for controller in self._clearance_controllers.values():
            granted += controller.tail_overlap_grant_count
            denials.update(controller.tail_overlap_denial_counts)
            stage_grants_issued += controller.stage_grants_issued
            stage_refusals += controller.stage_refusals
        return format_tail_overlap_tally(
            granted,
            denials,
            stage_grants_issued=stage_grants_issued,
            stage_refusals=stage_refusals,
        )

    def _build_stage_age_line(self) -> str | None:
        """A one-line per-stage census with the oldest age in each stage, or None when nothing is tracked.

        Ordered along the pipeline so a backlog that is *aging* (not just deep), e.g. jobs sitting in
        SAFETY_CHECKING while inference keeps finishing, is obvious. Emitted only inside the already-rate-
        limited status dump, so it adds no new log frequency.
        """
        summary = self._job_tracker.stage_age_summary()
        if not summary:
            return None
        order = (
            JobStage.PENDING_INFERENCE,
            JobStage.INFERENCE_IN_PROGRESS,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.SAFETY_CHECKING,
            JobStage.PENDING_SUBMIT,
        )
        parts = [
            f"{stage.name.lower()}={summary[stage][0]} (oldest {summary[stage][1]:.0f}s)"
            for stage in order
            if stage in summary
        ]
        return "Pipeline stages: " + " | ".join(parts) if parts else None

    def print_status_method(self) -> None:
        """Print the status of the worker if it's time to do so."""
        reporter = StatusReporter(
            last_status_message_time=self._last_status_message_time,
            status_message_frequency=self._status_message_frequency,
        )

        if not reporter.should_print_status(self._state.last_pop_maintenance_mode):
            return

        # Gather active models
        active_models = {
            process.loaded_horde_model_name
            for process in self._process_map.values()
            if process.loaded_horde_model_name is not None
        }

        # Print status and get updated frequency
        updated_frequency = reporter.print_status(
            bridge_data=self.bridge_data,
            process_info_strings=self._process_map.get_process_info_strings(),
            api_messages_received=self._job_popper.api_messages_received,
            jobs_pending_inference=self._job_tracker.jobs_pending_inference,
            active_models=active_models,
            pending_megapixelsteps=self._job_tracker.get_pending_megapixelsteps(),
            num_jobs_total=self.num_jobs_total,
            total_num_completed_jobs=self._job_tracker.total_num_completed_jobs,
            num_jobs_faulted=self._job_tracker.num_jobs_faulted,
            num_job_slowdowns=self._job_submitter.num_job_slowdowns,
            num_process_recoveries=self._process_lifecycle._num_process_recoveries,
            num_lane_start_failures=self._process_lifecycle._num_lane_start_failures,
            time_spent_no_jobs_available=self._job_popper.time_spent_no_jobs_available,
            user_info=self.user_info,
            max_concurrent_inference_processes=self.max_concurrent_inference_processes,
            device_map=self._device_map,
            too_many_consecutive_failed_jobs=self._state.too_many_consecutive_failed_jobs,
            too_many_consecutive_failed_jobs_time=self._state.too_many_consecutive_failed_jobs_time,
            too_many_consecutive_failed_jobs_wait_time=self._state.too_many_consecutive_failed_jobs_wait_time,
            session_start_time=self.session_start_time,
            shutting_down=self._state.shutting_down,
            jobs_pending_safety_check=len(self._job_tracker.jobs_pending_safety_check),
            jobs_being_safety_checked=len(self._job_tracker.jobs_being_safety_checked),
            jobs_in_progress=len(self._job_tracker.jobs_in_progress),
            total_ram_gigabytes=self.total_ram_gigabytes,
            system_memory=self._sample_system_memory(),
            download_status=self._model_availability.status,
            download_plan=self._download_coordinator.get_download_plan_summary(),
            stage_age_line=self._build_stage_age_line(),
            aux_hold_line=self._aux_prefetch_coordinator.hold_summary(),
            model_pool_status=self._model_pool_status(),
            post_processing_offered=self._state.post_processing_offered,
            post_processing_offer_withheld_reason=self._state.post_processing_offer_withheld_reason,
        )

        self._last_status_message_time = reporter.last_status_message_time
        self._status_message_frequency = updated_frequency

    _supervisor_publish_min_interval = 0.0
    """A hard floor between snapshots regardless of change (0 = publish every tick when state changed)."""
    _supervisor_publish_floor_interval = 1.0
    """Maximum seconds between snapshots when nothing changes; a heartbeat so the TUI knows we're alive."""

    def _handle_supervisor_commands(self) -> None:
        """Drain and apply any control commands from a supervising frontend (no-op if unsupervised)."""
        if self._supervisor is None:
            return
        for command in self._supervisor.drain_commands():
            try:
                self._apply_supervisor_command(command)
            except Exception as e:
                logger.warning(f"Failed to apply supervisor command {command.command.name}: {e}")
        if self._supervisor.closed:
            self._drop_closed_supervisor()

    def _apply_supervisor_command(self, command: SupervisorControlMessage) -> None:
        """Dispatch one supervisor command onto the worker's existing control mechanisms."""
        match command.command:
            case SupervisorCommand.PAUSE | SupervisorCommand.DRAIN:
                # Compared before the assignment: a frontend may send PAUSE over an already-paused worker,
                # and the ring records the operator's pause beginning rather than each command.
                if not self._state.supervisor_paused:
                    self._run_metrics.record_event(
                        WorkerEventKind.MAINTENANCE_ON,
                        detail="the operator paused this worker",
                    )
                self._state.supervisor_paused = True
                logger.info("Supervisor requested pause: no new jobs will be popped (in-flight jobs finish).")
            case SupervisorCommand.RESUME:
                if self._state.supervisor_paused:
                    self._run_metrics.record_event(
                        WorkerEventKind.MAINTENANCE_OFF,
                        detail="scheduled pause ended"
                        if command.scheduled_resume
                        else "the operator resumed this worker",
                    )
                self._state.supervisor_paused = False
                logger.info("Supervisor requested resume: job popping re-enabled.")
                # An operator resume may also lift any horde-side maintenance the worker is in, but only
                # when the operator opted into that via remove_maintenance_on_init; otherwise a local
                # resume must never silently clear server-side maintenance (use the explicit toggle).
                if self.bridge_data.remove_maintenance_on_init and not command.scheduled_resume:
                    self._note_deliberate_server_maintenance(False, None)
                    threading.Thread(
                        target=self._set_server_maintenance_safe,
                        args=(False,),
                        name="resume-clear-maintenance",
                        daemon=True,
                    ).start()
            case SupervisorCommand.RESTART_PROCESS:
                if command.process_id is None:
                    logger.warning("RESTART_PROCESS supervisor command missing process_id; ignoring.")
                    return
                if command.process_id == DOWNLOAD_PROCESS_ID:
                    # The download process lives outside the process map (it serves no jobs), so it is not an
                    # inference slot; route its restart to the dedicated lifecycle path. This is the operator
                    # path to revive a dead or stuck downloader.
                    logger.warning("Supervisor requested restart of the background download process.")
                    self._process_lifecycle.restart_download_process()
                    return
                process_info = self._process_map.get(command.process_id)
                if process_info is None:
                    logger.warning(f"RESTART_PROCESS: no process with id {command.process_id}.")
                    return
                if process_info.process_type == HordeProcessType.INFERENCE:
                    logger.warning(f"Supervisor requested restart of inference process {command.process_id}.")
                    self._process_lifecycle._replace_inference_process(
                        process_info,
                        allow_while_recovery_parked=True,
                    )
                    return
                # A service lane (COMPONENT/VAE_LANE/POST_PROCESS/UTILITIES) accrues host commit charge (its
                # CUDA context and allocator arenas) that an in-process model unload cannot return; a process
                # recycle is the only reset. Route it through the lane's normal respawn machine.
                lane_state = "idle" if process_info.can_accept_job() else "mid-stage"
                if self._process_lifecycle.recycle_lane_process(process_info):
                    logger.warning(
                        f"Supervisor requested recycle of {process_info.process_type.name} lane "
                        f"{command.process_id} ({lane_state}); routing through its respawn machine to reset its "
                        "host commit charge. Any in-flight stage is re-dispatched from held state.",
                    )
                    return
                logger.warning(
                    f"RESTART_PROCESS: process {command.process_id} ({process_info.process_type.name}) is not "
                    "restartable via this command (the safety and download processes are excluded).",
                )
            case SupervisorCommand.RELOAD_CONFIG:
                logger.info("Supervisor requested config reload from disk.")
                # Off the control loop: the resolve is network-bound and must not stall the worker.
                self._bridge_data_reloader.schedule_config_reload()
            case SupervisorCommand.SET_CONCURRENCY:
                self._apply_set_concurrency(command.target_threads, command.target_processes)
            case SupervisorCommand.RESIZE_CAPACITY:
                self._apply_resize_capacity(command)
            case SupervisorCommand.PAUSE_DOWNLOADS:
                logger.info("Supervisor requested download pause.")
                self._process_lifecycle.set_download_controls(paused=True)
            case SupervisorCommand.RESUME_DOWNLOADS:
                logger.info("Supervisor requested download resume.")
                self._process_lifecycle.set_download_controls(paused=False)
            case SupervisorCommand.SET_DOWNLOAD_RATE_LIMIT:
                rate = command.download_rate_limit_kbps or 0
                limit_label = "unlimited" if rate == 0 else f"{rate} KB/s"
                logger.info(f"Supervisor set download rate limit to {limit_label}.")
                self._process_lifecycle.set_download_controls(rate_limit_kbps=rate)
            case SupervisorCommand.SET_DOWNLOAD_PRIORITY_POLICY:
                policy = command.download_priority_policy
                if policy is None:
                    logger.warning("SET_DOWNLOAD_PRIORITY_POLICY: no policy given; leaving the queue order alone.")
                    return
                logger.info(f"Supervisor set download queue order to '{policy.value}'.")
                self._process_lifecycle.set_download_controls(priority_policy=policy)
            case SupervisorCommand.DOWNLOADS_ONLY_HOLD:
                self._download_coordinator.enter_downloads_only_hold()
            case SupervisorCommand.GO_LIVE:
                self._download_coordinator.leave_downloads_only_hold()
            case SupervisorCommand.DOWNLOAD_MODELS:
                self._download_coordinator.download_models_on_demand(
                    command.download_model_names, include_aux=command.download_include_aux
                )
            case SupervisorCommand.SET_SERVER_MAINTENANCE:
                enabled = bool(command.server_maintenance_enabled)
                workloads = command.server_maintenance_workloads
                addressed = "every enabled role" if workloads is None else ", ".join(w.value for w in workloads)
                logger.warning(
                    f"Supervisor requested server-side maintenance {'ON' if enabled else 'OFF'} for {addressed} "
                    "(horde API).",
                )
                # A deliberate request, from the dashboard key or the attach supervisor's frozen-parent
                # guard: while it stands the worker's own maintenance recovery leaves the flag alone.
                self._note_deliberate_server_maintenance(enabled, workloads)
                # The horde API call is blocking; run it off the control loop so a slow or unreachable
                # horde can never stall the worker's tick.
                threading.Thread(
                    target=self._set_server_maintenance_safe,
                    args=(enabled, workloads),
                    name="set-server-maintenance",
                    daemon=True,
                ).start()
            case SupervisorCommand.SHUTDOWN:
                logger.warning("Supervisor requested shutdown.")
                # Graceful first: drain in-flight work via the normal shutdown path; the
                # (drain-aware, idempotent) timed-shutdown is only the force-kill backstop.
                self._shutdown()
                self._start_timed_shutdown()
            case SupervisorCommand.SET_STATS_EXPORT:
                enabled = bool(command.stats_export_enabled)
                import horde_worker_regen

                self._run_metrics.set_stats_export(enabled, worker_version=horde_worker_regen.__version__)
                if enabled:
                    self._run_metrics.record_session_start(config=self._stats_config_snapshot())
                logger.info(f"Supervisor {'enabled' if enabled else 'disabled'} stats JSONL export.")

    def _apply_set_concurrency(self, target_threads: int | None, target_processes: int | None) -> None:
        """Adjust the live concurrent-inference cap and/or running inference-process count.

        Both knobs are independent: ``target_threads`` changes how many inferences may run at once
        (clamped to the provisioned ceiling), while ``target_processes`` changes how many inference
        processes are staged. The benchmark drives both per level; an operator can use either as a
        memory/VRAM-pressure lever.
        """
        if target_threads is not None:
            applied = self._runtime_config.set_effective_max_threads(target_threads)
            logger.info(f"Supervisor set concurrent-inference cap to {applied} (requested {target_threads}).")
        if target_processes is not None:
            result = self._process_lifecycle.scale_inference_processes(target_processes)
            self._download_coordinator.inference_processes_started = True
            logger.info(f"Supervisor scaled inference processes to {result} (requested {target_processes}).")

    def _apply_resize_capacity(self, command: SupervisorControlMessage) -> None:
        """Resize shared card capacity only at a paused, fully drained boundary."""
        device_index = command.device_index
        threads = command.target_threads
        if device_index is None or threads is None:
            logger.warning("Capacity resize requires a card and a positive thread count.")
            return
        reason = self._resize_capacity_refusal(device_index, threads)
        retryable = (
            reason is not None
            and device_index in self._card_runtimes
            and threads > 0
            and (
                self._state.supervisor_paused
                and isinstance(self._card_runtimes[device_index].inference_semaphore, ResizableInferenceGate)
            )
        )
        if reason is None:
            card = self._card_runtimes[device_index]
            concurrency = resolve_card_concurrency(
                max_threads=threads,
                queue_size=card.config.queue_size,
                num_models_to_load=len(card.config.image_models_to_load),
                gpu_sampling_lease_enabled=card.config.gpu_sampling_lease_enabled,
                gpu_sampling_lease_slots=card.config.gpu_sampling_lease_slots,
                gpu_sampling_lease_tail_overlap=card.config.gpu_sampling_lease_tail_overlap is True,
                max_threads_ceiling=threads,
            )
            targets = {index: item.target_process_count for index, item in self._card_runtimes.items()}
            targets[device_index] = concurrency.target_process_count
            targets = cap_card_processes_to_vram_fit(
                per_card_target_processes=targets,
                total_vram_mb_by_card={index: item.total_vram_mb for index, item in self._card_runtimes.items()},
                idle_context_overhead_mb=_EstimatedContextFootprint.IDLE_CONTEXT_VRAM_MB,
                working_set_footprint_mb=_EstimatedContextFootprint.SDXL_CONTEXT_VRAM_MB,
            )
            targets = cap_card_process_counts(
                per_card_target_processes=targets,
                total_ram_bytes=self.total_ram_bytes,
                target_ram_overhead_bytes=self.target_ram_overhead_bytes,
            )
            if targets[device_index] < threads or any(
                count < self._card_runtimes[index].target_process_count
                for index, count in targets.items()
                if index != device_index
            ):
                reason = "normal host RAM or VRAM process sizing withholds the requested capacity"
            else:
                gate = card.inference_semaphore
                assert isinstance(gate, ResizableInferenceGate)
                controller = self._clearance_controllers.get(device_index)
                try:
                    if controller is not None:
                        controller.resize_slots(concurrency.gpu_sampling_lease_slots)
                    gate.resize(concurrency.inference_semaphore_size)
                except (ValueError, RuntimeError) as error:
                    reason = str(error)
                else:
                    self._card_runtimes[device_index] = dataclasses.replace(
                        card,
                        max_concurrent_inference=threads,
                        config=card.config.model_copy(update={"max_threads": threads}),
                    )
                    ceiling = max(item.max_concurrent_inference for item in self._card_runtimes.values())
                    self._runtime_config.resize_ceiling(ceiling)
                    self._runtime_config.set_effective_max_threads(ceiling)
                    self._max_concurrent_inference_processes = ceiling
                    self._process_lifecycle.resize_card_target(device_index, targets[device_index])
        self._capacity_change = CapacityChangeResult(
            request_id=command.request_id,
            device_index=device_index,
            requested_threads=threads,
            accepted=reason is None,
            reason=reason or "capacity updated; child starts remain subject to normal resource admission",
            retryable=reason is not None and retryable,
        )
        logger.info(f"Card capacity request: {self._capacity_change.model_dump()}")

    def _resize_capacity_refusal(self, device_index: int, threads: int) -> str | None:
        """Return why a capacity change would cross a live-work or fixed-gate boundary."""
        if threads < 1 or device_index not in self._card_runtimes:
            return "unknown card or nonpositive capacity"
        if not self._state.supervisor_paused:
            return "pause intake before resizing capacity"
        if self._state.capacity_pops_in_flight:
            return "an image or alchemy pop is still in flight"
        if self._job_tracker.num_jobs_total or self._alchemy_coordinator.num_in_flight:
            return "accepted image or alchemy work has not finalized"
        if any(
            item.process_type == HordeProcessType.INFERENCE and not item.can_accept_job()
            for item in self._process_map.values()
        ):
            return "an inference child is busy or booting"
        gate = self._card_runtimes[device_index].inference_semaphore
        if not isinstance(gate, ResizableInferenceGate):
            return "the supplied inference gate has fixed capacity"
        if gate.get_value() != gate.capacity:
            return "an inference permit is still held"
        controller = self._clearance_controllers.get(device_index)
        if controller is not None and controller.has_outstanding_grants:
            return "a child still holds a stage or sample grant"
        return None

    def install_benchmark_scenario(
        self,
        *,
        jobs: list[ImageGenerateJobPopResponse] | None,
        alchemy_forms: list[AlchemyFormSpec] | None = None,
        text_jobs: list[TextGenerateJobPopResponse] | None = None,
        forget_terminal_faults: bool = True,
    ) -> None:
        """Swap in a fresh canned scenario and reset per-level metrics (warm benchmark worker).

        The worker keeps running between levels; this replaces the job/alchemy sources it pops from
        and clears the aggregated run metrics so the next level's numbers start clean. Completion is
        tracked by the caller against the per-level run metrics, with job-tracker count deltas as the
        fallback (the tracker itself is not reset).

        ``forget_terminal_faults`` clears the terminal-fault ledger the installed source consults, which
        is what a genuinely new scenario wants: the incoming jobs have their own generation ids and no
        history. A caller re-installing the *same* job objects (a pre-warm pass followed by the measured
        pass) clears it so the measured pass scores those jobs itself rather than inheriting the pre-warm
        pass's refusals.
        """
        if forget_terminal_faults:
            self._canned_terminal_fault_ids.clear()
        # Always install concrete (possibly empty) sources: a None job source under skip_api would
        # make the popper fall back to the default cycling scenario, polluting the level.
        self._job_popper.set_canned_job_source(
            CannedJobSource(jobs or [], terminal_fault_ledger=self._canned_terminal_fault_ids),
        )
        self._alchemy_coordinator.set_canned_alchemy_source(CannedAlchemySource(alchemy_forms or []))
        self._text_coordinator.set_canned_text_source(CannedTextSource(text_jobs or []))
        self._run_metrics.reset()
        # The recovery counter is cumulative for the worker's lifetime; the warm benchmark reuses one
        # worker across levels, so it must be zeroed here too or each level after the first recovery
        # would inherit a non-zero count and be failed for a recovery it never had.
        self._process_lifecycle.reset_recovery_counter()

    def abandon_benchmark_alchemy_forms(self) -> int:
        """Drop the canned alchemy forms a finished warm level left behind and return how many were dropped."""
        return self._alchemy_coordinator.abandon_canned_forms()

    def request_benchmark_memory_cleanup(self) -> dict[int, float]:
        """Ask idle alchemy service lanes to discard transient RAM before the next warm probe.

        Returns each targeted process id mapped to its last parent-receive timestamp as of the request. The
        warm harness uses that marker to wait for a newer child message, proving the asynchronous unload was
        handled before it installs the next scenario. The marker is read after the request is sent: the
        send path restamps the same timestamp on the parent side (``ProcessMap.on_model_ram_clear``), and a
        marker taken before it would be beaten by that bookkeeping with no child answer at all.
        """
        if self._alchemy_coordinator.num_in_flight:
            raise RuntimeError("cannot clean benchmark alchemy lanes while forms are still pending or in flight")

        requested: dict[int, float] = {}
        for process_info in self._process_map.values():
            if process_info.process_type not in (HordeProcessType.SAFETY, HordeProcessType.POST_PROCESS):
                continue
            if not process_info.is_process_alive() or not process_info.can_accept_job():
                continue
            self._inference_scheduler.unload_from_ram(process_info.process_id)
            requested[process_info.process_id] = process_info.last_received_timestamp
        return requested

    def _supervisor_state_signature(self) -> tuple[object, ...]:
        """A cheap fingerprint of the display-relevant worker state.

        Publishing is gated on this changing (plus a periodic floor): it captures the per-process states,
        sampling progress, and headline counters that the dashboards render; but deliberately omits
        constantly-jittering memory/kudos figures, which ride the floor refresh instead. Computing it each
        tick avoids the cost of a full snapshot build (notably ``run_metrics.snapshot``) when idle.
        """
        per_process = tuple(
            (
                info.process_id,
                info.last_process_state,
                info.last_current_step,
                info.last_total_steps,
                info.loaded_horde_model_name,
            )
            for info in self._process_map.values()
        )
        # The download process lives outside the process map, so its phase/current-download is folded in
        # here too; otherwise a startup that is only downloading (e.g. the required safety models, before
        # any process is up) would ride the 2s heartbeat and read as a frozen frame for that window.
        download_status = self._model_availability.status
        download_fingerprint: tuple[object, ...] = (
            (download_status.phase, download_status.current.model_name if download_status.current else None)
            if download_status is not None
            else ()
        )
        return (
            per_process,
            self._config_revision,
            self._capacity_change.request_id if self._capacity_change is not None else None,
            download_fingerprint,
            self.num_jobs_total,
            self._job_tracker.total_num_completed_jobs,
            self._job_tracker.num_jobs_faulted,
            len(self._job_tracker.jobs_in_progress),
            len(self._job_tracker.jobs_pending_inference),
            len(self._job_tracker.jobs_pending_safety_check),
            len(self._job_tracker.jobs_being_safety_checked),
            self._state.last_pop_maintenance_mode or self._state.supervisor_paused,
            self._state.shutting_down,
            self._user_info_failed,
        )

    def _publish_supervisor_snapshot(self) -> None:
        """Push a worker-state snapshot when display state changed, or at the periodic heartbeat floor.

        Snapshots go out whenever the cheap state signature changes (so transitions and sampling progress
        surface within one control-loop tick, ~2 Hz) and at least every ``_supervisor_publish_floor_interval``
        seconds otherwise. A hard ``_supervisor_publish_min_interval`` floor can rate-limit bursts. The send
        itself is non-blocking (the channel's daemon thread owns the pipe), so this never stalls the loop.

        Building the snapshot is also what records the periodic stats sample, and the exported stats file
        is what offline duty analysis reads. A headless run (no supervisor attached, or one that has gone
        away) therefore still builds the snapshot at the floor interval so its stats session carries the
        per-second duty spine; it just has nowhere to send it.
        """
        now = time.time()
        since_last = now - self._last_supervisor_publish_time
        if self._supervisor is None:
            if since_last < self._supervisor_publish_floor_interval:
                return
            self._last_supervisor_publish_time = now
            try:
                self._build_worker_state_snapshot()
            except Exception as e:
                logger.debug(f"Failed to build stats snapshot: {e}")
            return
        if since_last < self._supervisor_publish_min_interval:
            return

        signature = self._supervisor_state_signature()
        changed = signature != self._last_supervisor_signature
        if not changed and since_last < self._supervisor_publish_floor_interval:
            return

        self._last_supervisor_publish_time = now
        self._last_supervisor_signature = signature
        try:
            snapshot = self._build_worker_state_snapshot()
        except Exception as e:
            logger.debug(f"Failed to build supervisor snapshot: {e}")
            return
        if not self._supervisor.send_snapshot(snapshot):
            self._drop_closed_supervisor()

    def _drop_closed_supervisor(self) -> None:
        """Stop using a supervisor channel whose transport has died, saying so once.

        Without the line a lost channel is invisible in the worker's log, while the supervisor reads the silence
        that follows as a frozen control loop.
        """
        # Log contract: analysis/log_signatures.py (supervisor_channel_dropped).
        logger.warning(
            "The supervisor channel closed. The worker keeps running without reporting liveness or state to its "
            "supervisor.",
        )
        self._supervisor = None

    def _safe_model_baseline(self, model_name: str | None) -> str | None:
        """Resolve a model's baseline as a plain string for the wire, swallowing lookup misses.

        The metadata may not know a model (custom checkpoints, a reference that has not loaded yet), so a
        miss yields None rather than failing snapshot assembly, which must never raise on the control loop.
        """
        if not model_name:
            return None
        try:
            baseline = self.get_model_baseline(model_name)
        except Exception:
            return None
        return str(baseline) if baseline is not None else None

    _SD15_COST_RATIO_BASELINES: frozenset[str] = frozenset(
        {
            str(KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1),
            str(KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_512),
            str(KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_2_768),
        },
    )
    """Baselines whose per-step cost is read from the SDK's 512x512 ratio column rather than its 1024x1024
    one. The SDK publishes both because per-step host work is a visible fraction of a small step and is
    swamped by a large one, so the two columns disagree for the same sampler."""

    @classmethod
    def _sampler_summary(cls, sampler_name: str | None, baseline: str | None) -> SamplerSummary | None:
        """Project a job's sampler onto its published work profile and measured per-step cost.

        A sampler the SDK has no record of still yields a summary carrying its name: the horde asked for it,
        so the operator should see it, with the cost fields left unstated rather than guessed. An unresolved
        baseline reads the 1024x1024 column, which is the SDK's own guidance for what a sampler itself costs.
        """
        if not sampler_name:
            return None
        try:
            constraints = SAMPLER_CONSTRAINTS[KNOWN_IMAGE_SAMPLERS(sampler_name)]
        except (KeyError, ValueError):
            return SamplerSummary(name=sampler_name)

        profile = constraints.work_profile
        return SamplerSummary(
            name=sampler_name,
            work_per_step=(
                profile.marginal_work_units_per_trajectory_step
                if isinstance(profile, FixedRateSamplerWorkProfile)
                else None
            ),
            adaptive=isinstance(profile, AdaptiveSamplerWorkProfile),
            cost_ratio=(
                constraints.measured_cost_ratio_sd15
                if baseline in cls._SD15_COST_RATIO_BASELINES
                else constraints.measured_cost_ratio_sdxl
            ),
        )

    @staticmethod
    def _job_id_text(job_id: object | None) -> str:
        """Return a stable string form for Horde generation IDs and SDK job IDs."""
        if job_id is None:
            return ""
        root = getattr(job_id, "root", None)
        return str(root if root is not None else job_id)

    @staticmethod
    def _ledger_stage(stage: JobStage) -> WorkLedgerStage:
        """Map the internal job stage to the operator-facing work-ledger stage.

        Every :class:`JobStage` a tracked job can occupy must map, so snapshot assembly never raises on the
        control loop (a ``KeyError`` here would drop the whole supervisor snapshot for that tick). A disaggregated
        job whose sampling has finished is still being decoded on the image lane, so it reads as INFERENCE: the
        pipeline is still producing this job's images even though its sampler slot has been released.
        """
        return {
            JobStage.PENDING_INFERENCE: WorkLedgerStage.QUEUED,
            JobStage.PENDING_ANNOTATION: WorkLedgerStage.QUEUED,
            JobStage.INFERENCE_IN_PROGRESS: WorkLedgerStage.INFERENCE,
            JobStage.DISAGGREGATION_DECODING: WorkLedgerStage.INFERENCE,
            JobStage.DETACHED: WorkLedgerStage.PREPARING,
            JobStage.PENDING_POST_PROCESSING: WorkLedgerStage.POST_PROCESSING,
            JobStage.POST_PROCESSING: WorkLedgerStage.POST_PROCESSING,
            JobStage.PENDING_STRIP: WorkLedgerStage.POST_PROCESSING,
            JobStage.PENDING_SAFETY_CHECK: WorkLedgerStage.SAFETY,
            JobStage.SAFETY_CHECKING: WorkLedgerStage.SAFETY,
            JobStage.PENDING_SUBMIT: WorkLedgerStage.SUBMIT,
        }[stage]

    def _process_for_job(self, job_id: str, stage: WorkLedgerStage) -> ProcessSnapshot | None:
        """Return the process snapshot actively serving ``job_id`` in ``stage``, if any."""
        for process in (ProcessSnapshot.from_process_info(info) for info in self._process_map.values()):
            if process.current_job_id != job_id:
                continue
            if stage == WorkLedgerStage.INFERENCE and process.last_process_state in (
                "INFERENCE_PRIMED",
                "INFERENCE_STARTING",
            ):
                return process
            if stage == WorkLedgerStage.POST_PROCESSING and process.last_process_state == "POST_PROCESSING":
                return process
            if stage == WorkLedgerStage.SAFETY and process.last_process_state == "EVALUATING_SAFETY":
                return process
        return None

    def _queue_order_by_job_id(self) -> dict[str, int]:
        """Return a 1-based order for active image jobs by original pop order."""
        ordered = sorted(
            (tracked for tracked in self._job_tracker.tracked_jobs() if tracked.time_popped is not None),
            key=lambda tracked: tracked.pop_order,
        )
        return {self._job_id_text(tracked.job_id): index + 1 for index, tracked in enumerate(ordered)}

    def _tracked_job_to_ledger_entry(
        self,
        tracked: TrackedJob,
        *,
        now: float,
        queue_order_by_job_id: dict[str, int],
    ) -> WorkLedgerEntry:
        """Project an active tracked job into the Overview work ledger."""
        sdk_job = tracked.sdk_api_job_info
        payload = sdk_job.payload
        features = JobFeatureSummary.from_payload(payload)
        job_id = self._job_id_text(tracked.job_id)
        model_name = str(sdk_job.model) if sdk_job.model is not None else None
        baseline = self._safe_model_baseline(model_name)
        stage = self._ledger_stage(tracked.stage)
        process = self._process_for_job(job_id, stage)
        intent = {
            WorkLedgerStage.QUEUED: "waiting for model/process",
            WorkLedgerStage.PREPARING: "between orchestration stages",
            WorkLedgerStage.INFERENCE: "sampling" if process is not None and process.is_busy else "dispatched",
            WorkLedgerStage.POST_PROCESSING: "post-processing",
            WorkLedgerStage.SAFETY: "safety check",
            WorkLedgerStage.SUBMIT: "awaiting submit",
        }.get(stage)
        return WorkLedgerEntry(
            job_id=job_id,
            stage=stage,
            model=model_name,
            baseline=baseline,
            process_id=process.process_id if process is not None else None,
            device_index=process.device_index if process is not None else tracked.last_dispatched_device_index,
            progress_current=process.last_current_step if process is not None else None,
            progress_total=process.last_total_steps if process is not None else None,
            iterations_per_second=process.last_iterations_per_second if process is not None else None,
            width=payload.width,
            height=payload.height,
            steps=payload.ddim_steps,
            batch_size=payload.n_iter,
            sampler=self._sampler_summary(str(payload.sampler_name) if payload.sampler_name else None, baseline),
            features=features if not features.is_empty() else None,
            age_seconds=max(0.0, now - tracked.current_stage_since) if tracked.current_stage_since else None,
            intent=intent,
            queue_order=queue_order_by_job_id.get(job_id),
        )

    def _recent_job_to_ledger_entry(self, job: RecentJobRecord) -> WorkLedgerEntry:
        """Project a finished job record into the Overview work ledger."""
        return WorkLedgerEntry(
            job_id=job.job_id,
            stage=WorkLedgerStage.FAULTED if job.faulted else WorkLedgerStage.COMPLETED,
            workload=job.workload,
            model=job.model_name,
            baseline=job.baseline,
            width=job.width,
            height=job.height,
            steps=job.steps,
            batch_size=job.batch_size,
            sampler=job.sampler,
            features=job.features,
            queue_wait_seconds=job.queue_wait_seconds,
            safety_seconds=job.safety_seconds,
            e2e_seconds=job.e2e_seconds,
            faulted=job.faulted,
            intent="recent fault" if job.faulted else "recent completion",
        )

    _ALCHEMY_STAGE_TO_LEDGER: dict[str, WorkLedgerStage] = {
        "pending": WorkLedgerStage.QUEUED,
        "in_flight": WorkLedgerStage.INFERENCE,
        "awaiting_submit": WorkLedgerStage.SUBMIT,
    }
    """Maps an alchemy form's pipeline stage onto the work-ledger's job stages so a form reads in the same
    queued -> processing -> submit vocabulary as an image job."""

    def _alchemy_status_to_ledger_entry(self, status: AlchemyFormStatus) -> WorkLedgerEntry:
        """Project one active alchemy form into a work-ledger row (form as model, resolution as size)."""
        return WorkLedgerEntry(
            job_id=status.form_id,
            stage=self._ALCHEMY_STAGE_TO_LEDGER.get(status.stage, WorkLedgerStage.INFERENCE),
            workload=WorkloadKind.ALCHEMY,
            model=f"⚗ {status.form} ({status.additional_info})" if status.additional_info else f"⚗ {status.form}",
            baseline=None,
            process_id=status.process_id,
            width=status.width,
            height=status.height,
        )

    def _text_job_to_ledger_entry(self, row: TextJobInFlightRow, *, now: float) -> WorkLedgerEntry:
        """Project one in-flight text generation into the Overview work ledger.

        A text generation runs in a separate program the worker reaches over HTTP, so the row carries no
        process id and no card: there is no lane serving it and naming one would point an operator at a
        process that is doing something else. What it counts depends on what its backend reports. A
        backend with a statistics route counts tokens, which the horde's requested generation length is a
        total for; a stock one offers only the stream's record count, which is not a token count and has
        no total, so the row says ``chunks`` and leaves the total unset for the renderer to show as
        indeterminate rather than dividing by a figure that means something else.
        """
        progress = row.progress
        generating = row.is_generating
        stage = WorkLedgerStage.INFERENCE if generating else WorkLedgerStage.QUEUED
        counts_tokens = progress is not None and progress.completion_tokens is not None
        unit = WorkLedgerProgressUnit.TOKENS if counts_tokens else WorkLedgerProgressUnit.CHUNKS
        progress_current: int | None = None
        if progress is not None:
            progress_current = progress.completion_tokens if counts_tokens else progress.chunks_received
        stage_since = row.time_generation_started if generating else row.time_popped
        return WorkLedgerEntry(
            job_id=row.job_id,
            stage=stage,
            workload=WorkloadKind.TEXT_GENERATION,
            model=row.model_name,
            progress_current=progress_current,
            progress_total=row.max_length if counts_tokens else None,
            progress_unit=unit,
            progress_age_seconds=self._text_progress_age_seconds(progress),
            iterations_per_second=progress.tokens_per_second if progress is not None else None,
            age_seconds=max(0.0, now - stage_since) if stage_since else None,
            intent="generating" if generating else "waiting for the text backend",
        )

    @staticmethod
    def _text_progress_age_seconds(progress: TextGenerationProgress | None) -> float | None:
        """Return how long ago a generation's last chunk arrived, or None before any has.

        ``last_chunk_at`` is a monotonic reading (a wall clock that stepped would make the age lie), so
        it is turned into an age here rather than shipped as a timestamp a dashboard would have to
        compare against a clock it does not share.
        """
        if progress is None or progress.last_chunk_at is None:
            return None
        return max(0.0, time.monotonic() - progress.last_chunk_at)

    def _text_in_flight_rows(self) -> list[TextJobInFlightRow]:
        """Return the text flow's in-flight jobs, or nothing on a worker with no text flow."""
        text_coordinator = self._text_coordinator
        return [] if text_coordinator is None else text_coordinator.in_flight_view()

    def _build_work_ledger(self, recent_jobs: list[RecentJobRecord]) -> list[WorkLedgerEntry]:
        """Build active rows first, then recent completed/faulted rows for the Overview work ledger.

        Active image jobs come first and in pop order, so the ledger reads in the order the worker will
        serve the jobs rather than in tracker insertion order. Then come an alchemist worker's active forms
        (each shown with the form as its model and the source-image resolution as its size), then a scribe
        worker's in-flight generations, then recent finished work, all capped. A job the tracker holds but
        has no pop order for sorts after the ordered ones rather than displacing them.

        The three workloads share one ledger rather than each getting a list of its own: they are all work
        the worker has in hand, every surface that shows work would otherwise need a second data path, and
        the row itself names which workload it came from.
        """
        now = time.time()
        queue_order_by_job_id = self._queue_order_by_job_id()
        rows = sorted(
            (
                self._tracked_job_to_ledger_entry(
                    tracked,
                    now=now,
                    queue_order_by_job_id=queue_order_by_job_id,
                )
                for tracked in self._job_tracker.tracked_jobs()
            ),
            key=lambda row: (row.queue_order is None, row.queue_order or 0),
        )
        rows.extend(
            self._alchemy_status_to_ledger_entry(status) for status in self._alchemy_coordinator.active_form_statuses()
        )
        rows.extend(self._text_job_to_ledger_entry(text_row, now=now) for text_row in self._text_in_flight_rows())
        active_ids = {row.job_id for row in rows}
        for job in reversed(recent_jobs):
            if len(rows) >= WORK_LEDGER_ENTRIES_IN_SNAPSHOT:
                break
            if job.job_id in active_ids:
                continue
            rows.append(self._recent_job_to_ledger_entry(job))
        return rows[:WORK_LEDGER_ENTRIES_IN_SNAPSHOT]

    @staticmethod
    def _format_remaining_seconds(seconds: float) -> str:
        """Format a remaining-time value compactly for the orchestrator intent (e.g. ``2m 30s``).

        Kept here rather than importing ``human_duration`` from the TUI layer to avoid a dependency
        inversion: the orchestrator owns the intent, the TUI only renders it.
        """
        total = int(max(seconds, 0))
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {secs:02d}s"
        if minutes:
            return f"{minutes}m {secs:02d}s"
        return f"{secs}s"

    # Mapping of AI Horde API skip-reason keys to operator-facing phrases, so the "Why" line
    # in the Now/Next/Why strip is intelligible rather than raw key=value pairs. Unknown keys
    # fall through unchanged.
    _SKIP_REASON_PHRASES: dict[str, str] = {
        "models": "no matching models offered",
        "nsfw": "NSFW mismatch",
        "max_pixels": "max pixels exceeded",
        "trusted": "trusted-worker-only jobs",
        "allow_img2img": "img2img not allowed",
        "allow_controlnet": "controlnet not allowed",
        "allow_sdxl_controlnet": "SDXL controlnet not allowed",
        "allow_lora": "LoRA not offered",
        "allow_post_processing": "post-processing not allowed",
        "allow_painting": "inpainting not allowed",
        "safety_backlog": "safety backlogged",
        "submit_backlog": "submit backlogged",
        "kudos": "insufficient kudos",
        "worker_id": "worker-id mismatch",
    }

    def _build_orchestration_intent(self) -> OrchestrationIntentSnapshot:
        """Summarize what the orchestrator is doing now and what it is waiting on next.

        The cascade is priority-ordered: the first matching condition wins, so higher-priority
        states (shutdown, pauses, holds) dominate lower-priority operational states (sampling,
        safety, idle). Each early-return path that stops job popping should have a distinct
        intent so the operator can see *why* the worker is not taking new work.
        """
        raw_gate = self._head_block_reason()
        head = next(
            (job for job in self._job_tracker.jobs_pending_inference if job not in self._job_tracker.jobs_in_progress),
            None,
        )
        target_job_id = self._job_id_text(head.id_) if head is not None else None
        target_model = str(head.model) if head is not None and head.model is not None else None

        # Terminal / operator-commanded states
        if self._state.shutting_down:
            return OrchestrationIntentSnapshot(
                summary="Draining before shutdown.",
                why="In-flight work finishes first.",
            )

        if self._state.supervisor_paused:
            return OrchestrationIntentSnapshot(summary="Paused by operator.", why="No new jobs are being popped.")

        # Download-only hold (operator-initiated pre-fetch posture)
        if self._state.downloads_only_hold:
            return OrchestrationIntentSnapshot(
                summary="Download-only mode: pre-fetching models without serving.",
                next_action="Use the Downloads tab to go live when ready.",
                why="Inference and safety are held; the GPU is not committed.",
            )

        # Self-throttle (worker-initiated, auto-resuming); the summary names the backstop that armed it.
        if self._state.self_throttle_paused:
            remaining = max(0.0, self._state.self_throttle_paused_until - time.time())
            why = "The worker is backing off before the horde forces maintenance."
            if remaining > 0:
                why += f" Resumes in ~{self._format_remaining_seconds(remaining)}."
            pause_owner = self._state.self_throttle_pause_owner
            throttle_summary = "Self-throttled."
            if pause_owner is not None:
                throttle_summary = {
                    PopPauseOwner.FAULT_THROTTLE: "Self-throttled after resource faults.",
                    PopPauseOwner.RAM_PRESSURE: "Self-throttled under host RAM pressure.",
                    PopPauseOwner.SAFETY: "Self-throttled: safety could not check a result.",
                }.get(pause_owner, "Self-throttled.")
            return OrchestrationIntentSnapshot(
                summary=throttle_summary,
                why=why,
            )

        # Background model download
        if self._model_availability.background_download_active:
            model_hint = ""
            status = self._model_availability.status
            if status is not None and status.active:
                model_hint = f" ({status.active[0].model_name})"
            return OrchestrationIntentSnapshot(
                summary=f"Downloading model assets{model_hint}.",
                next_action="Serve each model as soon as it is ready.",
                why="Feature/model readiness gates job popping.",
            )

        # Horde-forced maintenance (server-side pause)
        if self._state.last_pop_maintenance_mode:
            return OrchestrationIntentSnapshot(
                summary="In horde maintenance mode.",
                next_action="Press the Maintenance (horde) key to clear it when ready.",
                why="The horde has paused this worker; it will not be given new jobs until cleared.",
            )

        # Dispatch stall (head parked, no job dispatched this cycle)
        if raw_gate:
            return OrchestrationIntentSnapshot(
                summary="Holding dispatch.",
                next_action="Re-check the head job on the next scheduler tick.",
                why=raw_gate,
                raw_gate=raw_gate,
                target_job_id=target_job_id,
                target_model=target_model,
            )

        # Jobs in progress (sampling or post-processing)
        if self._job_tracker.jobs_in_progress:
            count = len(self._job_tracker.jobs_in_progress)
            sampling = self._process_map.num_busy_with_inference()
            post = self._process_map.num_busy_with_post_processing()
            if sampling > 0:
                summary = f"Sampling {sampling} job{'s' if sampling != 1 else ''}"
                if post > 0:
                    summary += f" (+ {post} in post-processing)"
                summary += "."
            elif post > 0:
                summary = f"Post-processing {post} job{'s' if post != 1 else ''}."
            else:
                summary = f"{count} job{'s' if count != 1 else ''} in progress."

            return OrchestrationIntentSnapshot(
                summary=summary,
                next_action=(f"Prepare {target_model}." if target_model else "Keep the pipeline fed."),
                target_job_id=target_job_id,
                target_model=target_model,
            )

        # A queued job is waiting but nothing is in progress
        if head is not None:
            if target_model and self._horde_model_map.is_model_loading(target_model):
                summary = f"Preloading {target_model}."
                why = "The queued job's model is loading into a process."
            else:
                summary = f"Preparing queued job {target_job_id[:8] if target_job_id else ''}.".strip()
                resident = self._inference_scheduler.resident_process_for_job(head)
                if resident is not None:
                    if resident.last_process_state.name == "INFERENCE_STARTING":
                        why = f"Process {resident.process_id} is busy sampling."
                    elif resident.last_process_state.name == "INFERENCE_PRIMED":
                        why = f"Process {resident.process_id} is staging a job toward sampling."
                    else:
                        state_phrase = resident.last_process_state.name.lower().replace("_", " ")
                        why = f"Process {resident.process_id} is {state_phrase}."
                else:
                    why = "Waiting for a resident model and an accepting process."
            return OrchestrationIntentSnapshot(
                summary=summary,
                next_action="Dispatch when the process can accept work.",
                why=why,
                target_job_id=target_job_id,
                target_model=target_model,
            )

        # Consecutive failure backoff
        if self._state.too_many_consecutive_failed_jobs:
            remaining = max(
                0.0,
                self._state.too_many_consecutive_failed_jobs_time + CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS - time.time(),
            )
            why = f"{self._state.consecutive_failed_jobs} consecutive job failures."
            if remaining > 0:
                why += f" Resumes in ~{self._format_remaining_seconds(remaining)}."
            return OrchestrationIntentSnapshot(
                summary="Paused after consecutive job failures.",
                next_action="Check logs and diagnostics to identify the fault.",
                why=why,
            )

        # Checked ahead of the safety backlog and activity branches below: with no safety process, results
        # back up and the backlog branch would promise a catch-up that no process can deliver.
        if self._recovery_coordinator.intake_held_without_safety():
            return self._no_safety_process_intent()

        # Safety backlog backpressure (pops withheld to let the safety stage catch up)
        safety_backlog = self._job_tracker.safety_backlog_depth
        gates = self._job_popper.post_inference_gates()
        if PopGate.SUBMIT_BACKLOG in gates:
            stages = "Safety and submission" if PopGate.SAFETY_BACKLOG in gates else "Submission"
            return OrchestrationIntentSnapshot(
                summary=(
                    f"{stages} backlogged: withholding pops "
                    f"({len(self._job_tracker.jobs_pending_submit)} awaiting submit)."
                ),
                next_action="Pops resume when downstream queues drain.",
                why="Finished jobs are waiting to submit. Check upload and API connectivity.",
            )
        if PopGate.SAFETY_BACKLOG in gates:
            return OrchestrationIntentSnapshot(
                summary=f"Safety backlogged: withholding pops ({safety_backlog} waiting).",
                next_action="Pops resume when the safety stage catches up.",
                why="The safety stage is slower than inference; enable safety_on_gpu or speed safety up.",
            )

        # API error backoff
        if self._job_popper._pop_throttler.is_in_error_backoff:
            return OrchestrationIntentSnapshot(
                summary="Backing off after API errors.",
                next_action="Pops resume automatically after the backoff interval.",
                why="The horde API returned errors on recent pop attempts.",
            )

        # Warm-up rule: don't queue ahead until the first job completes
        if self._job_tracker.total_num_completed_jobs == 0 and self._job_tracker.jobs_pending_inference:
            return OrchestrationIntentSnapshot(
                summary="Warming up: withholding queue-ahead until the first job completes.",
                next_action="The queue will fill once the inaugural job succeeds.",
                why="If the worker is doomed to fail with one job, it is doomed to fail with two.",
            )

        # Safety stage activity (normal, not backlogged)
        safety = self._job_tracker.safety_backlog_depth
        if safety:
            return OrchestrationIntentSnapshot(
                summary=f"Safety checking {safety} job{'s' if safety != 1 else ''}.",
                next_action="Jobs will be submitted once safety completes.",
            )

        # Submission stage
        if self._job_tracker.jobs_pending_submit:
            return OrchestrationIntentSnapshot(
                summary="Submitting completed jobs to the horde.",
                next_action="Results are being uploaded and reported.",
            )

        # Alchemy active with no inference work
        alchemy_active = self._alchemy_coordinator.num_forms_in_flight + self._alchemy_coordinator.num_forms_pending
        if alchemy_active > 0:
            return OrchestrationIntentSnapshot(
                summary=f"Processing alchemy: {alchemy_active} form{'s' if alchemy_active != 1 else ''}.",
                next_action="Pop inference jobs when alchemy work completes.",
                why="Alchemy (upscale/face-fix/interrogate/caption) is using the GPU.",
            )

        # Last pop returned no job; surface the API's skip reasons in friendly prose
        if self._state.last_pop_skipped_reasons:
            phrases: list[str] = []
            for key, value in sorted(self._state.last_pop_skipped_reasons.items()):
                phrase = self._SKIP_REASON_PHRASES.get(key, key)
                phrases.append(f"{value} {phrase}")
            reasons = " · ".join(phrases)
            return OrchestrationIntentSnapshot(
                summary="Looking for matching horde work.",
                next_action="Pop again after the throttle interval.",
                why=f"Last pop skipped: {reasons}.",
            )

        # Default: ready and waiting
        return OrchestrationIntentSnapshot(summary="Ready for work.", next_action="Pop the next matching job.")

    def _no_safety_process_intent(self) -> OrchestrationIntentSnapshot:
        """Return the intent for an image intake held because no safety process is running.

        Next names what the lifecycle is doing about it, read from the same state its backstops act on: a
        start deferred for card headroom moves to the CPU when the card makes no progress, and a pool that
        keeps failing is escalated by the recovery coordinator rather than rebuilt forever.
        """
        waiting = self._job_tracker.safety_backlog_depth
        summary = (
            f"{waiting} result{'s' if waiting != 1 else ''} waiting: no safety process is running."
            if waiting
            else "Image intake held: no safety process is running."
        )
        lifecycle = self._process_lifecycle
        if lifecycle.has_pending_safety_starts():
            next_action = "Waiting for room on the card; safety starts on the CPU if none comes."
        elif lifecycle.safety_pool_failing or lifecycle.safety_pool_start_failing:
            next_action = "Safety keeps failing to start; recovery is escalating."
        elif any(info.process_type == HordeProcessType.SAFETY for info in self._process_map.values()):
            next_action = "Starting a safety process."
        else:
            next_action = "Waiting for recovery to start a safety process."
        held_since = self._state.pop_gate_held_since()
        why = (
            f"No image jobs taken for {self._format_remaining_seconds(time.time() - held_since)}."
            if held_since is not None
            else None
        )
        return OrchestrationIntentSnapshot(summary=summary, next_action=next_action, why=why)

    def _build_pending_jobs_list(self) -> list[JobQueueEntry]:
        """Build a capped list of pending work for the overview queue display.

        Image jobs awaiting inference come first; an alchemist worker's popped-but-not-yet-dispatched forms
        follow, each shown with the form as its model and the source-image resolution as its size, so the
        queue reads the same way for both workloads.
        """
        entries: list[JobQueueEntry] = []
        queue_order_by_job_id = self._queue_order_by_job_id()
        for api_job in self._job_tracker.jobs_pending_inference[:PENDING_JOBS_IN_SNAPSHOT]:
            payload = api_job.payload
            candidate = JobFeatureSummary.from_payload(payload)
            features = candidate if not candidate.is_empty() else None
            model_name = str(api_job.model) if api_job.model is not None else "?"
            entries.append(
                JobQueueEntry(
                    job_id=str(api_job.id_.root) if api_job.id_ is not None else "",
                    model=model_name,
                    baseline=self._safe_model_baseline(model_name),
                    steps=payload.ddim_steps,
                    width=payload.width,
                    height=payload.height,
                    features=features,
                    queue_order=queue_order_by_job_id.get(str(api_job.id_.root) if api_job.id_ is not None else ""),
                )
            )
        for status in self._alchemy_coordinator.active_form_statuses():
            if len(entries) >= PENDING_JOBS_IN_SNAPSHOT:
                break
            if status.stage != "pending":
                continue
            entries.append(
                JobQueueEntry(
                    job_id=status.form_id,
                    model=f"⚗ {status.form} ({status.additional_info})"
                    if status.additional_info
                    else f"⚗ {status.form}",
                    baseline=None,
                    steps=None,
                    width=status.width,
                    height=status.height,
                    features=None,
                ),
            )
        return entries

    @staticmethod
    def _to_int_mb(value: float | None) -> int | None:
        """Round an MB figure to a whole MB for the wire, preserving None."""
        return int(round(value)) if value is not None else None

    @staticmethod
    def _process_rss_bytes(os_pid: int | None) -> int:
        """Sample one process's resident-set size (bytes) by OS pid, returning 0 if it cannot be read.

        Used for processes the worker does not get a self-reported RAM figure from (the download
        process). A dead pid, a permission error, or a missing pid all yield 0 rather than raising on
        the control loop.
        """
        if not os_pid:
            return 0
        import psutil

        try:
            return int(psutil.Process(os_pid).memory_info().rss)
        except (psutil.Error, OSError):
            return 0

    def _sample_system_memory(self) -> SystemMemorySummary:
        """Build the current system-RAM summary: total/available plus the worker's per-role RSS share.

        Every child on the process map (inference, safety, and the component/VAE/post-processing/utilities
        lanes) self-reports its RSS in its periodic memory reports, so those are summed from the map keyed by
        process type. The orchestrator (this process) and the background download process do not report, so
        their RSS is sampled directly via psutil. A child whose type maps to no role is left out of the
        worker subtotal and so falls into ``other`` rather than being mislabelled. All figures are
        resident-set size; see :mod:`system_memory` for why the per-role sum is an upper bound.
        """
        import psutil

        from horde_worker_regen.process_management.resources.system_memory import (
            ROLE_COMPONENT,
            ROLE_DOWNLOAD,
            ROLE_INFERENCE,
            ROLE_ORCHESTRATOR,
            ROLE_POST_PROCESS,
            ROLE_SAFETY,
            ROLE_UTILITIES,
            ROLE_VAE_LANE,
            build_system_memory_summary,
        )

        virtual_memory = psutil.virtual_memory()

        process_type_roles: dict[HordeProcessType, str] = {
            HordeProcessType.INFERENCE: ROLE_INFERENCE,
            HordeProcessType.SAFETY: ROLE_SAFETY,
            HordeProcessType.POST_PROCESS: ROLE_POST_PROCESS,
            HordeProcessType.COMPONENT: ROLE_COMPONENT,
            HordeProcessType.VAE_LANE: ROLE_VAE_LANE,
            HordeProcessType.UTILITIES: ROLE_UTILITIES,
        }
        worker_rss_by_role: dict[str, int] = dict.fromkeys(process_type_roles.values(), 0)
        for process_info in self._process_map.values():
            role = process_type_roles.get(process_info.process_type)
            if role is not None:
                worker_rss_by_role[role] += max(0, process_info.ram_usage_bytes)

        download_info = self._process_lifecycle.download_process_info
        worker_rss_by_role[ROLE_DOWNLOAD] = self._process_rss_bytes(
            download_info.os_pid if download_info is not None else None,
        )

        try:
            worker_rss_by_role[ROLE_ORCHESTRATOR] = int(psutil.Process().memory_info().rss)
        except (psutil.Error, OSError):
            worker_rss_by_role[ROLE_ORCHESTRATOR] = 0

        return build_system_memory_summary(
            total_bytes=virtual_memory.total,
            available_bytes=virtual_memory.available,
            worker_rss_by_role=worker_rss_by_role,
        )

    def _whole_card_residency_status(self) -> WholeCardResidencyStatus:
        """Project the scheduler's whole-card residency state onto the wire model (MB rounded to int).

        The paced model comes from the job popper's large-model governor, which keeps it out of the offer.
        """
        state = self._inference_scheduler.whole_card_residency_state()
        paced = next(iter(self._job_popper.low_earning_pacing_status()), None)
        now = time.time()
        return WholeCardResidencyStatus(
            possible=state.possible,
            enabled=state.enabled,
            safety_off_gpu_enabled=state.safety_off_gpu_enabled,
            cooldown_seconds=int(round(state.cooldown_seconds)),
            per_process_overhead_mb=int(round(state.per_process_overhead_mb)),
            total_vram_mb=int(round(state.total_vram_mb)) if state.total_vram_mb else 0,
            active=state.active,
            model=state.model,
            phase=state.phase,
            safety_paused=state.safety_paused,
            processes_now=state.processes_now,
            processes_target=state.processes_target,
            processes_max=state.processes_max,
            cooldown_remaining_seconds=state.cooldown_remaining_seconds,
            pop_claim_model=state.pop_claim_model,
            pop_claim_remaining_seconds=state.pop_claim_remaining_seconds,
            pop_claim_release=state.pop_claim_release,
            pop_claim_card_index=state.pop_claim_card_index,
            pop_claim_verdict=state.pop_claim_verdict,
            pop_claim_withheld_model=state.pop_claim_withheld_model,
            pop_claim_hold_reason=state.pop_claim_hold_reason,
            pop_claim_exemption=state.pop_claim_exemption,
            paced_model=paced.model if paced is not None else None,
            paced_model_left_seconds_ago=max(0.0, now - paced.left_at) if paced is not None else None,
            paced_model_returns_in_seconds=(
                max(0.0, paced.returns_at - now) if paced is not None and paced.returns_at is not None else None
            ),
            weights_mb=self._to_int_mb(state.weights_mb),
            reserve_mb=self._to_int_mb(state.reserve_mb),
            free_now_mb=self._to_int_mb(state.free_now_mb),
            free_if_alone_mb=self._to_int_mb(state.free_if_alone_mb),
            max_resident_processes=state.max_resident_processes,
        )

    @staticmethod
    def _standing_pop_claim_samples(residency: WholeCardResidencyStatus) -> list[StandingPopClaimSample]:
        """Return the standing pop claim in ``residency`` as stats sample entries, or an empty list without one.

        The claim stands only on a host with at most one card runtime, so the list holds at most one entry.
        """
        if (
            residency.pop_claim_model is None
            or residency.pop_claim_card_index is None
            or residency.pop_claim_verdict is None
        ):
            return []
        return [
            StandingPopClaimSample(
                device_index=residency.pop_claim_card_index,
                model=residency.pop_claim_model,
                verdict=residency.pop_claim_verdict,
            ),
        ]

    def _update_pop_governors(self) -> None:
        """Feed the governor registry this tick's readings, so spells advance and ENTER/EXIT lines log.

        Runs every control-loop tick (not only when a snapshot is published), so the grep-friendly boundary
        lines and the session aggregates are produced whether or not a TUI is attached. Wrapped so a transient
        read failure on one cycle skips that update rather than disturbing the control loop, which must never
        raise here.
        """
        now = time.time()
        try:
            self._job_popper.update_post_inference_backpressure()
            self._pop_governor_registry.update(self._collect_pop_governor_readings(now), now=now)
        except Exception as e:  # never let observability bookkeeping break the control loop
            logger.debug(f"Pop-governor update skipped this tick: {type(e).__name__} {e}")

    def _low_earning_return_reading(self, now: float) -> PopGovernorReading:
        """Return the governor reading of the paced return, with the time left when the model's jobs are done."""
        paced = self._job_popper.low_earning_pacing_status()
        if not paced:
            return PopGovernorReading(name="low_earning_return", label="Low-earning model paced", active=False)
        return_seconds = self.bridge_data.whole_card_low_earning_return_seconds
        models = ", ".join(status.model for status in paced)
        remaining = [max(0.0, status.returns_at - now) for status in paced if status.returns_at is not None]
        return PopGovernorReading(
            name="low_earning_return",
            label="Low-earning model paced",
            active=True,
            reason=(
                f"not asking the horde for {models}, which earns below the rest of the card, until "
                f"{return_seconds}s after its jobs finish"
            ),
            expected_remaining_seconds=min(remaining) if remaining else None,
        )

    def _collect_pop_governor_readings(self, now: float) -> list[PopGovernorReading]:
        """Read every known pop/scheduling governor's current engagement into a list of readings.

        Each governor is a *condition* that holds back or reshapes job pops; the readings are levels (engaged
        now, why, expected remaining), and the registry derives the spell edges. Timers are supplied where a
        governor releases on a clock (residency cooldown, the switch/re-entry windows, the consecutive-failure
        and self-throttle pauses, the megapixelstep wait); the rest clear when their underlying state changes
        and report no fixed remaining.
        """
        bridge_data = self.bridge_data
        readings: list[PopGovernorReading] = []

        residency = self._inference_scheduler.whole_card_residency_state()
        readings.append(
            PopGovernorReading(
                name="whole_card_residency",
                label="Whole-card residency",
                active=residency.active,
                reason=(f"{residency.model} holds the card ({residency.phase})" if residency.active else None),
                expected_remaining_seconds=residency.cooldown_remaining_seconds if residency.active else None,
            ),
        )

        large = self._job_popper.large_model_governor_status(
            now=now,
            residency_active=self._inference_scheduler.is_whole_card_residency_active(),
        )
        readings.append(
            PopGovernorReading(
                name="large_model_switch",
                label="Large-model switch throttle",
                active=large.switch_active,
                reason=large.switch_reason,
                expected_remaining_seconds=large.switch_remaining_seconds,
            ),
        )
        readings.append(
            PopGovernorReading(
                name="large_model_reentry",
                label="Large-model re-entry cooldown",
                active=large.reentry_active,
                reason=large.reentry_reason,
                expected_remaining_seconds=large.reentry_remaining_seconds,
            ),
        )
        readings.append(self._low_earning_return_reading(now))

        gates = self._job_popper.post_inference_gates()
        stages = " and ".join("safety" if gate is PopGate.SAFETY_BACKLOG else "submit" for gate in gates)
        readings.append(
            PopGovernorReading(
                name="post_inference_backpressure",
                label="Post-inference backpressure",
                active=bool(gates),
                reason=f"{stages} backlogged, holding pops so jobs do not age past their deadline" if gates else None,
            ),
        )

        held_unservable = models_held_for_offer(
            bridge_data, self._job_tracker, self._fleet_image_models(), self._card_runtimes
        )
        readings.append(
            PopGovernorReading(
                name="unservable_model_holdback",
                label="Unservable-model holdback",
                active=bool(held_unservable),
                reason=(
                    f"{len(held_unservable)} model(s) held by faults or VRAM ceiling on every serving card: "
                    f"{', '.join(sorted(held_unservable))}"
                )
                if held_unservable
                else None,
            ),
        )

        failure_pause = bool(self._state.too_many_consecutive_failed_jobs)
        failure_remaining = (
            CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS - (now - self._state.too_many_consecutive_failed_jobs_time)
            if failure_pause
            else None
        )
        readings.append(
            PopGovernorReading(
                name="consecutive_failure_pause",
                label="Consecutive-failure pause",
                active=failure_pause,
                reason="paused pops after three consecutive faulted jobs" if failure_pause else None,
                expected_remaining_seconds=max(0.0, failure_remaining) if failure_remaining is not None else None,
            ),
        )

        readings.append(
            PopGovernorReading(
                name="pop_error_backoff",
                label="Pop error-backoff",
                active=self._job_popper.is_in_error_backoff,
                reason="backing off the API after recent pop errors" if self._job_popper.is_in_error_backoff else None,
            ),
        )

        lora_by_disk = bool(bridge_data.allow_lora and self._state.lora_disk_exhausted)
        lora_by_download = bool(bridge_data.allow_lora and self._model_availability.background_download_active)
        lora_reason = None
        if lora_by_disk:
            lora_reason = "LoRA cache volume below its free-space floor"
        elif lora_by_download:
            lora_reason = "LoRA support suppressed while bulk model downloads run"
        readings.append(
            PopGovernorReading(
                name="lora_pop_backoff",
                label="LoRA pop backoff",
                active=lora_by_disk or lora_by_download,
                reason=lora_reason,
            ),
        )

        self_throttle = bool(self._state.self_throttle_paused)
        throttle_remaining = (self._state.self_throttle_paused_until - now) if self_throttle else None
        throttle_reason: str | None = None
        if self_throttle:
            owner = self._state.self_throttle_pause_owner
            owner_label = owner.value if owner is not None else "self_throttle"
            specific = self._state.self_throttle_pause_reason
            throttle_reason = f"{owner_label}: {specific}" if specific else f"paused by {owner_label}"
        readings.append(
            PopGovernorReading(
                name="self_throttle_pause",
                label="Self-throttle pause",
                active=self_throttle,
                reason=throttle_reason,
                expected_remaining_seconds=max(0.0, throttle_remaining) if throttle_remaining is not None else None,
            ),
        )

        mps_remaining = self._job_popper.megapixelstep_wait_remaining(bridge_data, now=now)
        readings.append(
            PopGovernorReading(
                name="megapixelstep_wait",
                label="Megapixelstep wait",
                active=mps_remaining is not None,
                reason="letting long-running jobs make progress before popping more"
                if mps_remaining is not None
                else None,
                expected_remaining_seconds=mps_remaining,
            ),
        )

        stickiness = bridge_data.horde_model_stickiness
        loaded_count = sum(1 for p in self._process_map.values() if p.loaded_horde_model_name is not None)
        stickiness_active = bool(
            isinstance(stickiness, (int, float))
            and not isinstance(stickiness, bool)
            and stickiness > 0
            and len(self._fleet_image_models()) > self.max_inference_processes
            and loaded_count >= self.max_inference_processes,
        )
        readings.append(
            PopGovernorReading(
                name="model_stickiness",
                label="Model stickiness",
                active=stickiness_active,
                reason="preferring already-resident models (stickiness)" if stickiness_active else None,
            ),
        )

        return readings

    @staticmethod
    def _round_optional_mb(value: float | None) -> int | None:
        """Round an optional MB reading for the supervisor snapshot."""
        return int(round(value)) if value is not None else None

    def _scheduling_governance_status(self) -> SchedulingGovernanceSnapshot:
        """Project scheduler governance decisions onto the wire snapshot the TUI renders."""
        ram_snapshot = self._inference_scheduler.latest_host_memory_governance_snapshot()
        if ram_snapshot is None:
            ram = RamGovernanceSnapshot()
        else:
            pause_remaining = (
                max(0.0, ram_snapshot.pop_pause_until - time.time()) if ram_snapshot.pop_pause_active else None
            )
            ram = RamGovernanceSnapshot(
                measured=True,
                under_pressure=ram_snapshot.verdict.under_pressure,
                reason=ram_snapshot.verdict.reason(),
                available_mb=self._round_optional_mb(ram_snapshot.verdict.available_mb),
                floor_mb=int(round(ram_snapshot.verdict.floor_mb)),
                total_mb=self._round_optional_mb(ram_snapshot.verdict.total_mb),
                pop_hold_active=self._state.ram_pressure_pop_hold,
                pop_pause_active=ram_snapshot.pop_pause_active,
                pop_pause_remaining_seconds=pause_remaining,
                draining_process_ids=sorted(ram_snapshot.draining_process_ids),
                shed_card_indices=sorted(ram_snapshot.shed_card_indices),
                restore_headroom_mb=int(round(ram_snapshot.restore_headroom_mb)),
                per_context_ram_estimate_mb=int(round(ram_snapshot.per_context_ram_estimate_mb)),
                per_process_ceiling_mb=self._round_optional_mb(ram_snapshot.per_process_ceiling_mb),
            )

        preload_status = self._inference_scheduler.preload_admission_for_job(self._job_tracker.undispatched_head())
        if preload_status is None:
            preload = PreloadAdmissionSnapshot()
        else:
            preload = PreloadAdmissionSnapshot(
                decision=str(preload_status.decision),
                model=preload_status.model,
                process_id=preload_status.process_id,
                reason=preload_status.reason,
                timestamp=preload_status.timestamp,
            )

        return SchedulingGovernanceSnapshot(ram=ram, preload=preload)

    def _pop_governors_status(self) -> PopGovernorsSnapshot:
        """Project the governor registry onto the wire snapshot the TUI renders."""
        elapsed = max(0.0, time.time() - self.session_start_time)
        views = self._pop_governor_registry.views(now=time.time(), session_elapsed_seconds=elapsed)
        governors = [
            PopGovernorStatus(
                name=view.name,
                label=view.label,
                active=view.active,
                reason=view.reason,
                current_spell_seconds=view.current_spell_seconds,
                expected_remaining_seconds=view.expected_remaining_seconds,
                triggers=view.triggers,
                total_active_seconds=view.total_active_seconds,
                fraction_of_session=view.fraction_of_session,
            )
            for view in views
        ]
        return PopGovernorsSnapshot(governors=governors, any_active=any(v.active for v in views))

    def _model_pool_status(self) -> ModelPoolSnapshot | None:
        """Project the fixed model pool onto the wire snapshot, or None when the pool is disabled.

        A disabled pool leaves the field unset so older supervisors and the no-pool case are unaffected. The
        engine keeps its timing in a monotonic clock, so every seat/bench/demand stamp is resolved to an age or
        countdown against a single ``time.monotonic()`` reading here; no raw monotonic value travels.
        """
        pool_config = self.bridge_data.model_pool
        if not pool_config.enabled:
            return None

        now = time.monotonic()
        seats = [self._model_pool_seat_row(seat, now) for seat in self._model_pool.seats()]
        bench = [
            ModelPoolBenchRow(
                model=bench_entry.model,
                reason=str(bench_entry.reason),
                cooldown_remaining_seconds=max(0.0, bench_entry.cooldown_until - now),
            )
            for bench_entry in self._model_pool.bench()
        ]
        lane = self._job_popper.latest_pool_lane()
        tally = self._job_popper.latest_pool_lane_tally()
        demand_snapshot = self._model_demand_poller.latest()
        demand_age = max(0.0, now - demand_snapshot.fetched_at) if demand_snapshot is not None else None

        return ModelPoolSnapshot(
            enabled=True,
            seats=seats,
            bench=bench,
            current_lane=str(lane) if lane is not None else None,
            last_fixed_seat_count=self._job_popper.latest_pool_fixed_seat_count(),
            demand_age_seconds=demand_age,
            download_budget_gb=pool_config.download_budget_gb,
            download_bytes_charged=self._model_pool_download_bytes_charged,
            fixed_pops=tally.fixed_pops,
            fixed_fulfilled=tally.fixed_fulfilled,
            fixed_resident_hits=tally.fixed_resident_hits,
            free_pops=tally.free_pops,
            free_fulfilled=tally.free_fulfilled,
            free_resident_hits=tally.free_resident_hits,
        )

    def _model_pool_seat_row(self, seat: SeatView, now: float) -> ModelPoolSeatRow:
        """Project one seat onto its wire row, resolving the monotonic stamps to ages against ``now``."""
        dwell_seconds = max(0.0, now - seat.seated_at) if seat.model is not None else None
        last_fulfilled_age = max(0.0, now - seat.last_fulfilled_at) if seat.last_fulfilled_at is not None else None
        rescue_expires_in = max(0.0, seat.rescue_expires_at - now) if seat.rescue_expires_at is not None else None
        resident_processes = [
            process
            for process in self._process_map.values()
            if seat.model is not None
            and process.process_type is HordeProcessType.INFERENCE
            and process.is_process_alive()
            and process.loaded_horde_model_name == seat.model
        ]
        if seat.model is None:
            readiness = ModelPoolSeatReadiness.EMPTY
        elif resident_processes:
            readiness = ModelPoolSeatReadiness.RESIDENT
        else:
            readiness = ModelPoolSeatReadiness.COLD
        return ModelPoolSeatRow(
            model=seat.model,
            source=str(seat.source) if seat.source is not None else None,
            state=str(seat.state),
            dwell_seconds=dwell_seconds,
            empty_pops=seat.empty_pops,
            last_fulfilled_age_seconds=last_fulfilled_age,
            last_match_was_resident=seat.last_match_was_resident,
            readiness=readiness,
            resident_process_ids=sorted(process.process_id for process in resident_processes),
            resident_device_indices=sorted({process.device_index for process in resident_processes}),
            pending_model=seat.pending_model,
            rescue_expires_in_seconds=rescue_expires_in,
        )

    def _build_card_snapshots(
        self,
        intake_status: dict[int, CardIntakeStatus] | None = None,
    ) -> list[CardSnapshot]:
        """Project per-card multi-GPU state onto wire models, one per driven card.

        A single-GPU host has exactly one card runtime, so it reports one ``CardSnapshot`` (the collapsed card
        the dashboard renders). Per-card residency, fault streaks and the jobs/hr source are keyed by real
        device index only when the worker drives more than one card; on a single-GPU host the worker-wide
        ``None`` key is used, matching how dispatch and streak bookkeeping key those facts. The VRAM/context
        figures filter the process map by the slot's pinned ``device_index`` (a real attribute, 0 on a
        single-GPU host), so the single-card figure equals the worker-wide one.
        """
        multi_gpu = len(self._card_runtimes) > 1
        if intake_status is None:
            intake_status = self._job_popper.card_intake_status(now=time.time())
        cards: list[CardSnapshot] = []
        for device_index, card_runtime in sorted(self._card_runtimes.items()):
            fault_key = device_index if multi_gpu else None
            device_info = self._device_map.root.get(device_index)

            busy_contexts = sum(
                1
                for info in self._process_map.values()
                if info.process_type == HordeProcessType.INFERENCE
                and info.device_index == device_index
                and info.is_process_alive()
                and info.last_process_state
                in (
                    HordeProcessState.INFERENCE_PRIMED,
                    HordeProcessState.INFERENCE_STARTING,
                )
            )

            residency_model, residency_phase = self._inference_scheduler.card_residency(fault_key)

            unservable_models: list[str] = []
            worst_fault_streak = 0
            card_models = effective_image_models(card_runtime.config)
            for model in card_models:
                worst_fault_streak = max(
                    worst_fault_streak,
                    self._job_tracker.get_model_overbudget_fault_count(model, device_index=fault_key),
                )
                if is_model_locally_unservable_for(
                    card_runtime.config,
                    self._job_tracker,
                    model,
                    device_index=fault_key,
                ):
                    unservable_models.append(model)

            total_vram_mb = self._process_map.get_reported_total_vram_mb(device_index=device_index)
            if total_vram_mb is None:
                total_vram_mb = card_runtime.total_vram_mb

            unserviceable_models: list[str] = []
            constrained_models: dict[str, int] = {}
            for model in card_models:
                for _, verdict in model_serviceability_verdicts(
                    model,
                    card_runtimes={device_index: card_runtime},
                    model_metadata=self._model_metadata,
                    admission_baseline_provider=self._inference_scheduler.serviceability_baseline_mb,
                    max_pixels=max_power_to_pixels(card_runtime.config.max_power),
                    whole_card_seat_provider=self._inference_scheduler.whole_card_seat,
                    fixed_reserved_vram_mb_by_card=self._inference_scheduler.fixed_reserved_vram_mb_by_card(),
                ):
                    if verdict.tier is ModelServiceabilityTier.UNSERVICEABLE:
                        unserviceable_models.append(model)
                    elif (
                        verdict.tier is ModelServiceabilityTier.CONSTRAINED
                        and verdict.largest_fitting_max_power is not None
                    ):
                        constrained_models[model] = verdict.largest_fitting_max_power

            cards.append(
                CardSnapshot(
                    device_index=device_index,
                    device_name=device_info.device_name if device_info is not None else None,
                    kind=card_runtime.kind,
                    total_vram_mb=total_vram_mb,
                    free_vram_mb=self._process_map.get_free_vram_mb(device_index=device_index),
                    loaded_contexts=self._process_map.num_loaded_inference_processes(device_index=device_index),
                    busy_contexts=busy_contexts,
                    target_process_count=card_runtime.target_process_count,
                    max_concurrent_inference=card_runtime.max_concurrent_inference,
                    live_max_concurrent_inference=self._inference_scheduler.card_thread_limit(card_runtime),
                    jobs_completed=self._job_tracker.get_card_inference_results(fault_key),
                    residency_model=residency_model,
                    residency_phase=residency_phase,
                    unservable_models=unservable_models,
                    worst_fault_streak=worst_fault_streak,
                    unserviceable_models=unserviceable_models,
                    constrained_models=constrained_models,
                ).model_copy(update=_card_intake_snapshot_fields(intake_status.get(device_index))),
            )
        return cards

    def _enforce_alchemist_only_scale_down(self) -> None:
        """Collapse the inference fleet to one process per card once a runtime CPU-only build is detected.

        A worker whose install sentinel was never set (a manual CPU torch install) comes up sized for image
        generation. When an inference child reports a CPU-only torch build at runtime
        (``torch_build_cpu_only``), image generation is disabled and the extra contexts are reaped. No
        alchemy form runs on an inference process, so the one left per card serves nothing; it is kept
        because it is the process that made the report, and an install whose sentinel says ``cpu`` plans
        none at all (``resolve_card_concurrency``).

        Each card's ``target_process_count`` is capped at one (authoritative for recovery placement, the
        VRAM/RAM budget, and any target-based scale-up), then idle contexts are reaped toward one. The cap takes
        the minimum of the card's target and one, so a card whose slot was retired stays at zero: raising it
        would plan a lane that card already failed to start, and the collapse only ever removes lanes. Run every
        control tick while the flag is set: lowering the target happens once (idempotent thereafter), and the
        reap retries cheaply until each card is at one, so a context that was briefly mid-alchemy at detection
        is collapsed on a later tick. Busy processes are never killed.
        """
        if not self._state.torch_build_cpu_only:
            return

        if self._process_lifecycle.cap_inference_targets(per_card_limit=1):
            logger.info(
                "CPU-only torch build detected at runtime; collapsing inference processes to one per card "
                "(image generation disabled, alchemy continues).",
            )

        for index in sorted(self._card_runtimes):
            if self._process_map.num_loaded_inference_processes(device_index=index) > 1:
                self._process_lifecycle.scale_inference_processes(1, device_index=index)

    def _on_max_inference_processes_changed(self, max_inference_processes: int) -> None:
        """Mutate every cached copy of the worker-wide inference ceiling to the lifecycle's refreshed value.

        The pricing lookahead, affinity and the planned-count budget split in the scheduler and the popper read
        these copies, so a slot retired or restored at runtime changes what they plan against. The LRU capacity
        sized from the construction-time ceiling is left as it was.
        """
        self.max_inference_processes = max_inference_processes
        self._inference_scheduler.set_max_inference_processes(max_inference_processes)
        self._job_popper.set_max_inference_processes(max_inference_processes)

    def _served_workloads(self, bridge_data: reGenBridgeData) -> list[str]:
        """The workloads actually served, as sorted ``WorkloadKind`` values, for the snapshot.

        Starts from the declarative :func:`enabled_workloads` (config + install sentinel) and additionally
        drops image generation when an inference child has reported a CPU-only torch build at runtime
        (``torch_build_cpu_only``). That keeps the dashboard's mode identity truthful for a CPU torch build
        whose ``bin/backend`` sentinel was never set: it reshapes to alchemist-only just as the install
        sentinel would, matching the image popper which is already gated on the same flag.
        """
        workloads = enabled_workloads(bridge_data)
        if self._state.torch_build_cpu_only:
            workloads = workloads - {WorkloadKind.IMAGE_GENERATION}
        return [workload.value for workload in workloads]

    def _has_pipeline_work(self) -> bool:
        """Whether the worker currently holds any job or alchemy form anywhere in its pipeline.

        Drives the eligible-seconds (productive-time) clock: an empty pipeline earns no kudos regardless of
        why it is empty (idle, server maintenance, or a pause that has already drained the local queue),
        while a still-draining pipeline keeps earning kudos and so counts as productive time.
        """
        tracker = self._job_tracker
        if (
            tracker.jobs_pending_inference
            or tracker.jobs_in_progress
            or tracker.jobs_pending_safety_check
            or tracker.jobs_being_safety_checked
            or tracker.jobs_pending_post_processing
            or tracker.jobs_being_post_processed
            or tracker.jobs_pending_submit
        ):
            return True
        coordinator = self._alchemy_coordinator
        return bool(
            coordinator.num_forms_pending or coordinator.num_forms_in_flight or coordinator.num_forms_awaiting_submit,
        )

    def _build_disagg_job_stages(self) -> list[DisaggStageRow]:
        """Project the orchestrator's in-flight disaggregated jobs into wire rows for the snapshot.

        Empty when disaggregation is off or no disaggregated job is in flight (the orchestrator always
        exists, so no None-guard is needed; it simply reports no jobs). The stage is carried as its
        ``DisaggJobStage`` string value.
        """
        return [
            DisaggStageRow(
                job_id=entry.job_id,
                stage=str(entry.stage),
                process_id=entry.process_id,
                process_launch_identifier=entry.process_launch_identifier,
            )
            for entry in self._disaggregation_orchestrator.stage_snapshot()
        ]

    def _supervised_snapshot_sources(self) -> list[SupervisedProcessSnapshotSource]:
        """Return the external processes the worker supervises that project themselves as a process row.

        These are programs the worker launches but holds no pipe to, so they are deliberately absent from
        ``ProcessMap``; the dashboard sees them only through this list. Today that is the managed text
        backend, and only once the text flow has registered one.
        """
        text_backend_supervisor = self._text_backend_supervisor
        return [] if text_backend_supervisor is None else [text_backend_supervisor]

    def _managed_text_backend_tenant(self) -> ManagedVramTenant | None:
        """Return the managed text backend as a known VRAM tenant, or None while it holds no measured card.

        Only a serving backend with a measured footprint on a known card is a tenant. A relaunch replaces the
        figure when the new process is ready, and a backend that stops serving is no tenant.
        """
        supervisor = self._text_backend_supervisor
        if supervisor is None or not supervisor.is_serving:
            return None
        footprint_mb = supervisor.footprint_mb
        device_index = supervisor.device_index
        if footprint_mb is None or device_index is None:
            return None
        return ManagedVramTenant(device_index=device_index, footprint_mb=footprint_mb)

    def _supervised_process_row(self, source: SupervisedProcessSnapshotSource) -> ProcessSnapshot:
        """Return one supervised program's row, adding what only the worker's own flows can see.

        The protocol asks a supervised program for what it knows about itself, and the text backend's
        supervisor knows the process but never sees a generation. The requests in flight against it and
        the rate they are arriving at belong to the text flow, so they are handed to the row here rather
        than mirrored onto the supervisor, where a copy could go stale between snapshots.
        """
        text_backend_supervisor = self._text_backend_supervisor
        if text_backend_supervisor is not None and source is text_backend_supervisor:
            return text_backend_supervisor.to_process_snapshot(activity=self._text_backend_activity())
        return source.to_process_snapshot()

    def _text_backend_activity(self) -> TextBackendActivity:
        """Summarize what the text flow currently has in flight, for the backend's process row.

        Generating jobs are the backend's active requests and popped-but-not-yet-taken ones are its
        queue, which is the worker's own view of the queue rather than the backend's: a stock backend
        exposes no per-request depth. The rate is the most recent one any live generation reported, and
        stays None where none of them can report one, because a rate the worker guessed at would be read
        as a measurement.
        """
        rows = self._text_in_flight_rows()
        latest_rate: float | None = None
        for row in rows:
            if row.progress is not None and row.progress.tokens_per_second is not None:
                latest_rate = row.progress.tokens_per_second
        return TextBackendActivity(
            active_requests=sum(1 for row in rows if row.is_generating),
            queued_requests=sum(1 for row in rows if not row.is_generating),
            tokens_per_second=latest_rate,
        )

    # region whole-worker job counters

    # A worker's headline job figures are the whole worker's. The image job tracker records only image jobs,
    # so a worker serving alchemy or text alone would report the tracker's zero while its own counters
    # climbed. Each flow's counters keep the semantics the tracker's have, which is what makes them
    # addable, and the per-workload split stays on the ``alchemy_*``/``text_*`` fields and
    # ``workload_totals``. Defined once here because the snapshot, its stats sample and the durable run
    # record all state the same totals.

    def _terminal_jobs_every_flow(self) -> int:
        """Return terminal jobs across every workload, faults included, as the image tracker counts them.

        ``JobTracker.total_num_completed_jobs`` is a movement counter that includes faults, so each other
        flow contributes its delivered submits plus its fault reports: those two are disjoint in both flows,
        and together they are the work that reached an end.
        """
        alchemy = self._alchemy_coordinator
        text = self._text_coordinator
        terminal = self._job_tracker.total_num_completed_jobs
        terminal += alchemy.num_forms_submitted + alchemy.num_forms_faulted
        if text is not None:
            terminal += text.num_jobs_submitted + text.num_jobs_faulted
        return terminal

    def _faulted_jobs_every_flow(self) -> int:
        """Return the faults recorded across every workload this session."""
        text = self._text_coordinator
        faulted = self._job_tracker.num_jobs_faulted + self._alchemy_coordinator.num_forms_faulted
        return faulted if text is None else faulted + text.num_jobs_faulted

    def _popped_jobs_every_flow(self) -> int:
        """Return the work units popped across every workload this session, cumulative.

        Each flow counts at its own pop site, so the figure only climbs; what the worker holds right now is the
        snapshot's ``jobs_in_hand``, never this one.
        """
        text = self._text_coordinator
        popped = self._state.num_jobs_popped + self._alchemy_coordinator.num_forms_popped
        return popped if text is None else popped + text.num_jobs_popped

    def _jobs_in_hand_other_flows(self) -> int:
        """Return the work units the non-image flows currently hold, popped through to awaiting submit.

        Held and in-flight are one number for both of these flows, unlike an image job's several stages, so
        the same term serves the snapshot's queued and in-progress figures.
        """
        text = self._text_coordinator
        in_hand = self._alchemy_coordinator.num_in_flight
        return in_hand if text is None else in_hand + text.num_in_flight

    def _seconds_since_last_pop_per_flow(self, now: float) -> dict[WorkloadKind, float]:
        """Return each flow's time since its own most recent pop, leaving out flows that have not popped.

        A flow that has never popped is absent rather than zero, which a reader would take for a pop just now.
        """
        last_pop_times = {kind: flow.last_pop_time for kind, flow in self._flows.items()}
        return {kind: now - popped_at for kind, popped_at in last_pop_times.items() if popped_at}

    def _seconds_since_any_flows_last_pop(self, now: float) -> float | None:
        """Return the age of the most recent pop any flow made, or None when none has popped yet.

        Every flow asks the horde for its own work, so a worker that popped a second ago on one of them has
        popped: reading the image popper alone says "never" for the whole life of a scribe-only worker.
        """
        ages = self._seconds_since_last_pop_per_flow(now)
        return min(ages.values()) if ages else None

    # endregion

    def _build_worker_state_snapshot(self) -> WorkerStateSnapshot:
        """Assemble current worker state for the supervisor pipe (mirrors what StatusReporter prints)."""
        import horde_worker_regen

        bridge_data = self.bridge_data
        processes = [
            *(ProcessSnapshot.from_process_info(info) for info in self._process_map.values()),
            *(self._supervised_process_row(source) for source in self._supervised_snapshot_sources()),
        ]
        active_models = sorted(
            {info.loaded_horde_model_name for info in self._process_map.values() if info.loaded_horde_model_name},
        )

        run_metrics = self._run_metrics.snapshot(
            num_process_recoveries=self._process_lifecycle._num_process_recoveries,
            num_job_slowdowns=self._job_submitter.num_job_slowdowns,
            job_slowdown_events=self._process_lifecycle._num_slowdown_events,
            paging_victim_replacements=self._process_lifecycle._paging_victim_replacements,
            time_spent_no_jobs_available=self._job_popper.time_spent_no_jobs_available,
            disk_min_free_bytes=self._disk_monitor.min_free_bytes,
        )

        kudos_session = self._state.kudos_generated_this_session
        eligible_seconds = self._state.eligible_seconds_total
        # Denominate by productive seconds since the first submit, not wall-clock since process start: this
        # keeps the cold-start lead-in and idle/maintenance/drained-pause stretches out of the rate.
        kudos_per_hour = (
            kudos_session / eligible_seconds * 3600.0
            if self._state.first_kudos_event_time is not None and eligible_seconds > 0
            else None
        )

        now = time.time()
        gpu_duty_per_card = self._gpu_sampler.mean_percent_per_card(
            window_seconds=self._DUTY_CYCLE_SNAPSHOT_WINDOW_SECONDS,
        )
        gpu_busy_per_card = self._gpu_sampler.busy_fraction_per_card(
            window_seconds=self._DUTY_CYCLE_SNAPSHOT_WINDOW_SECONDS,
        )
        # Reduce from the per-card figures already computed rather than re-walking each card's buffer.
        gpu_utilization_mean_percent = mean_across_cards(gpu_duty_per_card.values())
        gpu_utilization_busy_fraction = mean_across_cards(gpu_busy_per_card.values())
        # The text flow is registered only for a scribe worker, so everything about the text backend is
        # unknown (rather than zero) on a worker that never had one. Its advertisement is what the
        # readiness gate established the backend can serve, so it is also the readiness signal.
        text_coordinator = self._text_coordinator
        text_advertisement = text_coordinator.advertisement if text_coordinator is not None else None
        text_jobs_in_flight = text_coordinator.num_in_flight if text_coordinator is not None else 0
        text_jobs_submitted = text_coordinator.num_jobs_submitted if text_coordinator is not None else 0
        text_jobs_faulted = text_coordinator.num_jobs_faulted if text_coordinator is not None else 0
        jobs_submitted_total = self._terminal_jobs_every_flow()
        jobs_faulted_total = self._faulted_jobs_every_flow()
        jobs_in_hand_other_flows = self._jobs_in_hand_other_flows()
        seconds_since_last_pop = self._seconds_since_any_flows_last_pop(now)
        api_messages: list[str] = []
        for api_message in self._job_popper.api_messages_received.values():
            if api_message.message_text:
                api_messages.append(api_message.message_text)

        recent_jobs: list[RecentJobRecord] = []
        for job in run_metrics.jobs[-RECENT_JOBS_IN_SNAPSHOT:]:
            job_baseline = self._safe_model_baseline(job.model_name)
            recent_jobs.append(
                RecentJobRecord.from_metrics_record(
                    job,
                    baseline=job_baseline,
                    sampler=self._sampler_summary(job.sampler_name, job_baseline),
                ),
            )
        orchestration_intent = self._build_orchestration_intent()
        process_state_summary = " ".join(
            f"{process.process_type.lower()}#{process.process_id}={process.last_process_state}"
            for process in processes
        )
        maintenance_mode = (
            self._state.last_pop_maintenance_mode or self._state.supervisor_paused or self._state.self_throttle_paused
        )
        slot_duty_totals, slot_duty_capacity, dispatch_hold_bucket = self._inference_scheduler.slot_duty_snapshot()
        device_reading = self.latest_device_reading()
        reading_shadow = self.device_reading_shadow()
        whole_card_residency = self._whole_card_residency_status()
        card_intake_status = self._job_popper.card_intake_status(now=now)

        stats_sample = self._run_metrics.record_stats_sample(
            StatsSample(
                timestamp=now,
                jobs_submitted=jobs_submitted_total,
                jobs_faulted=jobs_faulted_total,
                kudos_per_hour=kudos_per_hour,
                kudos_this_session=kudos_session,
                eligible_seconds_total=eligible_seconds,
                gpu_duty_percent=gpu_utilization_mean_percent,
                gpu_busy_fraction=gpu_utilization_busy_fraction,
                pending_megapixelsteps=self._job_tracker.get_pending_megapixelsteps(),
                image_jobs_undispatched=self._job_tracker.image_jobs_undispatched,
                jobs_pending_inference=len(self._job_tracker.jobs_pending_inference),
                jobs_in_progress=len(self._job_tracker.jobs_in_progress) + jobs_in_hand_other_flows,
                jobs_pending_safety_check=len(self._job_tracker.jobs_pending_safety_check),
                jobs_being_safety_checked=len(self._job_tracker.jobs_being_safety_checked),
                jobs_pending_submit=len(self._job_tracker.jobs_pending_submit),
                time_spent_no_jobs_available=self._job_popper.time_spent_no_jobs_available,
                num_process_recoveries=self._process_lifecycle._num_process_recoveries,
                num_job_slowdowns=self._job_submitter.num_job_slowdowns,
                alchemy_forms_pending=self._alchemy_coordinator.num_forms_pending,
                alchemy_forms_in_flight=self._alchemy_coordinator.num_forms_in_flight,
                alchemy_forms_awaiting_submit=self._alchemy_coordinator.num_forms_awaiting_submit,
                alchemy_total_submitted=self._alchemy_coordinator.num_forms_submitted,
                alchemy_total_faulted=self._alchemy_coordinator.num_forms_faulted,
                process_state_summary=process_state_summary,
                orchestration_intent_summary=orchestration_intent.summary,
                orchestration_next_action=orchestration_intent.next_action,
                orchestration_why=orchestration_intent.why,
                orchestration_raw_gate=orchestration_intent.raw_gate,
                maintenance_mode=maintenance_mode,
                self_throttle_paused=self._state.self_throttle_paused,
                supervisor_paused=self._state.supervisor_paused,
                last_pop_maintenance_mode=self._state.last_pop_maintenance_mode,
                worker_details_maintenance=self._worker_details_maintenance,
                in_error_backoff=self._job_popper._pop_throttler.is_in_error_backoff,
                last_pop_no_jobs_available=self._state.pop_no_jobs_evidence_fresh(now),
                last_pop_skipped_reasons=dict(self._state.last_pop_skipped_reasons),
                last_reduced_pop_skipped_reasons=dict(self._state.last_reduced_pop_skipped_reasons),
                last_reduced_pop_max_power=self._state.last_reduced_pop_max_power,
                churn_counts={kind: len(times) for kind, times in run_metrics.churn_event_times.items()},
                slot_duty_totals=slot_duty_totals,
                slot_duty_capacity=slot_duty_capacity,
                dispatch_hold_bucket=dispatch_hold_bucket,
                device_free_mb=None if device_reading is None else device_reading.free_mb,
                device_free_provenance=None if device_reading is None else device_reading.provenance.value,
                device_free_child_reported_mb=reading_shadow.child_reported_free_mb,
                device_free_ledger_capped_mb=reading_shadow.ledger_capped_free_mb,
                device_free_adapter_counter_mb=reading_shadow.adapter_counter_free_mb,
                standing_pop_claims=self._standing_pop_claim_samples(whole_card_residency),
                card_intake=_card_intake_samples(card_intake_status),
            ),
        )
        latest_stats_sample = stats_sample or self._run_metrics.latest_stats_sample()

        capacity_settings = self._capacity_workload_settings()
        config = WorkerConfigSummary(
            dreamer_name=bridge_data.dreamer_worker_name,
            dreamer=bridge_data.dreamer,
            alchemist_name=bridge_data.alchemist_name,
            worker_version=horde_worker_regen.__version__,
            horde_username=self.user_info.username if self.user_info is not None else None,
            num_models=capacity_settings.num_models,
            custom_models=bool(bridge_data.custom_models),
            custom_models_ready=len(bridge_data.custom_model_ready_names),
            custom_models_configured=bridge_data.custom_model_configured_count,
            custom_model_issues=bridge_data.custom_model_issue_summaries,
            max_power=capacity_settings.max_power,
            max_threads=capacity_settings.max_threads,
            configured_max_threads=bridge_data.max_threads,
            max_threads_ceiling=self._runtime_config.max_threads_ceiling,
            queue_size=capacity_settings.queue_size,
            standby_job_when_busy=bridge_data.standby_job_when_busy,
            max_batch=capacity_settings.max_batch,
            safety_on_gpu=capacity_settings.safety_on_gpu,
            allow_img2img=capacity_settings.allow_img2img,
            allow_lora=capacity_settings.allow_lora,
            effective_allow_lora=(
                capacity_settings.allow_lora
                and not self._model_availability.background_download_active
                and not self._state.lora_disk_exhausted
            ),
            allow_controlnet=capacity_settings.allow_controlnet,
            allow_sdxl_controlnet=capacity_settings.allow_sdxl_controlnet,
            allow_post_processing=capacity_settings.allow_post_processing,
            high_performance_mode=capacity_settings.high_performance_mode,
            moderate_performance_mode=capacity_settings.moderate_performance_mode,
            extra_slow_worker=capacity_settings.extra_slow_worker,
            alchemist=capacity_settings.alchemist,
            alchemy_concurrent=capacity_settings.alchemy_concurrent,
            alchemy_max_concurrency=capacity_settings.alchemy_max_concurrency,
            alchemy_vram_headroom_mb=capacity_settings.alchemy_vram_headroom_mb,
            alchemy_caption_enabled=bridge_data.alchemy_caption_enabled,
            alchemy_forms=list(capacity_settings.alchemy_forms),
            config_fingerprint=capacity_workload_fingerprint(capacity_settings),
            scribe=bridge_data.scribe,
            scribe_name=bridge_data.scribe_name if bridge_data.scribe else None,
            text_stall_seconds=bridge_data.text_stall_seconds,
            text_backend_ready_patience_seconds=READY_SLOW_START_NOTICE_SECONDS,
            text_backend_managed=self._text_backend_is_managed(),
        )

        return WorkerStateSnapshot(
            capacity_change=self._capacity_change,
            config_revision=self._config_revision,
            session_start_time=self.session_start_time,
            shutting_down=self._state.shutting_down,
            maintenance_mode=maintenance_mode,
            self_throttle_paused=self._state.self_throttle_paused,
            supervisor_paused=self._state.supervisor_paused,
            last_pop_maintenance_mode=self._state.last_pop_maintenance_mode,
            worker_details_maintenance=self._worker_details_maintenance,
            worker_details_paused=self._worker_details_paused,
            worker_details_by_workload=dict(self._worker_details_by_workload),
            too_many_consecutive_failed_jobs=self._state.too_many_consecutive_failed_jobs,
            gpu_torch_incompatible=self._state.gpu_torch_incompatible,
            gpu_torch_incompatible_reason=(self._state.gpu_torch_incompatible_reason or None),
            accelerator_unusable=self._state.accelerator_unusable,
            accelerator_unusable_reason=(self._state.accelerator_unusable_reason or None),
            torch_build_cpu_only=self._state.torch_build_cpu_only,
            torch_build_cpu_only_reason=(self._state.torch_build_cpu_only_reason or None),
            post_processing_disabled=self._state.post_processing_disabled_by_breaker,
            post_processing_disabled_reason=(self._state.post_processing_disabled_reason or None),
            post_processing_offered=self._state.post_processing_offered,
            post_processing_offer_withheld_reason=(self._state.post_processing_offer_withheld_reason or None),
            worker_registered=self.user_info is not None,
            user_info_failed=self._user_info_failed,
            user_info_failed_reason=self._user_info_failed_reason,
            in_error_backoff=self._job_popper._pop_throttler.is_in_error_backoff,
            consecutive_failed_jobs=self._state.consecutive_failed_jobs,
            seconds_since_last_pop=seconds_since_last_pop,
            seconds_since_last_pop_per_workload=self._seconds_since_last_pop_per_flow(now),
            pop_gate=self._state.last_pop_gate,
            pop_gate_since=self._state.pop_gate_held_since(),
            pop_liveness=self._pop_liveness_verdict(now),
            last_pop_no_jobs_available=self._state.pop_no_jobs_evidence_fresh(now),
            last_pop_skipped_reasons=dict(self._state.last_pop_skipped_reasons),
            last_reduced_pop_skipped_reasons=dict(self._state.last_reduced_pop_skipped_reasons),
            last_reduced_pop_max_power=self._state.last_reduced_pop_max_power,
            api_messages=api_messages,
            config=config,
            processes=processes,
            num_jobs_popped=self._popped_jobs_every_flow(),
            jobs_in_hand=self.num_jobs_total + jobs_in_hand_other_flows,
            num_jobs_submitted=jobs_submitted_total,
            num_jobs_faulted=jobs_faulted_total,
            num_job_slowdowns=self._job_submitter.num_job_slowdowns,
            num_process_recoveries=self._process_lifecycle._num_process_recoveries,
            last_process_recovery_time=self._process_lifecycle._last_process_recovery_time,
            last_process_recovery_lane=(
                last_recovery_lane.display_name
                if (last_recovery_lane := self._process_lifecycle._last_process_recovery_lane) is not None
                else None
            ),
            num_lane_start_failures=self._process_lifecycle._num_lane_start_failures,
            pending_megapixelsteps=self._job_tracker.get_pending_megapixelsteps(),
            jobs_pending_inference=len(self._job_tracker.jobs_pending_inference),
            jobs_in_progress=len(self._job_tracker.jobs_in_progress) + jobs_in_hand_other_flows,
            jobs_pending_safety_check=len(self._job_tracker.jobs_pending_safety_check),
            jobs_being_safety_checked=len(self._job_tracker.jobs_being_safety_checked),
            jobs_pending_post_processing=len(self._job_tracker.jobs_pending_post_processing),
            jobs_being_post_processed=len(self._job_tracker.jobs_being_post_processed),
            jobs_pending_submit=len(self._job_tracker.jobs_pending_submit),
            time_spent_no_jobs_available=self._job_popper.time_spent_no_jobs_available,
            kudos_per_hour=kudos_per_hour,
            kudos_this_session=kudos_session,
            eligible_seconds_total=eligible_seconds,
            active_models=active_models,
            gpu_utilization_mean_percent=gpu_utilization_mean_percent,
            gpu_utilization_busy_fraction=gpu_utilization_busy_fraction,
            gpu_utilization_samples=self._gpu_sampler.sample_count,
            gpu_utilization_mean_percent_per_card=gpu_duty_per_card,
            gpu_utilization_busy_fraction_per_card=gpu_busy_per_card,
            gpu_utilization_samples_per_card=self._gpu_sampler.sample_count_per_card(),
            vram_high_water_mb_per_process=run_metrics.vram_used_high_water_mb_per_process,
            ram_high_water_mb_per_process=run_metrics.ram_used_high_water_mb_per_process,
            disk_free_bytes=dict(self._disk_monitor.current_free_bytes),
            recent_jobs=recent_jobs,
            recent_events=self._run_metrics.recent_events(),
            latest_stats_sample=latest_stats_sample,
            stats_model_rollups=self._run_metrics.model_rollups(),
            stats_baseline_rollups=self._run_metrics.baseline_rollups(),
            stats_form_rollups=self._run_metrics.form_rollups(),
            card_earning=self._current_card_earning_snapshot(),
            startup_context_readings=self._current_startup_context_readings(bridge_data),
            stats_export=self._run_metrics.stats_export_state(),
            stats_history_backfill=self._run_metrics.stats_history_backfill(),
            downloads=self._model_availability.status,
            download_plan=self._download_coordinator.get_download_plan_summary(),
            feature_readiness=self._build_feature_readiness_summary(bridge_data),
            lora_pops_blocked_by_downloads=(
                bridge_data.allow_lora and self._model_availability.background_download_active
            ),
            lora_pops_blocked_by_disk=(bridge_data.allow_lora and self._state.lora_disk_exhausted),
            alchemy_forms_pending=self._alchemy_coordinator.num_forms_pending,
            alchemy_forms_in_flight=self._alchemy_coordinator.num_forms_in_flight,
            alchemy_forms_awaiting_submit=self._alchemy_coordinator.num_forms_awaiting_submit,
            alchemy_total_submitted=self._alchemy_coordinator.num_forms_submitted,
            alchemy_total_faulted=self._alchemy_coordinator.num_forms_faulted,
            text_jobs_in_flight=text_jobs_in_flight,
            text_total_submitted=text_jobs_submitted,
            text_total_faulted=text_jobs_faulted,
            text_backend_ready=text_coordinator.backend_ready if text_coordinator is not None else False,
            text_model_name=text_advertisement.model_name if text_advertisement is not None else None,
            text_context_length=text_advertisement.max_context_length if text_advertisement is not None else None,
            text_max_length=text_advertisement.max_length if text_advertisement is not None else None,
            text_backend_not_ready_since=(
                text_coordinator.backend_not_ready_since if text_coordinator is not None else None
            ),
            text_backend_credentials_refused=(
                text_coordinator.credentials_refused if text_coordinator is not None else False
            ),
            workload_totals={
                workload: WorkloadTotalsSnapshot(
                    completed=totals.completed,
                    faulted=totals.faulted,
                    kudos=totals.kudos,
                    mean_generated_tokens=totals.mean_generated_tokens,
                )
                for workload, totals in run_metrics.workload_totals.items()
            },
            snapshot_interval_seconds=self._supervisor_publish_floor_interval,
            enabled_workloads=sorted(self._served_workloads(bridge_data)),
            pending_jobs=self._build_pending_jobs_list(),
            orchestration_intent=orchestration_intent,
            work_ledger=self._build_work_ledger(recent_jobs),
            disagg_job_stages=self._build_disagg_job_stages(),
            whole_card_residency=whole_card_residency,
            pop_governors=self._pop_governors_status(),
            scheduling_governance=self._scheduling_governance_status(),
            per_card=self._build_card_snapshots(card_intake_status),
            system_memory=SystemMemorySnapshot.from_summary(self._sample_system_memory()),
            model_pool=self._model_pool_status(),
        )

    def _build_feature_readiness_summary(self, bridge_data: reGenBridgeData) -> FeatureReadinessSummary:
        """Build the per-feature readiness shown in the TUI, matching the pop gate's offer decision.

        The gated rows fuse the (post-coercion) opt-in flag, the live dependency probe, and the on-disk
        presence reported by the download process; the informational rows surface LoRA and safety, which
        keep their own gating. Built from the same inputs the pop gate uses, so the table never disagrees
        with what the worker actually advertises.
        """
        from horde_worker_regen.capabilities import (
            controlnet_available,
            controlnet_install_hint,
            post_processing_install_hint,
            strip_background_available,
        )

        availability = self._model_availability
        controlnet_deps = controlnet_available()
        post_processing_deps = strip_background_available()
        controlnet_hint = controlnet_install_hint() if not controlnet_deps else ""
        post_processing_hint = post_processing_install_hint() if not post_processing_deps else ""

        gated = build_feature_readiness(
            {
                GatedFeature.CONTROLNET: FeatureInputs(
                    enabled=bridge_data.allow_controlnet,
                    present=availability.controlnet_present,
                    deps_available=controlnet_deps,
                    deps_hint=controlnet_hint,
                    failed=availability.controlnet_failed,
                    failed_detail=CONTROLNET_ANNOTATOR_FAILED_DETAIL,
                ),
                GatedFeature.SDXL_CONTROLNET: FeatureInputs(
                    enabled=bridge_data.allow_sdxl_controlnet,
                    present=availability.sdxl_controlnet_present,
                    deps_available=controlnet_deps,
                    deps_hint=controlnet_hint,
                    failed=availability.controlnet_failed,
                    failed_detail=CONTROLNET_ANNOTATOR_FAILED_DETAIL,
                ),
                GatedFeature.POST_PROCESSING: FeatureInputs(
                    enabled=bridge_data.allow_post_processing,
                    present=availability.post_processing_present,
                    deps_available=post_processing_deps,
                    deps_hint=post_processing_hint,
                ),
            },
        )

        informational = [
            self._lora_info_row(bridge_data),
            self._safety_info_row(),
        ]
        return FeatureReadinessSummary(gated=list(gated), informational=informational)

    def _lora_info_row(self, bridge_data: reGenBridgeData) -> FeatureInfoRow:
        """Read-only LoRA readiness: enabled, or paused by the download/disk guards (its own gating)."""
        if not bridge_data.allow_lora:
            return FeatureInfoRow(label="LoRA", status="not enabled in config", ok=False)
        if self._state.lora_disk_exhausted:
            return FeatureInfoRow(label="LoRA", status="paused: low disk on the LoRA volume", ok=False)
        if self._model_availability.background_download_active:
            return FeatureInfoRow(label="LoRA", status="paused while models download", ok=False)
        return FeatureInfoRow(label="LoRA", status="enabled (fetched per job)", ok=True)

    def _safety_info_row(self) -> FeatureInfoRow:
        """Read-only safety-model readiness: present, downloading (with progress), or failed (with the reason).

        No image job can be submitted without these models, so a row reading "unavailable (see logs)" sends
        the operator to a subprocess log to learn something the parent already has. The download process
        records both the live transfer and the reason an attempt failed against the ``safety models``
        feature; both are read back here so the readiness table states what is happening.
        """
        if self._model_availability.safety_present:
            return FeatureInfoRow(label="Safety models", status="present", ok=True)

        status = self._model_availability.status
        if status is not None:
            in_flight = status.active or ([status.current] if status.current is not None else [])
            for item in in_flight:
                if item.feature != FEATURE_SAFETY:
                    continue
                percent = item.percent
                progress = f"downloading ({percent:.0f}%)" if percent is not None else "downloading"
                return FeatureInfoRow(label="Safety models", status=progress, ok=False)
            for failure in status.failures:
                if failure.feature == FEATURE_SAFETY:
                    return FeatureInfoRow(
                        label="Safety models",
                        status=f"download failed: {failure.reason}",
                        ok=False,
                    )

        if self._model_availability.safety_attempted:
            return FeatureInfoRow(label="Safety models", status="unavailable (see logs)", ok=False)
        return FeatureInfoRow(label="Safety models", status="verifying / downloading", ok=False)

    def build_run_record(self) -> WorkerRunRecord:
        """Return a durable summary of this worker session for app-state persistence.

        Read after the main loop ends (the counters remain valid on the manager). ``clean_exit`` is
        False when the session tripped the consecutive-failure circuit breaker or needed terminal recovery,
        either of which flags a bad run and disqualifies the active config from being recorded as known-good.
        The job counts are the whole worker's: a session is judged productive by whether work was delivered,
        and a scribe-only or alchemist-only worker delivers none of it through the image job tracker.
        """
        import horde_worker_regen

        ended_at = time.time()
        return WorkerRunRecord(
            started_at=self.session_start_time,
            ended_at=ended_at,
            duration_seconds=max(0.0, ended_at - self.session_start_time),
            worker_version=horde_worker_regen.__version__,
            jobs_submitted=self._terminal_jobs_every_flow(),
            jobs_faulted=self._faulted_jobs_every_flow(),
            kudos_this_session=self._state.kudos_generated_this_session,
            clean_exit=(
                not self._state.too_many_consecutive_failed_jobs
                and self._recovery_disposition is RecoveryDisposition.CONTINUE_IN_PROCESS
            ),
        )

    def _capacity_workload_settings(self) -> CapacityWorkloadSettings:
        """Return the live capacity and workload settings.

        The snapshot's config summary and the fingerprint are both built from this one reading, so the two do
        not drift apart. ``max_threads`` is the live cap, so the supervisor's concurrency and capacity commands
        change it as a reload does.
        """
        bridge_data = self.bridge_data
        cards = sorted(self._card_runtimes.items())
        models = tuple((index, tuple(sorted(set(effective_image_models(card.config))))) for index, card in cards)
        return CapacityWorkloadSettings(
            num_models=len(self._fleet_image_models()),
            standby_job_when_busy=bridge_data.standby_job_when_busy,
            card_models=models,
            card_profiles=tuple(
                CardWorkloadSettings(
                    device_index=index,
                    provisioned_threads=card.max_concurrent_inference,
                    max_threads=card.config.max_threads,
                    queue_size=card.config.queue_size,
                    max_power=card.config.max_power,
                    max_batch=card.config.max_batch,
                    safety_on_gpu=card.config.safety_on_gpu,
                    allow_img2img=card.config.allow_img2img,
                    allow_inpainting=card.config.allow_inpainting,
                    allow_lora=card.config.allow_lora,
                    allow_controlnet=card.config.allow_controlnet,
                    allow_sdxl_controlnet=card.config.allow_sdxl_controlnet,
                    allow_post_processing=card.config.allow_post_processing,
                )
                for index, card in cards
            ),
            max_power=bridge_data.max_power,
            max_threads=self.max_concurrent_inference_processes,
            queue_size=bridge_data.queue_size,
            max_batch=bridge_data.max_batch,
            safety_on_gpu=bridge_data.safety_on_gpu,
            allow_img2img=bridge_data.allow_img2img,
            allow_lora=bridge_data.allow_lora,
            allow_controlnet=bridge_data.allow_controlnet,
            allow_sdxl_controlnet=bridge_data.allow_sdxl_controlnet,
            allow_post_processing=bridge_data.allow_post_processing,
            high_performance_mode=bridge_data.high_performance_mode,
            moderate_performance_mode=bridge_data.moderate_performance_mode,
            extra_slow_worker=bridge_data.extra_slow_worker,
            alchemist=bridge_data.alchemist,
            alchemy_concurrent=bridge_data.alchemy_allow_concurrent,
            alchemy_max_concurrency=bridge_data.alchemy_max_concurrency,
            alchemy_vram_headroom_mb=bridge_data.alchemy_vram_headroom_mb,
            alchemy_forms=tuple(bridge_data.forms) if bridge_data.forms else tuple(DEFAULT_ALCHEMY_FORMS),
            whole_card_claim_always=bridge_data.whole_card_claim_policy is WholeCardClaimPolicy.ALWAYS,
        )

    def _capacity_workload_fingerprint(self) -> str:
        """Return the fingerprint of the live capacity and workload settings."""
        return capacity_workload_fingerprint(self._capacity_workload_settings())

    def _restart_card_earning_window_if_changed(self) -> None:
        """Mutate the card earning window to start over when the live capacity or workload settings changed.

        Called once per control tick, because a reload and the supervisor's concurrency and capacity commands
        all move the settings, and one read here covers every path.
        """
        self._card_earning.restart_window_if_changed(self._capacity_workload_settings())

    def _current_card_earning_snapshot(self) -> CardEarningSnapshot:
        """Return the snapshot's card earning figures, read again when they are stale or the window restarted.

        The figures are reused for :attr:`_CARD_EARNING_SNAPSHOT_REFRESH_SECONDS`, because the read is too slow to
        repeat at the snapshot's rate.
        """
        now = time.time()
        last_restart = self._card_earning.last_restart
        cached = self._card_earning_snapshot_cache
        fresh = now - self._card_earning_snapshot_built_at < self._CARD_EARNING_SNAPSHOT_REFRESH_SECONDS
        if cached is not None and fresh and last_restart is self._card_earning_snapshot_restart:
            return cached
        built = self._card_earning_snapshot(self._card_earning)
        self._card_earning_snapshot_cache = built
        self._card_earning_snapshot_built_at = now
        self._card_earning_snapshot_restart = last_restart
        return built

    def _current_startup_context_readings(self, bridge_data: reGenBridgeData) -> list[StartupContextReading]:
        """Return the snapshot's startup context measurements, built again only when the override setting moved.

        The measurements are fixed for the session. ``vram_per_process_overhead_mb`` reloads with the config, so
        the cached list is rebuilt when its value changes.

        Args:
            bridge_data: The live config, which holds ``vram_per_process_overhead_mb``.
        """
        override_value = config_number(bridge_data.vram_per_process_overhead_mb)
        override_mb = int(override_value) if override_value is not None and override_value > 0 else None
        cached = self._startup_context_readings_cache
        if cached is not None and override_mb == self._startup_context_readings_override_mb:
            return cached
        built = startup_context_readings(self._startup_context_selections, first_context_override_mb=override_mb)
        self._startup_context_readings_cache = built
        self._startup_context_readings_override_mb = override_mb
        return built

    @staticmethod
    def _card_earning_snapshot(card_earning: CardEarningAccumulator) -> CardEarningSnapshot:
        """Return the earning window's figures for the supervisor snapshot, bands and verdicts computed here.

        The rows are ranked by attributed card seconds and cut at :data:`EARNING_ROWS_IN_SNAPSHOT`, so a worker
        that served many models keeps the rows with the most card time.
        """
        window = card_earning.read_window()
        rows: list[CardEarningRow] = []
        for (device_index, model), rate in window.rates.items():
            model_band = rate_95_band(
                rate=rate.model_kudos_per_second,
                standard_error=rate.model_standard_error,
                readings=rate.model_buckets,
            )
            rest_band = rate_95_band(
                rate=rate.rest_kudos_per_second,
                standard_error=rate.rest_standard_error,
                readings=rate.rest_buckets,
            )
            rows.append(
                CardEarningRow(
                    device_index=device_index,
                    model=model,
                    model_kudos_per_second=rate.model_kudos_per_second,
                    model_band_low=model_band.low if model_band is not None else None,
                    model_band_high=model_band.high if model_band is not None else None,
                    rest_kudos_per_second=rate.rest_kudos_per_second,
                    rest_band_low=rest_band.low if rest_band is not None else None,
                    rest_band_high=rest_band.high if rest_band is not None else None,
                    jobs=rate.jobs,
                    model_buckets=rate.model_buckets,
                    rest_buckets=rate.rest_buckets,
                    attributed_card_seconds=rate.model_seconds,
                    claim_seconds=rate.claim_seconds,
                    kudos_gap_to_rest=(
                        (rate.rest_kudos_per_second - rate.model_kudos_per_second) * rate.model_seconds
                        if rate.rest_kudos_per_second is not None and rate.model_kudos_per_second is not None
                        else None
                    ),
                    verdict=pop_claim_value_verdict(rate).value,
                ),
            )
        rows.sort(key=lambda row: (-row.attributed_card_seconds, row.device_index, row.model))
        last_restart = window.last_restart
        return CardEarningSnapshot(
            rows=rows[:EARNING_ROWS_IN_SNAPSHOT],
            rows_omitted=max(0, len(rows) - EARNING_ROWS_IN_SNAPSHOT),
            cards=[
                CardEarningCardRow(
                    device_index=card.device_index,
                    wall_seconds=card.wall_seconds,
                    attributed_seconds=card.attributed_seconds,
                    unattributed_seconds=card.unattributed_seconds,
                )
                for card in window.cards
            ],
            window_started_at=window.started_at,
            last_restart=(
                CardEarningWindowRestart(
                    at=last_restart.at,
                    changed_settings=(
                        list(last_restart.changed_settings) if last_restart.changed_settings is not None else None
                    ),
                )
                if last_restart is not None
                else None
            ),
            verdict_min_jobs=POP_CLAIM_VALUE_MIN_JOBS,
        )

    def _apply_reloaded_bridge_data(self, bridge_data: reGenBridgeData) -> None:
        """Swap in freshly-loaded bridge data and re-derive dependent state."""
        previous_effective = self._runtime_config.effective_max_threads
        previously_configured = set(self._fleet_image_models())
        previous_download_flags = self._download_coordinator.download_process_flags()

        previous_custom_models = [definition.model_dump() for definition in self.bridge_data.custom_models]
        reloaded_custom_models = [definition.model_dump() for definition in bridge_data.custom_models]
        bridge_data.inherit_custom_model_runtime(self.bridge_data)
        if reloaded_custom_models != previous_custom_models:
            logger.warning(
                "custom_models changed in bridgeData.yaml; keeping the running custom registry and offer "
                "unchanged until the worker restarts.",
            )

        self.bridge_data = bridge_data
        coerce_bridge_data_to_capabilities(self.bridge_data)
        new_effective = self._runtime_config.effective_max_threads
        if new_effective != previous_effective:
            logger.info(
                f"Concurrent-inference cap changed {previous_effective} -> {new_effective} "
                f"from {BRIDGE_CONFIG_FILENAME}.",
            )
        if self.bridge_data.max_threads > self._max_concurrent_inference_processes:
            logger.warning(
                f"max_threads={self.bridge_data.max_threads} exceeds this session's ceiling of "
                f"{self._max_concurrent_inference_processes} (capped to {new_effective}); "
                "restart the worker to raise the ceiling.",
            )
        logger.debug(f"Custom models: {self.bridge_data.custom_models}")

        self._refresh_card_configs()
        logger.debug(f"Models to load: {self._fleet_image_models()}")

        self._process_lifecycle.set_download_controls(
            paused=self.bridge_data.downloads_paused,
            rate_limit_kbps=self.bridge_data.download_rate_limit_kbps or 0,
            max_parallel_downloads=self.bridge_data.download_max_parallel_downloads,
            per_host_concurrency=self.bridge_data.download_per_host_concurrency,
            connections_per_file=self.bridge_data.download_connections_per_file,
            priority_policy=self.bridge_data.download_priority_policy,
        )
        self._download_coordinator.reconcile_downloads(
            run_aux_if_incomplete=False,
            previously_configured=previously_configured,
        )
        self._download_coordinator.forward_download_gating_if_changed(previous_download_flags)
        self._config_revision += 1

    def _refresh_card_configs(self) -> None:
        """Re-derive each driven card's effective config from the current bridge data.

        Card eligibility (max_pixels, the ``allow_*`` feature flags, nsfw, served models) is decided against
        :attr:`CardRuntime.config`, while the popper advertises from live bridge data. If the card configs
        stayed at their startup values, a reload that raises a limit or enables a feature would have the
        worker accept jobs it then hard-faults as ineligible, which the horde sees as dropped generations and
        which feeds the worker's own failure breakers.

        Config only: the card's concurrency primitives, clearance controllers, and process counts are sized
        for this session and must not move under a running pool. The runtime map is mutated in place because
        the popper, scheduler, and lifecycle manager hold the same dict.
        """
        if not self._card_runtimes:
            return
        refreshed = resolve_all_effective_gpu_configs(self.bridge_data, sorted(self._card_runtimes))
        for index, card in list(self._card_runtimes.items()):
            self._card_runtimes[index] = dataclasses.replace(card, config=refreshed[index])

    def _handle_exception(self, task: asyncio.Task[None]) -> None:
        """Supervise a finished main-loop task; shut down gracefully if one ends unexpectedly.

        Each main-loop coroutine is meant to run for the worker's whole life. If one finishes while
        the worker is not already shutting down, whether by raising or by returning early, the
        worker would otherwise limp on with a dead loop (e.g. jobs popped but never submitted, which
        orphans them). Instead, initiate a graceful shutdown so in-flight work drains and any
        supervising frontend relaunches us.

        This runs on the event-loop thread, so it must not block or ``sys.exit``: setting the
        shutdown flag lets the existing drain-and-exit path run, bounded by the timed-shutdown
        backstop.
        """
        if task.cancelled():
            return

        ex = task.exception()

        if self._state.shutting_down or self._state.shut_down:
            if ex is not None:
                logger.debug(f"main loop task ended during shutdown: {ex}")
            return

        if ex is not None:
            # Format the traceback from the exception object directly. This is a done-callback, not an
            # ``except`` block, so there is no active exception for ``logger.exception()`` to pick up;
            # calling it here logged only the (often empty) message and silently dropped the traceback,
            # which made a crashing main-loop task nearly impossible to diagnose.
            import traceback

            tb_text = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))
            logger.error(f"main loop task ended unexpectedly: {ex!r}\n{tb_text}")
        else:
            logger.error("A main loop task returned unexpectedly while the worker was running; shutting down.")

        self._shutdown()
        self._start_timed_shutdown()

    async def _supervisor_liveness_heartbeat(self) -> None:
        """Heartbeat the supervisor channel every second for as long as the event loop schedules timers.

        Runs as its own task so liveness reflects the loop's ability to run scheduled work at all: the
        signal the supervisor's frozen-parent detection needs. The control loop's own per-tick heartbeat
        cannot carry that meaning, because one tick's body may legitimately span a long message drain.
        """
        while not self._state.shut_down:
            supervisor = self._supervisor
            if supervisor is not None:
                supervisor.note_alive()
            await asyncio.sleep(1.0)

    async def _main_loop(self) -> None:
        aiohttp_session = ClientSession(requote_redirect_url=False)

        from horde_worker_regen.telemetry import instrument_aiohttp_client

        instrument_aiohttp_client()

        horde_session = AIHordeAPIAsyncClientSession(
            aiohttp_session=aiohttp_session,
            apikey=self.bridge_data.api_key,
        )

        self._api_sessions.set_aiohttp_session(aiohttp_session)
        self._api_sessions.set_horde_client_session(horde_session)

        async with aiohttp_session, horde_session:  # pyrefly: ignore
            # The per-workload flows (image generation, alchemy) are launched uniformly from the flow
            # registry; each flow owns its own pop/dispatch/submit loops. The image flow internally
            # supervises the job popper and submitter, carrying the same per-loop shutdown supervision
            # they had as top-level tasks (see ImageGenerationCoordinator.run).
            coroutines = [
                self._process_control_loop(),
                self._api_get_user_info_loop(),
                self._periodic_update_check_loop(),
                self._periodic_server_capabilities_loop(),
                *(flow.run() for flow in self._flows.values()),
            ]
            if self._supervisor is not None:
                # Liveness must track the event loop's health, not the control loop's tick boundary: a
                # long busy tick (heavy message drain) starves a per-tick heartbeat and reads as a frozen
                # parent to the supervisor, while a genuinely dead loop must still trip it. A dedicated
                # 1s task heartbeats between the busy tick's own awaits, so only real loop death alarms.
                coroutines.append(self._supervisor_liveness_heartbeat())
            if not self.bridge_data.dry_run_skip_api:
                # The fixed pool ranks against live horde demand. The loop itself follows the live
                # model_pool.enabled flag (so a mid-session hot-reload enable starts polling without a
                # restart); only dry-run is excluded outright, since it has no API session to query.
                coroutines.append(self._model_demand_poller_loop())
            if not self.bridge_data._loaded_from_env_vars:
                coroutines.append(self._bridge_data_reloader.bridge_data_loop())
            if not self.bridge_data.dry_run_skip_api:
                # Scheduled whether or not the role is on: it waits for the live config to ask for a
                # managed backend, so enabling `scribe` by hot reload launches one without a restart.
                coroutines.append(self._run_text_backend_supervisor())

            tasks = [asyncio.create_task(coro) for coro in coroutines]
            for task in tasks:
                task.add_done_callback(self._handle_exception)

            # The control loop owns the drain and the final child reap. Once it has proved every child dead
            # and set ``shut_down``, no sibling owns useful cleanup any longer. Cancel those siblings so a
            # request already blocked in network I/O cannot pin the gathered task group (and therefore the
            # worker process) after teardown has completed.
            tasks[0].add_done_callback(lambda _task: self._cancel_main_loop_siblings(tasks))

            # return_exceptions=True so one failing loop does not cancel its siblings mid-flight:
            # _handle_exception has already initiated a graceful shutdown, and we want the other
            # loops (notably the submitter) to keep draining in-flight work until done.
            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)

                if not self._state.shut_down:
                    self._shutdown()
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(result, CancelledError):
                        logger.error(f"main loop task raised during shutdown: {result}")
            finally:
                # The text backend is an external program: nothing else reaps it, so it is stopped here,
                # while the HTTP session its driver borrows is still open, whether the loops ended cleanly
                # or were cancelled.
                await self._stop_text_backend_supervisor()
                # Every loop that can finalize a job (the submitter, and the control loop's post-inference
                # drain) has returned, so no further job_completed record can be written and the terminal
                # totals now account for the whole stream. In a finally so a cancelled loop still leaves
                # the stream terminated.
                self._record_session_end_once(self._session_end_reason or "graceful_shutdown")

    def _text_backend_is_managed(self) -> bool:
        """Return whether this worker launches its text backend itself.

        True only for a worker serving text with `text_backend_managed` on and outside a dry run: a dry run
        has no inference program to launch and the flow talks to the in-process stand-in instead.
        """
        bridge_data = self.bridge_data
        return (
            WorkloadKind.TEXT_GENERATION in enabled_workloads(bridge_data)
            and bridge_data.text_backend_managed is True
            and bridge_data.dry_run_skip_api is not True
        )

    def _text_backend_address(self) -> str:
        """Return where the text backend this worker talks to listens.

        The worker's own loopback port when it launches the backend itself, and the operator's `kai_url`
        when they run it. One function so the driver's requests and every message about the backend name
        the same address; the flow reads it through a callable because `kai_url` can be hot-reloaded.
        """
        if not self._text_backend_is_managed():
            return self.bridge_data.kai_url
        return f"http://{LOOPBACK_HOST}:{self.bridge_data.text_backend_port}"

    def _text_backend_for(self, text_backend_kind: TEXT_BACKENDS) -> TextBackend:
        """Return the one driver the text flow and the backend supervisor share, building it on first use.

        Both callers run inside the main loop, after the shared HTTP session exists. One object rather
        than two so a relaunch the supervisor performs is observed by the flow through the same `ready()`
        it polls, and so the address is decided once.
        """
        if self._text_backend_driver is None:
            bridge_data = self.bridge_data
            self._text_backend_driver = build_text_backend(
                bridge_data=bridge_data,
                api_sessions=self._api_sessions,
                text_backend_kind=text_backend_kind,
                base_url=self._text_backend_address(),
                # Only a backend the operator runs can have a password: the worker starts its own on a
                # loopback port with no password set, so a credential sent there would be one the worker
                # invented and the backend would refuse.
                password=None if self._text_backend_is_managed() else bridge_data.text_backend_password,
            )
        return self._text_backend_driver

    def _text_backend_device_index(self, *, model_file_mb: float) -> int | None:
        """Return the card the managed backend uses: the configured one, else the driven card with most room.

        Each card's free VRAM is the reading the scheduler places the safety process by, and the card's total
        where nothing has reported yet. The choice itself is
        [`choose_text_backend_device`][horde_worker_regen.text_backends.launch_spec.choose_text_backend_device].

        Args:
            model_file_mb: The size of the model file the backend loads, which sets how close two cards'
                readings must be to count as equal.
        """
        configured = self.bridge_data.text_gpu_device_index
        free_mb_by_device: dict[int, float] = {}
        for device_index, device_info in self._device_map.root.items():
            measured_free_mb = self._inference_scheduler._measured_free_vram_mb(device_index=device_index)
            free_mb_by_device[device_index] = (
                measured_free_mb if measured_free_mb is not None else device_info.total_memory / (1024 * 1024)
            )
        chosen = choose_text_backend_device(
            configured_index=configured,
            free_mb_by_device=free_mb_by_device,
            model_file_mb=model_file_mb,
            safety_device_index=self._process_lifecycle.safety_gpu_card_index(),
        )
        if configured is None and len(free_mb_by_device) > 1:
            readings = ", ".join(
                f"card {device_index} {free_mb:.0f} MB" for device_index, free_mb in sorted(free_mb_by_device.items())
            )
            logger.info(
                f"Text backend placed on card {chosen}: the most free VRAM for a {model_file_mb:.0f} MB model "
                f"(free: {readings}). Set `text_gpu_device_index` to choose the card yourself.",
            )
        return chosen

    async def _run_text_backend_supervisor(self) -> None:
        """Keep the managed text backend alive for the worker's lifetime, from obtaining it onwards.

        The supervisor owns the whole of the backend's life, so it is built before anything is obtained and
        handed the step that obtains it. That is what puts the backend's row on the dashboard for the
        minutes a first-run download takes, instead of leaving the worker looking as though it has no
        backend; a backend that cannot be obtained at all is reported on that row by the supervisor.

        Waits first for the live config to call for a managed backend, on the shutdown-poll cadence the
        other background loops use, so a worker that never serves text ends this task at shutdown.
        """
        while not self._text_backend_is_managed():
            if self.is_time_for_shutdown() or self._state.shut_down:
                return
            await asyncio.sleep(1)
        if self.bridge_data.text_model is None:
            logger.error("The text backend is managed but `text_model` is unset; it will not be launched.")
            return
        kind = self.bridge_data.text_backend_kind
        supervisor = TextBackendSupervisor(
            launch_spec_factory=partial(self._render_text_backend_launch_spec, kind),
            backend=self._text_backend_for(kind),
            backend_kind=kind,
            owned_registry=self._owned_registry,
            read_device_memory=self._read_device_memory,
            on_event=self._run_metrics.record_event,
        )
        self._text_backend_supervisor = supervisor
        await supervisor.run()

    def _render_text_backend_launch_spec(self, kind: TEXT_BACKENDS) -> TextBackendLaunchSpec:
        """Obtain the managed backend's model file and executable, and render the command line that starts it.

        Blocking: a first provision downloads a pinned release and, for a catalogued model, the model file.
        The supervisor calls this in a thread, and every failure it can raise is reported there, on the
        backend's own row. The model's advertised spelling is kept for the flow, which reads it once the
        backend is ready.

        Args:
            kind: Which backend to obtain and render for.

        Raises:
            TextBackendProvisionError: The model file or the executable could not be obtained, or
                `text_model` names neither a file nor a catalogued model.
            UnsupportedTextBackendError: The worker has no command line for ``kind``.
        """
        bridge_data = self.bridge_data
        if bridge_data.text_model is None:
            raise TextBackendProvisionError("`text_model` is unset")
        manager = self.horde_model_reference_manager
        records = text_model_records(manager) if manager is not None else {}
        resolved = resolve_text_model(bridge_data.text_model, records, bridge_data.text_models_dir)
        model_path = ensure_text_model_file(resolved)
        self._text_model_canonical_name = resolved.canonical_name
        # One resolution serves both the binary variant and the launch flag, so the two cannot disagree.
        accelerator = effective_text_backend_accelerator(bridge_data.text_backend_accelerator)
        executable = bridge_data.text_backend_executable or provision_executable(kind, accelerator=accelerator)
        settings = TextBackendLaunchSettings(
            executable=executable,
            model_path=model_path,
            port=bridge_data.text_backend_port,
            device_index=self._text_backend_device_index(model_file_mb=model_path.stat().st_size / (1024 * 1024)),
            gpu_layers=bridge_data.text_gpu_layers,
            context_length=bridge_data.max_context_length,
            log_path=logs_dir(create=True) / TEXT_BACKEND_LOG_FILE_NAME,
            accelerator=accelerator,
            parallel_requests=bridge_data.text_threads,
        )
        try:
            return build_launch_spec(kind, settings)
        except UnsupportedTextBackendError:
            raise
        except ValueError as unrenderable:
            # A setting the backend's own command line cannot express (a device id outside what it lists)
            # is reported on the backend's row like any other launch that cannot be prepared.
            raise TextBackendProvisionError(str(unrenderable)) from unrenderable

    def _managed_text_model_canonical_name(self) -> str | None:
        """Return the managed model's advertised spelling, or None before its file has been resolved."""
        return self._text_model_canonical_name

    async def _stop_text_backend_supervisor(self) -> None:
        """Stop the managed text backend's process tree, if one was started."""
        if self._text_backend_supervisor is None:
            return
        await self._text_backend_supervisor.stop()

    def _managed_text_backend_launch_count(self) -> int:
        """Return how many times the worker has started the managed text backend this session.

        Zero before the supervisor exists, which is the number of launches that have happened by then.
        """
        supervisor = self._text_backend_supervisor
        return 0 if supervisor is None else supervisor.launch_count

    def _request_managed_text_backend_relaunch(self, reason: str) -> bool:
        """Ask the managed text backend's supervisor to relaunch it, returning whether one was scheduled.

        False before the supervisor exists, when there is no process to relaunch.
        """
        supervisor = self._text_backend_supervisor
        return False if supervisor is None else supervisor.request_relaunch(reason)

    def _cancel_main_loop_siblings(self, tasks: list[asyncio.Task[None]]) -> None:
        """Cancel background loops after the control loop has completed final child teardown.

        ``tasks[0]`` is the control loop. A false ``shut_down`` means it returned unexpectedly before proving
        teardown, in which case the timed backstop remains the owner and siblings are left alive to drain what
        they can. A true value makes cancellation safe: accepted work is finalized and every child is reaped.
        """
        if not self._state.shut_down:
            return
        for task in tasks[1:]:
            if not task.done():
                task.cancel()

    def start(self) -> RecoveryDisposition:
        """Run the process manager and return its terminal-recovery disposition after cleanup."""
        import atexit
        import signal

        # Backstop the clean-shutdown path: if the interpreter exits without ending children (a crash
        # that still unwinds to atexit, or a stray exit), kill any child we still own by OS pid so it
        # cannot linger holding the GPU. Identity is re-verified per pid, so a reused pid is never hit.
        atexit.register(self._kill_owned_children_on_exit)

        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        try:
            asyncio.run(self._main_loop())
        finally:
            # Stronger than ``WorkerState.shut_down``: the gathered task group itself has returned (or the
            # asyncio runner has failed and is unwinding), so the shutdown backstop must no longer os._exit
            # this process out from under session persistence and the outer entry point.
            self._main_loop_finished.set()
        return self._recovery_disposition

    def _kill_owned_children_on_exit(self) -> None:
        """Best-effort kill of any child still owned at interpreter exit (the atexit backstop)."""
        killed = self._process_lifecycle.kill_owned_children()
        if killed:
            logger.warning(f"atexit: killed {len(killed)} still-running owned child process(es): {killed}")
        # Detach the parent's status-queue feeder before multiprocessing's own atexit finalizers run (atexit
        # is LIFO, so this handler, registered in start(), fires first). A feeder left mid-send toward a dead
        # child would otherwise wedge the join-on-exit indefinitely.
        self._process_lifecycle.neutralize_message_queue_feeder()

    def signal_handler(self, sig: int, frame: object) -> None:
        """Handle SIGINT and SIGTERM."""
        self._shutdown_manager.signal_handler(sig, frame)

        global _caught_signal
        _caught_signal = True

    def _start_timed_shutdown(self) -> None:
        self._shutdown_manager.start_timed_shutdown()

    def _cancel_timed_shutdown(self) -> None:
        """Neutralize any armed force-kill backstop and join its thread.

        For embedders (the e2e harness) that run several worker lifecycles in one interpreter: once this
        manager's main loop has returned, its backstop must never be able to terminate the shared process
        during a later lifecycle.
        """
        self._shutdown_manager.cancel_timed_shutdown()

    def _note_session_end_reason(self, reason: str) -> None:
        """Remember why this session is ending, for the ``session_end`` marker written after the drain.

        The first reason wins: it names what began the teardown, which is what a reader of the stream
        wants, rather than whatever later stage happened to complete it.
        """
        if self._session_end_reason is None:
            self._session_end_reason = reason

    def _record_session_end_once(self, reason: str) -> None:
        """Emit the session_end marker at most once, with terminal totals. Best-effort; never raises.

        Called once every loop that can still finalize a job has returned, so the marker is the last
        line of the stats stream and its counters cover every ``job_completed`` record above it.
        """
        if self._session_end_recorded:
            return
        self._session_end_recorded = True
        try:
            scheduler = self._inference_scheduler
            self._run_metrics.record_session_end(
                reason=reason,
                process_recoveries=self.get_run_metrics_snapshot().num_process_recoveries,
                dispatch_holds=scheduler.dispatch_holds.holds,
                dispatch_hold_seconds=scheduler.dispatch_holds.hold_seconds,
                dispatch_holds_released_by_reclaim=scheduler.dispatch_holds.released_by_reclaim,
                dispatch_holds_released_by_natural_free=scheduler.dispatch_holds.released_by_natural_free,
                dispatch_holds_released_by_measured_attempt=scheduler.dispatch_holds.released_by_measured_attempt,
                dispatch_holds_released_by_reroute=scheduler.dispatch_holds.released_by_reroute,
            )
        except Exception as end_error:  # noqa: BLE001 - session_end is best-effort; never block shutdown
            logger.debug(f"session_end record skipped: {type(end_error).__name__}: {end_error}")

    def _shutdown(self) -> None:
        # Flush the latest self-calibration before exit so the next run starts warm.
        self._note_session_end_reason("graceful_shutdown")
        self._performance_model.save()
        self._learned_footprint_store.save()
        self._card_earning.save()
        self._shutdown_manager.shutdown()

    def _abort(self) -> None:
        """Exit as soon as possible, aborting all processes and jobs immediately."""
        self._note_session_end_reason("aborted")
        self._shutdown_manager.abort()

    def _restart_after_message_channel_corruption(self, reason: str) -> None:
        """Restart on a fresh IPC channel after the inherited child channel becomes irreparable."""
        logger.critical(f"Terminal restart required: {reason}")
        self._request_terminal_recovery(required=True)

    def _request_terminal_recovery(self, *, required: bool = False) -> RecoveryDisposition:
        """Request a fresh process and report whether a reliable relaunch contract accepted the request.

        A replacement process is the one remedy that clears state an in-place rebuild cannot, so the worker
        exits non-zero and lets whoever launched it start a new one. That is only a recovery if something is
        actually watching: a supervising frontend relaunches on the unexpected exit, and an operator running
        unattended can arrange the same with a service manager, which they signal by setting
        ``exit_on_unhandled_faults``.

        With neither in place, an ordinary recovery rung is withheld: exiting would end the worker's usefulness
        rather than restore it, so the escalation keeps driving its bounded in-process remedies. ``required``
        is reserved for conditions such as an irreparably corrupt inherited IPC channel where no in-process
        remedy exists; that path exits non-zero even without a known relauncher rather than remaining alive but
        unable to observe any child result.

        The returned disposition tells the coordinator whether to stop for process replacement or keep driving
        its bounded in-process ladder; once ordinary remedies are spent it holds the worker quiescent rather than
        churning.

        Returns:
            :attr:`RecoveryDisposition.RESTART_PROCESS` when cleanup has begun under a relaunch contract;
            otherwise :attr:`RecoveryDisposition.CONTINUE_IN_PROCESS`.
        """
        supervisor_would_relaunch = self._supervisor is not None
        if supervisor_would_relaunch or self.bridge_data.exit_on_unhandled_faults is True or required:
            if required and not supervisor_would_relaunch and self.bridge_data.exit_on_unhandled_faults is not True:
                logger.critical(
                    "A fresh worker process is required but no relaunch contract is configured; exiting non-zero "
                    "because the current process cannot recover in place. Restart the worker manually or run it "
                    "under the dashboard/service manager.",
                )
            # ``ShutdownManager.abort`` deliberately lets the event loop unwind through bounded cleanup. The
            # outer entry point converts this same retained outcome into failure only after session persistence.
            self._recovery_disposition = RecoveryDisposition.RESTART_PROCESS
            self._abort()
            return self._recovery_disposition
        logger.critical(
            "Save-our-ship: the escalation asked for a fresh process, but no supervisor is attached and "
            "exit_on_unhandled_faults is off, so exiting would leave nothing to restart this worker. Staying "
            "up and continuing to escalate in place. To let the worker restart itself unattended, run it "
            "under a service manager and set exit_on_unhandled_faults.",
        )
        return RecoveryDisposition.CONTINUE_IN_PROCESS
