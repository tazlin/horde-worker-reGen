from __future__ import annotations

import enum
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from multiprocessing import Queue

from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import GenMetadataEntry, ImageGenerateJobPopResponse
from horde_sdk.ai_horde_api.consts import METADATA_TYPE, METADATA_VALUE
from horde_sdk.ai_horde_api.fields import GenerationID
from horde_sdk.generation_parameters.alchemy.consts import is_strip_background_form
from loguru import logger

from horde_worker_regen.consts import AESTHETIC_METADATA_TYPE
from horde_worker_regen.process_management._internal.util import throttled_log_level
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger, LedgerEventType
from horde_worker_regen.process_management.ipc.messages import (
    AUX_RESOLVE_FAILED_INFO,
    HOST_COMMIT_FAILED_INFO,
    HordeAlchemyResultMessage,
    HordeAnnotationResultMessage,
    HordeAnnotatorAvailabilityMessage,
    HordeAuxPrefetchResultMessage,
    HordeDownloadAvailabilityMessage,
    HordeDownloadMetricsMessage,
    HordeHeartbeatType,
    HordeImageResult,
    HordeInferenceResultMessage,
    HordeJobMetricsMessage,
    HordeModelStateChangeMessage,
    HordePostProcessResultMessage,
    HordeProcessHeartbeatMessage,
    HordeProcessMemoryMessage,
    HordeProcessMessage,
    HordeProcessState,
    HordeProcessStateChangeMessage,
    HordeSafetyCpuCheckTimedMessage,
    HordeSafetyResultMessage,
    HordeSampleResultMessage,
    HordeStripResultMessage,
    HordeTextEncodeResultMessage,
    HordeVaeDecodeResultMessage,
    HordeVaeEncodeResultMessage,
    ModelLoadState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind, WorkerEventSink
from horde_worker_regen.process_management.jobs.failure_classification import is_resource_failure
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import (
    InferenceFailureResolution,
    JobTracker,
    PostProcessingFaultCause,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import ClearanceBoundaryReport, HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import InferenceLaneOutcome
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap, RetiredProcessLaunch
from horde_worker_regen.process_management.models.component_residency_map import ComponentResidencyMap
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.device_memory_source import DeviceMemoryReading
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    platform_context_constant_mb,
    predict_job_sampler_only_vram_mb,
    predict_job_weight_mb,
    predict_model_weight_mb,
)
from horde_worker_regen.process_management.resources.vram_footprints import (
    SAFETY_PROCESS_BASELINE,
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    ResolutionBucket,
    card_total_gb,
    job_class_key,
    plausible_activation_ceiling_mb,
    plausible_sampling_peak_mb,
    post_process_footprint_key,
)
from horde_worker_regen.process_management.scheduling.workload_flow import (
    POST_PROCESS_RESERVE_FLOW,
    SAFETY_CHECK_FLOW,
    WorkloadKind,
)
from horde_worker_regen.process_management.workers.download_process import DOWNLOAD_PROCESS_ID
from horde_worker_regen.telemetry_spans import (
    inference_duration_histogram,
    jobs_completed_counter,
    jobs_faulted_counter,
    queue_depth_counter,
)
from horde_worker_regen.utils.image_utils import ImageEncoding

_excludes_for_job_dump = {"source_image", "source_mask", "extra_source_images", "r2_upload"}

_STAGE_RESULT_MESSAGE_TYPES = (
    HordeTextEncodeResultMessage,
    HordeSampleResultMessage,
    HordeVaeEncodeResultMessage,
    HordeVaeDecodeResultMessage,
)
"""The disaggregated-stage result messages routed to the orchestrator's stage-result handler."""


class _RetiredLaunchMessageAction(enum.Enum):
    """How the dispatcher should treat a message from an intentionally retired launch."""

    NOT_RETIRED = enum.auto()
    IGNORE = enum.auto()
    ACCEPT_POST_PROCESS_RESULT = enum.auto()
    ACCEPT_SAFETY_RESULT = enum.auto()


_MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS = 20.0
"""How long a queue deadlock must persist continuously before it counts as a structural wedge.

The recovery supervisor's give-up budget is calibrated for *definitive* signals (a crash-looped pool),
which a slow model load or a normal slot replacement never trips. The instantaneous queue-deadlock flag
does not meet that bar on its own: it also flips during the brief all-idle window between a job finishing
and the scheduler preloading the next model, and the detector deliberately holds it set across that
preload (its anti-flap guard keeps it set while a process is starting). Requiring the deadlock to outlast
any normal model-load / churn window before it drives save-our-ship restores the supervisor's
definitive-signal assumption, so a head whose model is merely loading is not faulted as unrecoverable."""


_RESIDENT_OBSERVATION_SETTLE_SECONDS = 15.0
"""How long an inference slot's model residency must have been stable before its steady allocator
reservation counts as a resident-footprint observation.

A slot's reservation is still in motion around a model-load state change: the incoming weights stream in
over seconds and the outgoing model's blocks are released asynchronously, so a reading taken across that
window describes neither model. The child also samples its memory report on a fixed interval, so a reading
that arrives just after a load can predate it. Three of those report intervals is long enough that the load
has quiesced and any straddling reading has been superseded, while still leaving an ordinary idle slot
observable well before it is given its next job."""

_RESIDENT_OBSERVATION_IDLE_STATES = frozenset(
    {
        HordeProcessState.WAITING_FOR_JOB,
        HordeProcessState.PRELOADED_MODEL,
        HordeProcessState.INFERENCE_COMPLETE,
    },
)
"""Inference-slot states in which a loaded model sits on the card with no activation against it.

The resident footprint is the weights alone: a slot that is priming, sampling, or post-processing holds
transient activation on top of them, which belongs to the sampling stages and would permanently over-price
the resident watermark if folded into it."""

_WHOLE_WEIGHTS_TOLERANCE_FRACTION = 0.05
"""How far below the job's predicted core weights its measured resident peak may read and still count as whole.

The prediction is a per-baseline seed with per-model overrides, and a checkpoint's measured resident weights sit
within a few percent of it on either side. A partial load leaves a share of the weights off the card that is
far larger than that."""


@dataclass
class _JobSamplingPeak:
    """Represents the highest sampling reading attributed to one in-progress job, held until the job ends."""

    key: FootprintKey
    """The SAMPLE key the job's readings belong to."""
    class_key: FootprintKey
    """``key`` narrowed to the job's class (:func:`job_class_key`), recorded beside it at commit."""
    peak_mb: float
    """The highest plausible reading seen for the job so far (MB)."""
    plausible_max_mb: float | None
    """The bound the highest reading was checked against, passed on to the store at commit."""
    predicted_weights_mb: float | None
    """The job's predicted core diffusion weights (MB), against which its measured resident peak is judged whole."""
    activation_ceiling_mb: float | None
    """The job's static sampler-only seed (MB), the most its non-weight memory can plausibly be."""
    peak_resident_weights_mb: float | None = None
    """The weights the job held on the card at its peak, from its measured footprint, once its metrics arrive."""

    def sampled_with_weights_whole(self) -> bool:
        """Whether the job's measured resident weights show its checkpoint was on the card whole while it sampled.

        The footprint's ``peak_resident_weights_mb`` is the largest on-device weight set at one instant, so a
        partial load reads the share that fit and a whole load reads at least the core weights. Its
        ``sum_component_weights_mb`` is not used, since it sums every loaded component at its full size whether or not
        all of it was resident, so it reads the same for a partial load as for a whole one.
        """
        if self.peak_resident_weights_mb is None or self.predicted_weights_mb is None:
            return False
        whole_floor_mb = self.predicted_weights_mb * (1.0 - _WHOLE_WEIGHTS_TOLERANCE_FRACTION)
        return self.peak_resident_weights_mb >= whole_floor_mb


@dataclass
class _ChainPeak:
    """Represents what one post-processing chain's lane reported while it ran, held until its last report."""

    job: ImageGenerateJobPopResponse
    """The job whose chain the lane is running."""
    floor_reserved_mb: float
    """The lowest reservation the lane reported during the chain, which its growth is measured from."""
    peak_reserved_mb: float = 0.0
    """The highest reservation peak the lane reported during the chain."""
    finished: bool = False
    """Whether the chain's result has arrived. The lane's next report still includes the chain's last stretch,
    since each report's peak covers the time since the one before."""


def _no_aux_holds() -> set[GenerationID]:
    """Default aux-hold provider: report no jobs holding a lane open for prefetch (dispatcher wired alone)."""
    return set()


def _no_disagg_holds() -> set[str]:
    """Default disaggregation-hold provider: report no jobs in the disaggregated pipeline."""
    return set()


def _no_utilities_lane_holds() -> set[str]:
    """Default utilities-lane hold provider: report that no jobs are held for the image-utilities lane."""
    return set()


@dataclass(frozen=True)
class DeadlockSnapshot:
    """Represents the currently observed scheduler deadlock state."""

    in_deadlock: bool
    in_queue_deadlock: bool
    deadlock_started_at: float
    queue_deadlock_started_at: float
    queue_deadlock_model: str | None
    queue_deadlock_process_id: int | None

    def has_active_deadlock(self) -> bool:
        """Return whether any deadlock detector is currently active (diagnostics-grade)."""
        return self.in_deadlock or self.in_queue_deadlock

    def indicates_structural_wedge(self, now: float | None = None, *, measured_from: float | None = None) -> bool:
        """Return whether the deadlock state is a genuine, recoverable inference-pool wedge.

        Only a *sustained* queue deadlock qualifies: pending inference work exists, every process is
        idle, and the head's model is not becoming resident, held continuously past any normal
        model-load / churn window (:data:`_MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS`). A just-detected queue
        deadlock is the normal all-idle gap between jobs (or a model mid-preload) and must not drive the
        save-our-ship reset, whose give-up budget assumes only definitive signals reach it. The general
        ``in_deadlock`` flag is deliberately excluded too: it also fires for a job legitimately draining
        through the post-inference safety/submit tail during a queue lull.

        Args:
            now: The time the age is read at; the wall clock when omitted.
            measured_from: A time before which the caller excused the queue. The age runs from the later of
                this and the latch's start, because the latch keeps its age under an excuse it does not see.
        """
        if not self.in_queue_deadlock:
            return False
        reference = time.time() if now is None else now
        started_at = self.queue_deadlock_started_at
        if measured_from is not None:
            started_at = max(started_at, measured_from)
        return (reference - started_at) >= _MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS


class MessageDispatcher:
    """Drains the IPC message queue and updates process/model state."""

    _process_map: ProcessMap
    _horde_model_map: HordeModelMap
    _job_tracker: JobTracker
    _process_message_queue: Queue  # type: ignore[type-arg]

    _runtime_config: RuntimeConfig
    _model_metadata: ModelMetadata
    _action_ledger: ActionLedger
    _reserve_ledger: CommittedReserveLedger
    _on_unload_vram: Callable[[HordeProcessInfo], Awaitable[None]]
    _aux_hold_provider: Callable[[], set[GenerationID]]
    _disagg_hold_provider: Callable[[], set[str]]
    _utilities_lane_hold_provider: Callable[[], set[str]]
    _on_alchemy_result: Callable[[HordeAlchemyResultMessage], None] | None = None
    _on_annotation_result: Callable[[HordeAnnotationResultMessage], None] | None = None
    """Invoked when the image-utilities lane reports a ControlNet annotation result (map bytes or a fault)."""
    _on_annotator_availability: Callable[[HordeAnnotatorAvailabilityMessage], None] | None = None
    """Invoked when the image-utilities lane reports which control types it can currently annotate."""
    _on_strip_result: Callable[[HordeStripResultMessage], Awaitable[None]] | None = None
    """Invoked when the image-utilities lane reports a generation job's background-strip result."""
    _on_job_metrics: Callable[[HordeJobMetricsMessage], None] | None = None
    _on_download_metrics: Callable[[HordeDownloadMetricsMessage], None] | None = None
    _on_download_availability: Callable[[HordeDownloadAvailabilityMessage], None] | None = None
    _on_aux_prefetch_result: Callable[[HordeAuxPrefetchResultMessage], None] | None = None
    """Invoked when the download process reports per-entry ad-hoc LoRA/TI prefetch outcomes."""
    _on_model_load_failure: Callable[[int, str], None] | None = None
    _on_inference_lane_outcome: Callable[[InferenceLaneOutcome], None] | None = None
    """Invoked as ``(process_id, horde_model_name)`` when a child reports it failed to load a model."""
    _on_inference_step: Callable[[int], None] | None = None
    """Invoked as ``(process_id)`` on each INFERENCE_STEP heartbeat, so the parent's per-step floor can grade
    the slot's sampling pace. Registered by the parent; None leaves the detector idle (standalone tests)."""
    _event_sink: WorkerEventSink | None = None
    """Where a model becoming resident is recorded on the worker event ring; None records nothing."""
    _on_stage_result: Callable[[HordeProcessMessage], Awaitable[None]] | None = None
    """Invoked with a disaggregated-stage result (text-encode/sample/vae-encode/vae-decode), registered
    by the parent's disaggregation orchestrator; it dispatches by concrete message type."""
    _footprint_store: LearnedFootprintStore | None = None
    """Optional learned-footprint store observed on each memory report. Shadow-only: peaks are recorded
    but feed no decision. None (the default) disables observation entirely."""
    _component_residency_map: ComponentResidencyMap | None = None
    """Optional per-process component-residency map updated from each memory report's snapshot. None (the
    default) leaves residency untracked, so a dispatcher wired without it (and the tests) is unchanged."""

    _last_deadlock_detected_time: float = 0.0
    _in_deadlock: bool = False
    _in_queue_deadlock: bool = False
    _last_queue_deadlock_detected_time: float = 0.0
    _queue_deadlock_model: str | None = None
    _queue_deadlock_process_id: int | None = None
    _last_deadlock_detail_log_time: float = 0.0
    _deadlock_condition_since: float | None = None
    """When the raw all-idle-with-work condition last became true, or None while it is false. Print gating
    only; the detection latch and its timestamps are tracked separately."""
    _queue_deadlock_condition_since: float | None = None
    """When the raw queue-deadlock condition last became true, or None while it is false. Print gating only."""
    _deadlock_summary_logged: bool = False
    """Whether the current deadlock episode has had its diagnostics logged, so the "cleared" line is emitted
    only for an episode an operator actually saw reported."""
    _queue_deadlock_summary_logged: bool = False
    """Whether the current queue-deadlock episode has had its diagnostics logged."""
    _device_reading_provider: Callable[[int], DeviceMemoryReading | None] | None = None
    """The parent's device-level (NVML) free VRAM reading, or None when nothing injected one."""
    _deadlock_dispatch_progress_mark: tuple[int, int] | None = None
    """Cumulative (inference starts, completions) when the current queue deadlock was detected, else None.

    What the clear path is measured against, so a deadlock ends when work moves rather than when the process
    map does. Recovery remedies mutate the map by design (a paused lane, a slot replaced, safety moved off the
    card), and reading that as progress resets the escalation clock the remedy itself was issued under."""

    _DEADLOCK_PRINT_SUSTAIN_SECONDS = 10.0
    """How long a raw deadlock condition must hold continuously before any of its diagnostics are logged.
    The condition (work outstanding while no process is busy) is momentarily true during ordinary scheduling
    gaps between jobs, such as pending work the dispatch arbiter is deliberately holding back so a
    better-fitting candidate can run first, so a sub-threshold blip describes a healthy worker and the
    verbose dump that follows it is noise. Detection state, its timestamps and everything the recovery
    supervisor reads are unaffected: this gates emission only."""

    _DEADLOCK_DETAIL_LOG_INTERVAL_SECONDS = 30.0
    """How often the verbose deadlock dump (process/model maps, per-stage counts) may be emitted while a
    wedge persists. The recurring "still detected" branches run every control-loop tick, so without this
    throttle a sustained wedge floods the log with thousands of identical dumps."""

    _MEMORY_REPORT_DISPATCH_LOG_INTERVAL_SECONDS = 30.0
    """How often the per-message "received a memory report" line may be emitted at DEBUG for a given
    process; the reports in between are logged at TRACE. Every child reports its footprint several times a
    second, and the receipt itself carries nothing the applied report does not, so the unthrottled line is
    pure volume in the operator-facing log."""

    _READER_TICK_DRAIN_BUDGET_SECONDS = 0.5
    """Longest a single control-loop drain tick waits for the reader thread to quiesce (report the queue
    drained, or block on a read that cannot return) before it handles what has buffered so far and returns.
    A healthy drain of a handful of frames quiesces in well under a millisecond, so the bound only takes
    effect when a physical read cannot complete: there it keeps the single control-loop thread live rather
    than letting the read freeze deadlock detection, the recovery supervisor, and shutdown. A read still in
    flight when the bound elapses leaves its remaining messages for the next tick, so no message is lost."""

    _CHANNEL_STUCK_READ_THRESHOLD_SECONDS = 45.0
    """How long the reader may remain inside one physical queue read, while the queue still reports a
    backlog, before the shared child-to-parent channel is judged corrupt. A non-blocking ``get`` on a healthy
    queue returns promptly; a read that cannot return this long can only be a torn length-prefixed frame or a
    stalled shared writer lock, neither of which clears in place because every child inherits the same queue.
    Set well above any legitimate single-frame read latency so a merely slow host never trips it, yet bounded
    so the terminal restart is reached in tens of seconds rather than never."""

    _CHANNEL_SILENCE_THRESHOLD_SECONDS = 60.0
    """How long the channel may deliver nothing from any child, after it has delivered before and while a
    child that once reported is still meant to be running, before it is judged wedged on the write side.

    The stuck-read watchdog above sees a torn frame the parent is reading. It cannot see a writer that died
    holding the queue's shared writer lock: every other child's next ``put`` then blocks forever, the parent's
    reads find the queue empty, and the children keep working and logging while nothing they send arrives.
    Children report memory at one-second intervals and heartbeat throughout a job, so a minute with nothing
    from anyone is never healthy. Judging it channel-wide matters because the per-process silence timeouts
    read the same picture as many individual hangs and replace healthy children into the same dead channel,
    where the replacements cannot report either."""

    def __init__(
        self,
        *,
        process_map: ProcessMap,
        horde_model_map: HordeModelMap,
        job_tracker: JobTracker,
        process_message_queue: Queue,  # type: ignore[type-arg]
        runtime_config: RuntimeConfig,
        model_metadata: ModelMetadata,
        action_ledger: ActionLedger,
        reserve_ledger: CommittedReserveLedger,
        on_unload_vram: Callable[[HordeProcessInfo], Awaitable[None]],
        state: WorkerState,
        aux_hold_provider: Callable[[], set[GenerationID]] | None = None,
    ) -> None:
        """Initialize the dispatcher with references to shared state and the message queue.

        Args:
            process_map (ProcessMap): The shared process map to update based on messages from child processes.
            horde_model_map (HordeModelMap): The shared model map to update based on messages from child processes.
            job_tracker (JobTracker): The job tracker to update based on messages from child processes.
            process_message_queue (Queue): The queue from which to receive messages from child processes.
            runtime_config (RuntimeConfig): Holds the current bridge configuration snapshot.
            model_metadata (ModelMetadata): Provides lookups against the stable-diffusion model reference.
            action_ledger (ActionLedger): The shared lifecycle audit ledger; inference retries and terminal
                faults are recorded here so a job's failure history is self-explaining in a post-mortem.
            reserve_ledger: Shared committed-resource ledger used to release post-processing holds when a
                result arrives or is known lost.
            on_unload_vram (Callable[[HordeProcessInfo], None]): A callback to invoke when a process reports that it
                has unloaded a model from VRAM. This is used to trigger the unloading of the model from any other
                processes that have it loaded, if the current bridge configuration requires aggressive VRAM management.
            state (WorkerState): The shared worker state, which tracks various flags and timestamps related to the
                worker's operation, such as whether it's currently in a deadlock, when the last job was popped, etc.
            aux_hold_provider: Returns the ids of pending-inference jobs whose auxiliary (LoRA/TI) prefetch is
                still in flight, so deadlock detection excludes them from both deadlock conditions: such a job
                intentionally holds no lane while its files download, so "pending plus every process idle" is the
                prefetch gate working, not a wedge. A default reporting no holds keeps the detector unchanged for
                a dispatcher wired without a coordinator.
        """
        self._process_map = process_map
        self._horde_model_map = horde_model_map
        self._job_tracker = job_tracker
        self._process_message_queue = process_message_queue
        self._runtime_config = runtime_config
        self._model_metadata = model_metadata
        self._action_ledger = action_ledger
        self._reserve_ledger = reserve_ledger
        self._on_unload_vram = on_unload_vram
        self._state = state
        self._slow_cpu_safety_disclosed = False
        self._aux_hold_provider = aux_hold_provider if aux_hold_provider is not None else _no_aux_holds
        self._disagg_hold_provider = _no_disagg_holds
        self._utilities_lane_hold_provider = _no_utilities_lane_holds
        self._safety_verdicts_known_lost: set[GenerationID] = set()
        """Jobs whose safety verdict was dropped because its producing launch was retired.

        Positive evidence that a verdict will never arrive for these jobs (the message arrived and was
        discarded), as opposed to the orphan watchdog's timeout-based suspicion. Drained by the recovery
        coordinator so a job mid-check when its safety process is replaced is re-queued at once rather than
        only after the watchdog's grace elapses.
        """

        self._post_process_results_known_lost: set[GenerationID] = set()
        """Jobs whose post-processing result was dropped because its producing launch was retired.

        The post-processing analogue of ``_safety_verdicts_known_lost``: positive evidence the result will
        never arrive, drained by the recovery coordinator to skip the orphan watchdog's grace.
        """

        self._reader_buffer: deque[HordeProcessMessage] = deque()
        """Messages the reader thread has drained from the shared queue, awaiting handling on the loop thread."""
        self._reader_lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._reader_drain_request = threading.Event()
        self._reader_quiescent = threading.Event()
        self._reader_stop = threading.Event()
        self._reader_error: BaseException | None = None
        """An error raised by a physical ``empty()``/``get()`` in the reader, surfaced on the next tick."""
        self._reader_read_started_at: float | None = None
        """Monotonic stamp of the read the reader is currently inside, or None between reads. A value that
        stays set is a read that cannot return, which the corruption watchdog reads."""
        self._on_channel_corrupt: Callable[[str], None] | None = None
        self._channel_corruption_reported = False
        self._last_message_received_at: float | None = None
        """Monotonic stamp of the last message the channel delivered from any child, or None before the first.
        Read by the channel-silence rule in :meth:`check_message_channel_health`."""
        self._stale_messages_ignored = 0
        """Messages rejected because their process slot or launch identity is no longer current."""
        self._footprint_readings_on_other_model = 0
        """Sampling readings dropped because the lane still held a model other than its job's."""
        self._last_model_load_change_at: dict[int, float] = {}
        """Epoch time each process last had a child-confirmed model-load state change.

        The settle anchor for resident-footprint observation. Kept here rather than on the process map
        because this handler is where the child's model-state messages land: every load, unload, and load
        failure the child reports passes through it, which is the transition that moves a slot's allocator
        reservation. A slot with no entry has never confirmed a residency, so it is never observed.
        """
        self._chain_peaks: dict[int, _ChainPeak] = {}
        """Each post-processing lane's running chain readings, keyed by the lane's process id."""
        self._job_sampling_peaks: dict[GenerationID, _JobSamplingPeak] = {}
        """The running maximum of each in-progress monolithic job's sampling readings, keyed by job id.

        A child reports several readings per job, and the store's recent window prices jobs, so each job's
        readings are folded here and committed to the store once when the job ends.
        """

    def take_safety_verdicts_known_lost(self) -> set[GenerationID]:
        """Return and clear the jobs whose safety verdict was dropped with their launch retired."""
        lost = self._safety_verdicts_known_lost
        self._safety_verdicts_known_lost = set()
        return lost

    def take_post_process_results_known_lost(self) -> set[GenerationID]:
        """Return and clear the jobs whose post-processing result was dropped with their launch retired."""
        lost = self._post_process_results_known_lost
        self._post_process_results_known_lost = set()
        return lost

    @property
    def stale_messages_ignored(self) -> int:
        """Return how many messages this dispatcher rejected for a missing or replaced launch."""
        return self._stale_messages_ignored

    @property
    def footprint_readings_on_other_model(self) -> int:
        """Return how many sampling readings were dropped because the lane held a model other than its job's."""
        return self._footprint_readings_on_other_model

    def set_alchemy_result_handler(self, handler: Callable[[HordeAlchemyResultMessage], None]) -> None:
        """Register the callback invoked when a child process reports an alchemy form result."""
        self._on_alchemy_result = handler

    def set_annotation_result_handler(self, handler: Callable[[HordeAnnotationResultMessage], None]) -> None:
        """Register the callback invoked when the image-utilities lane reports an annotation result."""
        self._on_annotation_result = handler

    def set_annotator_availability_handler(
        self,
        handler: Callable[[HordeAnnotatorAvailabilityMessage], None],
    ) -> None:
        """Register the callback invoked when the image-utilities lane reports its servable control types."""
        self._on_annotator_availability = handler

    def set_strip_result_handler(self, handler: Callable[[HordeStripResultMessage], Awaitable[None]]) -> None:
        """Register the callback invoked when the image-utilities lane reports a background-strip result."""
        self._on_strip_result = handler

    def set_stage_result_handler(self, handler: Callable[[HordeProcessMessage], Awaitable[None]]) -> None:
        """Register the callback invoked when a disaggregated stage reports its result.

        Receives any of the stage result messages (text-encode/sample/vae-encode/vae-decode); the
        registered orchestrator dispatches by concrete type and advances the job's DAG.
        """
        self._on_stage_result = handler

    def set_disagg_hold_provider(self, provider: Callable[[], set[str]]) -> None:
        """Register the source of job ids currently held inside the disaggregated pipeline.

        Registered by the parent once its disaggregation orchestrator exists. Deadlock detection excludes
        these jobs from both deadlock conditions: a job whose sampling finished and whose remaining lane work
        (conditioning, VAE encode/decode, post-processing) runs on a service lane leaves every inference slot
        idle by design, so "work outstanding plus every process idle" is the pipeline advancing, not a wedge.
        """
        self._disagg_hold_provider = provider

    def set_utilities_lane_hold_provider(self, provider: Callable[[], set[str]]) -> None:
        """Register the source of job ids held for the image-utilities lane to serve their control type.

        Deadlock detection excludes these jobs from both deadlock conditions. A held job does not take an inference
        slot until the lane comes up, so a queue holding only such jobs leaves every process idle by design. The hold
        is bounded by the job's anti-starvation deadline and by the lane's own state, so a lane that never comes
        up stops shielding the queue once the job is faulted.
        """
        self._utilities_lane_hold_provider = provider

    def set_metrics_handlers(
        self,
        *,
        on_job_metrics: Callable[[HordeJobMetricsMessage], None],
        on_download_metrics: Callable[[HordeDownloadMetricsMessage], None],
    ) -> None:
        """Register the callbacks invoked when a child reports job or download metrics."""
        self._on_job_metrics = on_job_metrics
        self._on_download_metrics = on_download_metrics

    def set_download_availability_handler(
        self,
        handler: Callable[[HordeDownloadAvailabilityMessage], None],
    ) -> None:
        """Register the callback invoked when the download process reports on-disk availability."""
        self._on_download_availability = handler

    def set_aux_prefetch_result_handler(
        self,
        handler: Callable[[HordeAuxPrefetchResultMessage], None],
    ) -> None:
        """Register the callback invoked when the download process reports ad-hoc LoRA/TI prefetch outcomes."""
        self._on_aux_prefetch_result = handler

    def set_model_load_failure_handler(self, handler: Callable[[int, str], None]) -> None:
        """Register the callback invoked when a child reports it failed to load a model.

        Called as ``(process_id, horde_model_name)``. Lets the manager track per-model load failures and
        quarantine a deterministically-unloadable model instead of churning the process pool.
        """
        self._on_model_load_failure = handler

    def set_inference_lane_outcome_handler(self, handler: Callable[[InferenceLaneOutcome], None]) -> None:
        """Register the callback told how each inference job ended on its process, for the lane-fault streak."""
        self._on_inference_lane_outcome = handler

    def _report_inference_lane_outcome(
        self,
        message: HordeInferenceResultMessage,
        *,
        faulted: bool,
        resource_failure: bool,
    ) -> None:
        """Tell the lane-fault streak how a job ended on the process that ran it."""
        if self._on_inference_lane_outcome is None:
            return
        self._on_inference_lane_outcome(
            InferenceLaneOutcome(
                process_id=message.process_id,
                launch_identifier=message.process_launch_identifier,
                model=message.sdk_api_job_info.model,
                faulted=faulted,
                cuda_context_fault=faulted and message.cuda_context_fault,
                resource_failure=resource_failure,
            ),
        )

    def set_inference_step_observer(self, handler: Callable[[int], None]) -> None:
        """Register the callback invoked with ``(process_id)`` on each INFERENCE_STEP heartbeat.

        Lets the parent's per-step floor grade a slot's sampling pace beat by beat, off the child hot path.
        """
        self._on_inference_step = handler

    def set_event_sink(self, sink: WorkerEventSink) -> None:
        """Register the sink a completed preload is recorded on (the worker event ring)."""
        self._event_sink = sink

    def set_footprint_store(self, store: LearnedFootprintStore) -> None:
        """Register the learned-footprint store to observe measured device footprints into (shadow-only).

        Once set, each memory report is offered to the store under whichever footprint it cleanly attributes
        to: a running inference job's sampling peak (folded into one figure per job, committed when the job
        ends), an idle slot's resident weights, or the safety process's at-rest residency. Reports that
        attribute to none of those are left unrecorded. The store feeds no decision path. This is measurement
        for the future arbiter.
        """
        self._footprint_store = store

    def set_component_residency_map(self, residency_map: ComponentResidencyMap) -> None:
        """Register the component-residency map to update from each memory report's snapshot."""
        self._component_residency_map = residency_map

    async def receive_and_handle_process_messages(self) -> None:
        """Drain and handle any messages the child processes have queued.

        The physical queue reads run on a dedicated daemon reader thread (:meth:`_run_message_reader`), so a
        read that cannot return (a torn length-prefixed frame, a stalled shared writer lock) can never freeze
        this single control-loop thread. Each tick asks the reader to drain the current backlog, waits a
        bounded time for it to quiesce, then handles everything buffered so far on this thread in arrival
        order. All process-map, model-map, and job-tracker mutation stays single-threaded here, exactly as when
        the read happened inline; only the raw read has moved off-thread. A read still in flight when the bound
        elapses leaves its remaining messages for the next tick, so no message is lost or reordered.
        """
        self._ensure_message_reader_running()
        self._request_reader_drain_and_wait()
        for message in self._take_buffered_messages():
            await self._dispatch_buffered_message(message)
        self._raise_pending_reader_error()

    async def _dispatch_buffered_message(self, message: HordeProcessMessage) -> None:
        """Handle one message the reader thread drained from the shared queue.

        Returns early once a message is fully handled, the off-thread-read equivalent of the inline drain's
        per-message ``continue``.
        """
        # Any delivered frame, whatever its sender or fate below, proves the channel's write side is live.
        self._last_message_received_at = time.monotonic()
        # The download process lives outside the process map, so its messages must be handled
        # (or ignored) before any of the process-map lookups below, which would otherwise raise.
        if message.process_id == DOWNLOAD_PROCESS_ID:
            if isinstance(message, HordeDownloadAvailabilityMessage) and self._on_download_availability is not None:
                self._on_download_availability(message)
            elif isinstance(message, HordeAuxPrefetchResultMessage) and self._on_aux_prefetch_result is not None:
                self._on_aux_prefetch_result(message)
            return

        if not isinstance(message, HordeProcessMessage):
            raise ValueError(f"Received a message that is not a HordeProcessMessage: {message}")

        retired_launch_action = self._classify_retired_launch_message(message)
        if retired_launch_action is _RetiredLaunchMessageAction.IGNORE:
            self._record_stale_discard()
            return
        if retired_launch_action is _RetiredLaunchMessageAction.ACCEPT_POST_PROCESS_RESULT:
            if isinstance(message, HordePostProcessResultMessage):
                await self._handle_post_process_result(message)
            else:
                logger.error(
                    f"Retired-launch classifier accepted an unexpected message type: {type(message).__name__}",
                )
            return
        if retired_launch_action is _RetiredLaunchMessageAction.ACCEPT_SAFETY_RESULT:
            if isinstance(message, HordeSafetyResultMessage):
                await self._handle_safety_result(message)
            else:
                logger.error(
                    f"Retired-launch classifier accepted an unexpected message type: {type(message).__name__}",
                )
            return

        if message.process_id not in self._process_map:
            # A late IPC message from a process the map no longer knows. This is expected after an
            # intentional scale-down (whole-card residency teardown, RAM-reclaim cycling): the slot is
            # popped from the map, yet its already-queued terminal messages (PROCESS_ENDING, a final
            # memory report) still arrive. The retired-launch tombstone above normally absorbs these,
            # but it is keyed on the exact launch id and bounded by a TTL, so a message from an older
            # launch, or one arriving after the tombstone is pruned, can slip through. Dropping it is
            # always safe (the process is gone); raising here would crash the control loop and take the
            # whole worker down over a stale status update, which is exactly the fragility that stopping
            # processes mid-session must not introduce.
            self._record_stale_discard()
            logger.warning(
                f"Ignoring message from process {message.process_id} that is no longer in the process map "
                f"(launch {message.process_launch_identifier}); it was most likely intentionally stopped: "
                f"{type(message).__name__}",
            )
            return

        known_launch_identifier = self._process_map[message.process_id].process_launch_identifier

        if message.process_launch_identifier != known_launch_identifier:
            # An in-flight message from a since-replaced process generation. This is expected and
            # handled (we ignore it), so it is a WARNING, not an ERROR: a single process reload can
            # leave many queued messages behind, and logging each as an error floods the errors-only
            # trace with benign noise that makes a routine replacement (e.g. a maintenance-mode pool
            # reload) look like an error storm in the recovery diagnostics.
            self._record_stale_discard()
            logger.warning(
                f"Ignoring a stale message from process {message.process_id} (launch identifier "
                f"{message.process_launch_identifier}, expected {known_launch_identifier}); the process "
                f"was replaced. Message: {message}",
            )
            return

        # The message survived the map and launch-identifier checks, so this launch has provably reached its
        # own message loop. Recording that separates a child that never opened its side of the IPC from one
        # that initialised and later died.
        self._process_map[message.process_id].has_ever_reported = True

        # Adopt the child's self-reported pid (the real interpreter's os.getpid()) as the authoritative
        # os_pid, overriding the parent's spawn-handle guess, so per-PID telemetry addresses the process
        # that actually holds the GPU context even when a launcher stub sits between them. An older child
        # that does not include the field reports None and keeps the handle-derived value.
        self._process_map.reconcile_reported_os_pid(
            message.process_id,
            getattr(message, "reported_os_pid", None),
        )

        if isinstance(message, HordeProcessHeartbeatMessage):
            self._handle_heartbeat(message)
        else:
            receipt_level = "DEBUG"
            if isinstance(message, HordeProcessMemoryMessage):
                receipt_level = throttled_log_level(
                    f"message_dispatcher.memory_report:{message.process_id}",
                    self._MEMORY_REPORT_DISPATCH_LOG_INTERVAL_SECONDS,
                )
            elif isinstance(message, HordeAnnotatorAvailabilityMessage) or (
                isinstance(message, HordeProcessStateChangeMessage) and message.info == "Waiting for job"
            ):
                # Near-identical on every poll (annotator availability rarely changes; a process idling
                # between jobs reports the same state repeatedly), so the receipt itself is not worth DEBUG.
                receipt_level = "TRACE"
            # Log contract: analysis/log_signatures.py (ipc_drain).
            logger.log(
                receipt_level,
                f"Received {type(message).__name__} from process {message.process_id}: {message.info}",
            )

        if isinstance(message, HordeProcessMemoryMessage):
            self._handle_memory_report(message)
            return

        if isinstance(message, HordeJobMetricsMessage):
            self._process_map.on_job_metrics(message.process_id, message.phase_metrics)
            self._observe_job_footprint(message)
            if self._on_job_metrics is not None:
                self._on_job_metrics(message)
            return

        if isinstance(message, HordeDownloadMetricsMessage):
            self._process_map.on_download_metrics(message.process_id, message.events)
            if self._on_download_metrics is not None:
                self._on_download_metrics(message)
            return

        if isinstance(message, HordeProcessStateChangeMessage):
            self._handle_process_state_change(message)

        if isinstance(message, HordeModelStateChangeMessage):
            self._handle_model_state_change(message)

        if isinstance(message, HordeInferenceResultMessage):
            self._record_completed_job(message.process_id)
            await self._handle_inference_result(message)
        elif isinstance(message, HordePostProcessResultMessage):
            self._record_completed_job(message.process_id)
            await self._handle_post_process_result(message)
        elif isinstance(message, HordeSafetyResultMessage):
            self._record_completed_job(message.process_id)
            await self._handle_safety_result(message)
        elif isinstance(message, HordeSafetyCpuCheckTimedMessage):
            # A timing of a synthetic image, not a job, so it is not passed to ``_record_completed_job``.
            self._handle_safety_cpu_check_timed(message)
        elif isinstance(message, HordeAlchemyResultMessage):
            self._record_completed_job(message.process_id)
            if self._on_alchemy_result is not None:
                self._on_alchemy_result(message)
            else:
                logger.error(f"Received alchemy result with no handler registered: {message.form_id}")
        elif isinstance(message, _STAGE_RESULT_MESSAGE_TYPES):
            self._record_completed_job(message.process_id)
            if self._on_stage_result is not None:
                await self._on_stage_result(message)
            else:
                logger.error(f"Received {type(message).__name__} with no stage-result handler registered")
        elif isinstance(message, HordeAnnotationResultMessage):
            # An annotation is a pre-inference stage, not a job completion, so it is deliberately not
            # counted by ``_record_completed_job``; the handler releases the parked job back to inference.
            if self._on_annotation_result is not None:
                self._on_annotation_result(message)
            else:
                logger.error(f"Received annotation result with no handler registered: {message.job_id}")
        elif isinstance(message, HordeAnnotatorAvailabilityMessage):
            if self._on_annotator_availability is not None:
                self._on_annotator_availability(message)
        elif isinstance(message, HordeStripResultMessage):
            # The strip is a post-inference stage, not a fresh job completion (inference already counted
            # the job), so it is deliberately not passed to ``_record_completed_job``.
            if self._on_strip_result is not None:
                await self._on_strip_result(message)
            else:
                logger.error(f"Received background-strip result with no handler registered: {message.job_id}")

    def _record_stale_discard(self) -> None:
        """Record exactly one message discarded because its process launch is no longer current."""
        self._stale_messages_ignored += 1

    def set_channel_corruption_handler(self, handler: Callable[[str], None]) -> None:
        """Register the callback fired once when the shared child-to-parent channel is judged corrupt.

        The handler escalates through the worker's terminal machinery (a loud abort and restart). A corrupt
        shared channel cannot be repaired in place, since every child inherits the same queue, so the only
        correct terminal is to bring the worker down and let it return on a fresh channel.
        """
        self._on_channel_corrupt = handler

    def _ensure_message_reader_running(self) -> None:
        """Start the daemon reader thread on first use.

        Lazy, so a dispatcher exercised only through direct handler calls never spawns a thread. The thread is
        a daemon: a read that can never return leaves an abandoned thread that dies with the interpreter rather
        than blocking shutdown.
        """
        if self._reader_thread is not None:
            return
        thread = threading.Thread(
            target=self._run_message_reader,
            name="horde-message-queue-reader",
            daemon=True,
        )
        self._reader_thread = thread
        thread.start()

    def _run_message_reader(self) -> None:
        """Drain the shared queue into the buffer whenever a tick requests it, until stopped.

        Parks on the drain request between ticks so it consumes the queue no faster than the control loop asks
        for it, which keeps a scripted test double that hands out a finite ``empty()``/``get()`` sequence
        exact. A physical read that cannot return blocks only this thread; the requesting tick observes the
        missing quiescence and returns without it.
        """
        while True:
            self._reader_drain_request.wait()
            if self._reader_stop.is_set():
                return
            self._reader_drain_request.clear()
            self._drain_backlog_into_buffer()
            self._reader_quiescent.set()

    def _drain_backlog_into_buffer(self) -> None:
        """Move every currently-available message from the queue into the buffer, in arrival order.

        Uses the same ``empty()``-gated non-blocking ``get()`` the inline drain used, so the readable poll and
        the framed body read stay one operation against either the real queue or a test double. A read that
        blocks on a torn frame never returns here, leaving :attr:`_reader_read_started_at` stamped for the
        corruption watchdog. Any error other than an empty queue is captured and surfaced on the next tick
        rather than lost in the thread, matching how an inline read failure would have propagated.
        """
        while True:
            try:
                if self._process_message_queue.empty():
                    return
            except BaseException as exc:  # noqa: BLE001 - relayed to the control-loop thread verbatim
                self._reader_error = exc
                return
            self._reader_read_started_at = time.monotonic()
            try:
                message = self._process_message_queue.get(block=False)
            except queue.Empty:
                self._reader_read_started_at = None
                return
            except BaseException as exc:  # noqa: BLE001 - relayed to the control-loop thread verbatim
                self._reader_read_started_at = None
                self._reader_error = exc
                return
            self._reader_read_started_at = None
            with self._reader_lock:
                self._reader_buffer.append(message)

    def _request_reader_drain_and_wait(self) -> None:
        """Ask the reader to drain the current backlog and wait a bounded time for it to quiesce."""
        self._reader_quiescent.clear()
        self._reader_drain_request.set()
        self._reader_quiescent.wait(timeout=self._READER_TICK_DRAIN_BUDGET_SECONDS)

    def request_channel_drain(self) -> None:
        """Ask the reader to drain the shared queue now, without waiting for it or handling what it reads.

        For a caller that holds the control loop while it waits on a child, such as an end path joining a
        process. A child cannot finish exiting until its feeder thread has written every message it queued, and
        a write into a full pipe stalls while holding the queue's shared writer lock. The drained messages wait
        in the buffer and the next tick handles them in arrival order, as if that tick had read them itself.
        """
        self._ensure_message_reader_running()
        self._reader_drain_request.set()

    def _take_buffered_messages(self) -> list[HordeProcessMessage]:
        """Remove and return everything buffered so far, in arrival order."""
        with self._reader_lock:
            messages = list(self._reader_buffer)
            self._reader_buffer.clear()
        return messages

    def _raise_pending_reader_error(self) -> None:
        """Re-raise on the control-loop thread any error the reader captured, matching an inline read failure."""
        error = self._reader_error
        if error is None:
            return
        self._reader_error = None
        raise error

    def stop_message_reader(self) -> None:
        """Signal the reader thread to exit; a thread wedged in a read stays abandoned as a harmless daemon."""
        self._reader_stop.set()
        self._reader_drain_request.set()

    def check_message_channel_health(self) -> bool:
        """Judge the shared channel corrupt when a read has been stuck past the threshold with backlog present.

        A read stuck this long cannot clear in place, so on the first detection this logs CRITICAL and fires
        the registered escalation handler exactly once (a loud abort and restart). Returns whether the channel
        is judged corrupt. Called from the same control-loop maintenance point as deadlock detection.

        Two shapes are judged. A read stuck past :data:`_CHANNEL_STUCK_READ_THRESHOLD_SECONDS` with a backlog
        is a torn frame on the read side. Nothing delivered from any child for
        :data:`_CHANNEL_SILENCE_THRESHOLD_SECONDS`, after the channel has delivered before and while a child
        that once reported is still meant to be running, is a wedged write side (a writer that died holding
        the shared writer lock). Both are unrepairable in place and take the same escalation.
        """
        now = time.monotonic()
        started_at = self._reader_read_started_at
        if started_at is not None:
            stuck_seconds = now - started_at
            if stuck_seconds >= self._CHANNEL_STUCK_READ_THRESHOLD_SECONDS and self._queue_reports_backlog():
                self._report_channel_corruption(
                    f"a queue read has not returned in {stuck_seconds:.0f}s while a backlog remains",
                    f"shared message channel read stuck {stuck_seconds:.0f}s with backlog",
                )
                return True
        last_received_at = self._last_message_received_at
        if last_received_at is None:
            return False
        silent_seconds = now - last_received_at
        if silent_seconds < self._CHANNEL_SILENCE_THRESHOLD_SECONDS:
            return False
        if not self._a_reporting_child_is_expected_alive():
            return False
        self._report_channel_corruption(
            f"no child has delivered a message in {silent_seconds:.0f}s although children that reported before "
            "are still running (their sends are blocked on the shared writer lock)",
            f"shared message channel silent {silent_seconds:.0f}s with live children",
        )
        return True

    def _a_reporting_child_is_expected_alive(self) -> bool:
        """Whether some child that once reported over the channel is still meant to be running."""
        return any(info.has_ever_reported and not info.end_intended for info in self._process_map.values())

    def _report_channel_corruption(self, description: str, reason: str) -> None:
        """Log the verdict and fire the escalation handler, once per dispatcher lifetime."""
        if self._channel_corruption_reported:
            return
        self._channel_corruption_reported = True
        logger.critical(
            f"Shared child-to-parent message channel is corrupt: {description}. The channel cannot be repaired "
            "in place (children inherit it); escalating to a terminal restart.",
        )
        if self._on_channel_corrupt is not None:
            self._on_channel_corrupt(reason)

    def _queue_reports_backlog(self) -> bool:
        """Whether the queue can confirm pending items. A queue that cannot report depth cannot deny a backlog."""
        try:
            return self._process_message_queue.qsize() > 0
        except NotImplementedError:
            # Platforms without a shared counter (e.g. macOS) cannot report depth; a read stuck this long is
            # itself evidence of an unconsumed frame, so a missing count must not veto the corruption verdict.
            return True
        except Exception:  # noqa: BLE001 - a queue that cannot answer its own depth is treated as backlogged
            return True

    def _classify_retired_launch_message(self, message: HordeProcessMessage) -> _RetiredLaunchMessageAction:
        """Classify a message that may belong to an intentionally retired launch."""
        retired_launch = self._process_map.get_retired_launch(
            message.process_id,
            message.process_launch_identifier,
        )
        if retired_launch is None:
            return _RetiredLaunchMessageAction.NOT_RETIRED

        if isinstance(
            message,
            (
                HordeInferenceResultMessage,
                HordeSafetyResultMessage,
                HordeAlchemyResultMessage,
                HordeAnnotationResultMessage,
                HordeStripResultMessage,
                HordePostProcessResultMessage,
                *_STAGE_RESULT_MESSAGE_TYPES,
            ),
        ):
            if isinstance(message, HordePostProcessResultMessage) and self._should_accept_retired_post_process_result(
                message,
                retired_launch,
            ):
                logger.info(
                    f"Accepting post-processing result from retired post_process process {message.process_id} "
                    f"launch {message.process_launch_identifier} for job {message.job_id}.",
                )
                return _RetiredLaunchMessageAction.ACCEPT_POST_PROCESS_RESULT

            if isinstance(message, HordeSafetyResultMessage) and self._should_accept_retired_safety_result(
                message,
                retired_launch,
            ):
                logger.info(
                    f"Accepting safety verdict from retired safety process {message.process_id} launch "
                    f"{message.process_launch_identifier} for job {message.job_id}; the job is still awaiting "
                    "the verdict this launch produced.",
                )
                return _RetiredLaunchMessageAction.ACCEPT_SAFETY_RESULT

            logger.warning(
                f"Ignoring result message from retired {retired_launch.process_type.name.lower()} process "
                f"{message.process_id} launch {message.process_launch_identifier} "
                f"({retired_launch.reason}): {type(message).__name__}",
            )
            # A safety verdict dropped here belonged to a launch that no longer owns the job's check, so it is
            # the only signal that this launch will not deliver one; flag it so the recovery coordinator
            # re-checks the job at once instead of leaving it stranded in SAFETY_CHECKING until the orphan
            # watchdog's grace elapses. Replacing the safety process is routine (whole-card residency moves it
            # off and back onto the GPU), so without this such drops can pile up faster than the watchdog
            # clears them and wedge the pipeline.
            if isinstance(message, HordeSafetyResultMessage):
                self._safety_verdicts_known_lost.add(message.job_id)
            if isinstance(message, HordePostProcessResultMessage):
                self._post_process_results_known_lost.add(message.job_id)
                self._release_post_process_reserve(message.job_id)
            return _RetiredLaunchMessageAction.IGNORE

        if self._is_late_retired_liveness_message(message):
            logger.debug(
                f"Ignoring late {type(message).__name__} from retired "
                f"{retired_launch.process_type.name.lower()} process {message.process_id} "
                f"launch {message.process_launch_identifier} ({retired_launch.reason})",
            )
            return _RetiredLaunchMessageAction.IGNORE

        logger.warning(
            f"Ignoring unexpected {type(message).__name__} from retired "
            f"{retired_launch.process_type.name.lower()} process {message.process_id} "
            f"launch {message.process_launch_identifier} ({retired_launch.reason})",
        )
        return _RetiredLaunchMessageAction.IGNORE

    def _should_accept_retired_post_process_result(
        self,
        message: HordePostProcessResultMessage,
        retired_launch: RetiredProcessLaunch,
    ) -> bool:
        """Return whether a retired post-processing launch still owns the job result it produced."""
        if retired_launch.process_type is not HordeProcessType.POST_PROCESS:
            return False
        if message.state == GENERATION_STATE.faulted or message.job_image_results is None:
            return False
        return self._job_tracker.is_current_post_processing_attempt(
            message.job_id,
            process_id=message.process_id,
            process_launch_identifier=message.process_launch_identifier,
        )

    def _should_accept_retired_safety_result(
        self,
        message: HordeSafetyResultMessage,
        retired_launch: RetiredProcessLaunch,
    ) -> bool:
        """Return whether a retired safety launch still owns the verdict the job is waiting for.

        A safety verdict is keyed on the job, not on the launch generation: a launch retired mid-check (the
        safety process is moved off and back onto the GPU as a routine placement change) still evaluates and
        returns the jobs it was given, and that verdict is the only one those jobs will ever get. Ownership
        is what keeps the retired-launch guard's protection intact for everything else: a job already
        resolved, or one a later launch is re-checking, no longer matches, so a stale or duplicate verdict
        cannot overwrite state the current attempt owns.
        """
        if retired_launch.process_type is not HordeProcessType.SAFETY:
            return False
        return self._job_tracker.is_current_safety_attempt(
            message.job_id,
            process_id=message.process_id,
            process_launch_identifier=message.process_launch_identifier,
        )

    def _is_late_retired_liveness_message(self, message: HordeProcessMessage) -> bool:
        """Return true for stale terminal/liveness messages expected after intentional retirement."""
        if isinstance(message, (HordeProcessHeartbeatMessage, HordeProcessMemoryMessage)):
            return True
        return isinstance(message, HordeProcessStateChangeMessage) and message.process_state in (
            HordeProcessState.PROCESS_ENDING,
            HordeProcessState.PROCESS_ENDED,
        )

    def _record_completed_job(self, process_id: int) -> None:
        """Bump the producing process's completed-work counter (inference, safety check, or alchemy form).

        Surfaced per-process in the live view as running feedback; the safety process is the main
        beneficiary, since its checks are otherwise too fast for any state change to be visible.
        """
        process_info = self._process_map.get(process_id)
        if process_info is not None:
            process_info.num_jobs_completed += 1

    def _release_post_process_reserve(self, job_id: GenerationID) -> None:
        """Drop the active post-processing VRAM reserve for ``job_id``."""
        self._reserve_ledger.release(POST_PROCESS_RESERVE_FLOW, str(job_id))

    def _observe_chain_peak(self, message: HordeProcessMemoryMessage) -> None:
        """Fold a post-processing lane's report into the chain it is running, and commit a finished chain.

        The figure learned is the growth of the lane's reservation over the chain, its highest peak less its lowest
        reservation while the chain ran, which is the quantity a chain's booking charges. Each report's peak covers
        the time since the report before, so a chain is committed on the first report after its result. The lane's
        report at a chain's start covers the time before it and is read for its reservation alone.
        """
        if self._footprint_store is None:
            return
        process_info = self._process_map.get(message.process_id)
        if process_info is None or process_info.process_type is not HordeProcessType.POST_PROCESS:
            return
        reserved_mb = message.process_reserved_mb
        peak_mb = message.process_peak_reserved_mb
        running = self._chain_peaks.get(message.process_id)
        if running is not None and running.finished:
            if peak_mb is not None:
                running.peak_reserved_mb = max(running.peak_reserved_mb, float(peak_mb))
            self._commit_chain_peak(running, total_vram_mb=message.vram_total_mb)
            del self._chain_peaks[message.process_id]
            running = None
        job = process_info.last_job_referenced
        if (
            process_info.last_process_state is not HordeProcessState.POST_PROCESSING
            or job is None
            or reserved_mb is None
        ):
            return
        if running is None or running.job.id_ != job.id_:
            self._chain_peaks[message.process_id] = _ChainPeak(job=job, floor_reserved_mb=float(reserved_mb))
            return
        running.floor_reserved_mb = min(running.floor_reserved_mb, float(reserved_mb))
        if peak_mb is not None:
            running.peak_reserved_mb = max(running.peak_reserved_mb, float(peak_mb))

    def _note_chain_finished(self, job_id: GenerationID) -> None:
        """Mark the chain of ``job_id`` finished, so its lane's next report commits it."""
        for running in self._chain_peaks.values():
            if running.job.id_ == job_id:
                running.finished = True

    def _commit_chain_peak(self, running: _ChainPeak, *, total_vram_mb: int | None) -> None:
        """Record one finished chain's growth under its post-processing key for the lane's card."""
        key = post_process_footprint_key(running.job, card_total_gb=card_total_gb(total_vram_mb))
        growth_mb = running.peak_reserved_mb - running.floor_reserved_mb
        if self._footprint_store is None or key is None or growth_mb <= 0.0:
            return
        self._footprint_store.observe_peak(
            key,
            growth_mb,
            plausible_max_mb=plausible_activation_ceiling_mb(total_vram_mb),
        )

    def _handle_heartbeat(self, message: HordeProcessHeartbeatMessage) -> None:
        """Handle a heartbeat message from a child process."""
        self._process_map.on_heartbeat(
            message.process_id,
            heartbeat_type=message.heartbeat_type,
            percent_complete=message.percent_complete,
            current_step=message.current_step,
            total_steps=message.total_steps,
            iterations_per_second=message.iterations_per_second,
            nonadvancing_step_repeats=message.nonadvancing_step_repeats,
        )

        # Grade the slot's sampling pace beat by beat (the per-step floor). Runs after on_heartbeat so the
        # freshly-updated inter-beat delta and step count are what the detector reads.
        if message.heartbeat_type == HordeHeartbeatType.INFERENCE_STEP and self._on_inference_step is not None:
            self._on_inference_step(message.process_id)

        in_progress_job_info = self._process_map[message.process_id].current_inference_job()

        if message.process_warning is not None and (
            in_progress_job_info is not None and in_progress_job_info.payload.n_iter < 4
        ):
            logger.warning(f"Process {message.process_id} warning: {message.process_warning}")

            model_name = self._process_map[message.process_id].loaded_horde_model_name
            model_baseline = self._model_metadata.get_baseline(model_name) if model_name is not None else None

            if model_baseline is not None:
                logger.warning(f"Model baseline triggering warning: {model_baseline}")

            if in_progress_job_info.payload.n_iter != 1:
                logger.warning(f"Batched job triggering warning: {in_progress_job_info.payload.n_iter} images")
                logger.warning("If you think this is in error, please contact the devs on github or discord.")

    def _handle_memory_report(self, message: HordeProcessMemoryMessage) -> None:
        """Handle a memory usage report from a child process."""
        if self._component_residency_map is not None:
            # Reached only after the exact-launch-id gate above, so the map's own stale-launch guard is a
            # belt-and-suspenders defence for a report that slipped past (e.g. a race with expiry).
            self._component_residency_map.update_from_report(
                message.process_id,
                message.process_launch_identifier,
                message.held_components,
            )
        self._process_map.on_memory_report(
            process_id=message.process_id,
            ram_usage_bytes=message.ram_usage_bytes,
            ram_private_bytes=message.ram_private_bytes,
            ram_private_peak_bytes=message.ram_private_peak_bytes,
            vram_usage_mb=message.vram_usage_mb,
            total_vram_mb=message.vram_total_mb,
            open_fds=message.open_fds,
            fd_soft_limit=message.fd_soft_limit,
            process_reserved_mb=message.process_reserved_mb,
            process_allocated_mb=message.process_allocated_mb,
            process_peak_reserved_mb=message.process_peak_reserved_mb,
            process_aimdo_mb=message.process_aimdo_mb,
            report_sampled_at=message.sampled_at,
            held_components=message.held_components,
        )
        if message.clearance_wait_entry:
            self._note_clearance_wait_entered(message)
        self._observe_footprint_peak(message)
        self._observe_chain_peak(message)
        self._observe_resident_footprint(message)
        self._observe_safety_footprint(message)
        self._observe_safety_check_peak(message)

    def _note_clearance_wait_entered(self, message: HordeProcessMemoryMessage) -> None:
        """Stamp the child's clearance wait entry on its record, at the instant the child sampled the report.

        The child's sample time is compared against the parent's ownership stamp on the same host clock. The
        receipt time would lag by however long the report sat in the queue. A report with a job is also kept as
        that job's encode boundary, with the report's reservation and the sending launch.
        """
        process_info = self._process_map.get(message.process_id)
        if process_info is None:
            return
        sampled_at = message.sampled_at if message.sampled_at is not None else time.time()
        process_info.note_clearance_wait_entered(sampled_at)
        if message.clearance_wait_job_id is None:
            return
        process_info.note_clearance_boundary(
            ClearanceBoundaryReport(
                job_id=message.clearance_wait_job_id,
                process_launch_identifier=message.process_launch_identifier,
                reserved_mb=float(message.process_reserved_mb) if message.process_reserved_mb is not None else None,
                sampled_at=sampled_at,
            ),
        )

    def _observe_footprint_peak(self, message: HordeProcessMemoryMessage) -> None:
        """Fold a reported VRAM peak into its running job's sampling figure, if cleanly attributable.

        The store's SAMPLE window counts jobs, so a reading is not an observation on its own. Each reading
        attributed to a job raises that job's running maximum, and the maximum is committed once when the
        job ends (:meth:`_commit_job_sampling_peak`). Readings after the backend's end-of-run unload stay in
        the fold: the child resets its high-water at each read, so the report sent after the unload still
        includes the sampling interval before it, and a lower reading cannot raise a maximum anyway.

        The measured peaks recorded here raise admission pricing of sampling work (the scheduler reads the
        same store when pricing a job's sampling peak). Only the unambiguous case is wired here: a monolithic
        inference process whose single tracked job is genuinely in progress on a lane that holds the job's
        model, whose baseline is known, and whose peak reading is positive. The disaggregated case is observed
        by the orchestrator, not here. Such a report's peak is attributed to the SAMPLE stage (the dominant
        activation term of a whole monolithic job). Reports from the disaggregated lanes
        (VAE/text-encode/post-process), from idle or between-job inference slots, from a slot still primed ahead
        of its first step, or with an unknown baseline are left unattributed rather than guessed: the parent
        cannot reliably bind those peaks to one stage/job at this seam.
        """
        if self._footprint_store is None:
            return
        self._commit_ended_job_sampling_peaks()

        peak_mb = message.process_peak_reserved_mb
        if peak_mb is None or peak_mb <= 0:
            return

        process_info = self._process_map.get(message.process_id)
        if process_info is None or process_info.process_type is not HordeProcessType.INFERENCE:
            return

        job = process_info.current_inference_job()
        if job is None or job.id_ is None or job.model is None:
            return
        # A lane still holding another model reports that model's allocator high-water, and the first reading
        # freezes the job's key, so a swap's readings would raise the previous model's figure for the whole job.
        if process_info.loaded_horde_model_name != job.model:
            self._footprint_readings_on_other_model += 1
            logger.trace(
                f"Learned footprint: dropping process {message.process_id}'s {peak_mb:.0f} MB reading for "
                f"{job.model}, since the lane holds {process_info.loaded_horde_model_name}.",
            )
            return

        # Bind the peak to a genuinely-running job: the slot's referenced job must be in progress, which
        # ties the peak-since-last-report to that job's sampling rather than to a merely-preloaded slot.
        if job not in self._job_tracker.jobs_in_progress:
            return
        # A primed lane has taken the job but not reached its first step: under the clearance lease it holds its
        # encode working set alone, otherwise it is still loading. Either peak is well under the sampling peak,
        # and once trusted the store's measurement lowers the job's price toward it.
        if process_info.last_process_state is HordeProcessState.INFERENCE_PRIMED:
            return

        baseline = self._model_metadata.get_baseline(job.model)
        if baseline is None:
            return

        width = job.payload.width
        height = job.payload.height
        card_gb = card_total_gb(process_info.total_vram_mb)
        if width is None or height is None or card_gb is None:
            return

        key = FootprintKey(
            model_baseline=str(baseline),
            resolution_bucket=ResolutionBucket.from_dimensions(width, height, job.payload.n_iter or 1),
            platform=sys.platform,
            card_total_gb=card_gb,
            stage=FootprintStage.SAMPLE,
        )
        # The reading is the process's allocator high-water, not the job's. A process that cached another
        # checkpoint, or overflowed, reports a figure near the size of the card against this job's key, and the
        # watermark only rises, so the reading is bounded by what a job in this key's band can plausibly need.
        # The bound is applied per reading so one implausible reading never costs the job its plausible ones.
        plausible_max_mb = plausible_sampling_peak_mb(
            key,
            self._process_map.get_reported_total_vram_mb(device_index=process_info.device_index),
            batch=job.payload.n_iter or 1,
        )
        if plausible_max_mb is not None and peak_mb > plausible_max_mb:
            logger.trace(
                f"Learned footprint {key.stage}/{key.model_baseline}: dropping {peak_mb:.0f} MB above the "
                f"plausible ceiling {plausible_max_mb:.0f} MB.",
            )
            return
        running = self._job_sampling_peaks.get(job.id_)
        if running is None:
            self._job_sampling_peaks[job.id_] = _JobSamplingPeak(
                key=key,
                class_key=job_class_key(key, job),
                peak_mb=float(peak_mb),
                plausible_max_mb=plausible_max_mb,
                predicted_weights_mb=predict_job_weight_mb(job, str(baseline)),
                activation_ceiling_mb=predict_job_sampler_only_vram_mb(job, str(baseline)),
            )
        elif peak_mb > running.peak_mb:
            running.peak_mb = float(peak_mb)
            running.plausible_max_mb = plausible_max_mb

    def _commit_job_sampling_peak(self, job_id: GenerationID) -> None:
        """Commit ``job_id``'s highest sampling reading to the store as one observation, if it has one.

        A job whose measured footprint shows its checkpoint was on the card whole
        (:meth:`_JobSamplingPeak.sampled_with_weights_whole`) also commits its peak less the weights it held under
        the activation key. A partially loaded job commits no activation. Its peak can carry streamed weights and
        whatever else the process held, which read as activation once only the small resident share is taken off.
        The activation is bounded by the job's static sampler-only seed, since the non-weight part of a job cannot
        exceed the whole job's seed.
        """
        running = self._job_sampling_peaks.pop(job_id, None)
        if running is None or self._footprint_store is None:
            return
        self._footprint_store.observe_job_peak(
            running.key,
            running.class_key,
            running.peak_mb,
            plausible_max_mb=running.plausible_max_mb,
        )
        if running.peak_resident_weights_mb is None or not running.sampled_with_weights_whole():
            return
        activation = {"stage": FootprintStage.SAMPLE_ACTIVATION}
        self._footprint_store.observe_job_peak(
            running.key.model_copy(update=activation),
            running.class_key.model_copy(update=activation),
            running.peak_mb - running.peak_resident_weights_mb,
            plausible_max_mb=running.activation_ceiling_mb,
        )

    def _commit_ended_job_sampling_peaks(self) -> None:
        """Commit the figure of every folded job that has left progress without a result reaching this handler.

        A job ends here on its result, but a replaced or ended process takes its job out of progress
        elsewhere. Committing on the next report keeps those readings and keeps the fold from growing.
        """
        if not self._job_sampling_peaks:
            return
        in_progress_ids = {job.id_ for job in self._job_tracker.jobs_in_progress}
        for job_id in [job_id for job_id in self._job_sampling_peaks if job_id not in in_progress_ids]:
            self._commit_job_sampling_peak(job_id)

    def _observe_job_footprint(self, message: HordeJobMetricsMessage) -> None:
        """Record a child's measured per-job VRAM footprint into the learned-footprint store.

        The backend measures what the run actually occupied on the device and reports it with the geometry
        and stage needed to bucket it, which is stronger evidence than anything the parent can infer from a
        memory report: the parent has to bind a peak to a job by timing and slot state, while the footprint
        arrives already attributed. The store's own keying is used (see
        :meth:`~horde_worker_regen.process_management.resources.vram_footprints.LearnedFootprintStore.observe_job_footprint`),
        so there is one bucketing rule rather than one per observation seam.

        Alchemy forms carry no image-generation baseline and are skipped. A footprint that does not name its
        baseline falls back to the parent's model metadata; one that cannot be keyed at all is dropped by the
        store rather than guessed at here.

        The weights the job held at its peak are kept beside its running sampling peak, which commits when the
        job's result arrives after these metrics, so the two can be split into weights and activation there.
        """
        store = self._footprint_store
        if store is None or message.is_alchemy:
            return

        footprint = message.phase_metrics.vram_footprint
        if footprint is None:
            return

        running = next(
            (peak for job_id, peak in self._job_sampling_peaks.items() if str(job_id) == message.job_id),
            None,
        )
        if running is not None:
            running.peak_resident_weights_mb = footprint.peak_resident_weights_mb

        baseline = self._model_metadata.get_baseline(footprint.model_name) if footprint.model_name else None
        process_info = self._process_map.get(message.process_id)
        store.observe_job_footprint(
            footprint,
            baseline=str(baseline) if baseline is not None else None,
            platform=sys.platform,
            card_total_gb=card_total_gb(process_info.total_vram_mb) if process_info is not None else None,
            # The backend measures weights alone; the resident population the store keeps (and every consumer
            # that nets it back out) is in whole-device terms, the process's context included.
            context_constant_mb=platform_context_constant_mb(),
            resident_floor_mb=predict_model_weight_mb(footprint.model_name, str(baseline) if baseline else None),
        )

    def _model_residency_settled(self, process_id: int, *, sampled_at: float | None) -> bool:
        """Whether ``process_id``'s model residency has been stable long enough to be measured.

        Measured from the last model-load state change the child confirmed, against the time the reading was
        sampled rather than the time it was handled, so a report queued behind a burst is judged by when the
        allocator was actually read. A slot with no confirmed residency change reads unsettled: there is no
        evidence its reservation has come to rest, and a guess in the permissive direction would fold a
        mid-load reading into a raise-only watermark.
        """
        changed_at = self._last_model_load_change_at.get(process_id)
        if changed_at is None:
            return False
        reference = time.time() if sampled_at is None else sampled_at
        return (reference - changed_at) >= _RESIDENT_OBSERVATION_SETTLE_SECONDS

    def _observe_resident_footprint(self, message: HordeProcessMemoryMessage) -> None:
        """Record an idle inference slot's resident weight footprint into the learned-footprint store.

        The resident figure is what a loaded checkpoint costs the card with nothing running against it, which
        a consumer needs in order to price keeping (or displacing) a slot that already holds a model. It is
        taken only from the unambiguous case: an inference slot in an idle state, holding a model whose
        baseline is known, with no tracked job of its own in progress, whose residency has been stable for
        :data:`_RESIDENT_OBSERVATION_SETTLE_SECONDS`. Anything else is a slot whose reservation still holds
        activation or is still moving, and folding either into a raise-only watermark would over-price
        residency permanently.

        The charge is the process's live allocation (``process_allocated_mb``) plus the platform's fixed
        CUDA-context constant. The allocator's reservation is deliberately not used: the caching allocator
        retains blocks freed by earlier activation, so an idle slot's reservation is the high-water mark of
        the work it last ran rather than the at-rest cost of its weights, and it is reclaimable on demand.
        Device-view readings (``vram_usage_mb``) are likewise not consulted: they report device-wide
        occupancy on one platform and a per-process view on another, so they are never a per-process charge.
        """
        store = self._footprint_store
        if store is None:
            return

        allocated_mb = message.process_allocated_mb
        if allocated_mb is None or allocated_mb <= 0:
            return

        process_info = self._process_map.get(message.process_id)
        if process_info is None or process_info.process_type is not HordeProcessType.INFERENCE:
            return
        if process_info.last_process_state not in _RESIDENT_OBSERVATION_IDLE_STATES:
            return

        model_name = process_info.loaded_horde_model_name
        if model_name is None:
            return

        job = process_info.current_inference_job()
        if job is not None and job in self._job_tracker.jobs_in_progress:
            return

        if not self._model_residency_settled(message.process_id, sampled_at=message.sampled_at):
            return

        # "Loaded" names the slot's model, not where its weights are. Under the clearance lease a slot keeps
        # its checkpoint in system RAM between jobs, so its allocator holds a context and at most a text
        # encoder. Recorded as the checkpoint's resident cost, that figure would contradict the seed and
        # retire the whole-card claim a heavy model really needs. The check is the same one admission uses to
        # credit resident weights, so the store only learns what admission would also count.
        if not self._horde_model_map.weights_resident_on_process(model_name, process_info):
            return

        baseline = self._model_metadata.get_baseline(model_name)
        card_gb = card_total_gb(process_info.total_vram_mb)
        if baseline is None or card_gb is None:
            return

        key = FootprintKey(
            model_baseline=str(baseline),
            resolution_bucket=None,
            platform=sys.platform,
            card_total_gb=card_gb,
            stage=FootprintStage.RESIDENT,
            checkpoint=model_name,
        )
        store.observe_peak(
            key,
            platform_context_constant_mb() + float(allocated_mb),
            plausible_min_mb=predict_model_weight_mb(model_name, str(baseline)),
        )

    def _observe_safety_footprint(self, message: HordeProcessMemoryMessage) -> None:
        """Record the safety process's at-rest device footprint into the learned-footprint store.

        A GPU-resident safety process reports its allocator fields like any other GPU child, so what it
        actually costs the card is measurable rather than assumed. The charge is the live allocation
        (``process_allocated_mb``), never the peak and never the reservation: an evaluation's transient spike
        is reclaimable and is not what safety costs while it waits, and the caching allocator holds that
        spike's blocks in its reservation long after the evaluation ends, so pricing residency from either
        would keep safety off the card long after it would fit. For the same reason a busy safety process is
        skipped, since its allocation still holds the evaluation it is running. The context constant is added
        because the residency question is about the whole device footprint, the context included, which is
        only freed by the process exiting.
        """
        store = self._footprint_store
        if store is None:
            return

        allocated_mb = message.process_allocated_mb
        if allocated_mb is None or allocated_mb <= 0:
            return

        process_info = self._process_map.get(message.process_id)
        if process_info is None or process_info.process_type is not HordeProcessType.SAFETY:
            return
        card_gb = card_total_gb(process_info.total_vram_mb)
        if process_info.is_process_busy() or card_gb is None:
            return

        key = FootprintKey(
            model_baseline=SAFETY_PROCESS_BASELINE,
            resolution_bucket=None,
            platform=sys.platform,
            card_total_gb=card_gb,
            stage=FootprintStage.SAFETY,
        )
        store.observe_peak(key, platform_context_constant_mb() + float(allocated_mb))

    def _observe_safety_check_peak(self, message: HordeProcessMemoryMessage) -> None:
        """Record the safety process's device footprint at the peak of an evaluation.

        The allocator's peak counter covers the interval since the child's previous report, and the child
        reports as each evaluation ends, so the report that follows a check carries that check's high
        water. Its excess over the at-rest footprint is the room a check needs while it runs, which the
        scheduler books before sending the next one.
        """
        store = self._footprint_store
        peak_reserved_mb = message.process_peak_reserved_mb
        if store is None or peak_reserved_mb is None or peak_reserved_mb <= 0:
            return
        process_info = self._process_map.get(message.process_id)
        if process_info is None or process_info.process_type is not HordeProcessType.SAFETY:
            return
        card_gb = card_total_gb(process_info.total_vram_mb)
        if card_gb is None:
            return
        key = FootprintKey(
            model_baseline=SAFETY_PROCESS_BASELINE,
            resolution_bucket=None,
            platform=sys.platform,
            card_total_gb=card_gb,
            stage=FootprintStage.SAFETY_CHECK,
        )
        store.observe_peak(key, platform_context_constant_mb() + float(peak_reserved_mb))

    def _handle_process_state_change(self, message: HordeProcessStateChangeMessage) -> None:
        """Handle a process state change message."""
        reporting = self._process_map[message.process_id]
        if message.vram_unload_served and message.process_launch_identifier == reporting.process_launch_identifier:
            # Retired before the same-state return below: an idle lane serves an unload without changing state.
            # A report from an earlier launch is ignored, because the count belongs to the launch it was sent to.
            reporting.note_vram_unload_served()

        if self._process_map[message.process_id].last_process_state == message.process_state:
            # No transition to apply, but the report is still evidence the child is alive. A child that
            # re-sends its current state (a boot progress beat, where no heartbeat is legal yet) must not be
            # judged silent for the whole window it spends there.
            self._process_map.note_liveness_report(message.process_id)
            return

        # Captured before the slot's state is advanced below; the lost-result reap needs the state the
        # slot is transitioning *from* to tell a post-inference idle from the dispatch window.
        previous_state = self._process_map[message.process_id].last_process_state
        previous_state_started_at = self._process_map[message.process_id].last_process_state_started_at

        # A refused state is stale, so the reactions below must not fire on it. An idle report from an ended
        # launch must not reap a lost result, and a sampling report from one must not mark a model in use.
        if not self._process_map.on_process_state_change(
            process_id=message.process_id,
            new_state=message.process_state,
        ):
            return

        if message.process_state == HordeProcessState.PROCESS_ENDING:
            logger.info(f"Process {message.process_id} is ending")
            self._process_map.on_process_ending(process_id=message.process_id)

        if message.process_state == HordeProcessState.PROCESS_ENDED:
            logger.info(f"Process {message.process_id} has ended with message: {message.info}")
        else:
            logger.debug(f"Process {message.process_id} changed state to {message.process_state}")

        if message.process_state == HordeProcessState.TORCH_GPU_INCOMPATIBLE:
            # A torch-bearing inference child found the installed PyTorch does not carry kernels for this GPU. Latch
            # it here (the parent never imports torch) so the poppers stop popping and the TUI can surface
            # the reason. The child includes the operator-facing detail in `info`. Relay it verbatim. The
            # mismatch is a build/hardware fact, so this is sticky for the session.
            if not self._state.gpu_torch_incompatible:
                logger.critical(
                    f"Process {message.process_id} reports the installed PyTorch cannot run this GPU; "
                    f"the worker will stop popping jobs. {message.info}",
                )
            self._state.gpu_torch_incompatible = True
            self._state.gpu_torch_incompatible_reason = message.info

        if message.process_state == HordeProcessState.ACCELERATOR_UNUSABLE:
            # The device refused a child's first allocation. Latched here because the parent never imports
            # torch and cannot test the device itself. Sticky for the session, since nothing the worker
            # restarts repairs a host driver.
            if not self._state.accelerator_unusable:
                # Log contract: analysis/log_signatures.py (accelerator_unusable).
                logger.critical(
                    f"Process {message.process_id} reports the accelerator is unusable. The worker will stop "
                    f"popping jobs. {message.info}",
                )
            self._state.accelerator_unusable = True
            self._state.accelerator_unusable_reason = message.info

        if message.process_state == HordeProcessState.TORCH_BUILD_CPU_ONLY:
            # A torch-bearing inference child found the installed PyTorch is a CPU-only build. Latch it here
            # (the parent never imports torch) so the image popper stops popping while alchemy keeps running,
            # and the TUI can surface the reason. Build fact, so sticky for the session. This is the runtime
            # equivalent of a 'cpu' install sentinel, for a CPU torch build whose sentinel was never set.
            if not self._state.torch_build_cpu_only:
                logger.warning(
                    f"Process {message.process_id} reports a CPU-only torch build; image generation is "
                    f"disabled (alchemy continues). {message.info}",
                )
            self._state.torch_build_cpu_only = True
            self._state.torch_build_cpu_only_reason = message.info

        # INFERENCE_PRIMED is the dispatch-edge state the whole-job slot now reports (it advances to
        # INFERENCE_STARTING parent-side on the first step), so the model-in-use bookkeeping fires here;
        # stage lanes (disaggregated sample, text-encode) still emit INFERENCE_STARTING directly, so both
        # are handled. The bookkeeping is idempotent for the primed->starting upgrade.
        if message.process_state in (
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.INFERENCE_STARTING,
        ):
            self._handle_inference_starting(message.process_id)

        if message.process_state == HordeProcessState.UNLOADED_MODEL_FROM_VRAM:
            self._process_map.on_model_vram_clear(process_id=message.process_id)

        if (
            message.process_state == HordeProcessState.UNLOADED_MODEL_FROM_RAM
            and self._process_map[message.process_id].last_process_state != HordeProcessState.UNLOADED_MODEL_FROM_RAM
        ):
            logger.opt(colors=True).info(
                "<fg #7b7d7d>Process {} cleared RAM: {}</>",
                message.process_id,
                message.info,
            )
            self._process_map.on_model_ram_clear(process_id=message.process_id)

        if message.process_state == HordeProcessState.WAITING_FOR_JOB:
            self._reap_lost_inference_result(
                message.process_id,
                previous_state=previous_state,
                previous_state_started_at=previous_state_started_at,
            )

    def _handle_inference_starting(self, process_id: int) -> None:
        """Apply the whole-job inference bookkeeping when an INFERENCE process reports it is sampling.

        The parent-tracked model residency and batch invariant belong to whole-job inference on an INFERENCE
        process. The disaggregated stage lanes reuse busy states to mark themselves working (the encode
        service reports ``INFERENCE_STARTING``, the image lane ``POST_PROCESSING``) but hold no parent-tracked
        model on that process, so they carry none of this bookkeeping; applying it would fault on their absent
        model. A disaggregated sample stage runs on an INFERENCE process and keeps the loaded-model invariant
        (its UNet is resident), but it batches per-slice and reports no matching model-load transition to flip
        an ``IN_USE`` mark back, so the whole-job batch guard and the model-map ``IN_USE`` update (which assume
        a whole job) are skipped for a pinned sampler. The reservation is that sampler's marker and is still
        held when it reports ``INFERENCE_STARTING`` (it is released only on the sample result).
        """
        process_info = self._process_map[process_id]
        if process_info.process_type != HordeProcessType.INFERENCE:
            return
        loaded_model_name = process_info.loaded_horde_model_name
        if loaded_model_name is None:
            raise ValueError(
                f"Process {process_id} has no model loaded, but is starting inference",
            )
        if self._process_map.is_reserved_for_disaggregation(process_id):
            return
        if process_info.batch_amount is None:
            raise ValueError(
                f"Process {process_id} is starting inference without a batch amount",
            )
        self._horde_model_map.update_entry(
            horde_model_name=loaded_model_name,
            load_state=ModelLoadState.IN_USE,
            process_id=process_id,
        )

    def _reap_lost_inference_result(
        self,
        process_id: int,
        *,
        previous_state: HordeProcessState,
        previous_state_started_at: float,
    ) -> None:
        """Release a job left in progress after its slot returned to idle without a result.

        Inference results and process-state changes share one ordered message stream, and a completing
        job's result is always enqueued before the slot's transition back to ``WAITING_FOR_JOB``. So once
        that transition is processed, a job the slot still references that is *still* marked in progress
        can only mean its result never arrived (e.g. it was dropped by the launch-identifier guard while
        the slot was being replaced). No result will ever move that job on, so it would otherwise sit in
        progress, count against the concurrent-job cap, and wedge dispatch. Releasing it here (retryable,
        so it requeues) recovers the moment the loss is detectable. The periodic orphaned-job watchdog
        remains the backstop for losses where even this transition never arrives (e.g. the slot is
        replaced outright before reporting idle).

        That reasoning only holds for a slot returning to idle *after* running the job. Execution ownership
        and the in-progress mark are stamped by the scheduler the instant it dispatches a job, before the
        child acknowledges it, so a slot can have a freshly dispatched job while it is still draining
        state messages from *before* the dispatch: the ``WAITING_FOR_JOB`` it reports after unloading the
        previous model to free VRAM, for example. Reading that stale idle report against the optimistically
        stamped job would fault a job that never ran (a window that widens on slower disks/model swaps). Which
        idle reports close the owned job is decided on the ownership record
        (:meth:`HordeProcessInfo.idle_report_closes_owned_job`), the same record the orphaned-job watchdog
        reads.
        """
        process_info = self._process_map.get(process_id)
        if process_info is None:
            return
        # Only a whole-job INFERENCE slot can lose an inference result here. A disaggregated stage lane
        # (the encode service reports INFERENCE_STARTING, then WAITING_FOR_JOB) would otherwise trip this
        # inference-active-to-idle check though it holds no whole-job result; the orchestrator owns its
        # stage results, so this reap does not apply to it.
        if process_info.process_type != HordeProcessType.INFERENCE:
            return
        job = process_info.idle_report_closes_owned_job(
            previous_state=previous_state,
            previous_state_started_at=previous_state_started_at,
        )
        if job is None or job not in self._job_tracker.jobs_in_progress:
            return

        job_id = str(job.id_) if job.id_ is not None else None
        logger.error(
            f"Process {process_id} returned to idle while job {job_id} was still in progress; its inference "
            "result was lost. Releasing the job so it can be retried.",
        )
        self._action_ledger.record(
            LedgerEventType.INFERENCE_FAULTED,
            process_id=process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
            job_id=job_id,
            reason="inference result lost (slot returned to idle with job still in progress)",
        )
        # Deliberately not passed as a process crash: the slot is alive and idle, only the result was
        # lost, so this takes the ordinary bounded retry (requeue while attempts remain, else fault and
        # report so the horde reissues) rather than the crash path.
        self._job_tracker.handle_job_fault_now(
            faulted_job=job,
            process_timeout=self._runtime_config.bridge_data.process_timeout,
            retryable=True,
        )
        # The slot is idle and the job is gone from it, so the lane is free for the next dispatch in this
        # same message rather than on the next control-loop reconcile.
        process_info.retire_inference_ownership(job)

    def _handle_model_state_change(self, message: HordeModelStateChangeMessage) -> None:
        """Handle a model state change message."""
        # Every reported transition (load, unload, failure) moves the slot's allocator reservation, so it
        # restarts the settle window resident-footprint observation measures from.
        self._last_model_load_change_at[message.process_id] = time.time()

        if message.vram_unload_refused:
            # Recorded before the map is updated: the state this message carries is the residency the device
            # really has (VRAM, not RAM), and the refusal is what keeps the slot out of a reclaim that would
            # ask the same question again next tick.
            self._process_map.on_vram_unload_refused(message.process_id)

        if message.horde_model_state == ModelLoadState.FAILED:
            # The model could not be loaded. Do not record it as resident anywhere: clear any LOADING entry
            # this process held for it (left by the PRELOADING_MODEL message moments earlier) so the model is
            # not pinned to a slot that never actually loaded it, then hand the failure to the manager so it
            # can track repeated failures and quarantine the model. The lane record the LOADING report set is
            # dropped with the map entry, since dispatch and the preload gate read that record as the model
            # being held there.
            self._horde_model_map.expire_entry(message.horde_model_name)
            self._process_map.on_model_load_failed(message.process_id, message.horde_model_name)
            if message.info == HOST_COMMIT_FAILED_INFO:
                # The host refused the checkpoint mapping: a memory condition at map time. With the lane record
                # gone, the next load of the model goes through the preload gate's host admission. The model is
                # not implicated and the slot stays up, so neither is counted against.
                logger.warning(
                    f"Process {message.process_id} could not map {message.horde_model_name} because the host refused "
                    "to commit the checkpoint mapping. The load will be re-admitted against host memory.",
                )
                return
            logger.error(
                f"Process {message.process_id} failed to load model {message.horde_model_name}",
            )
            if self._on_model_load_failure is not None:
                self._on_model_load_failure(message.process_id, message.horde_model_name)
            return

        # Read before the map is updated: a child reports LOADED_IN_VRAM both when a preload finishes and
        # after every job it runs on those weights, so "the model was loading on this slot" is the only
        # thing that distinguishes a load completing from a slot restating what it still holds.
        previous_entry = self._horde_model_map.root.get(message.horde_model_name)
        was_loading_here = (
            previous_entry is not None
            and previous_entry.horde_model_load_state == ModelLoadState.LOADING
            and previous_entry.process_id == message.process_id
        )

        self._horde_model_map.update_entry(
            horde_model_name=message.horde_model_name,
            load_state=message.horde_model_state,
            process_id=message.process_id,
        )

        model_baseline = self._model_metadata.get_baseline(message.horde_model_name)

        if message.horde_model_state != ModelLoadState.ON_DISK:
            self._process_map.on_model_load_state_change(
                process_id=message.process_id,
                horde_model_name=message.horde_model_name,
                horde_model_baseline=model_baseline,
            )

            if message.horde_model_state == ModelLoadState.LOADING:
                # Log contract: analysis/log_signatures.py (model_loading).
                logger.debug(f"Process {message.process_id} is loading model {message.horde_model_name}")

            if (
                message.horde_model_state == ModelLoadState.LOADED_IN_VRAM
                or message.horde_model_state == ModelLoadState.LOADED_IN_RAM
            ):
                if was_loading_here and self._event_sink is not None:
                    self._event_sink(
                        WorkerEventKind.PRELOAD_READY,
                        workload=WorkloadKind.IMAGE_GENERATION,
                        model=message.horde_model_name,
                        duration_seconds=message.time_elapsed,
                        process_id=message.process_id,
                    )
                if message.horde_model_state == ModelLoadState.LOADED_IN_VRAM:
                    if message.vram_unload_refused:
                        # Nothing materialized here: this is the same tenancy an unload failed to remove, so
                        # re-stamping it would make a refused slot read as the newest resident and put it at
                        # the head of the reclaim order it has already refused. The refusal record retires the
                        # spent unload command in its place.
                        loaded_message = (
                            f"Process {message.process_id} still has {message.horde_model_name} in VRAM "
                            "after an unload it did not honour."
                        )
                    else:
                        # Stamp the VRAM-materialization time so the reclaim ladder can rank this idle
                        # resident by recency (LIFO): the driver demotes the least-recently-touched
                        # allocator, so the newest resident is reclaimed first.
                        self._process_map.note_vram_materialized(message.process_id)
                        loaded_message = (
                            f"Process {message.process_id} just finished inference, and has "
                            f"{message.horde_model_name} in VRAM."
                        )
                    logger.debug(loaded_message)
                elif message.horde_model_state == ModelLoadState.LOADED_IN_RAM:
                    # Log contract: analysis/log_signatures.py (model_moved_to_system_ram).
                    loaded_message = (
                        f"Process {message.process_id} moved model {message.horde_model_name} to system RAM. "
                    )

                    if message.time_elapsed is not None:
                        loaded_message += f"Loading took {message.time_elapsed:.2f} seconds."

                    logger.opt(colors=True).info("<fg #7b7d7d>{}</>", loaded_message)

        else:
            # FIXME this message is wrong for download processes
            # The name is passed as a formatting argument rather than interpolated into the template: a
            # download process reports auxiliary models here under names that come from the model host (a
            # LoRA title may contain HTML), and loguru parses only the template for colour tags, so a name
            # like "<p>" cannot be read as a colour directive and abort the emission.
            # Log contract: analysis/log_signatures.py (model_unloaded).
            logger.opt(colors=True).info(
                "<fg #7b7d7d>Process {} unloaded model {}</>",
                message.process_id,
                message.horde_model_name,
            )

    async def handle_synthetic_inference_result(self, message: HordeInferenceResultMessage) -> None:
        """Route a parent-synthesized inference result through the same completion path as a child's.

        The disaggregation orchestrator assembles a :class:`HordeInferenceResultMessage` from a job whose
        stages ran across the encode service, samplers, and image lane, then hands it here so its images (or
        its fault) flow into the identical safety/submit path a monolithic child result takes. The images are
        the VAE lane's raw decode output, so a job requesting post-processing routes to the dedicated
        post-processing lane exactly as a monolithic completion does.
        """
        await self._handle_inference_result(message, is_disaggregated_completion=True)

    async def _handle_inference_result(
        self,
        message: HordeInferenceResultMessage,
        *,
        is_disaggregated_completion: bool = False,
    ) -> None:
        """Handle an inference job result message.

        ``is_disaggregated_completion`` is set for a parent-synthesized disaggregated completion: the
        in-progress release tolerates the job's disaggregation-decoding stage (it never sat in
        ``INFERENCE_IN_PROGRESS`` at completion). Post-processing routing is identical to a monolithic
        completion: the synthetic result carries raw decoded images, so a job requesting post-processing is
        queued for the dedicated post-processing lane.
        """
        # A result ends the job's sampling readings whatever its outcome, so a fault commits its figure too.
        if message.sdk_api_job_info.id_ is not None:
            self._commit_job_sampling_peak(message.sdk_api_job_info.id_)
        # A result (success, fault, or even one for a job we no longer track) means the slot is no longer
        # sampling, so retire its in-flight timestamps first: before the graded-slowdown monitor can read
        # them against a finished job, and before any early-return below. A dropped result (job gone from
        # jobs_lookup) that left ``current_inference_started_at`` set could otherwise leave the slot looking
        # like the dispatch-in-flight owner of a *different* freshly dispatched job.
        if message.process_id in self._process_map:
            process_info = self._process_map[message.process_id]
            # The job that just ended decides what the slot holds on the device next: a granted job leaves
            # its model resident, an ungranted one ended with the explicit evictor returning the card. A
            # result for a job the slot no longer owns is a late duplicate and must not resolve the grant
            # belonging to whatever was dispatched after it.
            owned_job = process_info.current_inference_job()
            if owned_job is None or owned_job.id_ == message.sdk_api_job_info.id_:
                if message.state == GENERATION_STATE.faulted:
                    # A fault is evidence about the job, never about the device. The grant's whole claim is
                    # that the child finished its sampling and left the weights standing; a job that failed
                    # part-way through may have left them, freed them, or never loaded them, and the parent
                    # cannot tell which. Recording residency on that guess is what makes the retention fit
                    # charge weights that are not there and same-model routing seat a successor on an empty
                    # slot, so the grant is dropped with the record instead.
                    self._process_map.on_model_vram_clear(process_id=message.process_id)
                else:
                    process_info.settle_retention_after_job()
            process_info.current_inference_started_at = None
            process_info.current_first_step_at = None
            process_info.current_job_expected_sampling_seconds = None
            process_info.retire_inference_ownership(message.sdk_api_job_info)

        job_info = await self._job_tracker.get_job_info(message.sdk_api_job_info)
        if job_info is None:
            logger.error(
                f"Job {message.sdk_api_job_info.id_} not found in jobs_lookup. (Process {message.process_id})",
            )
            if message.sdk_api_job_info in self._job_tracker.jobs_in_progress:
                logger.error(
                    f"Job {message.sdk_api_job_info.id_} found in jobs_in_progress. (Process {message.process_id})",
                )
                await self._job_tracker.release_in_progress(message.sdk_api_job_info)
            if message.sdk_api_job_info in self._job_tracker.jobs_pending_inference:
                logger.error(
                    f"Job {message.sdk_api_job_info.id_} found in job_deque. (Process {message.process_id})",
                )
                await self._job_tracker.drop_pending_inference(message.sdk_api_job_info)
            return

        # Faults are resolved before the success bookkeeping: a retryable failure is requeued (and must
        # not be counted as completed), and the retry brain owns the stage move for both outcomes.
        if message.state == GENERATION_STATE.faulted:
            await self._handle_faulted_inference_result(
                message,
                job_info,
                is_disaggregated_completion=is_disaggregated_completion,
            )
            return

        if not is_disaggregated_completion:
            self._report_inference_lane_outcome(message, faulted=False, resource_failure=False)

        released = await self._job_tracker.release_in_progress(message.sdk_api_job_info)
        # A disaggregated completion never sits in INFERENCE_IN_PROGRESS at this point: the sampler slot was
        # released (and the job moved to the disaggregation-decoding stage) the moment sampling finished, so a
        # failed release is expected there and not an error.
        if not released and not is_disaggregated_completion:
            logger.error(
                f"Job {message.sdk_api_job_info.id_} not found in jobs_in_progress. "
                "Did it fault? "
                f"(Process {message.process_id})",
            )

        if message.sdk_api_job_info.id_ is not None:
            await self._job_tracker.drop_pending_inference_by_id(message.sdk_api_job_info.id_)

        await self._job_tracker.increment_jobs_completed()
        queue_depth_counter.add(-1)
        bridge_data = self._runtime_config.bridge_data
        if bridge_data.unload_models_from_vram_often:
            await self._on_unload_vram(self._process_map[message.process_id])

        if message.time_elapsed is not None:
            inference_duration_histogram.record(message.time_elapsed)
            # The model name and the child's free-form info are formatting arguments, not template text, so
            # colour-tag parsing never sees a value the parent did not author.
            # Log contract: analysis/log_signatures.py (inference_finished).
            logger.opt(colors=True).info(
                "\0<fg #da9dff>"
                "Inference finished for job {} <u>({})</u> on process {}. "
                "It took {} seconds, finishing at {} and reported {} faults."
                "</>",
                str(message.sdk_api_job_info.id_)[:8],
                message.sdk_api_job_info.model,
                message.process_id,
                round(message.time_elapsed, 2),
                message.info,
                message.faults_count,
            )

        else:
            logger.info(f"Inference finished for job {message.sdk_api_job_info.id_}")
            logger.debug(f"Job didn't include time_elapsed: {message.sdk_api_job_info.id_}")

        job_info.state = message.state
        job_info.time_to_generate = message.time_elapsed
        job_info.job_image_results = message.job_image_results

        jobs_completed_counter.add(1)

        requested_post_processing = job_info.sdk_api_job_info.payload.post_processing
        if requested_post_processing:
            # Background removal runs on the image-utilities lane as the last transform, so it is split from
            # the pure-torch transforms (upscale/face-fix) that run on the post-processing lane. A job with
            # any pure-torch transform goes to the post-processing lane first (which drops strip from its
            # pass), and the strip is applied afterward; a strip-only job skips the post-processing lane.
            non_strip_forms = [form for form in requested_post_processing if not is_strip_background_form(form)]
            has_strip = any(is_strip_background_form(form) for form in requested_post_processing)
            if non_strip_forms:
                if bridge_data.post_processing_lane_available:
                    await self._job_tracker.queue_for_post_processing(job_info)
                    return
                # The lane is the only path for the pure-torch transforms; with it disabled the job should
                # never have been popped with post-processing at all. Report a no-image fault so the horde
                # reissues it instead of silently returning a result that did not receive its post-processing.
                reason = "job requested post-processing but the dedicated post-processing lane is disabled"
                logger.error(
                    f"Job {message.sdk_api_job_info.id_} requested post-processing "
                    f"({requested_post_processing}) but the dedicated post-processing lane is disabled; "
                    "reporting the job faulted without images.",
                )
                self._job_tracker.note_post_processing_overcommit_fault(
                    PostProcessingFaultCause.POST_PROCESSING_LANE_DISABLED,
                )
                await self._job_tracker.fault_post_inference_job(job_info, reason=reason)
                return
            if has_strip:
                if bridge_data.enable_image_utilities is not True:
                    await self._fault_strip_lane_unavailable(job_info)
                    return
                # Strip-only: skip the post-processing lane entirely and go straight to the utilities strip.
                await self._job_tracker.queue_for_strip(job_info, from_post_processing=False)
                return

        await self._job_tracker.queue_for_safety(job_info)

    async def _fault_strip_lane_unavailable(self, job_info: HordeJobInfo) -> None:
        """No-image fault a job needing background removal while the image-utilities lane is disabled.

        Background removal has no in-graph fallback, so a job that requested it cannot be served anywhere
        while the lane is off (an operator flipping ``enable_image_utilities`` off mid-run with strip work in
        flight is the realistic path). Report a no-image fault so the horde reissues it, rather than parking
        the job in a stage whose driver never runs while the lane is disabled (which would strand it).
        """
        reason = "job requested background removal but the image-utilities lane is disabled"
        logger.error(
            f"Job {job_info.sdk_api_job_info.id_} requested background removal but the image-utilities lane "
            "is disabled; reporting the job faulted without images.",
        )
        self._job_tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.UTILITIES_LANE_DISABLED)
        await self._job_tracker.fault_post_inference_job(job_info, reason=reason)

    async def _handle_post_process_result(self, message: HordePostProcessResultMessage) -> None:
        """Handle a post-processing result: adopt the processed images and move the job on to safety.

        A faulted post-processing pass is reported to the horde as a no-image fault. The worker advertised
        post-processing for this job, so returning raw images would violate the job contract; the horde should
        reissue the job to another worker instead.
        """
        self._release_post_process_reserve(message.job_id)
        self._note_chain_finished(message.job_id)

        if message.time_elapsed is not None:
            if (
                message.chain_seconds is not None
                and message.encode_seconds is not None
                and message.output_width is not None
                and message.output_height is not None
                and message.operations is not None
            ):
                logger.info(
                    f"Post-processing finished for job {str(message.job_id)[:8]} in "
                    f"{message.time_elapsed:.2f} seconds on process {message.process_id} "
                    f"(chain {message.chain_seconds:.2f}s, encode {message.encode_seconds:.2f}s, "
                    f"{message.output_width}x{message.output_height}, {', '.join(message.operations)}).",
                )
            else:
                logger.info(
                    f"Post-processing finished for job {str(message.job_id)[:8]} in "
                    f"{round(message.time_elapsed, 2)} seconds on process {message.process_id}.",
                )

        measured_job = self._job_tracker.get_tracked_job(message.job_id)
        if measured_job is not None:
            measured_job.post_processing_chain_seconds = message.chain_seconds
            measured_job.post_processing_encode_seconds = message.encode_seconds
            measured_job.post_processing_output_width = message.output_width
            measured_job.post_processing_output_height = message.output_height

        if message.state == GENERATION_STATE.faulted or message.job_image_results is None:
            fault_reason = message.fault_reason or message.info or "post-processing failed"
            tracked = self._job_tracker.get_tracked_job(message.job_id)
            if tracked is None or tracked.job_info is None:
                logger.error(
                    f"Post-processing faulted for job {message.job_id} on process {message.process_id}, "
                    "but the job is no longer tracked.",
                )
                return
            logger.error(
                f"Post-processing faulted for job {message.job_id} on process {message.process_id}; "
                f"reporting the job faulted without images so the horde reissues it: {fault_reason}",
            )
            # Only a resource-class failure is evidence the card cannot host the post-processing peak, which
            # is what this counter drives (a VRAM reclaim now, and the breaker that disables post-processing
            # worker-wide if they keep coming). A lane that failed for any other reason (a loader raising, a
            # model file that will not read) says nothing about VRAM, and counting it spends reclaim on a
            # problem reclaim cannot fix and moves the worker toward dropping a feature it can still serve.
            if message.fault_is_resource_class:
                self._job_tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.VRAM_OVERCOMMIT)
            self._action_ledger.record(
                LedgerEventType.POST_PROCESS_FAULTED,
                process_id=message.process_id,
                job_id=str(message.job_id),
                reason=fault_reason,
                detail={
                    "fallback": "fault_no_images",
                    "resource_class": message.fault_is_resource_class,
                },
            )
            await self._job_tracker.fault_post_inference_job(
                tracked.job_info,
                reason=fault_reason,
            )
            return

        completed_job_info = await self._job_tracker.take_being_post_processed(message.job_id)

        if completed_job_info is None:
            logger.error(
                f"Expected to find a job being post-processed with ID {message.job_id} but none was found. "
                "This should only happen when certain process crashes occur.",
            )
            return

        completed_job_info.job_image_results = message.job_image_results

        # If this job also requested background removal, the post-processing lane ran only the pure-torch
        # transforms; the strip is applied last on the image-utilities lane before safety.
        post_processing = completed_job_info.sdk_api_job_info.payload.post_processing or []
        if any(is_strip_background_form(form) for form in post_processing):
            if self._runtime_config.bridge_data.enable_image_utilities is not True:
                await self._fault_strip_lane_unavailable(completed_job_info)
                return
            await self._job_tracker.queue_for_strip(completed_job_info, from_post_processing=True)
            return

        await self._job_tracker.queue_for_safety_post_processed(completed_job_info)

    async def _handle_faulted_inference_result(
        self,
        message: HordeInferenceResultMessage,
        job_info: HordeJobInfo,
        *,
        is_disaggregated_completion: bool = False,
    ) -> None:
        """Resolve a faulted inference result: requeue it for another attempt, or fault it terminally.

        Routes through the job tracker's bounded/degraded retry policy. A resource (out-of-memory) failure,
        recognized from the result's diagnostic ``info``, earns one degraded, isolated retry. On exhaustion
        the tracker has already moved the job to ``PENDING_SUBMIT`` and counted it; here we only emit the
        telemetry, audit, and VRAM cleanup the success path would otherwise have done.

        ``is_disaggregated_completion`` is the parent-synthesized fault of a disaggregated job. The
        orchestrator only synthesizes such a completion for a non-resource-class stage fault (a resource-class
        one defers then re-routes upstream, never reaching here), so it is exactly the structural-fault signal
        that latches the job monolithic on requeue.
        """
        job_id = str(message.sdk_api_job_info.id_) if message.sdk_api_job_info.id_ is not None else None

        # A host commit refusal is a capacity result, which the RAM admission re-judges on the requeue. It is no
        # verdict on the model, the card or the process, so it reaches neither the resource-fault streaks nor the
        # lane streak, and a requeue counts no fault anywhere.
        if message.host_commit_refused:
            resolution = await self._job_tracker.handle_host_commit_refusal(
                message.sdk_api_job_info,
                process_timeout=message.time_elapsed if message.time_elapsed is not None else 0.0,
            )
            if resolution is not InferenceFailureResolution.FAULTED:
                self._action_ledger.record(
                    LedgerEventType.INFERENCE_RETRIED,
                    process_id=message.process_id,
                    job_id=job_id,
                    reason=message.info or HOST_COMMIT_FAILED_INFO,
                    detail={"host_commit_refused": True},
                )
                return
            await self._record_terminal_inference_fault(message, job_id, detail={"host_commit_refused": True})
            return

        # A child that could not resolve a job's auxiliary files returns it (:data:`AUX_RESOLVE_FAILED_INFO`).
        # The download process reported those files present for this job under its eviction pins, so a miss
        # means a file was evicted between that report and the child's read, or the ad-hoc reference lost the
        # file's record. Neither is a CivitAI download failure, so the fault does not arm the LoRA-download
        # backoff. The child checks before any load, so no inference ran and the requeue does not charge an inference
        # attempt, a degraded retry or a lane streak. The tracker withdraws the job's prepared state and its
        # presence reports, and the prefetch reconcile sweep then queries the download process about every file the
        # job references again, within the deadline the coordinator measures from the job's pop.
        if message.info == AUX_RESOLVE_FAILED_INFO:
            resolution = await self._job_tracker.requeue_for_aux_resolve(message.sdk_api_job_info)
            if resolution is not InferenceFailureResolution.FAULTED:
                self._action_ledger.record(
                    LedgerEventType.INFERENCE_RETRIED,
                    process_id=message.process_id,
                    job_id=job_id,
                    reason=message.info,
                    detail={"degraded": False, "resource_failure": False},
                )
                # Log contract: analysis/log_signatures.py (job_faulted_on_process).
                logger.warning(
                    f"Job {job_id} faulted on process {message.process_id} ({message.info}); requeued for "
                    "another attempt.",
                )
                return
            await self._record_terminal_inference_fault(message, job_id, detail={"resource_failure": False})
            return
        # A CUDA context fault is a verdict on the process, which is replaced for it. Its "out of memory" wording
        # must not earn the degraded retry or count against the model and the card the way an allocator OOM does.
        resource_failure = is_resource_failure(message.info) and not message.cuda_context_fault
        # Faults the worker already attributes elsewhere stay out of the lane streak. A disaggregated stage fault is
        # about the pipeline's shape, and a measured attempt's failure is the card's ceiling. Read before the
        # tracker resolves the fault, which ends the measured attempt.
        counts_against_lane = not is_disaggregated_completion and not self._job_tracker.is_measured_attempt(
            message.sdk_api_job_info,
        )

        resolution = await self._job_tracker.handle_job_fault(
            message.sdk_api_job_info,
            process_timeout=message.time_elapsed if message.time_elapsed is not None else 0.0,
            is_resource_failure=resource_failure,
            retryable=True,
            was_disaggregated_structural_fault=is_disaggregated_completion,
        )
        if counts_against_lane:
            self._report_inference_lane_outcome(message, faulted=True, resource_failure=resource_failure)

        if resolution is not InferenceFailureResolution.FAULTED:
            degraded = resolution is InferenceFailureResolution.RETRY_DEGRADED
            self._action_ledger.record(
                LedgerEventType.INFERENCE_RETRIED,
                process_id=message.process_id,
                job_id=job_id,
                reason=message.info or "inference failed",
                detail={"degraded": degraded, "resource_failure": resource_failure},
            )
            # Log contract: analysis/log_signatures.py (job_faulted_on_process).
            logger.warning(
                f"Job {job_id} faulted on process {message.process_id} ({message.info}); requeued for "
                f"{'a degraded, isolated' if degraded else 'another'} attempt.",
            )
            return

        await self._record_terminal_inference_fault(message, job_id, detail={"resource_failure": resource_failure})

    async def _record_terminal_inference_fault(
        self,
        message: HordeInferenceResultMessage,
        job_id: str | None,
        *,
        detail: dict[str, str | int | float | bool | None],
    ) -> None:
        """Emit the telemetry, audit and VRAM cleanup for a job the tracker has just faulted terminally."""
        # Terminal fault: the tracker has moved the job to PENDING_SUBMIT and counted it as terminal.
        jobs_faulted_counter.add(1)
        queue_depth_counter.add(-1)
        bridge_data = self._runtime_config.bridge_data
        if bridge_data.unload_models_from_vram_often and message.process_id in self._process_map:
            await self._on_unload_vram(self._process_map[message.process_id])

        self._action_ledger.record(
            LedgerEventType.INFERENCE_FAULTED,
            process_id=message.process_id,
            job_id=job_id,
            reason=message.info or "inference failed",
            detail=detail,
        )
        # Log contract: analysis/log_signatures.py (job_faulted_on_process).
        logger.error(
            f"Job {message.sdk_api_job_info.id_} faulted on process {message.process_id}: {message.info}",
        )
        logger.debug(
            f"Job data: {message.sdk_api_job_info.model_dump(exclude=_excludes_for_job_dump)}",  # type: ignore
        )

    SLOW_CPU_SAFETY_CHECK_WARN_SECONDS = 10.0
    """Warn once when a warm probe or an actual CPU check takes this many seconds."""

    def _handle_safety_cpu_check_timed(self, message: HordeSafetyCpuCheckTimedMessage) -> None:
        """Seed the CPU check average with the warm figure from a starting safety process, and store both figures."""
        self._state.safety_cpu_check_cold_seconds = message.cold_seconds
        self._state.safety_cpu_check_warm_seconds = message.warm_seconds
        self._state.record_safety_cpu_duration(message.warm_seconds)
        logger.info(
            f"A safety check on the CPU takes {message.warm_seconds:.2f} seconds on this host. The first CPU check "
            f"of a safety process takes {message.cold_seconds:.2f} seconds, because the process also builds the "
            "text-feature caches during it.",
        )
        self._warn_slow_cpu_safety(message.warm_seconds)

    def _warn_slow_cpu_safety(self, seconds: float) -> None:
        if self._slow_cpu_safety_disclosed or seconds < self.SLOW_CPU_SAFETY_CHECK_WARN_SECONDS:
            return
        self._slow_cpu_safety_disclosed = True
        logger.warning(
            f"Safety checks on the CPU are slow on this host. One check took {seconds:.1f} seconds. "
            "The worker keeps taking jobs, but the horde can drop late submissions. Check `safety_on_gpu` "
            "and available VRAM. Even GPU safety can route a check to the CPU when VRAM is tight.",
        )

    async def _handle_safety_result(self, message: HordeSafetyResultMessage) -> None:
        """Handle a safety check result message."""
        # Feed the post-inference backpressure model: the popper throttles new pops when the safety
        # backlog can no longer clear within the job ttl, so a safety stage that is slower than inference
        # cannot grow an unbounded backlog that ages jobs out into horde-forced maintenance. Recorded
        # before any early return: the measurement describes the safety stage's wall-clock regardless of
        # whether its job is still waiting, and a stage slow enough that every verdict arrives late is
        # exactly the one whose average the orphan-grace scaling needs to see.
        safety_elapsed = message.time_elapsed
        if safety_elapsed is not None:
            self._state.record_safety_duration(safety_elapsed)
            if message.evaluated_on_cpu:
                self._state.record_safety_cpu_duration(safety_elapsed)
                self._warn_slow_cpu_safety(safety_elapsed)
        # The check has run, so the room booked for it on the card is no longer owed.
        self._reserve_ledger.release(SAFETY_CHECK_FLOW, str(message.job_id))

        completed_job_info = await self._job_tracker.take_being_safety_checked(message.job_id)

        if completed_job_info is None:
            # The orphan watchdog requeued this job because its verdict seemed lost, but the check was
            # only slow and the verdict is now here. Accept it and cancel the pending re-check; the
            # duplicate request the requeue queued (if safety already holds one) resolves to a discard
            # here when its verdict returns for a job that is no longer waiting.
            completed_job_info = await self._job_tracker.take_pending_safety_check(message.job_id)
            if completed_job_info is not None:
                logger.info(
                    f"Job {message.job_id} received its safety verdict after being requeued for a fresh "
                    "check; accepting the verdict and cancelling the re-check.",
                )

        if completed_job_info is None or completed_job_info.job_image_results is None:
            logger.error(
                f"Expected to find a completed job with ID {message.job_id} but none was found. "
                "This should only happen when certain process crashes occur.",
            )
            return

        num_images_censored = 0
        num_images_csam = 0

        any_safety_failed = False

        job_fault_entries = await self._job_tracker.get_faults_for_job(message.job_id)

        for i in range(len(completed_job_info.job_image_results)):
            if completed_job_info.sdk_api_job_info.id_ is None:
                continue
            completed_job_info.job_image_results[i].generation_faults += job_fault_entries
            replacement_image = message.safety_evaluations[i].replacement_image_bytes

            if message.safety_evaluations[i].failed:
                logger.error(
                    f"Job {message.job_id} image #{i} faulted during safety checks. "
                    "Check the safety process logs for more information.",
                )
                any_safety_failed = True
                continue

            # The aesthetic score (when the safety pass produced one) rides along as gen_metadata so a
            # client can rank/curate generations. The float lives in `ref`; `value` is the categorical
            # see_ref sentinel, matching how batch_index/information entries have a non-enum payload.
            aesthetic_score = message.safety_evaluations[i].aesthetic_score
            if aesthetic_score is not None:
                completed_job_info.job_image_results[i].generation_faults.append(
                    GenMetadataEntry(
                        type=AESTHETIC_METADATA_TYPE,
                        value=METADATA_VALUE.see_ref,
                        ref=str(aesthetic_score),
                    ),
                )

            if replacement_image is not None:
                # Replace the result whole: the replacement is PNG, and bytes swapped in under the checked
                # image's encoding marker would be uploaded as something they are not.
                completed_job_info.job_image_results[i] = HordeImageResult(
                    image_bytes=replacement_image,
                    generation_faults=completed_job_info.job_image_results[i].generation_faults,
                    image_encoding=ImageEncoding.PNG,
                )
                num_images_censored += 1
                if message.safety_evaluations[i].is_csam:
                    num_images_csam += 1
        if completed_job_info.sdk_api_job_info.id_ is None:
            logger.error(
                f"Job {message.job_id} has no id; cannot clear its fault entries. This is unexpected.",
            )
        elif job_fault_entries:
            await self._job_tracker.clear_faults_for_job(completed_job_info.sdk_api_job_info.id_)

        safety_elapsed_display = f"{safety_elapsed:.2f}" if safety_elapsed is not None else "unknown"

        # Log contract: analysis/log_signatures.py (safety_checked).
        logger.debug(
            f"Job {message.job_id} had {num_images_censored} images censored and took "
            f"{safety_elapsed_display} seconds to check safety",
        )

        if any_safety_failed:
            completed_job_info.state = GENERATION_STATE.faulted
        completed_job_info.censored = False
        for i in range(len(completed_job_info.job_image_results)):
            if message.safety_evaluations[i].is_csam:
                new_meta_entry = GenMetadataEntry(
                    type=METADATA_TYPE.censorship,
                    value=METADATA_VALUE.csam,
                )
                completed_job_info.job_image_results[i].generation_faults.append(new_meta_entry)
                completed_job_info.state = GENERATION_STATE.csam
                completed_job_info.censored = True
            elif message.safety_evaluations[i].is_nsfw:
                if message.safety_evaluations[i].replacement_image_bytes is None:
                    new_meta_entry = GenMetadataEntry(
                        type=METADATA_TYPE.information,
                        value=METADATA_VALUE.nsfw,
                    )
                    completed_job_info.job_image_results[i].generation_faults.append(new_meta_entry)
                else:
                    new_meta_entry = GenMetadataEntry(
                        type=METADATA_TYPE.censorship,
                        value=METADATA_VALUE.nsfw,
                    )
                    completed_job_info.job_image_results[i].generation_faults.append(new_meta_entry)
                    completed_job_info.censored = True
                    if completed_job_info.state != GENERATION_STATE.csam:
                        completed_job_info.state = GENERATION_STATE.censored

        if any_safety_failed:
            # The safety process could not produce a verdict for at least one image, so we cannot vouch
            # that this job's images are safe. Per the no-unchecked-submit invariant we drop every image
            # and report the whole job faulted (the horde reissues it) rather than upload an image the
            # safety classifier never cleared. ``fault_job`` clears ``job_image_results`` so the submitter
            # uploads nothing; ``safety_evaluated`` is deliberately left False to reflect that no clean
            # verdict was obtained.
            logger.error(
                f"Job {message.job_id} had a safety evaluation failure; dropping its images and faulting it "
                "so the horde reissues it (an image the safety check could not clear is never submitted).",
            )
            completed_job_info.fault_job()
        else:
            # The verdict has now been applied to every image, so mark the job safety-evaluated. This is the
            # one and only writer of this flag; the submit boundary refuses to upload any job carrying images
            # without it, so a job whose safety result was lost (and never re-checked) can never be submitted.
            completed_job_info.safety_evaluated = True

        await self._job_tracker.queue_for_submit(completed_job_info)

    def get_deadlock_snapshot(self) -> DeadlockSnapshot:
        """Return a snapshot of the currently detected deadlock state."""
        return DeadlockSnapshot(
            in_deadlock=self._in_deadlock,
            in_queue_deadlock=self._in_queue_deadlock,
            deadlock_started_at=self._last_deadlock_detected_time,
            queue_deadlock_started_at=self._last_queue_deadlock_detected_time,
            queue_deadlock_model=self._queue_deadlock_model,
            queue_deadlock_process_id=self._queue_deadlock_process_id,
        )

    def _print_deadlock_info(self) -> None:
        """Dump the current job/process/model state for a deadlock post-mortem (verbose; throttled).

        Emitted at TRACE: the whole-map dump is an investigation aid rather than an operator-facing signal,
        and the compact summary line that precedes it carries what the operator-facing log needs.
        """
        logger.trace(f"Jobs in queue: {len(self._job_tracker.jobs_pending_inference)}")
        logger.trace(f"Jobs in progress: {len(self._job_tracker.jobs_in_progress)}")
        logger.trace(f"Jobs pending safety check: {len(self._job_tracker.jobs_pending_safety_check)}")
        logger.trace(f"Jobs being safety checked: {len(self._job_tracker.jobs_being_safety_checked)}")
        logger.trace(f"Jobs completed: {len(self._job_tracker.jobs_pending_submit)}")
        logger.trace(f"Jobs faulted: {self._job_tracker.num_jobs_faulted}")
        logger.trace(f"horde_model_map: {self._horde_model_map}")
        logger.trace(f"process_map: {self._process_map}")

    def set_device_reading_provider(self, provider: Callable[[int], DeviceMemoryReading | None]) -> None:
        """Inject the parent's device memory reading, for the deadlock diagnostics.

        Optional: with no provider the summary reports the child-derived figure alone, exactly as before.
        """
        self._device_reading_provider = provider

    def _deadlock_state_summary(self) -> str:
        """Compact one-line description of the outstanding work and slot states behind a deadlock condition.

        Carries the parent's device reading beside the children's when one is available. A wedge is argued
        about in these terms, and the child view is the untrustworthy half of the pair on a paging card.
        """
        reading = None if self._device_reading_provider is None else self._device_reading_provider(0)
        measured_free_mb = None if reading is None else reading.free_mb
        return (
            f"pending={len(self._job_tracker.jobs_pending_inference)} "
            f"in_progress={len(self._job_tracker.jobs_in_progress)} "
            f"pending_safety={len(self._job_tracker.jobs_pending_safety_check)} "
            f"pending_submit={len(self._job_tracker.jobs_pending_submit)} "
            f"{self._process_map.residency_snapshot(measured_device_free_mb=measured_free_mb)}"
        )

    def _deadlock_print_due(self, condition_since: float | None) -> bool:
        """Whether a raw deadlock condition has held long enough for its diagnostics to be worth logging.

        Args:
            condition_since: When the condition last became true, or None while it is false.

        Returns:
            True once the condition has held continuously for the sustain threshold.
        """
        if condition_since is None:
            return False
        return (time.time() - condition_since) >= self._DEADLOCK_PRINT_SUSTAIN_SECONDS

    def _should_log_deadlock_detail(self) -> bool:
        """Whether the recurring verbose deadlock dump may be emitted now (throttled per interval).

        The detection-state timestamps mean "first detected" and must stay intact for the snapshot, so a
        separate clock gates the spammy "still detected" dumps to at most once per interval.
        """
        now = time.time()
        if (now - self._last_deadlock_detail_log_time) >= self._DEADLOCK_DETAIL_LOG_INTERVAL_SECONDS:
            self._last_deadlock_detail_log_time = now
            return True
        return False

    def _dispatch_progress_counters(self) -> tuple[int, int]:
        """The worker's cumulative (inference starts, terminal completions), the only real dispatch progress.

        Both are monotonic movement counters over jobs, so neither can be advanced by the recovery ladder
        rearranging processes: a paused lane, a replaced slot or a safety move changes the process map and
        nothing here.
        """
        return (
            self._job_tracker.total_num_inference_starts,
            self._job_tracker.total_num_completed_jobs,
        )

    def _dispatch_progressed_since_deadlock(self) -> bool:
        """Whether a job has entered inference or finished since the current deadlock was first detected.

        A detection with no mark (a latch set before this bookkeeping existed, or already cleared) reads as
        progress so the clear path is never wedged by its own absence of history.
        """
        if self._deadlock_dispatch_progress_mark is None:
            return True
        return self._dispatch_progress_counters() != self._deadlock_dispatch_progress_mark

    def detect_deadlock(self) -> None:
        """Detect if there are jobs in the queue but no processes doing anything.

        The detection latches are set and cleared on the instantaneous conditions, since the recovery
        supervisor applies its own patience to them. The diagnostics are held back until a condition has
        held for ``_DEADLOCK_PRINT_SUSTAIN_SECONDS``, so an ordinary scheduling gap between jobs reports
        nothing.
        """
        if self._state.last_pop_recently():
            if self._deadlock_summary_logged or self._queue_deadlock_summary_logged:
                logger.debug("Deadlock cleared after recent job pop.")
            self._in_deadlock = False
            self._in_queue_deadlock = False
            self._queue_deadlock_model = None
            self._queue_deadlock_process_id = None
            self._deadlock_condition_since = None
            self._queue_deadlock_condition_since = None
            self._deadlock_summary_logged = False
            self._queue_deadlock_summary_logged = False
            return

        # A pending job whose auxiliary prefetch is still in flight is holding no lane on purpose (its
        # dispatch is gated until its LoRA/TI files land in the background download process). Exclude those
        # jobs from every deadlock term: "pending plus every process idle" is that gate working as designed,
        # not a wedge. The hold is bounded by the coordinator's per-job deadline, so a genuinely stalled
        # prefetch stops shielding the queue once its deadline lapses.
        # A job inside the disaggregated pipeline holds no inference slot between its stages: once its sampler
        # emits the latent it returns to waiting-for-job while the service lanes decode, so every inference
        # process is legitimately idle with the job still outstanding. Exclude those jobs from every deadlock
        # term for the same reason aux-held jobs are excluded. The exclusion is bounded by the orchestrator's
        # own stage patience: a job whose stage never returns is faulted (or rerouted monolithic) and leaves
        # the pipeline, so it stops shielding the queue.
        aux_held = self._aux_hold_provider()
        disagg_held = self._disagg_hold_provider()
        lane_held = self._utilities_lane_hold_provider()

        def _deadlock_exempt(job: ImageGenerateJobPopResponse) -> bool:
            return job.id_ in aux_held or str(job.id_) in disagg_held or str(job.id_) in lane_held

        unheld_pending = tuple(job for job in self._job_tracker.jobs_pending_inference if not _deadlock_exempt(job))
        unheld_in_progress = tuple(job for job in self._job_tracker.jobs_in_progress if not _deadlock_exempt(job))

        queue_deadlock_condition = (
            self._process_map.all_waiting_for_job()
            and len(unheld_pending) > 0
            and not any(job in self._job_tracker.jobs_in_progress for job in unheld_pending)
        )

        deadlock_condition = (
            len(unheld_pending) > 0
            or len(unheld_in_progress) > 0
            or any(not _deadlock_exempt(job) for job in self._job_tracker.jobs_lookup)
        ) and self._process_map.num_busy_processes() == 0

        # The latches below are detection state the recovery supervisor reads and their timestamps mean
        # "first detected"; these two clocks track the raw conditions instead, purely so a condition that
        # has not lasted long enough to mean anything prints nothing.
        if queue_deadlock_condition:
            if self._queue_deadlock_condition_since is None:
                self._queue_deadlock_condition_since = time.time()
        else:
            self._queue_deadlock_condition_since = None

        if deadlock_condition:
            if self._deadlock_condition_since is None:
                self._deadlock_condition_since = time.time()
        else:
            self._deadlock_condition_since = None

        if (
            self._in_queue_deadlock
            and not queue_deadlock_condition
            and (self._process_map.num_starting_processes() == 0 or self._process_map.has_inference_in_progress())
            and self._dispatch_progressed_since_deadlock()
        ):
            # The ``num_starting_processes() == 0`` term is an anti-flap guard so a model-preload window (a
            # re-spawning slot in PROCESS_STARTING) does not prematurely clear a real all-idle deadlock. But a
            # slot genuinely mid-inference disproves the all-idle premise outright, so a slow-to-spawn sibling
            # must not keep the flag latched over a healthy, advancing worker.
            #
            # The condition alone is not enough to clear, because the recovery ladder's own remedies falsify
            # it: pausing a lane or moving safety off the card takes a process out of the waiting-for-job
            # population, so "not every process is idle" becomes true without a single job moving. Clearing
            # there hands the escalation a fresh clock every time it acts, and the ladder oscillates between
            # its cheapest rungs forever instead of reaching its terminal rung or the give-up assessor. Only
            # a job actually entering inference or completing is progress a deadlock can be cleared on.
            if self._queue_deadlock_summary_logged:
                logger.debug("Queue deadlock cleared.")
            self._in_queue_deadlock = False
            self._queue_deadlock_model = None
            self._queue_deadlock_process_id = None
            self._queue_deadlock_summary_logged = False
            self._deadlock_dispatch_progress_mark = None

        if not self._in_queue_deadlock and queue_deadlock_condition:
            self._deadlock_dispatch_progress_mark = self._dispatch_progress_counters()
            model_process_map: dict[str, int] = {}
            for process in self._process_map.values():
                if process.loaded_horde_model_name is not None:
                    model_process_map[process.loaded_horde_model_name] = process.process_id

            # Attribution names the head of the queue. The head is the job the queue is stopped on; every
            # later entry is merely waiting its turn behind it, so naming whichever one happens to match a
            # resident model sends the reader after a job that is not blocked at all. No diagnostics here:
            # the condition is one tick old at this edge, so the sustain gate below decides whether it ever
            # lasted long enough to be worth reporting.
            head = unheld_pending[0]
            self._in_queue_deadlock = True
            self._last_queue_deadlock_detected_time = time.time()
            self._queue_deadlock_model = head.model
            if head.model is not None:
                self._queue_deadlock_process_id = model_process_map.get(head.model)

        elif self._in_queue_deadlock and (self._last_queue_deadlock_detected_time + 30) < time.time():
            if self._process_map.num_starting_inference_processes() > 0:
                # Only an inference slot booting is capacity arriving for the pending queue, so only that is
                # worth restarting this clock for. A recovery remedy that cycles a safety or service-lane
                # child does so on its own cadence, and crediting those boots as progress would let such a
                # remedy hold the wedge clock at zero for as long as it keeps running.
                logger.debug("Queue deadlock detected but an inference slot is starting. Waiting.")
                self._last_queue_deadlock_detected_time = time.time()
                return

            # The detector revisits this branch every tick for the life of the wedge; throttle the
            # verbose dump so a sustained deadlock does not flood the log with identical state.
            if self._should_log_deadlock_detail():
                logger.debug("Queue deadlock still detected after 30 seconds.")
                self._print_deadlock_info()

                if self._queue_deadlock_model is not None:
                    logger.debug(f"Model of the blocked head of queue: {self._queue_deadlock_model}")
                else:
                    logger.warning("Queue deadlock detected but the head of queue names no model.")

            # Keep the flag set so the recovery supervisor can act on a sustained deadlock.

        if (
            self._in_queue_deadlock
            and self._queue_deadlock_process_id is None
            and not self._queue_deadlock_summary_logged
            and self._deadlock_print_due(self._queue_deadlock_condition_since)
        ):
            # A None process id is how the latch above records "no loaded model explains the pending work".
            self._queue_deadlock_summary_logged = True
            logger.debug(f"Queue deadlock detected without a model causing it. {self._deadlock_state_summary()}")
            self._print_deadlock_info()

        if (not self._in_deadlock) and deadlock_condition:
            self._last_deadlock_detected_time = time.time()
            self._in_deadlock = True
        elif self._in_deadlock and not deadlock_condition:
            if self._deadlock_summary_logged:
                logger.debug("Deadlock cleared.")
            self._in_deadlock = False
            self._deadlock_summary_logged = False

        if self._in_deadlock and self._deadlock_print_due(self._deadlock_condition_since):
            if not self._deadlock_summary_logged:
                self._deadlock_summary_logged = True
                logger.debug(f"Deadlock detected. {self._deadlock_state_summary()}")
                self._print_deadlock_info()
            elif (self._last_deadlock_detected_time + 10) < time.time() and self._should_log_deadlock_detail():
                # Recurring every tick while the deadlock persists; share the same throttle as the queue dump.
                logger.debug("Deadlock still detected after 10 seconds.")
                self._print_deadlock_info()
