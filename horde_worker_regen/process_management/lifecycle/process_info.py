"""Contains information about a horde child process."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Protocol, override

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from hordelib.metrics import DownloadEvent, JobPhaseMetrics
from loguru import logger

from horde_worker_regen.process_management.ipc.messages import (
    HeldComponentSnapshot,
    HordeControlFlag,
    HordeControlMessage,
    HordeHeartbeatType,
    HordeProcessState,
)
from horde_worker_regen.process_management.lifecycle.horde_process import (
    DEFAULT_CAPABILITIES,
    MEMORY_REPORT_INTERVAL_SECONDS,
    HordeProcessType,
    WorkerCapability,
)
from horde_worker_regen.process_management.models.component_residency_map import holds_model

try:
    from multiprocessing.connection import PipeConnection as Connection  # type: ignore
except Exception:
    from multiprocessing.connection import Connection  # type: ignore


class ReleaseCacheGrade(enum.StrEnum):
    """How the allocator-cache release last sent to a lane stands against the lane's reservation."""

    NO_REQUEST = "no_request"
    """No release is outstanding."""
    AWAITING_GRADE = "awaiting_grade"
    """The release is inside its settle and the reservation has not yet moved."""
    RETURNED = "returned"
    """The reservation moved by at least the release threshold since the send."""
    RETURNED_NOTHING = "returned_nothing"
    """The settle has passed and the reservation is still within the release threshold of the send's figure."""


class ChildProcessHandle(Protocol):
    """The OS-process control surface the lifecycle drives a child process through.

    A spawned child is a ``multiprocessing.BaseProcess``, which satisfies this structurally. The
    image-utilities lane is not a spawn but an out-of-venv subprocess bridged by a parent-side adapter;
    the adapter exposes a handle satisfying this same surface (see ``lifecycle/utilities_adapter.py``), so
    the crash reaper and teardown treat both uniformly without knowing which is which.
    """

    @property
    def pid(self) -> int | None:
        """The OS process id, or None before the process has started."""
        ...

    @property
    def exitcode(self) -> int | None:
        """The exit code, or None while the process is still running or has not started."""
        ...

    def is_alive(self) -> bool:
        """Return whether the process is currently running."""
        ...

    def terminate(self) -> None:
        """Ask the process to terminate."""
        ...

    def kill(self) -> None:
        """Forcibly kill the process."""
        ...

    def join(self, timeout: float | None = None) -> None:
        """Wait for the process to exit, up to ``timeout`` seconds."""
        ...


@dataclass(frozen=True)
class LoadCompletionSample:
    """A process's private RAM reported with the completion of a model load.

    Taken before any job runs on the slot, so the growth it shows belongs to the checkpoint alone.
    """

    process_launch_identifier: int
    model: str | None
    sampled_at: float | None
    """Wall-clock time the child sampled the report, or None from a child that does not stamp reports."""
    private_bytes: int
    peak_private_bytes: int


_INFERENCE_ACTIVE_STATES = frozenset(
    {
        HordeProcessState.INFERENCE_STARTING,
        HordeProcessState.INFERENCE_COMPLETE,
        HordeProcessState.INFERENCE_FAILED,
    },
)
"""Slot states from which a return to idle can follow a run of the owned job."""


@dataclass(frozen=True)
class PreloadJobIntent:
    """A job that selected this launch for model preparation, without execution ownership."""

    job: ImageGenerateJobPopResponse
    process_launch_identifier: int


@dataclass(frozen=True)
class InferenceExecutionOwnership:
    """A dispatched inference attempt owned by one exact process launch."""

    job: ImageGenerateJobPopResponse
    process_launch_identifier: int
    attempt_ordinal: int
    recorded_at: float = 0.0
    """Wall-clock time the ownership was taken.

    A slot's state reports and its dispatches share no clock: a child's trailing idle report for the job it
    just finished can land after the parent has already given the slot its next job (a disaggregated sampler
    is re-bound inside the previous job's sample-result tick). Readers that close a job on an idle report
    compare the report's state start against this instant so a report older than the ownership is not read as
    the new job's slot having gone idle."""
    disaggregated: bool = False
    """Whether the attempt binds this slot as a disaggregated job's pinned sampler.

    The pin is taken at admission, before the job's encode runs on another lane, so the slot owns the job
    through a window in which it has nothing of its own to stage."""


@dataclass(frozen=True)
class ClearanceBoundaryReport:
    """One job's encode boundary report, sent after the child released the text encoder."""

    job_id: str
    """The job of the boundary reported by the child."""
    process_launch_identifier: int
    """The launch that sent the report."""
    reserved_mb: float | None
    """The child's allocator reservation (MB) in the report, or None when the report had no device reading."""
    sampled_at: float
    """Wall-clock time the child sampled the report."""


DEVICE_COPY_UNLOAD_FLAGS: frozenset[HordeControlFlag] = frozenset(
    {HordeControlFlag.UNLOAD_MODELS_FROM_VRAM, HordeControlFlag.UNLOAD_MODELS_FROM_RAM},
)
"""The unload commands after which a process does not hold a device copy. The unload senders and the admission
mirror of their targeting read this one set, so a lane skipped by the senders is not counted as reclaimable."""


class HordeProcessInfo:
    """Contains information about a horde child process."""

    mp_process: ChildProcessHandle
    """The OS-process control surface for this process (see :class:`ChildProcessHandle`).

    For a spawned child this is the ``BaseProcess`` returned by ``ctx.Process(...)`` (a ``SpawnProcess``,
    a sibling of ``multiprocessing.Process``, both subclassing ``BaseProcess``). For the out-of-venv
    image-utilities lane it is the adapter's handle wrapping the capability-service subprocess.
    """
    pipe_connection: Connection
    """The connection through which messages can be sent to this process."""
    process_id: int
    """The ID of this process. This is not an OS process ID."""
    os_pid: int | None
    """The OS process id (``mp_process.pid``), captured right after the process starts.

    Distinct from ``process_id`` (a stable logical slot 0,1,2...). Used to take ownership of the
    real process: it is logged in crash/timeout diagnostics and recorded in the owned-PID registry so
    a parent that dies hard can have its orphaned children reaped on the next startup. None until the
    process has been started.
    """
    process_type: HordeProcessType
    """The type of this process."""
    device_index: int
    """The stable index of the GPU this process is pinned to (0 on a single-GPU host).

    Set at spawn so the scheduler can route a job to a process on an eligible card and aggregate
    per-card VRAM/residency. Inference memory reports include the same index, measured from the child."""
    capabilities: WorkerCapability
    """The kinds of work this process can be dispatched (job routing keys on this)."""
    last_process_state: HordeProcessState
    """The last known state of this process."""
    spawned_at: float
    """Epoch time this slot's current process was launched (a replacement slot gets a fresh stamp).

    A young process has cold caches (component cache, staged checkpoints, allocator arenas), so work it
    serves early pays loads a long-lived process does not. Recorded per job at dispatch so an analysis can
    tell a cold-process job from a warm one."""
    last_process_state_started_at: float
    """Epoch time when ``last_process_state`` was first observed.

    This is intentionally separate from ``last_received_timestamp`` and heartbeat timestamps. A process
    can be alive and sending liveness messages while still spending too long in one state, and a process
    can also be legitimately quiet while inside blocking child-side work.
    """

    last_heartbeat_timestamp: float
    """Last time we received a heartbeat from this process."""
    last_heartbeat_delta: float
    """The delta between the last two heartbeats. Used to determine if the process is stuck."""
    last_heartbeat_type: HordeHeartbeatType
    """The type of the last heartbeat received from this process."""
    heartbeats_inference_steps: int
    """The number of inference steps that have been completed since the last heartbeat."""
    last_heartbeat_percent_complete: int | None
    """The last percentage reported by the process."""

    last_received_timestamp: float
    """Last time we updated the process info. If we're regularly working, then this value should change frequently."""
    has_ever_reported: bool
    """Whether the parent has accepted at least one message from this child since it was launched.

    ``last_received_timestamp`` is seeded at construction, so it cannot distinguish a child that has
    reported from one that never opened its side of the IPC at all. This can: False on a dead child means
    it died before its interpreter reached the message loop (a failed import, a driver that refuses to
    initialise), which is a different fault from a child that initialised, reported, and then crashed.
    Recovery diagnostics carry it so the two are separable after the fact."""
    loaded_horde_model_name: str | None
    """The name of the horde model that is (supposedly) currently loaded in this process."""
    loaded_horde_model_baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None
    """The baseline of the horde model that is (supposedly) currently loaded in this process."""
    last_control_flag: HordeControlFlag | None
    """The last control flag sent, to avoid duplication."""
    last_preload_requested_at: float
    """Epoch time when the parent last sent ``PRELOAD_MODEL`` to this process."""
    last_ram_unload_requested_at: float | None
    """Epoch time this slot's RAM residency was last cleared by an unload, or None if it never was.

    Stamped when the parent commands ``UNLOAD_MODELS_FROM_RAM`` and re-stamped when the child reports the
    clear, so it only ever moves later. Same clock as ``report_sampled_at``, which is what makes the pair
    usable: a memory report sampled at or before this stamp describes the slot's footprint *before* the
    unload and is no evidence of what the unload released."""

    preload_job_intent: PreloadJobIntent | None
    """The job that requested the current preload, which is not evidence that inference started."""
    inference_ownership: InferenceExecutionOwnership | None
    """The job attempt this exact process launch owns after successful dispatch."""
    utilities_work_sent_at: float | None
    """Epoch time the parent sent this image-utilities lane its current unit of work, or None between units.

    The lane's adapter handles each control message on the thread that reads the pipe, so a message sent while
    one runs is not read until that one's HTTP call returns, and a write larger than the pipe buffer blocks the
    parent's main loop until then. Every sender (an alchemy form, a pre-annotation, a background strip) sets this
    on send, and the work's result or the lane's end clears it, so the lane takes one unit of work at a time. The
    reported state cannot carry this, because the adapter can queue an idle report before it reads the message. A
    replacement launch gets a new entry, so it starts clear."""
    clearance_wait_entered_at: float | None
    """Wall-clock time the child last began waiting on its clearance permit, or None if it never has.

    The child reports it as its encode finishes and its first acquire is about to block, which is the only
    point at which the parent can tell a staged child that still allocates from one that holds all it will
    until cleared: the primed state is reported on receipt of the job, before the encode runs."""
    clearance_boundary: ClearanceBoundaryReport | None
    """The last encode boundary report that has a job, or None if the child has not sent one.

    Read through :meth:`clearance_boundary_for`, which returns it only for the job this launch owns."""

    current_inference_started_at: float | None
    """Epoch time inference was dispatched to this slot for its current job, or None when not inferring.

    Set by the scheduler at dispatch and cleared when a result (or fault) arrives, so the graded-slowdown
    monitor can measure how long the slot has actually been sampling against the expected sampling time."""
    current_first_step_at: float | None
    """Epoch time the first sampling step of the current job arrived, or None before sampling starts.

    Distinct from ``current_inference_started_at`` (stamped at dispatch): the gap between the two is the
    one-time pre-sampling work (cold VRAM load, read-only auxiliary resolve, prompt encode) that emits no
    sampling step. The graded-slowdown monitor measures sampling time from here, not from dispatch, so a
    long cold start is not mis-attributed to slow sampling. Stamped on the first ``INFERENCE_STEP`` beat
    and cleared at every job boundary (dispatch, result, slot reset)."""
    current_job_expected_sampling_seconds: float | None
    """The performance model's expected sampling seconds for the slot's current job, or None when unknown.

    Travels with the slot from dispatch so the watchdog can grade "slower than expected" without itself
    needing the performance model. None on a cold start (no seed/calibration yet) suppresses grading."""
    current_job_slowdown_level: int
    """Highest slowdown rung already logged for the current job (0 none, 1 notice, 2 warn).

    Reset to 0 at each dispatch so the graded-slowdown monitor escalates a job's notices at most once
    per rung instead of every watchdog tick."""
    consecutive_slow_per_steps: int
    """Count of the slot's most recent consecutive sampling steps each measured at or above the per-step
    floor multiple of the expected per-step time. The per-step floor is a fast crawl detector: a job whose
    individual steps have each run several times their expected pace is being demand-paged, not merely a
    heavy job (which crawls uniformly but near its own expected pace). Reset at each job boundary; the first
    step of a job is skipped (its inter-beat gap includes the one-time cold load/encode work)."""
    current_job_per_step_floor_tripped: bool
    """Whether the slot's current job has tripped the per-step floor (enough consecutive slow steps).

    The crawling signal the reclaim trigger and the last-rung kill read: distinct from the whole-job
    elapsed-ratio grade (``current_job_slowdown_level``), it fires within a couple of slow steps rather than
    after the job is minutes past its total expected time. Reset at each job boundary."""

    retention_granted_model: str | None
    """Model this slot's in-flight job was dispatched with a VRAM-retention grant for, else None.

    Stamped at dispatch from the scheduler's retention verdict and resolved into
    :attr:`retained_resident_model` when the job's result arrives. The completion path cannot see the
    dispatch decision, so this is the record that carries it across the job."""
    retained_resident_since: float | None
    """When this slot's current retention episode began holding idle, on the scheduler's clock, else None.

    A retention is a prediction that a same-model successor is about to arrive on this slot. Time without one
    is what falsifies that prediction, so the age of the hold is the term the under-pressure revoke reads: the
    history that issued the grant cannot say anything new about it, because a live grant's own dispatch is what
    that history contains. Stamped by the scheduler rather than at the settle, since the scheduler owns the
    clock every other retention window is measured on; cleared whenever the episode ends, so a reuse starts a
    fresh one rather than inheriting the previous hold's age."""
    retained_resident_model: str | None
    """Model whose weights this slot holds on the device between jobs, or None when it holds none.

    The parent's authoritative record of granted residency. The retention static fit charges every other
    slot's retained weights against the card total (weights held across jobs are as real a tenant as a
    sampling peak), and a dispatch for a different model returns them to the card before the new weights
    load. Cleared by every parent-side eviction actuation and when the slot dies."""
    retention_granted_component_only: bool
    """Whether the in-flight grant covers only the job's UNet, as a disaggregated sampler stage's does."""
    retained_resident_component_only: bool
    """Whether what this slot retains is a UNet alone rather than a whole checkpoint.

    A disaggregated sampler holds only the core diffusion weights: its text encoders and VAE ran in the
    encode service and the image lane. Pricing such a residency at the whole checkpoint would charge the card
    for support weights no process is holding, and the charge is what decides later grants and dispatch holds,
    so the distinction has to survive the job boundary alongside the model name."""

    ram_usage_bytes: int
    """The process's resident-set size, including mapped checkpoint pages."""
    ram_private_bytes: int | None = None
    """Non-reclaimable private working-set bytes, or None before measurement."""
    load_completion_sample: LoadCompletionSample | None = None
    """The report that completed this launch's latest model load, or None before one arrives."""
    vram_usage_mb: int
    """The amount of VRAM (MB) used by this process."""
    total_vram_mb: int
    """The total amount of VRAM (MB) available to this process."""
    process_reserved_mb: int | None
    """This process's own committed device memory (MB) from the torch allocator, excluding its CUDA context.

    The honest, sibling-independent, platform-independent per-process VRAM charge (from
    ``torch.cuda.memory_reserved``). Its full device footprint is ``context_constant + process_reserved_mb``;
    the committed-VRAM ledger sums that over live GPU processes. None until a GPU process reports it (older
    children, CPU-only, or a cold start). Distinct from ``vram_usage_mb`` (device-wide on Linux, a
    per-process view on Windows), which is never a per-process charge."""
    process_allocated_mb: int | None
    """This process's own live (in-use) device memory (MB), the in-use subset of ``process_reserved_mb``."""
    process_peak_reserved_mb: int | None
    """This process's peak reserved device memory (MB) over the last report interval (the child resets its
    allocator peak after each report), or None until reported. The activation spike a between-jobs snapshot of
    ``process_reserved_mb`` never shows."""
    process_aimdo_mb: int | None
    """This process's device memory in the engine's direct-IO weight pool (MB), or None until reported.

    Captures the ``comfy_aimdo`` direct-IO pool *if* that subsystem is initialised, where weights would be
    reserved outside the torch allocator. In the current embedding the subsystem is inert (nothing calls its
    native init, so it reports 0) and weights flow through the torch allocator, counted by
    ``process_reserved_mb``. Kept as a disjoint, future-proof complement (no double-count): the full device
    footprint is ``context_constant + process_reserved_mb + process_aimdo_mb``."""
    report_sampled_at: float | None
    """Wall-clock (``time.time()`` epoch) when the child sampled its most recent memory report, or None.

    The parent ages each process's contribution against this so the VRAM attribution reconciler treats a
    process whose report has gone stale as an UNKNOWN tenant (an incomparable ledger) rather than trusting a
    figure the process may have moved far past. Epoch, not monotonic, so it is comparable across processes on
    the same host. None until the process has sent a memory report (older children never set it)."""
    vram_materialized_monotonic: float | None
    """Monotonic time the parent last observed this process materialize VRAM, or None before any such event.

    The LIFO ranking key for the reclaim ladder: the reclaim engine gives back the most-recently-materialized
    tenant first (under WDDM the driver demotes the least-recently-touched allocator, so the newest resident
    is both the likeliest squatter and the cheapest to reclaim). Stamped when the parent observes a
    VRAM-materializing event for this process: its model reported LOADED_IN_VRAM, or its GPU process (an
    inference slot, a lane, or the on-GPU safety context) is spawned. Monotonic so it is immune to wall-clock
    changes; distinct from ``last_received_timestamp``, which refreshes on any report traffic and so is a poor
    materialization proxy. None (never materialized, or unset on an older child) falls back to the timestamp
    proxy for ranking."""
    vram_unload_refused: bool
    """Whether this slot's last VRAM unload left its weights on the device.

    An unload is a request, and a backend that cannot drop a model a live reference still pins skips it
    silently. Re-issuing the same unload the next tick asks the same question of the same refusal, so the
    reclaim ladder has to be able to pass this slot over and escalate to its next rung instead. Cleared when
    the slot next materialises weights or loads a model, which is the point the refusal stops describing it."""
    release_cache_requested_at_reserved_mb: int | None
    """The reservation (MB) this lane reported when the parent last sent it ``RELEASE_ALLOCATOR_CACHE``, or None.

    A release is graded on what it returned, after a settle. A reservation still within the release threshold of
    this figure once the settle has passed means the release returned nothing (live references still pin the
    blocks, or the reservation is not cache), and asking again asks the same question of the same refusal, so the
    lane stops being a release target. Cleared when the lane loads or unloads a model, since the reservation then
    describes a different tenancy."""
    release_cache_requested_at: float | None
    """The scheduler-clock instant the outstanding release was sent, or None; the settle is measured from it."""
    release_cache_refusal_logged: bool
    """Whether the refusal of the outstanding release has been logged, so the line fires once per request."""
    vram_unloads_outstanding: int
    """Number of VRAM and RAM unloads still awaiting acknowledgment for this launch.

    While the count is positive, the scheduler does not credit a candidate for the departing copy or the
    pre-unload allocator reading. The memory still counts as occupied until a report confirms the release."""

    batch_amount: int
    """The total amount of batching being run by this process."""

    held_components: list[HeldComponentSnapshot] | None
    """The component-cache entries this process last reported holding resident in RAM, or None off that path.

    Populated from each memory report of a GPU-bearing hordelib child (inference, the VAE lane, the component
    lane); None for a process that carries no component cache (safety, download, utilities) or has not yet
    reported. Only the transport view: it is the cache's own listing, so ``ram_usage_bytes`` minus the summed
    ``approx_ram_mb`` is the allocator-retained/other remainder the cache does not account for."""

    last_iterations_per_second: float | None
    """The most recent sampling rate reported by this process (-1.0 = not yet known)."""
    last_current_step: int | None
    """The most recent sampling step reported by this process."""
    last_total_steps: int | None
    """The total steps of the most recent sampling run reported by this process."""
    nonadvancing_step_repeats: int
    """Consecutive non-advancing sampling-progress reports the child has forwarded for the current job.

    0 during healthy sampling (each step is reported once). Climbs only when the child keeps receiving
    progress callbacks at the same step without advancing: the signature of a ComfyUI generation
    wedged on a single step (typically the final one) that will never return a result. The heartbeats
    that carry this keep arriving, so the silence-based hang watchdog cannot see the wedge; this count
    is what the stuck-step watchdog reaps on instead."""

    last_job_metrics: JobPhaseMetrics | None
    """The per-job metrics snapshot from the most recently finished job on this process."""
    vram_used_high_water_mb: int
    """The highest in-job VRAM usage (MB) ever reported by this process (0 = none yet)."""
    ram_used_high_water_mb: int
    """The highest in-job RAM usage (MB) ever reported by this process (0 = none yet)."""
    num_jobs_completed: int
    """Count of jobs/forms this slot has finished (inference result, safety check, or alchemy form).

    Resets to 0 when the slot is replaced (a fresh ``HordeProcessInfo`` is built), so it reads as the
    work done by the *current* process. Surfaced per-process in the live view as running feedback,
    most usefully for the safety process whose checks are otherwise too fast to see.
    """
    cumulative_download_events: list[DownloadEvent]
    """All ad-hoc download events reported by this process, in arrival order."""

    recently_unloaded_from_ram: bool
    """True if models were recently unloaded from RAM."""

    process_launch_identifier: int
    """The identifier for the process launch. Used to track restarting of specific process slots."""

    end_intended: bool
    """Whether the supervisor deliberately initiated this slot's end (shutdown, scale-down, replacement).

    Distinguishes an expected exit from an unexpected one. A child can reach ``PROCESS_ENDED`` two ways:
    the parent sent ``END_PROCESS`` (intended), or the child caught a fatal error (e.g. a ``PRELOAD_MODEL``
    handler that raised), set its own end flag, and exited gracefully-looking via the same shutdown path.
    The two are indistinguishable by state alone, so the parent records its own intent here: the reaper
    recovers a dead slot only when the end was *not* intended, and never double-counts a deliberate end as
    a recovery.
    """

    # TODO: VRAM usage

    def __init__(
        self,
        mp_process: ChildProcessHandle,
        pipe_connection: Connection,
        process_id: int,
        process_type: HordeProcessType,
        last_process_state: HordeProcessState,
        process_launch_identifier: int,
        capabilities: WorkerCapability | None = None,
        device_index: int = 0,
    ) -> None:
        """Initialize a new HordeProcessInfo object.

        Args:
            mp_process (ChildProcessHandle): The OS-process control surface for this process (a spawned \
                ``BaseProcess`` or the utilities adapter's subprocess handle).
            pipe_connection (Connection): The connection through which messages can be sent to this process.
            process_id (int): The ID of this process. This is not an OS process ID.
            process_type (HordeProcessType): The type of this process.
            last_process_state (HordeProcessState): The last known state of this process.
            process_launch_identifier (int): The identifier for the process launch. Used to track restarting of \
                specific process slots.
            capabilities (WorkerCapability | None, optional): The work kinds this process serves. \
                Defaults to the process type's defaults.
            device_index (int, optional): The stable index of the GPU this process is pinned to. Defaults to 0.
        """
        self.mp_process = mp_process
        self.pipe_connection = pipe_connection
        self.process_id = process_id
        self.os_pid = mp_process.pid
        self.process_type = process_type
        self.device_index = device_index
        self.capabilities = capabilities if capabilities is not None else DEFAULT_CAPABILITIES[process_type]
        self.last_process_state = last_process_state
        self.spawned_at = time.time()
        self.last_process_state_started_at = time.time()
        self.last_received_timestamp = time.time()
        self.has_ever_reported = False
        self.loaded_horde_model_name = None
        self.loaded_horde_model_baseline = None
        self.last_control_flag = None
        self.last_preload_requested_at = 0.0
        self.last_ram_unload_requested_at = None

        self.last_heartbeat_timestamp = time.time()
        self.last_heartbeat_delta = 0
        self.last_heartbeat_type = HordeHeartbeatType.OTHER
        self.heartbeats_inference_steps = 0
        self.last_heartbeat_percent_complete = None

        self.preload_job_intent = None
        self.inference_ownership = None
        self.utilities_work_sent_at = None
        self.clearance_wait_entered_at = None
        self.clearance_boundary = None
        self.current_inference_started_at = None
        self.current_first_step_at = None
        self.current_job_expected_sampling_seconds = None
        self.current_job_slowdown_level = 0
        self.consecutive_slow_per_steps = 0
        self.current_job_per_step_floor_tripped = False
        self.retention_granted_model = None
        self.retained_resident_model = None
        self.retained_resident_since = None
        self.retention_granted_component_only = False
        self.retained_resident_component_only = False
        self.vram_unload_refused = False
        self.vram_unloads_outstanding = 0
        self.release_cache_requested_at_reserved_mb = None
        self.release_cache_requested_at = None
        self.release_cache_refusal_logged = False

        self.ram_usage_bytes = 0
        self.ram_private_bytes = None
        self.load_completion_sample = None
        self.vram_usage_mb = 0
        self.total_vram_mb = 0
        self.process_reserved_mb = None
        self.process_allocated_mb = None
        self.process_peak_reserved_mb = None
        self.process_aimdo_mb = None
        self.report_sampled_at = None
        self.held_components = None
        self.vram_materialized_monotonic = None
        self.open_fds: int | None = None
        """Open descriptors/handles last reported by the process, or None if the platform metric is absent."""
        self.fd_soft_limit: int | None = None
        """The process's soft ``RLIMIT_NOFILE`` ceiling, or None where there is no finite limit."""
        self.fd_headroom_warned = False
        """Whether a low-descriptor-headroom warning has already fired for the current climb (rising-edge latch)."""
        self.batch_amount = 1

        self.last_iterations_per_second = None
        self.last_current_step = None
        self.last_total_steps = None
        self.nonadvancing_step_repeats = 0

        self.last_job_metrics = None
        self.vram_used_high_water_mb = 0
        self.ram_used_high_water_mb = 0
        self.num_jobs_completed = 0
        self.cumulative_download_events = []

        self.recently_unloaded_from_ram = False

        self.process_launch_identifier = process_launch_identifier
        self.end_intended = False

    @property
    def ram_working_set_bytes(self) -> int:
        """Return private working-set bytes when measured, otherwise the reported RSS."""
        return self.ram_private_bytes if self.ram_private_bytes is not None else self.ram_usage_bytes

    @property
    def last_job_referenced(self) -> ImageGenerateJobPopResponse | None:
        """Return the job most useful for display and model attribution.

        Execution ownership takes precedence over preload intent. Correctness decisions that fault, retry, or
        adopt results must inspect :attr:`inference_ownership` directly; this compatibility view deliberately
        cannot answer whether a job actually ran.
        """
        if self.inference_ownership is not None:
            return self.inference_ownership.job
        if self.preload_job_intent is not None:
            return self.preload_job_intent.job
        return None

    @last_job_referenced.setter
    def last_job_referenced(self, job: ImageGenerateJobPopResponse | None) -> None:
        """Maintain compatibility for callers while preserving preload versus execution meaning.

        New production callers use :meth:`record_preload_intent` or :meth:`record_inference_ownership`.
        Assignments in older integrations and tests are classified from the slot state/control flag.
        """
        if job is None:
            self.end_launch_job_references()
            return
        if self.last_control_flag == HordeControlFlag.START_INFERENCE or self.last_process_state in {
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.INFERENCE_STARTING,
            HordeProcessState.INFERENCE_COMPLETE,
        }:
            self.record_inference_ownership(job, attempt_ordinal=0)
            return
        self.record_preload_intent(job)

    def last_command_freed_device_copy(self) -> bool:
        """Return whether the last command sent to this process was an unload that frees its device copy.

        A RAM unload frees the device copy as well as the host copy. A sender of VRAM unloads that counted only
        its own flag would send again after a RAM unload and replace the flag, and the RAM sender would then send
        again too, once per control cycle for as long as both wanted the process empty.
        """
        return self.last_control_flag in DEVICE_COPY_UNLOAD_FLAGS

    def record_preload_intent(self, job: ImageGenerateJobPopResponse) -> None:
        """Attribute model preparation to ``job`` without granting it execution ownership."""
        self.preload_job_intent = PreloadJobIntent(job, self.process_launch_identifier)

    def record_inference_ownership(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        attempt_ordinal: int,
        disaggregated: bool = False,
    ) -> None:
        """Record that this exact launch owns a successfully dispatched inference attempt.

        Args:
            job: The dispatched job.
            attempt_ordinal: The attempt's ordinal among the job's inference attempts.
            disaggregated: Whether the slot is bound as a disaggregated job's pinned sampler.
        """
        self.inference_ownership = InferenceExecutionOwnership(
            job=job,
            process_launch_identifier=self.process_launch_identifier,
            attempt_ordinal=attempt_ordinal,
            recorded_at=time.time(),
            disaggregated=disaggregated,
        )
        if self.preload_job_intent is not None and self.preload_job_intent.job == job:
            self.preload_job_intent = None

    def current_inference_job(self) -> ImageGenerateJobPopResponse | None:
        """Return the job owned by this exact process launch, or None for stale or absent ownership."""
        ownership = self.inference_ownership
        if ownership is None or ownership.process_launch_identifier != self.process_launch_identifier:
            return None
        return ownership.job

    def is_staged_short_of_sampling(self) -> bool:
        """Return whether this slot owns a dispatched job it has not yet started sampling.

        Ownership is stamped at dispatch, before the child reads the job, so the slot's state is read against
        that stamp: the job has reached its denoise loop only once the slot reports an inference-active state
        that began after it. A child sent its job with a preload reports the preload's states before it primes,
        and a re-bound slot can still report its previous job's sampling or completion. The first-step stamp
        cannot mark the boundary because a completion report clears it while the job is still owned.

        A disaggregated job's pinned sampler is the one exception: it is staged only while it reports
        ``INFERENCE_PRIMED`` after the ownership. The pin binds the slot before the job's encode runs on another
        lane, so until its sample stage primes the slot has nothing to load and is not waiting on clearance.
        """
        ownership = self.inference_ownership
        if ownership is None or self.current_inference_job() is None:
            return False
        state_follows_ownership = self.last_process_state_started_at >= ownership.recorded_at
        if ownership.disaggregated:
            return state_follows_ownership and self.last_process_state == HordeProcessState.INFERENCE_PRIMED
        return not (state_follows_ownership and self.last_process_state in _INFERENCE_ACTIVE_STATES)

    def is_sampling_owned_job(self) -> bool:
        """Return whether this slot reports the denoise loop of the job it currently owns.

        A re-bound slot keeps reporting its previous job's sampling until its next report lands, so an
        ``INFERENCE_STARTING`` report is the owned job's only when it began after the ownership was recorded.
        Read without that check, the previous job's loop (and its step progress) is attributed to the new job,
        which then looks like it sampled without a clearance grant while it is in fact still waiting for one.
        """
        ownership = self.inference_ownership
        if ownership is None or self.current_inference_job() is None:
            return False
        return (
            self.last_process_state == HordeProcessState.INFERENCE_STARTING
            and self.last_process_state_started_at >= ownership.recorded_at
        )

    def note_clearance_wait_entered(self, entered_at: float) -> None:
        """Record that the child began waiting on its clearance permit at wall-clock ``entered_at``."""
        self.clearance_wait_entered_at = entered_at

    def note_clearance_boundary(self, report: ClearanceBoundaryReport) -> None:
        """Record the child's encode boundary report for ``report.job_id``."""
        self.clearance_boundary = report

    def clearance_boundary_for(self, job_id: str) -> ClearanceBoundaryReport | None:
        """Return the encode boundary report for ``job_id``, or None when this launch has not sent one for it.

        A report is the job's only while this launch owns the job, the report came from this launch and it was
        sampled at or after the ownership was recorded. An earlier job's report, a replaced launch's report and an
        earlier attempt's report for the same job all return None.
        """
        report = self.clearance_boundary
        ownership = self.inference_ownership
        job = self.current_inference_job()
        if report is None or ownership is None or job is None or job.id_ is None or str(job.id_) != job_id:
            return None
        if report.job_id != job_id or report.process_launch_identifier != self.process_launch_identifier:
            return None
        if report.sampled_at < ownership.recorded_at:
            return None
        return report

    def is_waiting_on_clearance(self) -> bool:
        """Return whether this slot is staged short of sampling and its child has entered its clearance wait.

        A wait entry counts only at or after the current ownership was recorded. An older one belongs to
        an earlier job.
        """
        ownership = self.inference_ownership
        entered_at = self.clearance_wait_entered_at
        if ownership is None or entered_at is None or entered_at < ownership.recorded_at:
            return False
        return self.is_staged_short_of_sampling()

    def retire_inference_ownership(self, job: ImageGenerateJobPopResponse) -> bool:
        """Retire matching execution ownership while retaining resident-model attribution.

        Returns False when the slot owns another job or launch, so a delayed result cannot clear a newer
        dispatch. The completed job becomes preload intent when no newer preparation intent exists; this
        preserves the display and resident-workflow association that historically outlived execution without
        allowing it to spend retries or shield an orphan.
        """
        ownership = self.inference_ownership
        if (
            ownership is None
            or ownership.process_launch_identifier != self.process_launch_identifier
            or ownership.job.id_ != job.id_
        ):
            return False
        self.inference_ownership = None
        if self.preload_job_intent is None:
            self.record_preload_intent(ownership.job)
        return True

    def idle_report_closes_owned_job(
        self,
        *,
        previous_state: HordeProcessState,
        previous_state_started_at: float,
    ) -> ImageGenerateJobPopResponse | None:
        """Return the owned job a ``WAITING_FOR_JOB`` report closes, or None when the report is no job boundary.

        Ownership is stamped at dispatch, before the child reads the job, so the child can still be draining
        reports from before the dispatch: the idle after evicting the previous model, or the end of a preload.
        Only a return to idle from an inference-active state that began after the dispatch can follow a run of
        the owned job.

        Args:
            previous_state: The state the slot reported before this idle.
            previous_state_started_at: When the parent recorded that state.
        """
        if previous_state not in _INFERENCE_ACTIVE_STATES:
            return None
        if (
            self.current_inference_started_at is not None
            and self.current_inference_started_at > previous_state_started_at
        ):
            return None
        # A disaggregated sampler takes no sampling-timing stamp at dispatch; its ownership record carries the
        # instant it was bound.
        ownership = self.inference_ownership
        if ownership is not None and ownership.recorded_at > previous_state_started_at:
            return None
        return self.current_inference_job()

    def clear_job_references(self) -> None:
        """Clear preload attribution when the parent tears the slot's model down.

        Execution ownership survives. A parent-side unload can reach a slot whose dispatched job is still queued
        in the child behind reports older than the dispatch, and the unload ends nothing about that job.
        Ownership ends with its job (:meth:`retire_inference_ownership`) or its launch
        (:meth:`end_launch_job_references`).
        """
        self.preload_job_intent = None

    def end_launch_job_references(self) -> None:
        """Clear preload attribution and execution ownership when the launch ends."""
        self.preload_job_intent = None
        self.inference_ownership = None

    def note_retention_grant(self, model: str | None, *, component_only: bool = False) -> None:
        """Record which model (if any) the dispatching job's retention verdict covers on this slot.

        The scheduler denies every grant while the legacy comfy unload regime is configured, because under
        that regime the child's executor returns the card at the end of each prompt no matter what the
        dispatch asked for. A ``None`` model is therefore the invariant there: nothing may be recorded as
        held that the child has already unloaded.

        Args:
            model: The model the grant covers, or None when the dispatch was granted nothing.
            component_only: Whether the grant covers the job's UNet alone, as a disaggregated sampler stage's
                does. Carried through the settle so the residency is priced at what the slot actually holds.
        """
        self.retention_granted_model = model
        self.retention_granted_component_only = component_only and model is not None

    def settle_retention_after_job(self) -> None:
        """Resolve the in-flight retention grant into the slot's retained-resident record at job end.

        A granted job leaves its model on the device, so the slot becomes (or stays) a retained resident
        for it; an ungranted job ends with the explicit evictor returning the card, so the slot retains
        nothing. Both directions are applied here, which is also how a granted job for a different model
        replaces the previously retained one.

        Under the legacy comfy unload regime no grant is ever recorded, so this only ever clears: the
        retained-resident map stays empty and no dispatch waits on, or is charged for, weights the child
        does not hold.
        """
        self.retained_resident_model = self.retention_granted_model
        self.retained_resident_component_only = self.retention_granted_component_only
        # A settle always begins a new episode: the job that just ended either left fresh weights behind or
        # left nothing. Either way the previous hold's age is spent, and the scheduler stamps the new one.
        self.retained_resident_since = None
        self.retention_granted_model = None
        self.retention_granted_component_only = False

    def clear_retained_resident(self) -> None:
        """Forget any retained residency because this slot's device weights are being (or were) returned."""
        self.retained_resident_model = None
        self.retention_granted_model = None
        self.retained_resident_since = None
        self.retained_resident_component_only = False
        self.retention_granted_component_only = False

    def note_vram_unload_sent(self) -> None:
        """Count one VRAM or RAM unload delivered to this inference lane's pipe.

        Both commands remove the device copy. Count only inference lanes because only inference children
        acknowledge unloads.
        """
        if self.process_type is HordeProcessType.INFERENCE:
            self.vram_unloads_outstanding += 1

    def note_vram_unload_served(self) -> None:
        """Decrement the count when the child acknowledges a VRAM or RAM unload."""
        self.vram_unloads_outstanding = max(0, self.vram_unloads_outstanding - 1)

    @property
    def device_copy_departing(self) -> bool:
        """Whether a pending VRAM or RAM unload prevents the scheduler from crediting the device copy."""
        return self.vram_unloads_outstanding > 0

    def note_release_cache_requested(self, *, now: float) -> None:
        """Record the reservation and the scheduler-clock instant a just-sent allocator-cache release is graded on."""
        self.release_cache_requested_at_reserved_mb = self.process_reserved_mb
        self.release_cache_requested_at = now
        self.release_cache_refusal_logged = False

    def forget_release_cache_request(self) -> None:
        """Drop the outstanding release, because it was graded as returned or a load or unload changed the lane."""
        self.release_cache_requested_at_reserved_mb = None
        self.release_cache_requested_at = None
        self.release_cache_refusal_logged = False

    def release_cache_grade(self, *, now: float, settle_seconds: float, min_return_mb: float) -> ReleaseCacheGrade:
        """Return how the outstanding release stands: a moved reservation at once, an unmoved one after the settle.

        Args:
            now: The scheduler-clock instant of this evaluation.
            settle_seconds: How long a release gets before an unmoved reservation is graded as returning nothing.
            min_return_mb: How far the reservation must move from the send's figure to count as returned.
        """
        requested_at_mb = self.release_cache_requested_at_reserved_mb
        requested_at = self.release_cache_requested_at
        if requested_at_mb is None or requested_at is None or self.process_reserved_mb is None:
            return ReleaseCacheGrade.NO_REQUEST
        if abs(self.process_reserved_mb - requested_at_mb) >= min_return_mb:
            return ReleaseCacheGrade.RETURNED
        if now - requested_at < settle_seconds:
            return ReleaseCacheGrade.AWAITING_GRADE
        return ReleaseCacheGrade.RETURNED_NOTHING

    def is_process_busy(self) -> bool:
        """Return true if the process is actively engaged in a task.

        This does not include the process starting up or shutting down.
        """
        return (
            self.last_process_state == HordeProcessState.INFERENCE_PRIMED
            or self.last_process_state == HordeProcessState.INFERENCE_STARTING
            or self.last_process_state == HordeProcessState.POST_PROCESSING
            or self.last_process_state == HordeProcessState.ALCHEMY_STARTING
            or self.last_process_state == HordeProcessState.DOWNLOADING_MODEL
            or self.last_process_state == HordeProcessState.PRELOADING_MODEL
            or self.last_process_state == HordeProcessState.PRELOADED_MODEL
            or self.last_process_state == HordeProcessState.JOB_RECEIVED
            or self.last_process_state == HordeProcessState.EVALUATING_SAFETY
            or self.last_process_state == HordeProcessState.PROCESS_STARTING
        )

    def holds_only_a_preload(self) -> bool:
        """Return whether this slot sits on a completed preload and owns no dispatched job.

        ``PRELOADED_MODEL`` counts as busy because a preload predicts a dispatch, and nothing may race that
        dispatch onto the slot. The slot itself holds no work until the dispatch comes, so a reader that knows the
        dispatch is withheld (a held whole-card residency) or overdue (a parked preload) can treat it as idle.
        """
        return self.last_process_state == HordeProcessState.PRELOADED_MODEL and self.current_inference_job() is None

    def is_parked_preload(self, *, now: float, dwell_seconds: float) -> bool:
        """Whether this slot has sat on a completed preload past ``dwell_seconds`` with no job to run.

        A preload is a prediction that a dispatch is about to follow it. ``PRELOADED_MODEL`` counts as busy
        so nothing races that dispatch, but the state carries no bound of its own: a slot whose dispatch
        never came stays busy forever and every reclaim sweep skips it, so weights no job is waiting on hold
        the card against a head that cannot fit. Past the dwell the prediction is falsified and the ladder
        may take the slot's residency back; the slot stays busy for dispatch and lease purposes either way,
        so this never opens a window for a job to land on a slot that is already committed.
        """
        if not self.holds_only_a_preload():
            return False
        return (now - self.last_process_state_started_at) >= dwell_seconds

    def is_process_alive(self) -> bool:
        """Return true if the process is alive."""
        if not self.mp_process.is_alive():
            return False
        return self.last_process_state not in (
            HordeProcessState.PROCESS_ENDING,
            HordeProcessState.PROCESS_ENDED,
        )

    def safe_send_message(self, message: HordeControlMessage) -> bool:
        """Send a message to the process.

        Args:
            message (HordeControlMessage): The message to send.

        Returns:
            bool: True if the message was sent successfully, False otherwise.
        """
        try:
            self.pipe_connection.send(message)
            return True
        except Exception as e:
            from horde_worker_regen.process_management.process_manager import _caught_signal

            # Pipe closure is expected when the child is ending/ended, or when the
            # worker is shutting down; log at debug level to avoid noise.
            _pipe_expected_to_close = (
                _caught_signal
                or self.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
                or not self.mp_process.is_alive()
            )
            if not _pipe_expected_to_close:
                logger.error(f"Failed to send message to process {self.process_id}: {e}")
            return False

    @override
    def __repr__(self) -> str:
        """Return a string representation of the process info."""
        return (
            f"HordeProcessInfo(process_id={self.process_id}, last_process_state={self.last_process_state}, "
            f"loaded_horde_model_name={self.loaded_horde_model_name})"
        )

    def note_utilities_work_sent(self) -> None:
        """Mutate the entry to record that a unit of work was just sent to this image-utilities lane."""
        self.utilities_work_sent_at = time.time()

    def clear_utilities_work(self) -> None:
        """Mutate the entry to record that this image-utilities lane does not hold a unit of work."""
        self.utilities_work_sent_at = None

    def holds_utilities_work(self) -> bool:
        """Return whether this image-utilities lane holds a unit of work whose result has not arrived."""
        return self.utilities_work_sent_at is not None

    def can_accept_job(self) -> bool:
        """Return true if the process can accept a job.

        A launch that owns an inference attempt accepts nothing, whatever state it last reported: a job
        dispatched alongside its preload leaves the child reporting the preload's states (``PRELOADED_MODEL``
        among them) while the job is still queued behind it. An image-utilities lane holding a unit of work does
        not accept a job until the result arrives (:attr:`utilities_work_sent_at`).
        """
        if self.current_inference_job() is not None:
            return False
        if self.holds_utilities_work():
            return False
        return (
            self.last_process_state == HordeProcessState.WAITING_FOR_JOB
            or self.last_process_state == HordeProcessState.PRELOADED_MODEL
            or self.last_process_state == HordeProcessState.INFERENCE_COMPLETE
            or self.last_process_state == HordeProcessState.ALCHEMY_COMPLETE
        )

    def is_unoccupied(self) -> bool:
        """Whether the slot holds no model and is idle, so loading onto it displaces nothing.

        Stronger than :meth:`can_accept_job`, which is also true of a slot holding a resident model.
        """
        return self.loaded_horde_model_name is None and self.last_process_state == HordeProcessState.WAITING_FOR_JOB

    def holds_different_model(self, model_name: str) -> bool:
        """Whether the slot has been loaded over with a model other than ``model_name``.

        A slot naming nothing is not read as displaced: that is the transient between a load being commanded
        and the slot being attributed, and treating it as displacement would discard a live load's record.
        """
        return self.loaded_horde_model_name is not None and self.loaded_horde_model_name != model_name

    def holds_model_in_ram(self, model_name: str) -> bool:
        """Whether the slot's last memory report lists ``model_name``'s diffusion weights as RAM-resident.

        A lane can hold a VRAM resident and a RAM-staged checkpoint at once, so :meth:`holds_different_model`
        alone does not show that the slot has let go of ``model_name``.
        """
        if not self.held_components:
            return False
        return holds_model(self.held_components, model_name)

    def progress_fraction(self) -> float:
        """Denoise progress in ``[0.0, 1.0]`` from the last reported step, else the last heartbeat percentage.

        A process that has not yet reported reads as ``0.0``, which is when a heavy overlap is most dangerous.
        """
        if self.last_total_steps is not None and self.last_total_steps > 0 and self.last_current_step is not None:
            return max(0.0, min(1.0, self.last_current_step / self.last_total_steps))
        if self.last_heartbeat_percent_complete is not None:
            return max(0.0, min(1.0, self.last_heartbeat_percent_complete / 100.0))
        return 0.0

    def ram_reading_postdates_unload(self) -> bool:
        """Whether the latest RSS reading was sampled late enough to describe the slot's post-unload state.

        A child samples RSS on a fixed interval, so the reading held in the moment after an unload was commanded
        predates it and still reports the footprint the unload was meant to release. The reading must be at
        least one report interval newer than the unload; a slot missing either timestamp carries no evidence.
        """
        if self.report_sampled_at is None or self.last_ram_unload_requested_at is None:
            return False
        return (self.report_sampled_at - self.last_ram_unload_requested_at) >= MEMORY_REPORT_INTERVAL_SECONDS

    def reclaim_recency_key(self, now_monotonic: float, now_wall: float) -> float:
        """A monotonic-scale key ranking this process by how recently it materialized VRAM.

        Falls back to the report-time proxy mapped onto the monotonic timeline when the materialization stamp is
        unset, so stamped and unstamped processes stay comparable in one ranking.
        """
        if self.vram_materialized_monotonic is not None:
            return self.vram_materialized_monotonic
        return now_monotonic - (now_wall - self.last_received_timestamp)
