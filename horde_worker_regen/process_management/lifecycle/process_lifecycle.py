"""Manages process start, stop, replace, and hung-process detection."""

from __future__ import annotations

import contextlib
import enum
import math
import multiprocessing.queues
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import BoundedSemaphore as BoundedSemaphore_MultiProcessing
from multiprocessing.synchronize import Lock as Lock_MultiProcessing
from multiprocessing.synchronize import Semaphore
from queue import Empty as QueueEmpty
from typing import TYPE_CHECKING, NamedTuple

import psutil
from loguru import logger

if TYPE_CHECKING:
    from horde_worker_regen.bridge_data.data_model import reGenBridgeData

from horde_sdk.ai_horde_api.fields import GenerationID

from horde_worker_regen.alchemy_forms import AuxiliaryFetchNeeds
from horde_worker_regen.capabilities import wanted_process_types
from horde_worker_regen.compute_mode import is_cpu_only_install
from horde_worker_regen.process_management._internal._aliased_types import ProcessQueue
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime, safety_permitted_card_indices
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger, LedgerEventType
from horde_worker_regen.process_management.ipc.inference_gate import InferenceGate
from horde_worker_regen.process_management.ipc.messages import (
    AuxModelRef,
    AuxPrefetchEntry,
    HordeAuxPrefetchControlMessage,
    HordeControlFlag,
    HordeControlMessage,
    HordeDownloadControlMessage,
    HordeHeartbeatType,
    HordeProcessState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind, WorkerEventSink
from horde_worker_regen.process_management.jobs.job_tracker import (
    JobStage,
    JobTracker,
    PostProcessingFaultCause,
    TrackedJob,
)
from horde_worker_regen.process_management.lifecycle.child_crash_capture import (
    read_last_startup_crash,
    read_startup_crash_for_launch,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType, WorkerCapability
from horde_worker_regen.process_management.lifecycle.owned_process_registry import OwnedProcessRegistry
from horde_worker_regen.process_management.lifecycle.process_info import ChildProcessHandle, HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.lifecycle.service_lane_start_gate import ServiceLaneStartGate
from horde_worker_regen.process_management.models.component_residency_map import ComponentResidencyMap
from horde_worker_regen.process_management.models.download_scheduler import DownloadPriorityPolicy
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.model_sizing import any_offered_model_wants_whole_card
from horde_worker_regen.process_management.resources.admission_identity import admission_margin_mb
from horde_worker_regen.process_management.resources.device_free_governor import (
    GovernorState,
    hard_floor_mb,
    soft_floor_mb,
)
from horde_worker_regen.process_management.resources.device_memory_source import DeviceMemoryReading
from horde_worker_regen.process_management.resources.resource_budget import ram_pressure_floor_mb
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
    ClearanceLeaseProxy,
)
from horde_worker_regen.process_management.scheduling.performance_model import (
    BatchBucket,
    ResolutionBucket,
    signature_from_job,
)
from horde_worker_regen.process_management.scheduling.workload_flow import (
    AlchemyFormDemand,
    UtilitiesLaneDemandInputs,
    UtilitiesLaneDemandReason,
    job_wants_pre_annotation,
    post_processing_is_strip_only,
    utilities_lane_demand,
)
from horde_worker_regen.process_management.worker_entry_points import ProcessEntryPoints
from horde_worker_regen.process_management.workers.download_process import DOWNLOAD_PROCESS_ID
from horde_worker_regen.run_root import logs_dir


class PauseOwner(enum.StrEnum):
    """Which subsystem initiated a GPU-bearing service process's off-GPU pause.

    Service-lane pauses have independent whole-card and reclaim-ladder restore paths, so only the initiator may
    clear them. Safety uses the same attribution even though one scheduler reconciler owns every actual safety
    placement transition: the owner records which request caused the CPU-only cycle, while the reconciler keeps
    the process off-GPU until every remaining request and restore veto clears. Whichever initiator transitions a
    process into the paused state owns it; another request arriving while it is paused does not take ownership.
    """

    WHOLE_CARD = "whole_card"
    """Whole-card residency initiated the off-GPU placement."""
    RECLAIM_LADDER = "reclaim_ladder"
    """The verified reclaim ladder initiated the off-GPU placement."""
    RUNTIME_SAFETY_PLACEMENT = "runtime_safety_placement"
    """The runtime placement policy moved safety off-GPU because its context did not fit beside sampling."""


@dataclass(frozen=True)
class UtilitiesDemandReconcile:
    """What one pass of :meth:`ProcessLifecycleManager.reconcile_utilities_demand` returned."""

    started_for: UtilitiesLaneDemandReason | None = None
    """The demand behind a lane start this pass, None when the pass started nothing."""
    held_down: bool = False
    """The lane is enabled and down because no job needs it."""


def _service_lane_name(process_type: HordeProcessType) -> str:
    """Return a lane's operator-facing name ending in "lane", such as "image utilities lane" or "VAE lane"."""
    name = process_type.display_name
    return name if name.endswith("lane") else f"{name} lane"


def _service_lane_reported_ready(process_info: HordeProcessInfo) -> bool:
    """Return whether a service-lane child has reported a state past startup other than its own ending."""
    return process_info.last_process_state not in (
        HordeProcessState.PROCESS_STARTING,
        HordeProcessState.PROCESS_ENDING,
        HordeProcessState.PROCESS_ENDED,
    )


def _pause_owner_phrase(owner: PauseOwner) -> str:
    """Return the human-readable subsystem name for a lane pause/restore log line.

    The pause and restore log lines name the actual initiator rather than a fixed phrase, so a reclaim-ladder
    pause is never mislabelled as a whole-card residency (they have different restore paths, and an honest
    label is what an operator reads to tell a transient pressure pause from a heavy-model residency).
    """
    if owner is PauseOwner.WHOLE_CARD:
        return "Whole-card residency"
    if owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT:
        return "Runtime safety placement"
    return "Reclaim ladder"


@dataclass(frozen=True)
class _PendingGpuStart:
    """Represents a GPU-bearing child process start waiting for device headroom."""

    process_type: HordeProcessType
    process_id: int | None
    device_index: int
    reason: str
    created_at: float


@dataclass(frozen=True)
class _StructuralShortfall:
    """Represents a GPU start whose required free VRAM exceeds the most its card can ever give back."""

    required_mb: float
    """The free VRAM (MB) the start waits for."""
    room_mb: float
    """The card's achievable ceiling (MB): total net of noise and its standing foreign floor."""


SAFETY_PROCESS_ID: int = 0
"""The reserved process-map slot for the safety process, by convention always PID 0.

Inference and safety processes share one integer slot space in the process map. The (currently single)
safety process owns slot 0; inference processes are allocated from 1 upward (:meth:`_allocate_inference_pid`)
so they can never collide with it, regardless of which on-disk gate (image models vs safety models) opens
first and starts its pool. The download process lives outside the map at its own reserved id.
"""

CRASH_LOOP_WINDOW_SECONDS: float = 300.0
"""Sliding window over which an inference slot's replacements are counted for crash-loop detection."""

CRASH_LOOP_MAX_REPLACEMENTS: int = 3
"""Replacements of a single slot within ``CRASH_LOOP_WINDOW_SECONDS`` before it is quarantined.

A slot that dies (or hangs) faster than it can do useful work is not worth respawning indefinitely:
each restart costs a model (re)load and starves the worker. Past this count the slot is quarantined
(left out of the pool) and the lost capacity is surfaced as a severity signal for the higher-level
recovery supervisor rather than papered over by an unbounded respawn loop.
"""

INFERENCE_LANE_FAULT_STREAK_THRESHOLD: int = 3
"""Consecutive faulted jobs on one launch of an inference process before it is replaced.

A process that fails jobs whatever model it runs is itself faulty. The per-model systems (the load quarantine, the
unservable holdback) cannot see it, because each model's share of the evidence stays small. Three replaces the
process before the worker-wide fault-rate breaker pauses intake on three terminal faults, since a faulty process can
also fail the retries of the jobs it faulted."""

INFERENCE_LANE_FAULT_STREAK_MIN_MODELS: int = 2
"""Distinct models a fault streak must span before it replaces the process.

A single model failing on every attempt is evidence against the model, which the per-model systems act on. Requiring
a second model keeps those systems and the lane streak from acting on the same evidence."""

INFERENCE_LANE_CUDA_CONTEXT_FAULT_REASON: str = "CUDA context fault"
"""Replacement reason for a process whose job failed with a CUDA runtime error."""

CRASH_LOOP_MAX_START_FAILURES: int = 3
"""Consecutive replacements while still in ``PROCESS_STARTING`` before a slot is quarantined.

This is the rate-independent companion to the sliding-window breaker above. A slot that *never*
advances past ``PROCESS_STARTING`` before dying has not proven it can initialise at all (a broken
dependency, a missing model, an import error). Such a failure is deterministic, so each restart costs
the full, slow cold-start before failing again, and if that cold-start is slower than
``CRASH_LOOP_WINDOW_SECONDS / CRASH_LOOP_MAX_REPLACEMENTS`` the window breaker can never accumulate
enough replacements *within the window* to trip (the early ones age out), so the slot would respawn
forever. Counting consecutive start-failures regardless of spacing catches exactly that case. The
streak resets the moment the slot reaches any later state (it did initialise, then failed differently).
"""

ENVIRONMENT_FATAL_CRASH_MARKERS: tuple[tuple[str, str], ...] = (
    (
        "Found no NVIDIA driver",
        "torch cannot find an NVIDIA driver: the driver has been unloaded or removed from the host (a driver "
        "update or the GPU dropping off the bus). No respawn can succeed until it is back; reboot the host or "
        "reinstall the driver, then restart the worker.",
    ),
    (
        "CUDA driver initialization failed",
        "torch cannot initialise the CUDA driver even though one is present; the driver is in a broken state "
        "(often after a driver update without a reboot, or a device reset). Reboot the host, then restart "
        "the worker.",
    ),
)
"""Child startup-crash fragments that identify a host-environment failure no respawn can fix, with the
operator-facing remedy for each.

The breakers and the recovery ladder still run (they bound the futile respawns and end in the abandon-ship
exit), but their logs describe the mechanism, not the cause; without this the operator is left to dig the
real reason out of a per-slot startup log. Matching a fragment here surfaces that cause, and its remedy,
as a single CRITICAL line the first time it is seen."""

SAFETY_CRASH_LOOP_MAX: int = 3
"""Safety-pool replacements within ``CRASH_LOOP_WINDOW_SECONDS`` before the pool is reported as failing.

The crash-loop circuit breaker quarantines individual *inference* slots, but the safety pool has no such
per-slot breaker. This count is the equivalent signal for safety: a pool that has been rebuilt more than
this many times in the window is failing (e.g. a safety process that crashes on every start), which the
recovery supervisor escalates rather than rebuilding the pool forever."""

SAFETY_CRASH_LOOP_MAX_START_FAILURES: int = 3
"""Consecutive safety-pool rebuilds without an intervening readiness before the pool is declared unrecoverable.

The safety-pool equivalent of ``CRASH_LOOP_MAX_START_FAILURES``, and for the same reason: the sliding-window
breaker above can only see rebuilds that coincide inside ``CRASH_LOOP_WINDOW_SECONDS``, so a deterministic
start failure whose cold start costs more than that window's per-rebuild budget ages its own evidence out and
respawns for as long as the worker runs. A streak of rebuilds where no safety process ever reached readiness
is structural whatever its spacing. Matching the inference threshold keeps one number to reason about, and
three is far enough above a single unlucky start (a transient device or disk fault the rebuild path exists
for) to stay quiet on ordinary churn. The streak resets the moment a safety process reaches readiness."""

SAFETY_INTENTIONAL_WINDOW_MAX_UNREADY_REBUILDS: int = 3
"""Rebuilds an open intentional-replacement window may absorb before rebuilds are counted again.

An intentional window (a whole-card pause/restore, a supervised pool rebuild) suppresses the crash-loop
record so deliberate placement churn is not mistaken for a crash loop, and it stays open until a safety
process reaches readiness. A pool that cannot start never reaches readiness, so without a bound the window
never closes and every crash-driven rebuild after it is laundered: the pool reports healthy while respawning
indefinitely. The bound is counted in rebuild attempts rather than wall time because the placement change it
covers is a fixed, small number of rebuilds regardless of how long each cold start takes, whereas a time
bound would have to be sized against the slowest legitimate start and would then be outrun by exactly the
slow deterministic failure this exists to catch. Three covers the pause, the restore, and one retry of
either; past that the window is no longer describing a placement change."""

SAFETY_READINESS_LATENCY_FLOOR_SECONDS: float = 30.0
"""Floor (seconds) on the priced cost of one safety placement flip, used before any flip has been measured.

Bringing safety up means a fresh child importing torch and materialising the classifier weights, which no host
completes instantly, and placement policy prices how long evidence must persist against that cost. The floor
keeps the first flip of a session from being priced at zero on a host that has not yet timed one; later flips
are priced from what this host actually took (see
:meth:`ProcessLifecycleManager.safety_readiness_latency_seconds`)."""

SAFETY_READINESS_LATENCY_CEILING_SECONDS: float = 300.0
"""Ceiling (seconds) on the measured safety readiness latency, so one pathological start cannot price a
placement dwell so long that placement stops responding to the card for the rest of the run."""

SAFETY_READINESS_LATENCY_ALPHA: float = 0.3
"""Weight of the newest readiness measurement in the latency average, so the figure tracks a host that has
warmed its model cache without being dominated by a single slow start."""

INFERENCE_END_GRACE_SECONDS: float = 5.0
"""How long a single inference-slot end waits for the child to exit cleanly before killing it, when not
shutting down. A busy child mid-sampling holds the GPU and cannot answer END_PROCESS until its current
operation yields, so a curt grace kills a child whose last results and reports have not yet left it.
A few seconds lets the common case exit on its own; a genuinely stuck child is still killed and reaped.
Shutdown keeps the shorter grace: there the whole tree is coming down promptly regardless."""

INFERENCE_SHUTDOWN_END_GRACE_SECONDS: float = 1.0
"""End grace during shutdown: brief, since the tree is coming down promptly and a clean per-slot exit no
longer matters."""

ALL_PROCESS_SHUTDOWN_REAP_GRACE_SECONDS: float = 2.0
"""Shared grace for every already-signalled child to exit during final worker teardown.

This stays below the empty-pipeline shutdown backstop. Children are signalled during preceding control-loop
ticks, so this is a final bounded reap rather than their primary drain window.
"""

ALL_PROCESS_SHUTDOWN_KILL_JOIN_SECONDS: float = 1.0
"""Final join after killing a child that outlived graceful worker teardown."""

_SHUTDOWN_REAP_DRAIN_INTERVAL_SECONDS: float = 0.05
"""How long the final reap waits on one child between drains of the status queue it is exiting into."""

_SHUTDOWN_REAP_DRAIN_LIMIT: int = 10_000
"""Reads one drain of the status queue may make: a bound on what is readable now, not a budget."""

SOFT_RESET_POOL_END_GRACE_SECONDS: float = 10.0
"""Total wall-clock budget for ending every victim of a soft-reset pool rebuild. Each victim is signalled
to end first (a parallel head start), then reaped against this one shared deadline, so a busy child gets
several seconds to exit cleanly while the whole batch stays prompt rather than paying a serial grace per
slot. Stragglers past the deadline are killed."""

_END_PATH_DRAIN_INTERVAL_SECONDS: float = 0.05
"""How long a live end path waits on one child between requests that the reader drain the status queue."""

STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS: float = 2.0
"""How long a kill waits to take the status queue's writer lock before signalling without it.

A writer holds the lock for one frame, and with the reader draining the pipe that frame lands in
milliseconds. A lock still held after this long belongs to a writer that will not release it (one that died
holding it), so waiting longer protects nothing and only holds the control loop."""

KILL_CONFIRM_JOIN_SECONDS: float = 1.0
"""How long an end path joins a child it has just signalled before giving up on reaping it there."""

UTILITIES_PROCESS_EXPECTED_VRAM_MB: float = 1024.0
"""Provisional expected device footprint (MB) charged when admitting the image-utilities lane.

A rough-order-of-magnitude seed covering the lane's second CUDA/onnxruntime context overhead plus a small
annotator/background-removal model headroom, charged against free VRAM at start so the lane is deferred
rather than started onto a pressured card. It is a placeholder to be recalibrated against the measured
footprint of the capability service once the job-flow routing exercises it."""

PENDING_GPU_START_NO_PROGRESS_SECONDS: float = 600.0
"""How long deferred GPU starts may show no free-VRAM progress before recovery may escalate normally.

A deferred safety start that outlives this window with no progress on its card is started on the CPU instead,
and a deferred inference start is retired while another inference lane is serving
(:meth:`ProcessLifecycleManager.drain_pending_gpu_starts`) until its card's room returns
(:meth:`ProcessLifecycleManager.restore_retired_inference_slots`). Headroom is the only thing that retries a deferred
start, and a card whose pressure comes from a tenant the reclaim ladder cannot evict never drains, so without
those outcomes intake stays held on a safety process nothing will start, and the plan keeps counting a lane
that will not come. The window covers only a shortfall the card could drain: one that exceeds the card's
achievable ceiling is structural and takes the same outcome on the next drain."""

PENDING_GPU_START_PROGRESS_EPSILON_MB: float = 128.0
"""Minimum free-VRAM increase that counts as drain progress for deferred GPU starts."""

RETIRED_INFERENCE_SLOT_RESTORE_DWELL_SECONDS: float = PENDING_GPU_START_NO_PROGRESS_SECONDS / 2
"""How long a card with a retired inference slot must hold room for a GPU start before the slot is planned again.

The room is measured free at or above the start requirement, a healthy governor and no structural shortfall,
held continuously. A lane's own churn (a model unloading between jobs, a tenant restarting) frees memory for
seconds to a few minutes, and a restore on that returns the slot to a start that defers again. Half the window
that retired the slot keeps a lost lane coming back within minutes of the tenant leaving."""

MODEL_INCIDENT_WINDOW_SECONDS: float = 600.0
"""Sliding window over which a single model's incidents are counted for quarantine.

Wider than the slot crash-loop window because a poison model surfaces once per job dispatch, not once per
fast respawn."""


class ModelIncidentKind(enum.StrEnum):
    """How a model implicated itself in the loss of an inference process.

    Each kind is counted separately against its own threshold, because the evidence they carry differs in
    strength, but they share one history and one quarantine set: a model is poison whichever way it kills
    the slots it is dispatched to.
    """

    LOAD_FAILURE = "load_failure"
    """The model could not be loaded: reported by the child, or a native crash while it was being preloaded."""

    SAMPLER_HANG = "sampler_hang"
    """Sampling on the model stopped advancing and the stuck-step watchdog had to kill the slot."""


class ModelIncident(NamedTuple):
    """One recorded incident against a model: what happened, when, and on which job."""

    kind: ModelIncidentKind
    """Which kind of incident this is; each kind counts against its own threshold."""

    at: float
    """When it was recorded, for ageing entries out of ``MODEL_INCIDENT_WINDOW_SECONDS``."""

    job_id: str | None
    """The job in flight at the time, where the recording site knows it."""


class InferenceLaneOutcome(NamedTuple):
    """How one inference job ended on the process that ran it, as the lane-fault streak reads it."""

    process_id: int
    """The slot that ran the job."""

    launch_identifier: int
    """The launch of that slot, so a streak never carries over to its replacement."""

    model: str | None
    """The job's model."""

    faulted: bool
    """Whether the job failed. A success clears the streak."""

    cuda_context_fault: bool
    """Whether the failure was a CUDA runtime error, which replaces the process at once."""

    resource_failure: bool
    """Whether the failure was classified as a resource/OOM fault, for the replacement's log line."""


@dataclass
class _InferenceLaneFaultStreak:
    """Consecutive faulted jobs on one launch of an inference slot since its last success."""

    launch_identifier: int
    faults: int = 0
    resource_faults: int = 0
    models: set[str] = field(default_factory=set)


def count_model_incidents(incidents: Iterable[ModelIncident], kind: ModelIncidentKind) -> int:
    """Count the incidents of ``kind`` that the quarantine threshold for that kind is judged against.

    Sampler hangs are counted per *distinct job*. The evidence a hang carries is that the model cannot
    finish a generation, and one generation reaching the watchdog more than once (it is requeued after the
    slot is replaced, and can hang again on the next slot) is a single piece of evidence however many
    slots it costs. Counting the kills instead would let one unlucky job quarantine a model that runs
    everything else fine. An unrecorded job id says nothing about which job it was, so each stands on its
    own rather than collapsing with other unknowns. Load failures happen before any job-specific work and
    are counted per occurrence.
    """
    if kind is not ModelIncidentKind.SAMPLER_HANG:
        return sum(1 for incident in incidents if incident.kind is kind)

    counted = 0
    seen_job_ids: set[str] = set()
    for incident in incidents:
        if incident.kind is not kind:
            continue
        if incident.job_id is None:
            counted += 1
        elif incident.job_id not in seen_job_ids:
            seen_job_ids.add(incident.job_id)
            counted += 1
    return counted


MODEL_LOAD_FAILURE_QUARANTINE_THRESHOLD: int = 3
"""Load failures of one model within ``MODEL_INCIDENT_WINDOW_SECONDS`` before it is quarantined.

A model that faults the backend every time it is loaded (an unsupported/corrupt checkpoint) is poison: the
slot crash-loop breaker keys on the *slot*, not the model, so re-dispatching the model round-robin across
fresh slots burns the whole pool down without any single slot tripping its breaker. Past this count the
model itself is taken out of rotation (its queued jobs faulted for reissue, further preloads skipped, and
the model dropped from the pop offer) so one bad model can no longer cascade into a pool-wide storm."""

MODEL_SAMPLER_HANG_QUARANTINE_THRESHOLD: int = 2
"""Sampler hangs of one model within ``MODEL_INCIDENT_WINDOW_SECONDS`` before it is quarantined.

Lower than the load-failure threshold because each hang is far more expensive: the model reaches the
sampler, occupies a slot for the whole stuck-step timeout, takes a kill, and double-faults the job it held,
so a second occurrence within the window is already enough evidence that the checkpoint cannot finish a
generation here. Two also stays above the noise floor of a one-off hang caused by something other than the
model (a driver hiccup, a paging stall)."""

MODEL_INCIDENT_QUARANTINE_THRESHOLDS: dict[ModelIncidentKind, int] = {
    ModelIncidentKind.LOAD_FAILURE: MODEL_LOAD_FAILURE_QUARANTINE_THRESHOLD,
    ModelIncidentKind.SAMPLER_HANG: MODEL_SAMPLER_HANG_QUARANTINE_THRESHOLD,
}
"""How many incidents of each kind, within the window, quarantine the model."""

SLOWDOWN_NOTICE_RATIO: float = 2.0
"""Sampling time past this multiple of the job's expected time logs a soft notice (rung 1 of the ladder)."""

SLOWDOWN_WARN_RATIO: float = 4.0
"""Sampling time past this multiple warns, audits, and counts toward the recovery-supervisor severity.

The hard kill remains the ``inference_step_timeout`` in :meth:`replace_hung_processes`; these softer,
evidence-based rungs sit below it so a measurable slowdown is logged before the slot is replaced."""

SLOWDOWN_WARN_LEVEL: int = 2
"""The ``current_job_slowdown_level`` value the WARN rung sets (``SLOWDOWN_WARN_RATIO`` reached).

The paged-slowdown watchdog only acts at this rung, never at the softer NOTICE rung (level 1)."""

WDDM_PAGING_VICTIM_MAX_AGE_SECONDS: float = 5.0
"""How recently the parent must have attributed WDDM paging to a slot for the paged-slowdown watchdog to
act on it.

The paging verdict and the hung-process watchdog run in the same control-loop tick (a handful of ~0.2s
loop-interval sleeps apart), and the verdict itself only fires after two consecutive elevated telemetry
samples, so a few seconds comfortably spans the freshest verdict plus normal sampling jitter. Kept short
so that a paging episode which has genuinely cleared (or telemetry that has stopped arriving) ages out
before it can drive a kill: the corroboration must be current, not a stale memory of past pressure."""

SATURATION_KILL_MIN_SECONDS: float = 10.0
"""How long a card must have been continuously SATURATED, with the reclaim ladder exhausted, before a
crawling sampler on it is replaced as the last reclaim rung.

The kill is the terminal rung of the reclaim ladder, not a first response: it fires only once the governor
has called the card SATURATED for this long without interruption AND the verified ladder has run every
softer rung (idle-model unload, cache release, lane pause, safety off-GPU) without relieving the card. Ten
seconds spans several governor samples plus the ladder's own per-rung verification windows, so a card that
any softer rung could still rescue is never killed; only a card genuinely wedged over the cliff reaches it."""

STEP_TIMEOUT_WORK_FACTOR: float = 2.0
"""Per-step hang grace scales with this multiple of a job's expected sampling time when no other widening
applies. A heavier job (more steps, larger pixels, hires) has longer legitimate heartbeat-silent stretches
than a light one, so the budget tracks its expected work, floored at ``inference_step_timeout`` and capped
at ``contended_step_timeout`` so a light job stays tight and a genuine wedge is still reaped."""


def _job_is_feature_heavy(process_info: HordeProcessInfo) -> bool:
    """Whether the slot's current job carries features that lengthen its heartbeat-silent work.

    ControlNet (an aux model plus a heavier graph), hires-fix (a whole second sampling pass), batching,
    and a large output resolution each raise a job's per-step wall time and add non-sampling phases (the
    hires pass and VAE decode emit no ``INFERENCE_STEP`` beat). The perf-model signature already buckets
    every one of these, so we read them from it rather than re-deriving from the payload. Returns False
    when the job cannot be characterised (no baseline / malformed payload).
    """
    job = process_info.current_inference_job()
    if job is None:
        return False
    signature = signature_from_job(job, process_info.loaded_horde_model_baseline)
    if signature is None:
        return False
    return (
        signature.has_controlnet
        or signature.has_hires_fix
        or signature.batch_bucket != BatchBucket.SINGLE
        or signature.resolution_bucket in (ResolutionBucket.LARGE, ResolutionBucket.HUGE)
    )


def is_sampling_at_final_step(process_info: HordeProcessInfo) -> bool:
    """Whether the slot's last reported sampling position is the last step of its schedule."""
    total_steps = process_info.last_total_steps
    current_step = process_info.last_current_step
    return total_steps is not None and total_steps > 0 and current_step is not None and current_step >= total_steps


def is_reported_mid_sample(process_info: HordeProcessInfo) -> bool:
    """Whether the slot's last beat was a sampling step short of the last step of a known schedule.

    The lane keeps ``INFERENCE_STARTING`` from its first step until its job ends, through the decode. A step
    beat with a position inside the schedule is the evidence that the denoise loop is still running. Once the
    first sampling pass ends the child sends pipeline beats, including for the steps of a later pass.
    """
    current_step = process_info.last_current_step
    total_steps = process_info.last_total_steps
    return (
        process_info.last_heartbeat_type == HordeHeartbeatType.INFERENCE_STEP
        and current_step is not None
        and current_step > 0
        and total_steps is not None
        and total_steps > 0
        and not is_sampling_at_final_step(process_info)
    )


def effective_stuck_step_repeat_limit(configured_limit: int, process_info: HordeProcessInfo) -> int:
    """Return how many non-advancing reports this slot may make before the stuck-step watchdog reaps it.

    Repeats below the final step have no legitimate explanation and keep the configured limit. Repeats
    *at* the final step do: an error-controlled ("adaptive") solver decides its own iteration count and
    routinely runs past the nominal schedule, and the backend clamps the reported position at the total,
    so every overtime iteration arrives as another report of the last step at full per-iteration cadence.
    Those reports are real GPU work, which is why the ceiling there is raised to twice the nominal step
    count: an overshoot of roughly the schedule's own length is within what such a solver asks for, and
    anything beyond it is no longer explainable that way. A genuinely wedged generation emits no work at
    all, and the silence-based ``inference_step_timeout`` remains the proof for that case.
    """
    total_steps = process_info.last_total_steps
    if total_steps is None or not is_sampling_at_final_step(process_info):
        return configured_limit
    return max(configured_limit, 2 * total_steps)


SAMPLER_OVERTIME_FAULT_REASON = (
    "stuck-step watchdog: non-advancing final-step reports exceeded 2x the step schedule; "
    "adaptive-sampler runaway suspected; faulted without retry"
)
"""Why a job reaped past the final-step overtime ceiling is faulted terminally.

Rides the faulted submit's ``gen_metadata`` (see
:meth:`~horde_worker_regen.process_management.jobs.job_tracker.JobTracker._record_fault_diagnostics`)
so the horde is told what the worker concluded about the payload, and is worded to stay inside the
255-character ``ref`` budget once the diagnostic's attempt-count prefix is applied.
"""


def _status_queue_writer_lock(status_queue: object) -> Lock_MultiProcessing | None:
    """Return the cross-process lock a status-queue writer holds while it writes one frame, or None.

    CPython's ``multiprocessing.Queue`` guards every frame a feeder thread writes with one lock shared by all
    writers on POSIX, and uses none on Windows, where each write is its own pipe message. A queue double has
    none either. A writer that dies holding the lock leaves it held, and every other writer then blocks
    before its next frame.
    """
    if not isinstance(status_queue, multiprocessing.queues.Queue):
        return None
    return status_queue._wlock  # pyrefly: ignore[missing-attribute] - the stdlib keeps the writer lock private


def safety_residency_is_fixed(card_runtimes: Mapping[int, CardRuntime], safety_card_index: int | None) -> bool:
    """Return whether safety's place on its card is fixed, so memory pressure does not move it off the card.

    True only on a worker driving more than one card while safety is on a card whose effective config permits it.
    The lifecycle manager and the dispatch-world simulator both read this rule.

    Args:
        card_runtimes: The driven cards keyed by stable device index.
        safety_card_index: The card the on-GPU safety process occupies, or None while it is off the GPU.
    """
    if len(card_runtimes) <= 1:
        return False
    return safety_card_index is not None and safety_card_index in safety_permitted_card_indices(card_runtimes)


class ProcessLifecycleManager:
    """Owns process start/stop/replace logic and related state."""

    _process_map: ProcessMap
    _horde_model_map: HordeModelMap
    _component_residency_map: ComponentResidencyMap | None
    _job_tracker: JobTracker
    _process_message_queue: ProcessQueue
    _child_facing_queues: list[ProcessQueue]
    _card_runtimes: dict[int, CardRuntime]
    _disk_lock: Lock_MultiProcessing
    _download_bandwidth_semaphore: Semaphore
    _gpu_sampling_lease_enabled: bool
    _gpu_sampling_lease_two_phase: bool
    _runtime_config: RuntimeConfig
    _max_inference_processes: int
    _max_safety_processes: int
    _child_cpu_thread_cap: int | None
    _amd_gpu: bool
    _directml: int | None
    _abort_callback: Callable[[], None]
    _state: WorkerState
    _entry_points: ProcessEntryPoints
    _download_process_info: HordeProcessInfo | None
    _owned_registry: OwnedProcessRegistry | None
    _action_ledger: ActionLedger

    num_processes_launched: int
    _num_process_recoveries: int
    _last_process_recovery_time: float | None
    _last_process_recovery_lane: HordeProcessType | None
    _num_lane_start_failures: int
    _service_lane_start_gates: dict[HordeProcessType, ServiceLaneStartGate]
    _safety_processes_should_be_replaced: bool
    _safety_processes_ending: bool
    _safety_end_deferred_work: frozenset[str]
    _post_process_processes_should_be_replaced: bool
    _post_process_processes_ending: bool
    _recently_recovered: bool
    _launches_running_at_recovery: set[int]
    """Launch identifiers of the inference processes that were already running at the last heuristic recovery."""
    _hung_processes_detected: bool
    _hung_processes_detected_time: float
    _slot_recovery_history: dict[int, list[float]]
    _slot_consecutive_start_failures: dict[int, int]
    _inference_lane_fault_streaks: dict[int, _InferenceLaneFaultStreak]
    _inference_lanes_due_replacement: dict[int, tuple[int, str]]
    """Slots flagged by the lane-fault streak, as process id to (launch identifier, replacement reason)."""
    _quarantined_inference_slots: set[int]
    _num_slots_quarantined: int
    _retired_inference_slots_by_device: dict[int, int]
    _retired_slot_room_since_by_device: dict[int, float]
    _max_inference_processes_listener: Callable[[int], None] | None
    _safety_recovery_history: list[float]
    _safety_start_gate: ServiceLaneStartGate
    _safety_intentional_window_rebuilds: int
    _safety_start_initiated_at: float | None
    _safety_readiness_latency_seconds: float | None
    _last_safety_child_ever_reported: bool | None
    _safety_child_failure_in_streak: bool
    _model_incident_history: dict[str, list[ModelIncident]]
    _quarantined_models: set[str]
    _recent_load_failure_by_process: dict[int, tuple[str, float]]
    _on_model_quarantined: Callable[[str], None] | None
    _blank_model_identity_warned: bool
    _models_that_crashed_a_child_natively: set[str]

    def __init__(
        self,
        *,
        ctx: BaseContext,
        process_map: ProcessMap,
        horde_model_map: HordeModelMap,
        component_residency_map: ComponentResidencyMap | None = None,
        job_tracker: JobTracker,
        process_message_queue: ProcessQueue,
        child_facing_queues: list[ProcessQueue] | None = None,
        card_runtimes: dict[int, CardRuntime],
        disk_lock: Lock_MultiProcessing,
        download_bandwidth_semaphore: Semaphore,
        gpu_sampling_lease_enabled: bool = False,
        gpu_sampling_lease_two_phase: bool = False,
        runtime_config: RuntimeConfig,
        max_safety_processes: int,
        amd_gpu: bool,
        directml: int | None,
        abort_callback: Callable[[], None],
        state: WorkerState,
        entry_points: ProcessEntryPoints | None = None,
        owned_registry: OwnedProcessRegistry | None = None,
        action_ledger: ActionLedger | None = None,
        wddm_paging_victims_provider: Callable[[float], dict[int, float]] | None = None,
        device_saturation_duration_provider: Callable[[int], float] | None = None,
        saturation_unresolved_provider: Callable[[int], bool] | None = None,
        device_reading_provider: Callable[[int], DeviceMemoryReading | None] | None = None,
        device_governor_state_provider: Callable[[int], GovernorState] | None = None,
        gpu_start_context_mb_provider: Callable[[], float] | None = None,
        clearance_proxy_registrar: Callable[[int, int, ClearanceLeaseProxy], None] | None = None,
        clearance_child_replaced_notifier: Callable[[int, int], None] | None = None,
        clearance_held_seconds_provider: Callable[[int], float] | None = None,
    ) -> None:
        """Initialize with shared references and callbacks from the parent manager."""
        # All child processes are created from this context (ctx.Process/ctx.Pipe), not the bare
        # multiprocessing.* helpers. Those resolve against the process-global default start method,
        # which on POSIX is 'fork'; a forked child of a parent that has initialized CUDA dies with
        # "Cannot re-initialize CUDA in forked subprocess". Pinning the spawn context here makes the
        # worker correct regardless of how it was launched, instead of depending on an earlier
        # set_start_method('spawn') side effect having run in this interpreter.
        self._ctx = ctx
        # typeshed declares Process only on the concrete context subclasses, not on BaseContext;
        # the spawn context we are handed has it at runtime. Bind it once as a typed factory so the
        # call sites stay statically checked (returning BaseProcess) without scattered ignores.
        self._new_process: Callable[..., BaseProcess] = ctx.Process  # pyrefly: ignore[missing-attribute]
        self._validate_spawn_start_method()
        self._process_map = process_map
        self._horde_model_map = horde_model_map
        self._component_residency_map = component_residency_map
        self._job_tracker = job_tracker
        self._process_message_queue = process_message_queue
        # Every parent-created child-facing queue to neutralize at teardown. Falls back to the single status
        # queue when a caller (e.g. a standalone test) does not thread the registry through, preserving the
        # historical single-queue behavior.
        self._child_facing_queues: list[ProcessQueue] = (
            child_facing_queues if child_facing_queues is not None else [process_message_queue]
        )
        self._card_runtimes = card_runtimes
        self._disk_lock = disk_lock
        self._download_bandwidth_semaphore = download_bandwidth_semaphore
        self._gpu_sampling_lease_enabled = gpu_sampling_lease_enabled
        self._gpu_sampling_lease_two_phase = gpu_sampling_lease_two_phase
        self._runtime_config = runtime_config
        # Total inference processes across all driven cards. Single-GPU = that one card's count, identical
        # to the old global value.
        self._max_inference_processes = sum(card.target_process_count for card in card_runtimes.values())
        self._max_safety_processes = max_safety_processes
        self._amd_gpu = amd_gpu
        self._directml = directml
        self._abort_callback = abort_callback
        self._state = state
        self._entry_points = entry_points if entry_points is not None else ProcessEntryPoints()
        self._child_cpu_thread_cap = self._compute_cpu_thread_cap()
        self._owned_registry = owned_registry
        # The ledger is always present (an in-memory ring by default) so diagnostics work under test;
        # the parent manager injects a file-backed one in a real run.
        self._action_ledger = action_ledger if action_ledger is not None else ActionLedger()
        # Environment-fatal crash causes already surfaced to the operator, so a crash loop repeats its
        # cause as one CRITICAL line rather than once per respawn.
        self._reported_environment_fatal_markers: set[str] = set()
        # Asks the status queue's reader to drain while an end path holds the control loop; registered by the
        # parent once its dispatcher exists. None (standalone tests) leaves end paths joining without a drain.
        self._channel_drain_requester: Callable[[], None] | None = None
        # Returns the fresh WDDM paging-victim map (os_pid -> shared MB) from the scheduler, or an empty
        # map when the parent has no current paging attribution. Injected lazily (the scheduler is built
        # after this manager), so a bare default here keeps the manager usable standalone in tests.
        self._wddm_paging_victims_provider: Callable[[float], dict[int, float]] = (
            wddm_paging_victims_provider if wddm_paging_victims_provider is not None else (lambda _max_age: {})
        )
        # How long a card has been continuously SATURATED (device-free below the hard floor), in seconds, and
        # whether the verified reclaim ladder has exhausted itself on that card without relieving it. These are
        # the two device-level gates the last-rung kill reads: they replace the old per-PID paging-victim gate,
        # which the measured LRU physics made structurally unsatisfiable (the demoted pid and the crawling pid
        # differ). Injected lazily by the parent (governor and ladder are built after this manager); bare
        # defaults keep the manager usable standalone in tests.
        self._device_saturation_duration_provider: Callable[[int], float] = (
            device_saturation_duration_provider
            if device_saturation_duration_provider is not None
            else (lambda _device_index: 0.0)
        )
        self._saturation_unresolved_provider: Callable[[int], bool] = (
            saturation_unresolved_provider
            if saturation_unresolved_provider is not None
            else (lambda _device_index: False)
        )
        self._device_reading_provider: Callable[[int], DeviceMemoryReading | None] = (
            device_reading_provider if device_reading_provider is not None else (lambda _device_index: None)
        )
        self._device_governor_state_provider: Callable[[int], GovernorState] = (
            device_governor_state_provider
            if device_governor_state_provider is not None
            else (lambda _device_index: GovernorState.HEALTHY)
        )
        self._gpu_start_context_mb_provider: Callable[[], float] = (
            gpu_start_context_mb_provider if gpu_start_context_mb_provider is not None else (lambda: 0.0)
        )
        # Each card's standing foreign floor (the learned floor, or the managed text backend's footprint when
        # larger) and the headroom-aware safety card choice. Both belong to the scheduler, which is built after
        # this manager and registers them; the defaults (no floor, no chooser) keep every deferred start
        # drainable and a rebuild on the recorded pin in standalone tests.
        self._standing_floor_mb_provider: Callable[[int], float | None] = lambda _device_index: None
        # The reservation ledger every admission prices against belongs to the scheduler, which registers the
        # booking of an admitted GPU start's context and the card's outstanding reservations. The defaults (no
        # booking, nothing outstanding) judge a start on the free reading alone in standalone tests.
        self._gpu_start_booking: Callable[[int, float], None] = lambda _process_id, _context_mb: None
        self._outstanding_reservations_mb_provider: Callable[[int], float] = lambda _device_index: 0.0
        self._safety_card_chooser: Callable[[], int | None] | None = None
        self._safety_rebuild_places_afresh = False
        # Register a freshly spawned inference child's clearance proxy with its card's controller, and notify
        # the controller when a child is replaced so it discards that child's grant state. Bound lazily through
        # the parent because the controllers are built after this manager; the no-op defaults keep the manager
        # usable standalone in tests and on cards without the clearance lease.
        self._clearance_proxy_registrar: Callable[[int, int, ClearanceLeaseProxy], None] = (
            clearance_proxy_registrar
            if clearance_proxy_registrar is not None
            else (lambda _device_index, _process_id, _proxy: None)
        )
        self._clearance_child_replaced_notifier: Callable[[int, int], None] = (
            clearance_child_replaced_notifier
            if clearance_child_replaced_notifier is not None
            else (lambda _device_index, _process_id: None)
        )
        # How long the clearance gate has withheld a process's current staged job (seconds). The liveness
        # watchdog widens the pre-first-step grace by it, since a child the parent itself is holding silent
        # is waiting, not hung. The zero default keeps the static one-lease-window widening for standalone
        # use, where no scheduler is wired in to report holds.
        self._clearance_held_seconds: Callable[[int], float] = (
            clearance_held_seconds_provider if clearance_held_seconds_provider is not None else (lambda _pid: 0.0)
        )

        self.num_processes_launched = 0
        self._num_process_recoveries = 0
        self._last_process_recovery_time = None
        self._last_process_recovery_lane = None
        # Service-lane children that died before reporting ready, counted apart from recoveries because the
        # recovery count feeds the runaway-recovery ceiling (see :meth:`_record_lane_start_failure`).
        self._num_lane_start_failures = 0
        self._service_lane_start_gates = {
            process_type: ServiceLaneStartGate()
            for process_type in (
                HordeProcessType.UTILITIES,
                HordeProcessType.POST_PROCESS,
                HordeProcessType.COMPONENT,
                HordeProcessType.VAE_LANE,
            )
        }
        self._num_slowdown_events = 0
        # Count of inference slots replaced as the reclaim ladder's last rung (a crawling sampler on a card
        # that has been SATURATED past the kill horizon with every softer reclaim rung exhausted). Surfaced on
        # the run-metrics snapshot as ``paging_victim_replacements`` (the counter's name is retained; it now
        # counts last-rung replacements rather than per-PID paging-victim matches).
        self._paging_victim_replacements = 0
        self._safety_processes_should_be_replaced = False
        self._safety_processes_ending = False
        self._safety_end_deferred_work = frozenset()
        # The alchemy flow's forms running on a process launch, each with its age since dispatch. A CLIP form runs
        # on the safety process, so a placement move waits for it. The alchemy coordinator is built after this
        # manager and registers it. Until then, forms are not reported.
        self._in_flight_form_ages_provider: Callable[[int, int], dict[str, float]] = lambda _pid, _launch: {}
        self._post_process_processes_should_be_replaced = False
        self._post_process_processes_ending = False
        self._post_process_results_known_lost: set[GenerationID] = set()
        self._component_processes_should_be_replaced = False
        self._component_processes_ending = False
        self._vae_lane_processes_should_be_replaced = False
        self._vae_lane_processes_ending = False
        # The image-utilities lane (an out-of-venv capability-service subprocess bridged by a parent-side
        # adapter) reuses the post-processing lane's simple end -> delete -> start replacement machine.
        self._utilities_processes_should_be_replaced = False
        self._utilities_processes_ending = False
        # Marks the *next* image-utilities-lane rebuild as a deliberate cycle (an operator recycle), so its
        # completion is not counted as a crash recovery (mirrors ``_post_process_replacement_intentional``).
        self._utilities_replacement_intentional = False
        self._utilities_unintended_replacements = 0
        # Runtime override forcing the safety process off-GPU (cpu_only) even when safety_on_gpu is configured.
        # Whole-card residency, verified reclaim, and runtime fit policy request this through one scheduler
        # reconciler so the safety process's CUDA context is freed without overlapping replacement cycles.
        self._safety_gpu_paused = False
        self._safety_gpu_pause_owner: PauseOwner | None = None
        self._safety_gpu_pause_count = 0
        self._safety_gpu_restore_count = 0
        # The driven card the safety process should be pinned to when it (re)spawns on-GPU, chosen by the
        # scheduler's headroom-aware placement identity and pushed here each control cycle. None (the default
        # and the only value on a single-GPU host) means "the lowest-index driven card", byte-identical to the
        # historical fixed pin. The re-promotion path respawns through the same bring-up, so honouring this at
        # spawn is all that is needed for both first bring-up and every restore to land on the chosen card.
        self._desired_safety_card: int | None = None
        # The device the currently-running on-GPU safety process is pinned to, recorded at its last spawn.
        # None whenever safety came up cpu_only. Read as the truthful "which card is safety on" signal so a
        # whole-card residency on a different card never needlessly evicts safety from a card it does not share.
        self._safety_pinned_card: int | None = None
        # Marks the *next* safety-pool rebuild as an intentional placement pause/restore cycle, so its
        # completion is not counted as a crash recovery and does not feed the safety crash-loop breaker.
        # Without this, repeated whole-card jobs cycling safety off/on read as a safety crash loop and trip
        # save-our-ship. Mirrors the intentional_reclaim path for inference RAM reclaim.
        self._safety_replacement_intentional = False
        self._safety_replacement_intentional_until_ready = False
        # Runtime override forcing the dedicated post-processing lane off the GPU (stopped, not merely
        # model-unloaded) while a whole-card (single-residency) model claims the device. Unlike the safety
        # process, which cycles cpu_only, the post-processing lane has no useful CPU fallback (upscalers on
        # CPU are impractically slow), so the whole lane is stopped: its CUDA context AND any warm upscaler
        # models are freed for the heavy model. On a tight card (Flux ~11.5GB weights + ~3GB activation on a
        # 16GB card) the lane's ~1.4GB bare context alone tips the head into host-RAM weight streaming, so it
        # must vacate the card exactly as safety does. The lane is restarted after the residency restores;
        # in-flight post-processing work is recorded known-lost so the recovery coordinator requeues it
        # (bounded), then reports a no-image fault if the lane cannot return a result.
        self._post_process_gpu_paused = False
        # The card each auxiliary lane was actually placed on, recorded at its spawn and held for the life of
        # the worker. Placement is a first-placement decision, not a per-start one: a pause is a temporary
        # eviction, so re-deriving the card at the restore reads a card map that the pause itself distorted
        # (safety held off-GPU during a reclaim makes its card look like the emptiest one) and lands the lane
        # on top of the very tenants it was placed away from. The pin is only given up when the card leaves
        # the driven set, so a hot-reload that drops a card still re-places the lane.
        self._post_process_pinned_card: int | None = None
        self._utilities_pinned_card: int | None = None
        # The last disclosed (safety card, lane names) co-tenancy, so the notice is edge-triggered: it fires
        # once when an auxiliary lane's pinned card becomes the on-GPU safety card and stays quiet until that
        # changes. None means nothing is currently shared.
        self._auxiliary_lane_safety_sharing_notice: tuple[int, tuple[str, ...]] | None = None
        # Which initiator (whole-card residency or the reclaim ladder) holds the current pause, so only its
        # restore path clears it; None while the lane is not paused. See :class:`PauseOwner`.
        self._post_process_pause_owner: PauseOwner | None = None
        # The monotonic instant the current post-processing pause was taken; meaningful only while paused.
        self._post_process_gpu_paused_at: float | None = None
        self._post_process_gpu_pause_count = 0
        # The image-utilities lane's off-GPU pause, on the same owner contract as the post-processing lane:
        # the reclaim ladder stops it for a starved head whose deficit nothing cheaper closes, and only the
        # owner's restore path brings it back. The lane is an external service, so a pause ends its
        # subprocess through the ordinary replacement state machine and the restore starts it again.
        self._utilities_gpu_paused = False
        self._utilities_pause_owner: PauseOwner | None = None
        # The monotonic instant the current image-utilities pause was taken; meaningful only while paused.
        self._utilities_gpu_paused_at: float | None = None
        self._utilities_gpu_pause_count = 0
        self._utilities_gpu_restore_count = 0
        # The alchemy flow's part of the lane's demand. The alchemy coordinator is built after this manager and
        # registers it. Until then, alchemy forms are not counted.
        self._utilities_alchemy_form_demand_provider: Callable[[], AlchemyFormDemand] = AlchemyFormDemand
        # Set when the demand driver requests a lane start, cleared once a lane is in the map or the demand
        # lapses, so a start that fails outright is tried once per demand episode and not on every tick.
        self._utilities_demand_start_attempted = False
        # Set when a restore leaves the lane down for want of demand, cleared when a lane starts, so the line
        # saying so is written once per stretch the lane stays down.
        self._utilities_left_down_logged = False
        self._post_process_gpu_restore_count = 0
        # Marks the *next* post-processing-lane rebuild as an intentional whole-card pause/restore cycle, so
        # its completion is not counted as a crash recovery (mirrors ``_safety_replacement_intentional``).
        self._post_process_replacement_intentional = False
        # The dedicated VAE lane (the disaggregated pipeline's VAE-encode/decode stage) mirrors the
        # post-processing lane's whole-card off-GPU handling: its permanent CUDA context is real device-wide
        # VRAM only reclaimed by the process exiting, so a whole-card model stops the lane outright rather
        # than merely unloading its models. In-flight VAE stages are re-dispatched from held state by the
        # disaggregation orchestrator (it owns per-stage recovery), so no parent-side known-lost set is kept.
        self._vae_lane_gpu_paused = False
        self._vae_lane_pause_owner: PauseOwner | None = None
        self._vae_lane_gpu_pause_count = 0
        self._vae_lane_gpu_restore_count = 0
        # Marks the *next* VAE-lane rebuild as an intentional whole-card pause/restore cycle (mirrors
        # ``_post_process_replacement_intentional``), so its completion is not counted as a crash recovery.
        self._vae_lane_replacement_intentional = False
        # The dedicated component lane (the disaggregated pipeline's text-encode service) mirrors the VAE
        # lane's whole-card off-GPU handling: its permanent CUDA context and resident text encoders are
        # real device-wide VRAM only reclaimed by the process exiting, so a whole-card model stops the lane
        # outright rather than leaving its context resident. The lane serves no jobs, so no in-flight work is
        # accounted; disaggregation consumers that lose the producer fall back to loading their own copies,
        # and dispatch demotes to monolithic while the lane is down (its liveness gates disagg eligibility).
        self._component_gpu_paused = False
        self._component_pause_owner: PauseOwner | None = None
        self._component_gpu_pause_count = 0
        self._component_gpu_restore_count = 0
        # Marks the *next* component-lane rebuild as an intentional whole-card pause/restore cycle (mirrors
        # ``_vae_lane_replacement_intentional``), so its completion is not counted as a crash recovery.
        self._component_lane_replacement_intentional = False
        self._recently_recovered = False
        self._launches_running_at_recovery: set[int] = set()
        self._hung_processes_detected = False
        self._hung_processes_detected_time = 0.0
        self._any_replaced = False
        self._on_process_recovery: Callable[[HordeProcessInfo, str], None] | None = None
        # Where a recovered process lands on the worker event ring; None (standalone tests) records nothing.
        self._event_sink: WorkerEventSink | None = None
        self._download_process_info = None
        self._slot_recovery_history = {}
        self._slot_consecutive_start_failures = {}
        self._quarantined_inference_slots = set()
        self._num_slots_quarantined = 0
        # Inference slots whose deferred start stalled on a card that never drained, taken out of the plan per
        # card (:meth:`_retire_stalled_inference_start`), and when each such card last began holding room for a
        # start (:meth:`restore_retired_inference_slots`).
        self._retired_inference_slots_by_device = {}
        self._retired_slot_room_since_by_device = {}
        # Told the new worker-wide ceiling whenever the per-card targets change at runtime.
        self._max_inference_processes_listener = None
        self._safety_recovery_history = []
        # The safety pool's start gate counts rebuilds since one last reached readiness and holds the next
        # start back by the respawn backoff. The window count is how many rebuilds an open intentional window
        # has absorbed so far.
        self._safety_start_gate = ServiceLaneStartGate()
        self._safety_intentional_window_rebuilds = 0
        # When the most recent safety start was launched (cleared once a pool reaches readiness), and the
        # running average of how long a start takes to reach readiness. Placement policy reads the latter to
        # price what one off-GPU/on-GPU flip costs in safety unavailability.
        self._safety_start_initiated_at = None
        self._safety_readiness_latency_seconds = None
        # Whether the safety child reaped most recently had ever reported to the parent; None before any
        # safety child has been reaped. Carried for the futility diagnostic, since the process info is gone
        # from the map by the time the rebuild completes.
        self._last_safety_child_ever_reported = None
        # Whether any safety child has failed on its own account (died, or was reaped for outstaying a state)
        # since the pool last reached readiness. Rebuilds the parent asked for (a whole-card pause/restore, a
        # supervised rebuild) end their child deliberately and leave this clear, which is what separates
        # placement churn from a pool that cannot keep a child alive.
        self._safety_child_failure_in_streak = False
        self._model_incident_history = {}
        self._quarantined_models = set()
        self._recent_load_failure_by_process = {}
        self._inference_lane_fault_streaks = {}
        self._inference_lanes_due_replacement = {}
        self._on_model_quarantined = None
        self._blank_model_identity_warned = False
        self._models_that_crashed_a_child_natively = set()
        self._pending_gpu_starts: dict[tuple[HordeProcessType, int], _PendingGpuStart] = {}
        self._pending_gpu_start_last_free_mb_by_device: dict[int, float] = {}
        self._pending_gpu_start_last_progress_at_by_device: dict[int, float] = {}

        self._print_config()

    def _print_config(self) -> None:
        """Emit a structured snapshot of the current configuration, so a future hang explains itself."""
        logger.info(
            f"ProcessLifecycleManager config: max_inference_processes={self._max_inference_processes}, "
            f"max_safety_processes={self._max_safety_processes}, "
            f"gpu_sampling_lease_enabled={self._gpu_sampling_lease_enabled}, "
            f"gpu_sampling_lease_two_phase={self._gpu_sampling_lease_two_phase}, "
            f"amd_gpu={self._amd_gpu}, directml={self._directml}, "
            f"runtime_config={self._runtime_config}"
        )

    def _validate_spawn_start_method(self) -> None:
        """Fail loudly if children would be created with a CUDA-unsafe start method.

        Inference/safety children import torch and ComfyUI, which initialize CUDA at import time. On
        POSIX the default start method is ``fork``; a forked child of a CUDA-initialized parent dies
        with "Cannot re-initialize CUDA in forked subprocess". The context is pinned to spawn at
        construction, so a non-spawn method here means a misconfigured launcher handed us the wrong
        context: surface it instead of crash-looping every child.
        """
        if sys.platform == "win32":
            return

        method = None

        try:
            method = self._ctx.get_start_method()
        except Exception:
            # A test double (Mock context) has no real start method; nothing to validate.
            return

        if not isinstance(method, str) or method == "spawn":
            return

        message = (
            f"Child processes would be created with the '{method}' start method, but CUDA requires "
            "'spawn'. Forked children of a CUDA-initialized parent raise 'Cannot re-initialize CUDA "
            "in forked subprocess'. Launch via the standard entry points so the spawn context is set."
        )
        logger.critical(message)
        if not os.environ.get("AI_HORDE_TESTING"):
            raise RuntimeError(message)

    def set_process_recovery_observer(self, observer: Callable[[HordeProcessInfo, str], None]) -> None:
        """Register a callback invoked with the process info and a reason on each recovery.

        Used by the run-metrics aggregator to record crash/hang events.
        """
        self._on_process_recovery = observer

    def set_event_sink(self, sink: WorkerEventSink) -> None:
        """Register the sink a recovered process is recorded on (the worker event ring)."""
        self._event_sink = sink

    def set_channel_drain_requester(self, requester: Callable[[], None]) -> None:
        """Register the callable that asks the status queue's reader to drain without waiting.

        The live end paths call it while they wait on a child, since the control loop that would otherwise
        drain the queue is held by the wait (see :meth:`_join_while_draining`).
        """
        self._channel_drain_requester = requester

    def _count_process_recovery(
        self,
        *,
        lane: HordeProcessType,
        reason: str | None,
        process_id: int | None = None,
        device_index: int | None = None,
    ) -> None:
        """Count one recovered process, note when and where, and record it on the event ring.

        The single place the recovery count rises, so a surface reading the ring and one reading the count
        cannot disagree about how much a session has recovered. A service lane rebuilt as a whole has
        neither a slot id nor a reason of its own, and passes None for both rather than a manufactured one.

        The count alone is monotonic for the session, so a reader cannot tell a lane cycling now from one
        replaced once at startup; the instant and the lane recorded here are what let it tell them apart.

        Args:
            lane: Which kind of process was replaced.
            reason: Why the process was replaced, or None where the site has no reason to give.
            process_id: The worker's own id for the replaced slot, or None for a whole-lane rebuild.
            device_index: The card the slot was pinned to, where the site knows it.
        """
        self._num_process_recoveries += 1
        self._last_process_recovery_time = time.time()
        self._last_process_recovery_lane = lane
        if self._event_sink is None:
            return
        self._event_sink(
            WorkerEventKind.PROCESS_RECOVERED,
            process_id=process_id,
            device_index=device_index,
            detail=reason,
        )

    def _record_lane_start_failure(self, process_info: HordeProcessInfo, exit_code: int | None) -> None:
        """Count a service-lane child that died before reporting ready, and hold its lane's next start back.

        Counted apart from :meth:`_count_process_recovery`, whose count feeds the runaway-recovery ceiling. The
        worker runs without these lanes. Counted as recoveries, the futile starts of one lane with a broken
        environment would exit the whole worker.

        Args:
            process_info: The dead child, still in the map.
            exit_code: The child's exit code, or None when the handle does not report one.
        """
        lane_name = _service_lane_name(process_info.process_type)
        gate = self._service_lane_start_gates[process_info.process_type]
        gate.record_start_failure(time.time())
        self._num_lane_start_failures += 1
        if self._event_sink is not None:
            self._event_sink(
                WorkerEventKind.LANE_START_FAILED,
                process_id=process_info.process_id,
                device_index=process_info.device_index,
                count=gate.consecutive_start_failures,
                detail=lane_name,
            )
        delay = gate.backoff_seconds()
        if delay <= 0:
            return
        logger.warning(
            f"{lane_name[0].upper()}{lane_name[1:]} failed to start {gate.consecutive_start_failures} times in a "
            f"row (exit code {exit_code}, see {self._lane_log_name(process_info)}). Next start in {delay:.0f} s.",
        )

    def _lane_log_name(self, process_info: HordeProcessInfo) -> str:
        """Return the file name of a service-lane child's log, which records why the child died."""
        if process_info.process_type is HordeProcessType.UTILITIES:
            return os.path.basename(self._utilities_lane_log_path(process_info.process_id))
        return f"bridge_{process_info.process_id}.log"

    def _service_lane_start_held(self, lane: HordeProcessType) -> bool:
        """Return whether the lane's start gate holds its next start back after repeated start failures."""
        return not self._service_lane_start_gates[lane].start_allowed(time.time())

    def _count_service_lane_replacement(self, lane: HordeProcessType) -> None:
        """Count a completed crash replacement of a service lane as a recovery, unless a start failure caused it.

        A lane that has not reported ready since its last start failure was counted by
        :meth:`_record_lane_start_failure`, so its replacement stays out of the recovery count.
        """
        if self._service_lane_start_gates[lane].consecutive_start_failures > 0:
            return
        self._count_process_recovery(lane=lane, reason=None)

    def _observe_service_lane_readiness(self) -> None:
        """Clear the start gate of every service lane whose child has reported ready.

        A child's first state past startup proves the lane can initialise, so the start failures before it are
        over and a later crash is an ordinary recovery.
        """
        for process_info in self._process_map.values():
            gate = self._service_lane_start_gates.get(process_info.process_type)
            if gate is not None and _service_lane_reported_ready(process_info):
                gate.observe_ready()

    def _notify_process_recovery(self, process_info: HordeProcessInfo, reason: str) -> None:
        if self._on_process_recovery is None:
            return
        try:
            self._on_process_recovery(process_info, reason)
        except Exception as e:
            logger.warning(f"Process recovery observer failed: {type(e).__name__} {e}")

    @property
    def recently_recovered(self) -> bool:
        """Whether a process was recently recovered (read-only for manager)."""
        return self._recently_recovered

    @property
    def num_slots_quarantined(self) -> int:
        """How many inference slots the crash-loop circuit breaker has taken out of the pool."""
        return self._num_slots_quarantined

    @property
    def quarantined_inference_slots(self) -> frozenset[int]:
        """The process ids of inference slots currently quarantined (read-only)."""
        return frozenset(self._quarantined_inference_slots)

    @property
    def num_inference_slots_retired(self) -> int:
        """How many inference slots are retired now (a stalled deferred start whose card has not earned a restore)."""
        return sum(self._retired_inference_slots_by_device.values())

    @property
    def download_process_info(self) -> HordeProcessInfo | None:
        """The background download process, or None if one is not running."""
        return self._download_process_info

    @property
    def action_ledger(self) -> ActionLedger:
        """The self-audited record of lifecycle actions taken on child processes (read-only)."""
        return self._action_ledger

    @staticmethod
    def _pending_gpu_start_key(process_type: HordeProcessType, process_id: int | None) -> tuple[HordeProcessType, int]:
        """Return the stable pending-start key for a process type and optional slot id."""
        return process_type, process_id if process_id is not None else -1

    def has_pending_gpu_starts(self) -> bool:
        """Return whether any GPU-bearing child start is intentionally waiting for device headroom."""
        return bool(self._pending_gpu_starts)

    def has_pending_inference_starts(self) -> bool:
        """Return whether any inference slot is intentionally waiting for device headroom."""
        return any(pending.process_type is HordeProcessType.INFERENCE for pending in self._pending_gpu_starts.values())

    def has_pending_safety_starts(self) -> bool:
        """Return whether the safety process is intentionally waiting for device headroom."""
        return any(pending.process_type is HordeProcessType.SAFETY for pending in self._pending_gpu_starts.values())

    def pending_safety_start_device_indices(self) -> set[int]:
        """Return the cards on which a safety GPU start is intentionally waiting for device headroom.

        Lets the scheduler scope its safety-recovery admission hold to the card whose safety start is
        deferred, so a preload bound for an unrelated card on a multi-GPU host is not held.
        """
        return {
            pending.device_index
            for pending in self._pending_gpu_starts.values()
            if pending.process_type is HordeProcessType.SAFETY
        }

    def pending_gpu_starts_backing_off(self) -> bool:
        """Return whether deferred starts are still an active, bounded backoff rather than a hard wedge.

        A pending start stays protected while it is young, or while device-free readings show recent drain
        progress. Once all pending starts have outlived the no-progress window and no card has made progress,
        the higher-level recovery backstop may treat the pool normally again. A deferred safety start does not
        wait on that backstop: the same stall starts it on the CPU (:meth:`drain_pending_gpu_starts`), because
        the backstop's remedies rebuild the pool and re-defer the start against the same card. A deferred
        inference start is retired on the same stall while another inference lane exists, which removes its
        entry; the worker's last inference lane stays pending and is left to the backstop.
        """
        if not self._pending_gpu_starts:
            return False
        now = time.monotonic()
        if any(
            (now - pending.created_at) < PENDING_GPU_START_NO_PROGRESS_SECONDS
            for pending in self._pending_gpu_starts.values()
        ):
            return True
        return any(
            (now - progressed_at) < PENDING_GPU_START_NO_PROGRESS_SECONDS
            for progressed_at in self._pending_gpu_start_last_progress_at_by_device.values()
        )

    def _note_pending_gpu_start_sample(self, device_index: int, device_free_mb: float | None = None) -> None:
        """Track free-VRAM progress while starts are deferred on a device."""
        free_mb = self._device_free_mb(device_index) if device_free_mb is None else device_free_mb
        if free_mb is None:
            return
        previous = self._pending_gpu_start_last_free_mb_by_device.get(device_index)
        if previous is not None and free_mb >= previous + PENDING_GPU_START_PROGRESS_EPSILON_MB:
            self._pending_gpu_start_last_progress_at_by_device[device_index] = time.monotonic()
        self._pending_gpu_start_last_free_mb_by_device[device_index] = free_mb

    def _device_free_mb(self, device_index: int) -> float | None:
        """Return the card's free VRAM (MB) from its last memory reading, or None before the first.

        Start gating and lane placement compare the figure with a context-sized requirement, which every
        provenance of reading can answer, so the figure is taken as it stands.
        """
        reading = self._device_reading_provider(device_index)
        return None if reading is None else reading.free_mb

    def _gpu_start_device_total_mb(self, device_index: int) -> float | None:
        """Return the card's measured total VRAM (MB), else its planned total, else None."""
        reading = self._device_reading_provider(device_index)
        total_mb = None if reading is None else reading.total_mb
        if total_mb is None:
            card = self._card_runtimes.get(device_index)
            total_mb = card.total_vram_mb if card is not None else None
        return total_mb

    def _gpu_start_required_free_mb(self, device_index: int) -> float:
        """Return the free-VRAM floor needed before starting another CUDA-bearing child."""
        total_mb = self._gpu_start_device_total_mb(device_index)
        return soft_floor_mb(total_mb) + self._gpu_start_context_mb()

    def _gpu_start_context_mb(self) -> float:
        """Return the VRAM (MB) one child's CUDA context is expected to take, or 0 when no estimate is available."""
        try:
            return max(0.0, float(self._gpu_start_context_mb_provider()))
        except Exception as e:
            logger.debug(f"GPU-start context estimate unavailable: {type(e).__name__} {e}")
            return 0.0

    def _outstanding_reservations_mb(self, device_index: int) -> float:
        """Return the VRAM (MB) admitted on the card whose allocation its free reading does not yet show."""
        return max(0.0, self._outstanding_reservations_mb_provider(device_index))

    def _book_gpu_start(self, process_info: HordeProcessInfo) -> None:
        """Book a just-admitted GPU start's context as a reservation every admission on its card prices against.

        The context forms some time after the start, and a free reading taken in between still counts that room
        as free, so without the booking a second start, a preload or a dispatch is admitted onto the same room.
        """
        self._gpu_start_booking(process_info.process_id, self._gpu_start_context_mb())

    def _gpu_start_has_headroom(
        self,
        device_index: int,
        *,
        cpu_only: bool = False,
        extra_required_mb: float = 0.0,
    ) -> tuple[bool, str]:
        """Return whether a CUDA-capable child may start now, plus a human-readable reason if not.

        ``extra_required_mb`` adds a per-process expected-footprint charge on top of the generic
        soft-floor + context requirement, for a lane (such as the image-utilities lane) whose own device
        footprint should be reserved before it is admitted.

        The requirement is compared with the free reading net of the card's outstanding reservations, the figure
        the preload, dispatch and clearance admissions read. Those include the context of every start still
        forming one (:meth:`_book_gpu_start`), so several starts judged in one pass are not each admitted onto
        the room for one.
        """
        if cpu_only:
            return True, ""
        free_mb = self._device_free_mb(device_index)
        if free_mb is None:
            return True, ""
        own_required_mb = self._gpu_start_required_free_mb(device_index) + extra_required_mb
        reserved_mb = self._outstanding_reservations_mb(device_index)
        governor_state = self._device_governor_state_provider(device_index)
        if free_mb - reserved_mb >= own_required_mb and governor_state == GovernorState.HEALTHY:
            return True, ""
        self._note_pending_gpu_start_sample(device_index, free_mb)
        room_mb = self._achievable_room_mb(device_index)
        # Reservations are transient, so only the start's own requirement can make a shortfall structural.
        structural_note = (
            f" (a structural shortfall, the card can give back at most {room_mb:.0f}MB beside its standing tenants)"
            if room_mb is not None and own_required_mb > room_mb
            else ""
        )
        reserved_note = f", {reserved_mb:.0f}MB reserved" if reserved_mb > 0.0 else ""
        unreserved_note = " unreserved" if reserved_mb > 0.0 else ""
        return (
            False,
            f"device {device_index} is {governor_state.value} with {free_mb:.0f}MB free{reserved_note}; "
            f"waiting for at least {own_required_mb:.0f}MB{unreserved_note} before starting another GPU process"
            f"{structural_note}",
        )

    def _achievable_room_mb(self, device_index: int) -> float | None:
        """Return the most free VRAM (MB) a card can ever give back, or None while its standing floor is unknown.

        The card's achievable ceiling: its total net of the admission margin and the standing foreign floor
        (:meth:`set_standing_floor_provider`), which includes the worker's managed text backend on its card. No
        eviction the worker can make frees more than that. The total is the one the start requirement is sized
        from, and the margin is the card's operator override, else the platform default, as the scheduler's
        ceiling takes it.
        """
        floor_mb = self._standing_floor_mb_provider(device_index)
        if floor_mb is None:
            return None
        total_mb = self._gpu_start_device_total_mb(device_index)
        if total_mb is None:
            return None
        card = self._card_runtimes.get(device_index)
        override_mb = card.config.vram_admission_noise_mb if card is not None else None
        margin_mb = admission_margin_mb(total_mb, override_mb=None if override_mb is None else float(override_mb))
        return total_mb - margin_mb - floor_mb

    def _structural_shortfall(self, device_index: int) -> _StructuralShortfall | None:
        """Return the shortfall when a GPU start needs more free VRAM than its card can ever give back, else None.

        The room is :meth:`_achievable_room_mb`, so a requirement above it is never met by waiting. None while
        the room is unknown.
        """
        room_mb = self._achievable_room_mb(device_index)
        if room_mb is None:
            return None
        required_mb = self._gpu_start_required_free_mb(device_index)
        if required_mb <= room_mb:
            return None
        return _StructuralShortfall(required_mb=required_mb, room_mb=room_mb)

    def _defer_gpu_start(
        self,
        *,
        process_type: HordeProcessType,
        process_id: int | None,
        device_index: int,
        reason: str,
    ) -> None:
        """Record a GPU-bearing process start that should be retried once the device drains."""
        key = self._pending_gpu_start_key(process_type, process_id)
        if key in self._pending_gpu_starts:
            return
        pending = _PendingGpuStart(
            process_type=process_type,
            process_id=process_id,
            device_index=device_index,
            reason=reason,
            created_at=time.monotonic(),
        )
        self._pending_gpu_starts[key] = pending
        self._note_pending_gpu_start_sample(device_index)
        self._action_ledger.record(
            LedgerEventType.PROCESS_START_DEFERRED,
            process_id=process_id,
            reason=reason,
            detail={"process_type": process_type.name, "device_index": device_index},
        )
        logger.warning(f"Deferred {process_type.name} process start: {reason}.")

    _VRAM_MATERIALIZING_PROCESS_TYPES = (
        HordeProcessType.INFERENCE,
        HordeProcessType.SAFETY,
        HordeProcessType.POST_PROCESS,
        HordeProcessType.VAE_LANE,
        HordeProcessType.COMPONENT,
        HordeProcessType.UTILITIES,
    )
    """GPU-context process types whose spawn is a VRAM-materializing event for LIFO reclaim ranking."""

    def _register_owned(self, process_info: HordeProcessInfo) -> None:
        """Record a just-started child in the action ledger and the owned-PID registry.

        A GPU-context process's spawn is also a VRAM-materializing event (its CUDA context forms on the card),
        so its monotonic materialization stamp is set here for the reclaim ladder's LIFO ranking; a model that
        later reports LOADED_IN_VRAM restamps it. The download process is not a GPU context and is skipped.
        """
        if process_info.process_type in self._VRAM_MATERIALIZING_PROCESS_TYPES:
            process_info.vram_materialized_monotonic = time.monotonic()
        self._action_ledger.record(
            LedgerEventType.PROCESS_SPAWNED,
            process_id=process_info.process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
            detail={"process_type": process_info.process_type.name},
        )
        if self._owned_registry is not None:
            self._owned_registry.record(
                os_pid=process_info.os_pid,
                launch_identifier=process_info.process_launch_identifier,
                process_type=process_info.process_type.name,
            )

    def _request_inference_process_start(self, pid: int, *, device_index: int, reason: str) -> bool:
        """Start an inference slot now, or defer it until the assigned device has headroom.

        Every path that adds an inference process (the initial pool, scaling, replacement) comes through
        here, so this is where a worker that serves no image generation is kept from growing one.
        """
        if not self.process_type_wanted(HordeProcessType.INFERENCE):
            return False
        key = self._pending_gpu_start_key(HordeProcessType.INFERENCE, pid)
        if key in self._pending_gpu_starts:
            return False
        can_start, defer_reason = self._gpu_start_has_headroom(device_index)
        if not can_start:
            self._defer_gpu_start(
                process_type=HordeProcessType.INFERENCE,
                process_id=pid,
                device_index=device_index,
                reason=f"{reason}: {defer_reason}",
            )
            return False
        self._start_inference_process(pid, device_index=device_index)
        return True

    def drain_pending_gpu_starts(self) -> int:
        """Retry deferred GPU-bearing starts whose devices have recovered enough headroom.

        A deferred start whose card has shown no headroom progress for the no-progress window is resolved
        instead of retried forever: safety starts on the CPU (:meth:`_escalate_safety_start_off_gpu`), and an
        inference slot is retired until its card's room returns (:meth:`_retire_stalled_inference_start`). A
        start whose shortfall is structural (:meth:`_structural_shortfall`) is resolved the same way without
        waiting out the window, because no drain can meet it.

        Returns:
            Number of pending starts that were launched on this tick.
        """
        if not self._pending_gpu_starts:
            return 0

        started = 0
        for key, pending in list(self._pending_gpu_starts.items()):
            self._note_pending_gpu_start_sample(pending.device_index)
            can_start, _ = self._gpu_start_has_headroom(pending.device_index)
            if not can_start:
                structural = self._structural_shortfall(pending.device_index)
                if structural is None and not self._pending_start_stalled(pending):
                    continue
                if pending.process_type is HordeProcessType.SAFETY and self._escalate_safety_start_off_gpu(
                    key,
                    pending,
                    structural=structural,
                ):
                    started += 1
                elif pending.process_type is HordeProcessType.INFERENCE:
                    self._retire_stalled_inference_start(key, pending, structural=structural)
                continue

            self._pending_gpu_starts.pop(key, None)
            if self._start_deferred_gpu_process(pending):
                started += 1
            else:
                self._pending_gpu_start_last_free_mb_by_device.pop(pending.device_index, None)
        return started

    def _pending_start_stalled(self, pending: _PendingGpuStart) -> bool:
        """Return whether a deferred start has outlived the no-progress window with no drain on its card."""
        now = time.monotonic()
        if (now - pending.created_at) < PENDING_GPU_START_NO_PROGRESS_SECONDS:
            return False
        progressed_at = self._pending_gpu_start_last_progress_at_by_device.get(pending.device_index)
        return progressed_at is None or (now - progressed_at) >= PENDING_GPU_START_NO_PROGRESS_SECONDS

    def _escalate_safety_start_off_gpu(
        self,
        key: tuple[HordeProcessType, int],
        pending: _PendingGpuStart,
        *,
        structural: _StructuralShortfall | None = None,
    ) -> bool:
        """Start a deferred safety process on the CPU because its card has stopped draining or never can.

        Every finished image waits on safety, and a card held by a tenant the reclaim ladder cannot evict
        never reaches the start threshold, so waiting on headroom alone holds intake indefinitely. The start
        goes through the existing off-GPU placement: the pause flag makes the bring-up ``cpu_only``, and it is
        recorded as a runtime safety placement pause so the scheduler's placement reconciler owns the way back.
        That reconciler restores safety to a card whose effective ``safety_on_gpu`` permits it once forecast
        headroom has held for the restore dwell, the same rule a pressure demotion earns its return by.

        Args:
            key: The pending-start key to remove.
            pending: The deferred start.
            structural: The shortfall when the card's achievable ceiling is below the requirement, so the
                escalation does not wait out the no-progress window; None for a stalled drainable wait.

        Returns:
            True if a CPU safety process was started.
        """
        self._pending_gpu_starts.pop(key, None)
        if not self.process_type_wanted(HordeProcessType.SAFETY) or self._process_map.num_safety_processes() > 0:
            return False
        device_index = pending.device_index
        waited_seconds = time.monotonic() - pending.created_at
        free_mb = self._pending_gpu_start_last_free_mb_by_device.get(device_index)
        required_mb = self._gpu_start_required_free_mb(device_index)
        governor_state = self._device_governor_state_provider(device_index)
        free_display = "unreported" if free_mb is None else f"{free_mb:.0f}MB"
        self._safety_gpu_paused = True
        self._safety_gpu_pause_owner = PauseOwner.RUNTIME_SAFETY_PLACEMENT
        self._safety_gpu_pause_count += 1
        detail: dict[str, str | int | float | bool | None] = {
            "device_index": device_index,
            "free_mb": None if free_mb is None else round(free_mb, 1),
            "required_mb": round(required_mb, 1),
            "governor_state": governor_state.value,
            "waited_seconds": round(waited_seconds, 1),
        }
        if structural is not None:
            detail["room_mb"] = round(structural.room_mb, 1)
        self._action_ledger.record(
            LedgerEventType.SAFETY_START_ESCALATED_TO_CPU,
            process_id=pending.process_id,
            reason=(
                f"deferred safety start on device {device_index} made no headroom progress"
                if structural is None
                else f"deferred safety start on device {device_index} has a structural shortfall"
            ),
            detail=detail,
        )
        if structural is None:
            logger.warning(
                f"Deferred SAFETY process start on device {device_index} has waited {waited_seconds:.0f}s with no "
                f"headroom progress ({free_display} free, governor {governor_state.value}; the start needs at least "
                f"{required_mb:.0f}MB and a healthy governor). Starting the safety process on the CPU so finished "
                "images can be checked; runtime safety placement returns it to a GPU once a permitted card shows "
                "durable room.",
            )
        else:
            logger.warning(
                f"Deferred SAFETY process start on device {device_index} has a structural shortfall. It needs "
                f"{structural.required_mb:.0f}MB free and the card can give back at most {structural.room_mb:.0f}MB "
                f"beside its standing tenants ({free_display} free now, waited {waited_seconds:.0f}s). Starting "
                "the safety process on the CPU so finished images can be checked; runtime safety placement "
                "returns it to a GPU once a permitted card shows durable room.",
            )
        return self.start_safety_processes()

    def _retire_stalled_inference_start(
        self,
        key: tuple[HordeProcessType, int],
        pending: _PendingGpuStart,
        *,
        structural: _StructuralShortfall | None = None,
    ) -> bool:
        """Retire a deferred inference slot because its card has stopped draining.

        An inference lane has no CPU fallback, and a card held by a tenant the reclaim ladder cannot evict never
        reaches the start threshold, so the slot would stay pending for the life of the worker while the plan
        still counts it. The slot comes off its card's ``target_process_count`` (the shared per-card plan the
        scheduler reads) and off the worker-wide ceiling, so no pool start or scale-up places it there again,
        and the worker serves on the lanes it has. Handing the slot to another card is not done: each card's
        target is sized from that card's own config, so an extra lane there would exceed what it was planned
        to hold. The slot is planned again on the same card once that card holds room for a start
        (:meth:`restore_retired_inference_slots`).

        The worker's last inference lane is never retired. With no other lane there is nothing left to serve
        on, and keeping the entry keeps the start if the card drains later; the recovery backstop, which
        :meth:`pending_gpu_starts_backing_off` releases after the same window, owns that case.

        Args:
            key: The pending-start key to remove.
            pending: The deferred start.
            structural: The shortfall when the card's achievable ceiling is below the requirement, so the
                slot is retired without waiting out the no-progress window; None for a stalled drainable wait.

        Returns:
            True if the slot was retired.
        """
        if self._process_map.num_inference_processes() == 0:
            return False
        self._pending_gpu_starts.pop(key, None)
        device_index = pending.device_index
        waited_seconds = time.monotonic() - pending.created_at
        free_mb = self._pending_gpu_start_last_free_mb_by_device.get(device_index)
        required_mb = self._gpu_start_required_free_mb(device_index)
        governor_state = self._device_governor_state_provider(device_index)
        free_display = "unreported" if free_mb is None else f"{free_mb:.0f}MB"
        card = self._card_runtimes.get(device_index)
        if card is not None and card.target_process_count > 0:
            self._card_runtimes[device_index] = replace(card, target_process_count=card.target_process_count - 1)
            self._retired_inference_slots_by_device[device_index] = (
                self._retired_inference_slots_by_device.get(device_index, 0) + 1
            )
            self._retired_slot_room_since_by_device.pop(device_index, None)
        self.refresh_max_inference_processes()
        card_target = self._card_runtimes[device_index].target_process_count if card is not None else 0
        detail: dict[str, str | int | float | bool | None] = {
            "device_index": device_index,
            "free_mb": None if free_mb is None else round(free_mb, 1),
            "required_mb": round(required_mb, 1),
            "governor_state": governor_state.value,
            "waited_seconds": round(waited_seconds, 1),
            "card_target_process_count": card_target,
        }
        if structural is not None:
            detail["room_mb"] = round(structural.room_mb, 1)
        self._action_ledger.record(
            LedgerEventType.INFERENCE_START_RETIRED,
            process_id=pending.process_id,
            reason=(
                f"deferred inference start on device {device_index} made no headroom progress"
                if structural is None
                else f"deferred inference start on device {device_index} has a structural shortfall"
            ),
            detail=detail,
        )
        cause = (
            f"has waited {waited_seconds:.0f}s with no headroom progress ({free_display} free, governor "
            f"{governor_state.value}; the start needs at least {required_mb:.0f}MB and a healthy governor)"
            if structural is None
            else f"has a structural shortfall (it needs {structural.required_mb:.0f}MB free and the card can give "
            f"back at most {structural.room_mb:.0f}MB beside its standing tenants, {free_display} free now, waited "
            f"{waited_seconds:.0f}s)"
        )
        logger.warning(
            f"Deferred INFERENCE process {pending.process_id} start on device {device_index} {cause}. Retiring the "
            f"slot: device {device_index} now plans {card_target} inference process(es) and the worker plans "
            f"{self._max_inference_processes}. It is planned again once the card has held room for a start for "
            f"{RETIRED_INFERENCE_SLOT_RESTORE_DWELL_SECONDS:.0f}s.",
        )
        return True

    def restore_retired_inference_slots(self) -> int:
        """Plan a retired inference slot again on each card that has held room for a start through the dwell.

        The reconciler behind :meth:`_retire_stalled_inference_start`, in the shape runtime safety placement
        uses for its way back: the card's measured free has stayed at or above the GPU-start requirement under a
        healthy governor for :data:`RETIRED_INFERENCE_SLOT_RESTORE_DWELL_SECONDS`, and the requirement is within
        the card's achievable room. Any reading that breaks the condition restarts the clock. A structural
        shortfall never restores, because the room it lacks is held by a standing tenant. One slot per card is
        restored per dwell, so a card that lost two lanes proves its room again before taking the second.

        The restored slot raises its card's target by one, refreshes the worker-wide ceiling and is started on
        that card at once. Nothing is restored while image generation is not served, which includes a runtime
        CPU-only torch build (:meth:`cap_inference_targets`).

        Returns:
            Number of slots restored on this call.
        """
        if not self._retired_inference_slots_by_device:
            return 0
        if (
            self._state.shutting_down
            or self._state.torch_build_cpu_only
            or not self.process_type_wanted(HordeProcessType.INFERENCE)
        ):
            self._retired_slot_room_since_by_device.clear()
            return 0
        now = time.monotonic()
        restored = 0
        for device_index in sorted(self._retired_inference_slots_by_device):
            if not self._retired_slot_card_has_room(device_index):
                self._retired_slot_room_since_by_device.pop(device_index, None)
                continue
            room_since = self._retired_slot_room_since_by_device.setdefault(device_index, now)
            if (now - room_since) < RETIRED_INFERENCE_SLOT_RESTORE_DWELL_SECONDS:
                continue
            self._restore_retired_inference_slot(device_index, held_seconds=now - room_since)
            restored += 1
        return restored

    def _retired_slot_card_has_room(self, device_index: int) -> bool:
        """Return whether a card with a retired slot has room for a GPU start right now.

        Unlike :meth:`_gpu_start_has_headroom`, an unreported free reading is not room: a restore needs evidence.
        This check also leaves the deferred-start progress samples alone.
        """
        if device_index not in self._card_runtimes:
            return False
        if any(
            pending.process_type is HordeProcessType.INFERENCE and pending.device_index == device_index
            for pending in self._pending_gpu_starts.values()
        ):
            return False
        free_mb = self._device_free_mb(device_index)
        if free_mb is None:
            return False
        if self._device_governor_state_provider(device_index) != GovernorState.HEALTHY:
            return False
        if free_mb < self._gpu_start_required_free_mb(device_index):
            return False
        return self._structural_shortfall(device_index) is None

    def _restore_retired_inference_slot(self, device_index: int, *, held_seconds: float) -> None:
        """Return one retired slot to its card's plan and start it there."""
        remaining = self._retired_inference_slots_by_device.pop(device_index, 0) - 1
        if remaining > 0:
            self._retired_inference_slots_by_device[device_index] = remaining
        self._retired_slot_room_since_by_device.pop(device_index, None)
        card = self._card_runtimes[device_index]
        card_target = card.target_process_count + 1
        self._card_runtimes[device_index] = replace(card, target_process_count=card_target)
        self.refresh_max_inference_processes()
        free_mb = self._device_free_mb(device_index)
        required_mb = self._gpu_start_required_free_mb(device_index)
        pid = self._allocate_inference_pid()
        self._action_ledger.record(
            LedgerEventType.INFERENCE_SLOT_RESTORED,
            process_id=pid,
            reason=f"device {device_index} held room for an inference start through the restore dwell",
            detail={
                "device_index": device_index,
                "free_mb": None if free_mb is None else round(free_mb, 1),
                "required_mb": round(required_mb, 1),
                "held_seconds": round(held_seconds, 1),
                "card_target_process_count": card_target,
            },
        )
        free_display = "unreported" if free_mb is None else f"{free_mb:.0f}MB"
        logger.info(
            f"Restoring a retired INFERENCE slot on device {device_index} as process {pid}: the card has held room "
            f"for a start for {held_seconds:.0f}s ({free_display} free, the start needs {required_mb:.0f}MB). Device "
            f"{device_index} now plans {card_target} inference process(es) and the worker plans "
            f"{self._max_inference_processes}.",
        )
        self._request_inference_process_start(pid, device_index=device_index, reason="retired inference slot restored")

    def process_type_wanted(self, process_type: HordeProcessType) -> bool:
        """Whether a served workload needs this process type at all.

        Read from the live config on every call, so a role switched by hot reload changes what the next
        start hook does. A type's own configuration gate still applies on top.
        """
        return process_type in wanted_process_types(self._runtime_config.bridge_data)

    def _start_deferred_gpu_process(self, pending: _PendingGpuStart) -> bool:
        """Start one previously deferred GPU-bearing process if it is still wanted."""
        if not self.process_type_wanted(pending.process_type):
            return False
        logger.info(
            f"Starting deferred {pending.process_type.name} process"
            + (f" {pending.process_id}" if pending.process_id is not None else "")
            + f" on device {pending.device_index}.",
        )
        if pending.process_type is HordeProcessType.INFERENCE:
            if pending.process_id is None or pending.process_id in self._quarantined_inference_slots:
                return False
            if pending.process_id in self._process_map:
                return False
            self._start_inference_process(pending.process_id, device_index=pending.device_index)
            return True
        if pending.process_type is HordeProcessType.SAFETY:
            if self._process_map.num_safety_processes() > 0:
                return False
            return self.start_safety_processes()
        if pending.process_type is HordeProcessType.POST_PROCESS:
            if self._process_map.num_post_process_processes() > 0:
                return False
            return self.start_post_process_processes()
        if pending.process_type is HordeProcessType.COMPONENT:
            if self._process_map.num_component_processes() > 0:
                return False
            return self.start_component_processes()
        if pending.process_type is HordeProcessType.VAE_LANE:
            if self._process_map.num_vae_lane_processes() > 0:
                return False
            return self.start_vae_lane_processes()
        if pending.process_type is HordeProcessType.UTILITIES:
            if self._process_map.num_utilities_processes() > 0:
                return False
            return self.start_utilities_processes()
        return False

    def _log_recovery_diagnostics(self, process_info: HordeProcessInfo, reason: str) -> None:
        """Emit a structured snapshot of why a process is being recovered, so a future hang explains itself.

        Pulls together the OS identity, the last state and heartbeat the parent saw, the child's exit
        code (if it died), and the slot's recent ledger history into one log line. Called at the moment
        of replacement, while ``process_info`` still reflects the faulted state.
        """
        now = time.time()
        exitcode: int | None = None
        with contextlib.suppress(Exception):
            exitcode = process_info.mp_process.exitcode

        recent = self._action_ledger.recent(process_id=process_info.process_id, limit=10)
        recent_summary = "; ".join(
            f"{event.event_type.name}@-{now - event.timestamp:.1f}s" + (f"({event.reason})" if event.reason else "")
            for event in recent
        )
        last_job = process_info.last_job_referenced
        startup_crash = self._startup_crash_for_launch(process_info)
        startup_crash_clause = f"; startup_crash='{startup_crash}'" if startup_crash is not None else ""
        logger.error(
            f"Recovery diagnostics for process {process_info.process_id} (os_pid={process_info.os_pid}, "
            f"launch={process_info.process_launch_identifier}): reason='{reason}'; "
            f"last_state={process_info.last_process_state.name}; exitcode={exitcode}; "
            f"last_heartbeat_type={process_info.last_heartbeat_type.name}; "
            f"since_last_heartbeat={now - process_info.last_heartbeat_timestamp:.1f}s; "
            f"since_last_message={now - process_info.last_received_timestamp:.1f}s; "
            f"last_job={last_job.id_ if last_job is not None else None}; recent_actions=[{recent_summary}]"
            f"{startup_crash_clause}",
        )

    @staticmethod
    def _startup_crash_for_launch(process_info: HordeProcessInfo) -> str | None:
        """Return the startup-crash summary this launch of the slot wrote, or None.

        A child that dies before its loguru sink opens leaves its traceback only in the startup backstop. The
        parent otherwise sees a child that never reported ready and cannot say why. The backstop's role name
        is the process type's lower-cased name plus the slot id, as each worker entry point arms it.
        """
        return read_startup_crash_for_launch(
            f"{process_info.process_type.name.lower()}_{process_info.process_id}",
            spawned_at=process_info.spawned_at,
            launch_identifier=process_info.process_launch_identifier,
        )

    def _forget_owned(self, process_info: HordeProcessInfo) -> None:
        """Drop a cleanly-ended child from the owned-PID registry (no-op if reaping is disabled)."""
        if self._owned_registry is not None:
            self._owned_registry.forget(process_info.os_pid)

    def kill_owned_children(self) -> list[int]:
        """Best-effort kill of every still-owned child by OS pid; for atexit / signal cleanup.

        Identity is re-verified per pid inside the registry, so a reused pid is never killed. Returns
        the pids actually killed. No-op (empty list) when orphan reaping is disabled.
        """
        if self._owned_registry is None:
            return []
        return self._owned_registry.kill_all_owned()

    def start_safety_processes(self) -> bool:
        """Start all the safety processes configured to be used."""
        if not self.process_type_wanted(HordeProcessType.SAFETY):
            return False
        bridge_data = self._runtime_config.bridge_data
        num_processes_to_start = self._max_safety_processes - self._process_map.num_safety_processes()

        if num_processes_to_start < 0:
            logger.critical(
                f"There are already {self._process_map.num_safety_processes()} safety processes running, but "
                f"max_safety_processes is set to {self._max_safety_processes}",
            )
            raise ValueError("num_processes_to_start cannot be less than 0")

        for _ in range(num_processes_to_start):
            # By convention the safety process owns the reserved slot ``SAFETY_PROCESS_ID`` (0); inference
            # processes are allocated from 1 upward, so the two never collide no matter which pool starts
            # first. A hypothetical second safety process (not used today) falls back to the lowest free
            # inference-range slot rather than re-taking 0.
            pid = (
                SAFETY_PROCESS_ID if self._process_map.num_safety_processes() == 0 else self._allocate_inference_pid()
            )

            # A CPU-only torch build has no CUDA device to pin to, so the safety process must come up
            # off-GPU regardless of config (otherwise loading the safety models on "cuda" raises). The
            # runtime pause likewise overrides the configured placement: while a whole-card job holds the
            # device, the safety process must come up off-GPU so it does not re-take a CUDA context.
            cpu_only = is_cpu_only_install() or (not self.safety_on_gpu_permitted) or self._safety_gpu_paused

            # When the safety model runs on-GPU it lives on the scheduler-chosen card (the driven card with the
            # most verified headroom net of its expected sampling peak); its mask_kind is None on a default
            # single-GPU host (so no pin, byte-identical) and set on a masked multi-GPU host. Absent a chosen
            # card (single-GPU, or before the scheduler has placed one) this is the lowest-index driven card,
            # the historical fixed pin. Only a card whose effective config permits safety may be chosen;
            # off-GPU the pin is irrelevant, so the lowest-index default stands there.
            permitted = self.safety_permitted_card_indices
            candidate_cards = (
                self._card_runtimes
                if cpu_only or not permitted
                else {index: self._card_runtimes[index] for index in permitted}
            )
            desired_card = self._desired_safety_card
            if desired_card is not None and desired_card in candidate_cards:
                safety_card = candidate_cards[desired_card]
            else:
                safety_card = candidate_cards[min(candidate_cards)]
            self._safety_pinned_card = None if cpu_only else safety_card.device_index
            key = self._pending_gpu_start_key(HordeProcessType.SAFETY, pid)
            if key in self._pending_gpu_starts:
                return False
            can_start, defer_reason = self._gpu_start_has_headroom(safety_card.device_index, cpu_only=cpu_only)
            if not can_start:
                self._defer_gpu_start(
                    process_type=HordeProcessType.SAFETY,
                    process_id=pid,
                    device_index=safety_card.device_index,
                    reason=f"safety process start: {defer_reason}",
                )
                return False

            pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)

            safety_kwargs: dict[str, object] = {
                "device_index": safety_card.device_index,
                "accelerator_kind": safety_card.mask_kind,
                "amd_gpu": self._amd_gpu,
                "directml": self._directml,
                "dry_run_skip_safety": bridge_data.dry_run_skip_safety,
                "cpu_thread_cap": self._child_cpu_thread_cap,
            }
            # The parent asks for a timing only for a start on the CPU, where the first job would otherwise pay for
            # the cold check. A start on a card would have to park CLIP in host RAM and build CPU caches that the
            # process may never use. The parent asks only while the CPU check average is unset, so a replacement or
            # a placement move after a measurement does not repeat it. The key is set only when the parent asks,
            # because the fake safety entry point used in dry-run mode does not accept it.
            if cpu_only and self._state.avg_safety_cpu_seconds <= 0 and bridge_data.dry_run_skip_safety is False:
                safety_kwargs["measure_cpu_check"] = True

            process = self._new_process(
                target=self._entry_points.safety_entry_point,
                args=(
                    pid,
                    self._process_message_queue,
                    child_pipe_connection,
                    self._disk_lock,
                    self.num_processes_launched,
                    cpu_only,
                ),
                kwargs=safety_kwargs,
            )

            process.start()

            self._process_map[pid] = HordeProcessInfo(
                mp_process=process,
                pipe_connection=pipe_connection,
                process_id=pid,
                process_type=HordeProcessType.SAFETY,
                last_process_state=HordeProcessState.PROCESS_STARTING,
                process_launch_identifier=self.num_processes_launched,
                device_index=safety_card.device_index,
            )
            self._register_owned(self._process_map[pid])
            if not cpu_only:
                self._book_gpu_start(self._process_map[pid])

            self._safety_start_initiated_at = time.time()
            # Log contract: analysis/log_signatures.py (safety_lane_started).
            logger.info(f"Started safety process (id: {pid})")
            self.num_processes_launched += 1
            self._note_auxiliary_lane_safety_sharing()
        return True

    def post_process_lane_enabled(self) -> bool:
        """Whether the dedicated post-processing lane should be running.

        Enabled by its own configuration flag, and additionally forced on by pipeline disaggregation: a
        disaggregated job's VAE lane emits raw decoded images and its requested post-processing runs on this
        lane, so disaggregation requires the lane exactly as it requires the VAE lane (see
        :meth:`vae_lane_enabled`).
        """
        return self._runtime_config.bridge_data.post_processing_lane_available

    def _place_auxiliary_lane(self, *, co_tenant_cards: tuple[int, ...]) -> CardRuntime:
        """Return the card best able to host an auxiliary lane placed now.

        A single-card host always answers card 0 without consulting anything, so nothing about the
        multi-card ordering below reaches it.

        On a multi-card host the safety card is excluded first (an auxiliary lane's peak must not compete
        with the safety context when somewhere else will take it), and the remaining cards are ordered by
        how many auxiliary lanes already sit on them, then by measured free VRAM (largest first), then by
        device index. Tenant count leads because an already-placed lane's peak is a claim on the card that
        its present free reading does not yet show, whereas the reading only describes the instant it was
        taken; spreading the lanes first and comparing readings second keeps two lanes from stacking on a
        card that merely happens to look empty between jobs.

        Without a measured free reading for any eligible card the order collapses to the device index,
        which is the historical static rule (the lowest-index card, or the second card when safety holds
        the first).

        Args:
            co_tenant_cards: Cards already carrying another auxiliary lane, counted as tenants.

        Returns:
            The chosen card runtime.
        """
        ordered_cards = [self._card_runtimes[index] for index in sorted(self._card_runtimes)]
        if len(ordered_cards) == 1:
            return ordered_cards[0]

        safety_holds_a_card = (
            self.safety_on_gpu_permitted and not is_cpu_only_install() and not self._safety_gpu_paused
        )
        eligible_cards = ordered_cards
        if safety_holds_a_card:
            safety_card_index = (
                self._safety_pinned_card if self._safety_pinned_card is not None else ordered_cards[0].device_index
            )
            eligible_cards = [
                card for card in ordered_cards if card.device_index != safety_card_index
            ] or ordered_cards

        free_mb_by_card = {card.device_index: self._device_free_mb(card.device_index) for card in eligible_cards}
        if all(free_mb is None for free_mb in free_mb_by_card.values()):
            return eligible_cards[0]

        def placement_rank(card: CardRuntime) -> tuple[int, float, int]:
            free_mb = free_mb_by_card[card.device_index]
            return (
                co_tenant_cards.count(card.device_index),
                -(free_mb if free_mb is not None else 0.0),
                card.device_index,
            )

        return min(eligible_cards, key=placement_rank)

    def _auxiliary_lane_card(self, *, pinned_card: int | None, co_tenant_cards: tuple[int, ...]) -> CardRuntime:
        """Return a lane's pinned card, re-placing it only when that card has left the driven set."""
        if pinned_card is not None and pinned_card in self._card_runtimes:
            return self._card_runtimes[pinned_card]
        return self._place_auxiliary_lane(co_tenant_cards=co_tenant_cards)

    def _note_auxiliary_lane_safety_sharing(self) -> None:
        """Disclose, once per onset, that an auxiliary lane's pinned card is now the on-GPU safety card.

        Nothing is moved: a pinned lane stays where it was placed, and migrating it is a scheduling
        decision. This exists so the placement is legible after a pause/restore has brought safety back to
        a card an auxiliary lane already holds. Silent on a single-card host, where the two always share.
        """
        if len(self._card_runtimes) < 2:
            return
        safety_card = self.safety_gpu_card_index()
        sharing_lanes: list[str] = []
        if safety_card is not None:
            if self._post_process_pinned_card == safety_card:
                sharing_lanes.append("post-processing")
            if self._utilities_pinned_card == safety_card:
                sharing_lanes.append("image-utilities")
        current_sharing = (safety_card, tuple(sharing_lanes)) if safety_card is not None and sharing_lanes else None
        if current_sharing == self._auxiliary_lane_safety_sharing_notice:
            return
        self._auxiliary_lane_safety_sharing_notice = current_sharing
        if current_sharing is None:
            return
        # Log contract: analysis/log_signatures.py (auxiliary_lane_safety_sharing).
        logger.info(
            f"The safety process and the {' and '.join(sharing_lanes)} lane(s) now share device "
            f"{safety_card}; the lane(s) stay on the card they were placed on.",
        )

    def _post_process_card(self) -> CardRuntime:
        """Return the card the dedicated post-processing lane is pinned to (placing it if it has none)."""
        return self._auxiliary_lane_card(
            pinned_card=self._post_process_pinned_card,
            co_tenant_cards=() if self._utilities_pinned_card is None else (self._utilities_pinned_card,),
        )

    def post_process_lane_card_index(self) -> int:
        """Return the device index the dedicated post-processing lane is (or would be) pinned to."""
        return self._post_process_card().device_index

    def start_post_process_processes(self) -> bool:
        """Start the dedicated post-processing process, if enabled and not already running."""
        if not self.post_process_lane_enabled() or not self.process_type_wanted(HordeProcessType.POST_PROCESS):
            return False

        # While a whole-card model holds the card the lane is deliberately kept off-GPU: this per-tick start
        # hook must not resurrect it until the residency restores and clears the pause.
        if self._post_process_gpu_paused:
            return False

        if self._process_map.num_post_process_processes() > 0:
            return True

        # A lane that keeps dying before it reports ready waits out its start backoff, from any call site.
        if self._service_lane_start_held(HordeProcessType.POST_PROCESS):
            return False

        bridge_data = self._runtime_config.bridge_data
        lane_card = self._post_process_card()
        key = self._pending_gpu_start_key(HordeProcessType.POST_PROCESS, None)
        if key in self._pending_gpu_starts:
            return False
        can_start, defer_reason = self._gpu_start_has_headroom(lane_card.device_index)
        if not can_start:
            self._defer_gpu_start(
                process_type=HordeProcessType.POST_PROCESS,
                process_id=None,
                device_index=lane_card.device_index,
                reason=f"post-processing lane start: {defer_reason}",
            )
            return False

        pid = self._allocate_inference_pid()
        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)

        process = self._new_process(
            target=self._entry_points.post_process_entry_point,
            args=(
                pid,
                self._process_message_queue,
                child_pipe_connection,
                self._disk_lock,
                self.num_processes_launched,
            ),
            kwargs={
                "device_index": lane_card.device_index,
                "accelerator_kind": lane_card.mask_kind,
                "amd_gpu": self._amd_gpu,
                "directml": self._directml,
                "dry_run_skip_post_processing": bridge_data.dry_run_skip_post_processing,
                "cpu_thread_cap": self._child_cpu_thread_cap,
            },
        )

        process.start()

        self._process_map[pid] = HordeProcessInfo(
            mp_process=process,
            pipe_connection=pipe_connection,
            process_id=pid,
            process_type=HordeProcessType.POST_PROCESS,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            device_index=lane_card.device_index,
        )
        self._register_owned(self._process_map[pid])
        self._book_gpu_start(self._process_map[pid])

        self._post_process_pinned_card = lane_card.device_index

        # Log contract: analysis/log_signatures.py (post_process_lane_started).
        logger.info(f"Started post-process process (id: {pid}, device_index: {lane_card.device_index})")
        self.num_processes_launched += 1
        self._note_auxiliary_lane_safety_sharing()
        return True

    def end_post_process_processes(self) -> None:
        """Ask every dedicated post-processing process to end.

        The child stays in the owned-PID registry until a reap confirms it dead (the replacement's
        :meth:`_end_replaced_children`, or the shutdown reap), so one that ignores the request is still found
        by the exit backstop.
        """
        for process_info in self._process_map.get_stoppable_post_process_processes():
            process_info.end_intended = True
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
            self._process_map.on_process_ending(process_id=process_info.process_id)

            logger.info(f"Ended post-process process {process_info.process_id}")

    def _initiate_post_process_replacement(self) -> None:
        """Flag the post-processing lane for replacement so the control loop's state machine restarts it."""
        self._post_process_processes_should_be_replaced = True

    def _initiate_component_replacement(self) -> None:
        """Flag the component lane for replacement so the control loop's state machine restarts it.

        Set when the lane is found dead (``_reap_if_crashed``). Consumers that lose the producer fall back to
        loading their own copies, so a lane crash degrades sharing rather than faulting jobs; respawning
        restores the dedup.
        """
        self._component_processes_should_be_replaced = True

    def take_post_process_results_known_lost(self) -> set[GenerationID]:
        """Return and clear the jobs whose post-processing result was lost to a lane replacement.

        A single lane serves every post-processing job, so tearing it down positively loses the result of
        any job mid-flight on it; the recovery coordinator drains this set to requeue those jobs at once
        rather than waiting out the orphan watchdog's grace.
        """
        lost = self._post_process_results_known_lost
        self._post_process_results_known_lost = set()
        return lost

    def _automatic_replacement_is_parked(self) -> bool:
        """Return whether automatic child replacement is suspended by recovery.

        A shutdown already in progress takes precedence: its hard timeout must still inspect liveness and invoke
        the unconditional abort callback. Explicit operator replacements use their own override at the inference
        replacement seam; ordinary watchdogs and lane state machines remain frozen until the bounded re-probe.
        """
        return self._state.recovery_parked and not self._state.shutting_down

    def _loaded_process_awaits_an_end_request(self, process_type: HordeProcessType) -> bool:
        """Whether a lane in its ending phase holds a loaded process that was never told to end.

        The ending phase sends its end request only to a loaded process, so one that was still starting is
        sent nothing. The next tick removes a process that never loaded, but a process that reports ready
        between the two ticks is loaded by then and that branch passes it over. Without an end request it
        stays on the card, and a whole-card pause that ordered the replacement waits on it without end.
        """
        return any(
            process_info.process_type == process_type
            and not process_info.end_intended
            and process_info.last_process_state
            not in (
                HordeProcessState.PROCESS_STARTING,
                HordeProcessState.PROCESS_ENDING,
                HordeProcessState.PROCESS_ENDED,
            )
            for process_info in self._process_map.values()
        )

    def _replace_all_post_process_process(self) -> None:
        """Replace the dedicated post-processing process across control-loop ticks.

        Mirrors the safety replacement state machine: enter the ending phase, wait for the old process to
        drain out of the map, then start a fresh one. Entering the ending phase unconditionally covers a
        process that died while still PROCESS_STARTING (never "loaded"), the same startup-crash wedge the
        safety flow guards against.
        """
        if self._automatic_replacement_is_parked() or not self._post_process_processes_should_be_replaced:
            return

        if not self._post_process_processes_ending:
            self._post_process_processes_ending = True
            # The lane being torn down positively loses any in-flight result; record those jobs so the
            # recovery coordinator requeues them immediately instead of after the orphan grace.
            self._post_process_results_known_lost.update(
                job_info.sdk_api_job_info.id_
                for job_info in self._job_tracker.jobs_being_post_processed
                if job_info.sdk_api_job_info.id_ is not None
            )
            if self._process_map.num_loaded_post_process_processes() > 0:
                self.end_post_process_processes()
            return

        if self._loaded_process_awaits_an_end_request(HordeProcessType.POST_PROCESS):
            self.end_post_process_processes()
            return

        if (
            self._process_map.num_loaded_post_process_processes() == 0
            and self._process_map.num_post_process_processes() > 0
        ):
            self._end_replaced_children(HordeProcessType.POST_PROCESS)
            self._process_map.delete_post_process_processes()

        if (
            self._post_process_processes_ending
            and self._process_map.num_loaded_post_process_processes() == 0
            and self._process_map.num_post_process_processes() == 0
        ):
            if self._service_lane_start_held(HordeProcessType.POST_PROCESS):
                return
            self.start_post_process_processes()
            self._post_process_processes_ending = False
            self._post_process_processes_should_be_replaced = False
            if self._post_process_replacement_intentional:
                # A deliberate whole-card pause (or its restore), not a lane crash: keep it out of the
                # recovery count so a burst of whole-card jobs cycling the lane is not read as a crash loop.
                self._post_process_replacement_intentional = False
            else:
                self._count_service_lane_replacement(HordeProcessType.POST_PROCESS)

    @property
    def post_process_processes_should_be_replaced(self) -> bool:
        """Whether the dedicated post-processing lane is flagged for replacement."""
        return self._post_process_processes_should_be_replaced

    def utilities_process_enabled(self) -> bool:
        """Whether the dedicated image-utilities lane should be running.

        Gated on an explicit config flag, guarded with ``is True`` so a mock bridge-data object (whose
        every attribute reads truthy) never spuriously enables the lane in tests.
        """
        return self._runtime_config.bridge_data.enable_image_utilities is True

    def _utilities_card(self) -> CardRuntime:
        """Return the card the image-utilities lane is pinned to (placing it if it has none).

        The post-processing lane's card counts as a tenant, so on a host with a spare card the two lanes
        do not stack; on a two-card host with safety on one of them they still share the other.
        """
        return self._auxiliary_lane_card(
            pinned_card=self._utilities_pinned_card,
            co_tenant_cards=() if self._post_process_pinned_card is None else (self._post_process_pinned_card,),
        )

    def utilities_lane_card_index(self) -> int:
        """Return the device index the image-utilities lane is (or would be) pinned to."""
        return self._utilities_card().device_index

    def _utilities_device_pin_env(self, lane_card: CardRuntime) -> dict[str, str]:
        """Return the env-var device-pin patch for the utilities subprocess, or empty when no pin applies.

        Mirrors :func:`worker_entry_points._apply_device_pin`, but returns the patch (for the child's env)
        rather than mutating this process's environment. ``mask_kind`` is None on a single-GPU host (no pin,
        byte-identical to before); DirectML/CPU/MPS need no env mask. Best-effort: a failure logs and yields
        no pin rather than blocking the lane.
        """
        kind = lane_card.mask_kind
        if kind is None:
            return {}
        try:
            from hordelib.utils.device_pinning import device_pin_env
            from hordelib.utils.torch_memory import AcceleratorKind

            accelerator = AcceleratorKind(kind)
            if accelerator in (AcceleratorKind.directml, AcceleratorKind.cpu, AcceleratorKind.mps):
                return {}
            pin_env, _extra_args = device_pin_env(accelerator, lane_card.device_index)
            return dict(pin_env)
        except Exception as pin_error:
            logger.warning(
                f"Could not compute a device pin for the image utilities lane on device "
                f"{lane_card.device_index} ({kind}): {type(pin_error).__name__} {pin_error}. Running unmasked.",
            )
            return {}

    def _build_utilities_child_env(self, lane_card: CardRuntime) -> dict[str, str]:
        """Build the hardened environment for the image-utilities subprocess.

        The annotator checkpoint directory is resolved through horde_model_reference's on-disk layout
        (torch-free, the same authority hordelib's preload writes through), so the service reads exactly
        the files the worker pre-places. The service's vendor directory (the pinned upstream clone) and
        rembg cache self-resolve from ``AIWORKER_CACHE_HOME``, so only the cache root is forwarded for
        those. Downloads stay disabled: a missing weight must surface as a typed error, not a fetch.
        """
        env = dict(os.environ)
        cache_home = os.environ.get("AIWORKER_CACHE_HOME")
        if cache_home:
            env["AIWORKER_CACHE_HOME"] = cache_home
            try:
                from horde_model_reference.on_disk_layout import annotator_root, resolve_weights_root

                env["HIU_ANNOTATOR_MODEL_DIR"] = str(annotator_root(resolve_weights_root()))
            except Exception as resolve_error:
                # Leave the variable unset so the service falls back to its own isolated-cache default; a
                # wrong directory would 409 every annotation, an unset one at least keeps the layout rule
                # in one place (the service's own resolution).
                logger.warning(
                    f"Could not resolve the annotator weights root for the utilities lane: "
                    f"{type(resolve_error).__name__} {resolve_error}",
                )
        env["HIU_ALLOW_DOWNLOADS"] = "false"
        env.update(self._utilities_device_pin_env(lane_card))
        return env

    def _utilities_lane_log_path(self, process_id: int) -> str:
        """Return the dedicated console-log path for the utilities lane occupying ``process_id``.

        The lane is an out-of-venv subprocess, not a hordelib child, so it never receives the per-slot
        ``HordeLog`` sinks; the launcher redirects its stdout/stderr here instead. Keyed by the lane's slot
        so a multi-GPU deployment (one lane per device) does not interleave two lanes into one file. Matches
        the ``bridge_utilities_<slot>.log`` family declared in :mod:`horde_worker_regen.log_file_registry`.
        """
        log_dir = logs_dir()
        with contextlib.suppress(Exception):
            log_dir.mkdir(exist_ok=True)
        return str(log_dir / f"bridge_utilities_{process_id}.log")

    def _utilities_interpreter_available(self) -> bool:
        """Return whether the real utilities venv interpreter exists (always True for an injected factory).

        Only the default (real) factory launches an actual subprocess, so only it needs the provisioned
        venv; a test-injected factory bypasses the check. This keeps an enabled-but-unprovisioned worker
        from crash-looping the lane instead of quietly declining to start it.
        """
        from horde_worker_regen.process_management.worker_entry_points import create_utilities_adapter

        if self._entry_points.utilities_adapter_factory is not create_utilities_adapter:
            return True
        from horde_worker_regen.capabilities import utilities_venv_usable

        return utilities_venv_usable()

    def set_utilities_alchemy_form_demand_provider(self, provider: Callable[[], AlchemyFormDemand]) -> None:
        """Register the alchemy flow's part of the image-utilities lane's demand.

        The alchemy coordinator's :meth:`AlchemyCoordinator.utilities_form_demand`. Until it is registered, alchemy
        forms do not count toward the demand.
        """
        self._utilities_alchemy_form_demand_provider = provider

    def set_in_flight_form_ages_provider(self, provider: Callable[[int, int], dict[str, float]]) -> None:
        """Register the alchemy flow's view of the forms running on a process launch.

        The alchemy coordinator's :meth:`AlchemyCoordinator.in_flight_form_ages`, read by
        :meth:`_safety_end_waits_for_work`. Until it is registered, a placement move does not wait for a form.
        """
        self._in_flight_form_ages_provider = provider

    def utilities_lane_demand_inputs(self) -> UtilitiesLaneDemandInputs:
        """Assemble what :func:`utilities_lane_demand` reads from the tracker, the live config and alchemy."""
        tracker = self._job_tracker
        strip_only_jobs = 0
        pre_annotation_candidates = 0
        for job in tracker.jobs_pending_inference:
            if post_processing_is_strip_only(job.payload.post_processing or ()):
                strip_only_jobs += 1
            if job.id_ is None or not job_wants_pre_annotation(job):
                continue
            tracked = tracker.get_tracked_job(job.id_)
            if (
                tracked is not None
                and tracked.stage is JobStage.PENDING_INFERENCE
                and not tracked.annotation_attempted
            ):
                pre_annotation_candidates += 1
        return UtilitiesLaneDemandInputs(
            lane_available=(
                self.utilities_process_enabled()
                and self.process_type_wanted(HordeProcessType.UTILITIES)
                and self._utilities_interpreter_available()
            ),
            shutting_down=self._state.shutting_down,
            alchemy=self._utilities_alchemy_form_demand_provider(),
            jobs_pending_strip=len(tracker.jobs_pending_strip),
            strip_only_jobs_before_strip=strip_only_jobs,
            pre_annotation_candidates=pre_annotation_candidates,
            jobs_pending_annotation=len(tracker.jobs_pending_annotation),
        )

    def utilities_lane_demand(self) -> UtilitiesLaneDemandReason | None:
        """Return why the image-utilities lane should be up now, or None when no job needs it."""
        return utilities_lane_demand(self.utilities_lane_demand_inputs())

    def utilities_lane_will_serve(self) -> bool:
        """Return whether the image-utilities lane is up, coming up, or down by policy and startable on demand.

        A job that needs the lane may wait for it in any of these states, since the demand driver starts a lane
        that is down by policy on the tick after the job arrives. Down by policy means enabled, provisioned, not
        paused by a reclaim or residency owner, no start deferred for VRAM, no crash replacement under way and no
        demand start that failed outright. A crashed lane or one whose start was refused is not waited for, and
        neither is one whose next start waits out the start backoff after repeated start failures.
        """
        if not self.utilities_process_enabled() or not self.process_type_wanted(HordeProcessType.UTILITIES):
            return False
        if self._state.shutting_down or self._utilities_gpu_paused:
            return False
        if self._service_lane_start_held(HordeProcessType.UTILITIES):
            return False
        if self._utilities_processes_should_be_replaced:
            # An operator recycle ends in a fresh start through the demand gate. A crash replacement is not waited for.
            return self._utilities_replacement_intentional
        lanes = [info for info in self._process_map.values() if info.process_type is HordeProcessType.UTILITIES]
        if lanes:
            return any(info.is_process_alive() and not info.end_intended for info in lanes)
        if self._pending_gpu_start_key(HordeProcessType.UTILITIES, None) in self._pending_gpu_starts:
            return False
        if self._utilities_demand_start_attempted:
            return False
        return self._utilities_interpreter_available()

    def utilities_lane_start_deferred(self) -> bool:
        """Return whether the image-utilities lane is down by policy with its start deferred for VRAM headroom.

        The deferred start is retried by :meth:`drain_pending_gpu_starts` once the card has room, so a job already
        holding for the lane may keep waiting on its hold clock. The lane does not count as will-serve
        (:meth:`utilities_lane_will_serve`), which keeps the offers withheld while the card lacks room for it.
        """
        if not self.utilities_process_enabled() or not self.process_type_wanted(HordeProcessType.UTILITIES):
            return False
        if self._state.shutting_down or self._utilities_gpu_paused or self._utilities_processes_should_be_replaced:
            return False
        if any(info.process_type is HordeProcessType.UTILITIES for info in self._process_map.values()):
            return False
        return self._pending_gpu_start_key(HordeProcessType.UTILITIES, None) in self._pending_gpu_starts

    def start_utilities_processes(self) -> bool:
        """Start the dedicated image-utilities lane, if enabled, not already running, and needed.

        Every start of the lane comes through here (the boot bring-up, a deferred retry, the replacement's final
        start, the reclaim ladder's restore and the demand driver), so the demand check below is the single gate on
        whether a lane comes up.
        """
        # While a starved head holds the lane off the card this per-tick start hook must not resurrect it;
        # the owner's restore clears the pause and starts the lane directly.
        if self._utilities_gpu_paused:
            return False
        if not self.utilities_process_enabled() or not self.process_type_wanted(HordeProcessType.UTILITIES):
            return False

        if self._process_map.num_utilities_processes() > 0:
            return True

        # A lane that keeps dying before it reports ready waits out its start backoff, from any call site.
        if self._service_lane_start_held(HordeProcessType.UTILITIES):
            return False

        if not self._utilities_interpreter_available():
            # The probe logs the reason and the remedy once per process. This line only records the refusal.
            logger.debug("Not starting the image-utilities lane: its environment cannot run.")
            return False

        # An idle lane holds a CUDA context and spends tens of seconds of CPU priming its
        # annotators, and the reclaim ladder then stops it again for the next post-processing chain.
        if self.utilities_lane_demand() is None:
            return False

        lane_card = self._utilities_card()
        key = self._pending_gpu_start_key(HordeProcessType.UTILITIES, None)
        if key in self._pending_gpu_starts:
            return False
        can_start, defer_reason = self._gpu_start_has_headroom(
            lane_card.device_index,
            extra_required_mb=UTILITIES_PROCESS_EXPECTED_VRAM_MB,
        )
        if not can_start:
            self._defer_gpu_start(
                process_type=HordeProcessType.UTILITIES,
                process_id=None,
                device_index=lane_card.device_index,
                reason=f"image utilities lane start: {defer_reason}",
            )
            return False

        from worker_bootstrap import paths

        pid = self._allocate_inference_pid()
        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)
        child_env = self._build_utilities_child_env(lane_card)
        log_path = self._utilities_lane_log_path(pid)

        try:
            adapter = self._entry_points.utilities_adapter_factory(
                pid,
                self._process_message_queue,
                child_pipe_connection,
                self.num_processes_launched,
                device_index=lane_card.device_index,
                python_executable=str(paths.utilities_python()),
                child_env=child_env,
                log_path=log_path,
            )
            adapter.start()
        except Exception as e:
            logger.error(f"Failed to start the image utilities lane: {type(e).__name__} {e}")
            return False

        self._process_map[pid] = HordeProcessInfo(
            mp_process=adapter.handle,
            pipe_connection=pipe_connection,
            process_id=pid,
            process_type=HordeProcessType.UTILITIES,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            device_index=lane_card.device_index,
        )
        self._register_owned(self._process_map[pid])
        self._book_gpu_start(self._process_map[pid])

        self._utilities_pinned_card = lane_card.device_index
        self._utilities_left_down_logged = False

        # Log contract: analysis/log_signatures.py (utilities_lane_started).
        logger.info(f"Started image utilities process (id: {pid}, device_index: {lane_card.device_index})")
        self.num_processes_launched += 1
        self._note_auxiliary_lane_safety_sharing()
        return True

    def end_utilities_processes(self) -> None:
        """End any dedicated image-utilities processes.

        The child stays in the owned-PID registry until a reap confirms it dead (the replacement's
        :meth:`_end_replaced_children`, or the shutdown reap), so one that ignores the request is still found
        by the exit backstop.
        """
        for process_info in self._process_map.get_stoppable_utilities_processes():
            process_info.end_intended = True
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
            self._process_map.on_process_ending(process_id=process_info.process_id)

            logger.info(f"Ended image utilities process {process_info.process_id}")

    def _initiate_utilities_replacement(self) -> None:
        """Flag the image-utilities lane for replacement so the control loop's state machine restarts it."""
        if not self._utilities_processes_should_be_replaced and not self._utilities_replacement_intentional:
            self._utilities_unintended_replacements += 1
        self._utilities_processes_should_be_replaced = True

    @property
    def utilities_unintended_replacements(self) -> int:
        """Return how many times this session the image-utilities lane was replaced after a crash or a hang.

        A ladder pause and an operator recycle mark their replacement intentional and are not counted. A reader
        compares the count against the value it recorded earlier to check whether the lane crashed since then.
        """
        return self._utilities_unintended_replacements

    def _replace_all_utilities_process(self) -> None:
        """Replace the dedicated image-utilities process across control-loop ticks.

        Mirrors the post-processing lane's replacement state machine: enter the ending phase (covering a
        process that died while still ``PROCESS_STARTING``), wait for the old process to drain out of the
        map, then start a fresh one.
        """
        if self._automatic_replacement_is_parked() or not self._utilities_processes_should_be_replaced:
            return

        if not self._utilities_processes_ending:
            self._utilities_processes_ending = True
            if self._process_map.num_loaded_utilities_processes() > 0:
                self.end_utilities_processes()
            return

        if self._loaded_process_awaits_an_end_request(HordeProcessType.UTILITIES):
            self.end_utilities_processes()
            return

        if self._process_map.num_loaded_utilities_processes() == 0 and self._process_map.num_utilities_processes() > 0:
            self._end_replaced_children(HordeProcessType.UTILITIES)
            self._process_map.delete_utilities_processes()

        if (
            self._utilities_processes_ending
            and self._process_map.num_loaded_utilities_processes() == 0
            and self._process_map.num_utilities_processes() == 0
        ):
            if self._service_lane_start_held(HordeProcessType.UTILITIES):
                return
            self.start_utilities_processes()
            self._utilities_processes_ending = False
            self._utilities_processes_should_be_replaced = False
            if self._utilities_replacement_intentional:
                # A deliberate operator recycle, not a lane crash: keep it out of the recovery count so a
                # commit-charge reset is not read as a crash loop.
                self._utilities_replacement_intentional = False
            else:
                self._count_service_lane_replacement(HordeProcessType.UTILITIES)

    @property
    def utilities_processes_should_be_replaced(self) -> bool:
        """Whether the dedicated image-utilities lane is flagged for replacement."""
        return self._utilities_processes_should_be_replaced

    def reconcile_utilities_demand(self, *, pause_stranded: bool) -> UtilitiesDemandReconcile:
        """Start the image-utilities lane when a job needs it and no other path is bringing it up.

        Run once per control-loop tick. The lane starts with demand, no lane in the map, no pause, no replacement
        under way and no deferred start pending, so the lane comes up on the tick after a job arrives that only
        the lane can serve, whichever path the job arrived by. A start that fails outright is not retried until
        the demand lapses and returns.

        A reclaim-ladder pause that no saturation episode, post-processing borrow or recovery remedy still claims
        (``pause_stranded``, computed by the caller, which holds those owners) does not have a restore path left,
        and the pause check in :meth:`start_utilities_processes` refuses every start behind it. With demand present
        it is restored here.

        Args:
            pause_stranded: Whether the lane's current pause has outlived every owner that could restore it.

        Returns:
            The demand a start served this pass, and whether the lane is held down for want of demand.
        """
        if self._automatic_replacement_is_parked():
            return UtilitiesDemandReconcile()
        if self._process_map.num_utilities_processes() > 0:
            self._utilities_demand_start_attempted = False
            return UtilitiesDemandReconcile()

        inputs = self.utilities_lane_demand_inputs()
        reason = utilities_lane_demand(inputs)
        if reason is None:
            self._utilities_demand_start_attempted = False
            lane_serviceable = inputs.lane_available and not inputs.shutting_down
            return UtilitiesDemandReconcile(held_down=lane_serviceable and not self._utilities_gpu_paused)

        if self._utilities_gpu_paused:
            if not pause_stranded or self._utilities_pause_owner is not PauseOwner.RECLAIM_LADDER:
                return UtilitiesDemandReconcile()
            logger.warning(
                "Restoring a stranded image-utilities lane: the reclaim ladder stopped it, but no saturation "
                f"episode, post-processing borrow or recovery remedy still claims it, and a job needs it ({reason}).",
            )
            self.restore_utilities_off_gpu(owner=PauseOwner.RECLAIM_LADDER)
            started = self._process_map.num_utilities_processes() > 0
            return UtilitiesDemandReconcile(started_for=reason if started else None)

        if self._utilities_processes_should_be_replaced:
            return UtilitiesDemandReconcile()
        if self._pending_gpu_start_key(HordeProcessType.UTILITIES, None) in self._pending_gpu_starts:
            return UtilitiesDemandReconcile()
        if self._service_lane_start_held(HordeProcessType.UTILITIES):
            # The backoff is not a failed start, so the attempt flag stays clear and the start runs once it is over.
            return UtilitiesDemandReconcile()
        if self._utilities_demand_start_attempted:
            return UtilitiesDemandReconcile()
        self._utilities_demand_start_attempted = True
        if not self.start_utilities_processes():
            return UtilitiesDemandReconcile()
        return UtilitiesDemandReconcile(started_for=reason)

    def recycle_lane_process(self, process_info: HordeProcessInfo) -> bool:
        """Recycle one service lane through its end -> respawn machine to reset its host commit charge.

        The operator lever for a lane whose host commit charge has ballooned past what an in-process model
        unload can return: a lane accrues a permanent CUDA context and allocator arenas that only a process
        recycle frees (an in-process unload can leave a small resident set behind tens of GB of commit).
        Routes through the same per-lane replacement state machine a crash would (the ``_initiate_*`` flag
        consumed by the per-tick ``_replace_all_*``), so the fresh lane respawns through the boot ``start_*``
        path with coherent process-id and process-type bookkeeping and its slot id reused from the freed one.
        The recycle is marked intentional so its completion is not counted as a crash recovery nor fed to the
        crash-loop breaker. Any stage in flight on a COMPONENT/VAE lane is re-dispatched from held state by the
        disaggregation orchestrator once the replacement launch appears; an in-flight post-processing result is
        recorded known-lost and requeued by the replacement machine itself.

        Args:
            process_info: The lane process to recycle.

        Returns:
            True if a lane recycle was initiated, False if the process is not a recyclable service lane
            (safety and inference processes are handled by their own restart paths).
        """
        match process_info.process_type:
            case HordeProcessType.POST_PROCESS:
                self._post_process_replacement_intentional = True
                self._initiate_post_process_replacement()
            case HordeProcessType.COMPONENT:
                self._component_lane_replacement_intentional = True
                self._initiate_component_replacement()
            case HordeProcessType.VAE_LANE:
                self._vae_lane_replacement_intentional = True
                self._initiate_vae_lane_replacement()
            case HordeProcessType.UTILITIES:
                self._utilities_replacement_intentional = True
                self._initiate_utilities_replacement()
            case _:
                return False
        return True

    def _component_lane_enabled(self) -> bool:
        """Whether the dedicated text-encode service should run.

        Gated on pipeline disaggregation being enabled: the service is the encode stage of the
        disaggregated pipeline (it produces CONDITIONING for the UNet-only samplers), so it is spawned
        exactly when disaggregation is on.
        """
        return self._runtime_config.bridge_data.enable_pipeline_disaggregation

    def start_component_processes(self) -> bool:
        """Start the dedicated text-encode service, if disaggregation is enabled and it is not running."""
        if not self._component_lane_enabled() or not self.process_type_wanted(HordeProcessType.COMPONENT):
            return False

        # While a whole-card model holds the card the lane is deliberately kept off-GPU: this per-tick start
        # hook must not resurrect it until the residency restores and clears the pause.
        if self._component_gpu_paused:
            return False

        if self._process_map.num_component_processes() > 0:
            return True

        # A lane that keeps dying before it reports ready waits out its start backoff, from any call site.
        if self._service_lane_start_held(HordeProcessType.COMPONENT):
            return False

        bridge_data = self._runtime_config.bridge_data
        lane_card = self._post_process_card()
        key = self._pending_gpu_start_key(HordeProcessType.COMPONENT, None)
        if key in self._pending_gpu_starts:
            return False
        can_start, defer_reason = self._gpu_start_has_headroom(lane_card.device_index)
        if not can_start:
            self._defer_gpu_start(
                process_type=HordeProcessType.COMPONENT,
                process_id=None,
                device_index=lane_card.device_index,
                reason=f"component lane start: {defer_reason}",
            )
            return False

        pid = self._allocate_inference_pid()
        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)

        process = self._new_process(
            target=self._entry_points.component_entry_point,
            args=(
                pid,
                self._process_message_queue,
                child_pipe_connection,
                self._disk_lock,
                self.num_processes_launched,
            ),
            kwargs={
                "device_index": lane_card.device_index,
                "accelerator_kind": lane_card.mask_kind,
                "amd_gpu": self._amd_gpu,
                "directml": self._directml,
                "horde_model_names": list(bridge_data.image_models_to_load),
                "dry_run_skip_component_lane": bridge_data.dry_run_skip_inference,
                "cpu_thread_cap": self._child_cpu_thread_cap,
            },
        )
        process.start()

        self._process_map[pid] = HordeProcessInfo(
            mp_process=process,
            pipe_connection=pipe_connection,
            process_id=pid,
            process_type=HordeProcessType.COMPONENT,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            device_index=lane_card.device_index,
        )
        self._register_owned(self._process_map[pid])
        self._book_gpu_start(self._process_map[pid])

        logger.info(f"Started component lane (id: {pid}, device_index: {lane_card.device_index})")
        self.num_processes_launched += 1
        return True

    def end_component_processes(self) -> None:
        """End the dedicated component lane process (its publications are withdrawn as it exits).

        The child stays in the owned-PID registry until a reap confirms it dead (the replacement's
        :meth:`_end_replaced_children`, or the shutdown reap), so one that ignores the request is still found
        by the exit backstop.
        """
        for process_info in self._process_map.get_stoppable_component_processes():
            process_info.end_intended = True
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
            self._process_map.on_process_ending(process_id=process_info.process_id)
            logger.info(f"Ended component lane {process_info.process_id}")

    def _replace_all_component_process(self) -> None:
        """Replace the component lane across control-loop ticks (mirrors the post-processing state machine).

        Enter the ending phase (unconditionally, covering a lane that died while still PROCESS_STARTING), wait
        for the old process to drain out of the map, then start a fresh one. Unlike the post-processing lane
        there are no in-flight job results to account for: the lane serves no jobs, and consumers that lose a
        producer fall back to loading their own copies.
        """
        if self._automatic_replacement_is_parked() or not self._component_processes_should_be_replaced:
            return

        if not self._component_processes_ending:
            self._component_processes_ending = True
            if self._process_map.num_loaded_component_processes() > 0:
                self.end_component_processes()
            return

        if self._loaded_process_awaits_an_end_request(HordeProcessType.COMPONENT):
            self.end_component_processes()
            return

        if self._process_map.num_loaded_component_processes() == 0 and self._process_map.num_component_processes() > 0:
            self._end_replaced_children(HordeProcessType.COMPONENT)
            self._process_map.delete_component_processes()

        if (
            self._component_processes_ending
            and self._process_map.num_loaded_component_processes() == 0
            and self._process_map.num_component_processes() == 0
        ):
            if self._service_lane_start_held(HordeProcessType.COMPONENT):
                return
            self.start_component_processes()
            self._component_processes_ending = False
            self._component_processes_should_be_replaced = False
            if self._component_lane_replacement_intentional:
                # A deliberate whole-card pause (or its restore), not a lane crash: keep it out of the
                # recovery count so a burst of whole-card jobs cycling the lane is not read as a crash loop.
                self._component_lane_replacement_intentional = False
            else:
                self._count_service_lane_replacement(HordeProcessType.COMPONENT)

    def component_lane_enabled(self) -> bool:
        """Whether the dedicated component (text-encode) lane should run (public view of the config gate)."""
        return self._component_lane_enabled()

    def component_lane_card_index(self) -> int:
        """Return the device index the dedicated component lane is (or would be) pinned to."""
        return self._post_process_card().device_index

    @property
    def is_component_gpu_paused(self) -> bool:
        """Whether the dedicated component lane is being held off-GPU for a whole-card job."""
        return self._component_gpu_paused

    @property
    def component_pause_owner(self) -> PauseOwner | None:
        """Which initiator holds the component lane's off-GPU pause (None when it is not paused)."""
        return self._component_pause_owner

    @property
    def component_gpu_pause_count(self) -> int:
        """How many whole-card residency component-lane off-GPU pauses this manager initiated."""
        return self._component_gpu_pause_count

    @property
    def component_gpu_restore_count(self) -> int:
        """How many whole-card residency component-lane restores this manager initiated."""
        return self._component_gpu_restore_count

    def pause_component_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Stop the dedicated component lane so its CUDA context and text encoders free for a whole-card model.

        A no-op (returns False) when the lane is not enabled or is already paused. Otherwise records ``owner``
        as the pause holder (so only its restore path clears it), sets the override (which suppresses the
        per-tick restart in :meth:`start_component_processes`) and triggers the lane replacement state machine
        to end the running process; the intentional flag keeps that teardown out of the crash-recovery count.
        It stays stopped until :meth:`restore_component_off_gpu` is called by the same owner. The lane serves no
        jobs, so nothing in flight is stranded: while it is down, disaggregation dispatch demotes to monolithic
        (its liveness gates eligibility) rather than faulting.

        Args:
            owner: The subsystem initiating the pause; only this owner's restore path clears it.

        Returns:
            True if a pause was initiated, False if it was already paused or the lane is not enabled.
        """
        if not self._component_lane_enabled() or self._component_gpu_paused:
            return False
        self._component_gpu_paused = True
        self._component_pause_owner = owner
        self._component_gpu_pause_count += 1
        if self._process_map.num_component_processes() > 0:
            self._component_lane_replacement_intentional = True
            self._initiate_component_replacement()
        logger.info(
            f"{_pause_owner_phrase(owner)}: stopping the component lane to free its VRAM context.",
        )
        return True

    def restore_component_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Restart the dedicated component lane after its pausing owner has released the device.

        A no-op (returns False) when the lane is not currently paused, or when ``owner`` is not the initiator
        that holds the pause (a foreign owner must not lift another's hold). Otherwise clears the override and
        starts the lane directly, for the same reason :meth:`restore_vae_lane_off_gpu` does: the replacement
        state machine consumed its flag during the pause (its final start call was suppressed by the pause
        gate), and the bring-up callers are one-shot latches, so without this the lane would stay down for the
        rest of the session and disaggregation would remain demoted to monolithic.

        Args:
            owner: The subsystem requesting the restore; it must match the owner that initiated the pause.

        Returns:
            True if a restore was initiated, False if it was not paused or is held by a different owner.
        """
        if not self._component_gpu_paused or self._component_pause_owner is not owner:
            return False
        self._component_gpu_paused = False
        self._component_pause_owner = None
        self._component_gpu_restore_count += 1
        logger.info(f"{_pause_owner_phrase(owner)}: restarting the component lane after releasing the card.")
        self.start_component_processes()
        return True

    @post_process_processes_should_be_replaced.setter
    def post_process_processes_should_be_replaced(self, value: bool) -> None:
        self._post_process_processes_should_be_replaced = value

    def vae_lane_enabled(self) -> bool:
        """Whether the dedicated VAE lane should run.

        Gated on pipeline disaggregation being enabled: the lane is the VAE-encode/decode stage of the
        disaggregated pipeline (it produces the source LATENT for img2img and decodes the sampler's LATENT
        to final images), so it is spawned exactly when disaggregation is on.
        """
        return self._runtime_config.bridge_data.enable_pipeline_disaggregation

    def vae_lane_card_index(self) -> int:
        """Return the device index the dedicated VAE lane is (or would be) pinned to."""
        return self._post_process_card().device_index

    def start_vae_lane_processes(self) -> bool:
        """Start the dedicated VAE lane, if disaggregation is enabled and it is not already running."""
        if not self.vae_lane_enabled() or not self.process_type_wanted(HordeProcessType.VAE_LANE):
            return False

        # While a whole-card model holds the card the lane is deliberately kept off-GPU: this per-tick start
        # hook must not resurrect it until the residency restores and clears the pause.
        if self._vae_lane_gpu_paused:
            return False

        if self._process_map.num_vae_lane_processes() > 0:
            return True

        # A lane that keeps dying before it reports ready waits out its start backoff, from any call site.
        if self._service_lane_start_held(HordeProcessType.VAE_LANE):
            return False

        bridge_data = self._runtime_config.bridge_data
        lane_card = self._post_process_card()
        key = self._pending_gpu_start_key(HordeProcessType.VAE_LANE, None)
        if key in self._pending_gpu_starts:
            return False
        can_start, defer_reason = self._gpu_start_has_headroom(lane_card.device_index)
        if not can_start:
            self._defer_gpu_start(
                process_type=HordeProcessType.VAE_LANE,
                process_id=None,
                device_index=lane_card.device_index,
                reason=f"VAE lane start: {defer_reason}",
            )
            return False

        pid = self._allocate_inference_pid()
        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)

        process = self._new_process(
            target=self._entry_points.vae_lane_entry_point,
            args=(
                pid,
                self._process_message_queue,
                child_pipe_connection,
                self._disk_lock,
                self.num_processes_launched,
            ),
            kwargs={
                "device_index": lane_card.device_index,
                "accelerator_kind": lane_card.mask_kind,
                "amd_gpu": self._amd_gpu,
                "directml": self._directml,
                "dry_run_skip_vae_lane": bridge_data.dry_run_skip_inference,
                "cpu_thread_cap": self._child_cpu_thread_cap,
            },
        )
        process.start()

        self._process_map[pid] = HordeProcessInfo(
            mp_process=process,
            pipe_connection=pipe_connection,
            process_id=pid,
            process_type=HordeProcessType.VAE_LANE,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            device_index=lane_card.device_index,
        )
        self._register_owned(self._process_map[pid])
        self._book_gpu_start(self._process_map[pid])

        logger.info(f"Started VAE lane (id: {pid}, device_index: {lane_card.device_index})")
        self.num_processes_launched += 1
        return True

    def end_vae_lane_processes(self) -> None:
        """End any dedicated VAE lane processes.

        The child stays in the owned-PID registry until a reap confirms it dead (the replacement's
        :meth:`_end_replaced_children`, or the shutdown reap), so one that ignores the request is still found
        by the exit backstop.
        """
        for process_info in self._process_map.get_stoppable_vae_lane_processes():
            process_info.end_intended = True
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
            self._process_map.on_process_ending(process_id=process_info.process_id)
            logger.info(f"Ended VAE lane {process_info.process_id}")

    def _initiate_vae_lane_replacement(self) -> None:
        """Flag the VAE lane for replacement so the control loop's state machine restarts it."""
        self._vae_lane_processes_should_be_replaced = True

    def _replace_all_vae_lane_process(self) -> None:
        """Replace the dedicated VAE lane across control-loop ticks (mirrors the post-processing state machine).

        Enter the ending phase (unconditionally, covering a lane that died while still PROCESS_STARTING), wait
        for the old process to drain out of the map, then start a fresh one. Unlike the post-processing lane
        no parent-side known-lost set is drained: in-flight VAE stages are held by the disaggregation
        orchestrator, which re-dispatches an orphaned stage from held state once the replacement lane appears.
        """
        if self._automatic_replacement_is_parked() or not self._vae_lane_processes_should_be_replaced:
            return

        if not self._vae_lane_processes_ending:
            self._vae_lane_processes_ending = True
            if self._process_map.num_loaded_vae_lane_processes() > 0:
                self.end_vae_lane_processes()
            return

        if self._loaded_process_awaits_an_end_request(HordeProcessType.VAE_LANE):
            self.end_vae_lane_processes()
            return

        if self._process_map.num_loaded_vae_lane_processes() == 0 and self._process_map.num_vae_lane_processes() > 0:
            self._end_replaced_children(HordeProcessType.VAE_LANE)
            self._process_map.delete_vae_lane_processes()

        if (
            self._vae_lane_processes_ending
            and self._process_map.num_loaded_vae_lane_processes() == 0
            and self._process_map.num_vae_lane_processes() == 0
        ):
            if self._service_lane_start_held(HordeProcessType.VAE_LANE):
                return
            self.start_vae_lane_processes()
            self._vae_lane_processes_ending = False
            self._vae_lane_processes_should_be_replaced = False
            if self._vae_lane_replacement_intentional:
                # A deliberate whole-card pause (or its restore), not a lane crash: keep it out of the
                # recovery count so a burst of whole-card jobs cycling the lane is not read as a crash loop.
                self._vae_lane_replacement_intentional = False
            else:
                self._count_service_lane_replacement(HordeProcessType.VAE_LANE)

    @property
    def vae_lane_processes_should_be_replaced(self) -> bool:
        """Whether the dedicated VAE lane is flagged for replacement."""
        return self._vae_lane_processes_should_be_replaced

    @vae_lane_processes_should_be_replaced.setter
    def vae_lane_processes_should_be_replaced(self, value: bool) -> None:
        self._vae_lane_processes_should_be_replaced = value

    @property
    def is_vae_lane_gpu_paused(self) -> bool:
        """Whether the dedicated VAE lane is being held off-GPU for a whole-card job."""
        return self._vae_lane_gpu_paused

    @property
    def vae_lane_pause_owner(self) -> PauseOwner | None:
        """Which initiator holds the VAE lane's off-GPU pause (None when it is not paused)."""
        return self._vae_lane_pause_owner

    @property
    def vae_lane_gpu_pause_count(self) -> int:
        """How many whole-card residency VAE-lane off-GPU pauses this manager initiated."""
        return self._vae_lane_gpu_pause_count

    @property
    def vae_lane_gpu_restore_count(self) -> int:
        """How many whole-card residency VAE-lane restores this manager initiated."""
        return self._vae_lane_gpu_restore_count

    def pause_vae_lane_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Stop the dedicated VAE lane so its CUDA context and models free for a whole-card model.

        A no-op (returns False) when the lane is not enabled or is already paused. Otherwise records ``owner``
        as the pause holder (so only its restore path clears it), sets the override (which suppresses the
        per-tick restart in :meth:`start_vae_lane_processes`) and triggers the lane replacement state machine to
        end the running process; the intentional flag keeps that teardown out of the crash-recovery count. Like
        the post-processing lane it stays stopped until :meth:`restore_vae_lane_off_gpu` is called by the same
        owner. Any VAE stage in flight on the lane is re-dispatched from held state by the disaggregation
        orchestrator once a replacement lane appears.

        Args:
            owner: The subsystem initiating the pause; only this owner's restore path clears it.

        Returns:
            True if a pause was initiated, False if it was already paused or the lane is not enabled.
        """
        if not self.vae_lane_enabled() or self._vae_lane_gpu_paused:
            return False
        self._vae_lane_gpu_paused = True
        self._vae_lane_pause_owner = owner
        self._vae_lane_gpu_pause_count += 1
        if self._process_map.num_vae_lane_processes() > 0:
            self._vae_lane_replacement_intentional = True
            self._initiate_vae_lane_replacement()
        logger.info(
            f"{_pause_owner_phrase(owner)}: stopping the VAE lane to free its VRAM context.",
        )
        return True

    def restore_vae_lane_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Restart the dedicated VAE lane after its pausing owner has released the device.

        A no-op (returns False) when the lane is not currently paused, or when ``owner`` is not the initiator
        that holds the pause (a foreign owner must not lift another's hold). Otherwise clears the override and
        starts the lane directly, for the same reason :meth:`restore_post_process_off_gpu` does: the replacement
        state machine consumed its flag during the pause (its final start call was suppressed by the pause
        gate), and the bring-up callers are one-shot latches, so without this the lane would stay down for the
        rest of the session and every VAE stage would queue against a lane that never returns.

        Args:
            owner: The subsystem requesting the restore; it must match the owner that initiated the pause.

        Returns:
            True if a restore was initiated, False if it was not paused or is held by a different owner.
        """
        if not self._vae_lane_gpu_paused or self._vae_lane_pause_owner is not owner:
            return False
        self._vae_lane_gpu_paused = False
        self._vae_lane_pause_owner = None
        self._vae_lane_gpu_restore_count += 1
        logger.info(f"{_pause_owner_phrase(owner)}: restarting the VAE lane after releasing the card.")
        self.start_vae_lane_processes()
        return True

    def start_download_process(self) -> None:
        """Start the singleton background download process, if not already running.

        The download process lives outside the process map (it serves no jobs and must not be
        swept up by the hung-process logic); its messages are routed by its reserved process id.
        """
        if self._download_process_info is not None:
            return
        if not self.process_type_wanted(HordeProcessType.DOWNLOAD):
            return

        bridge_data = self._runtime_config.bridge_data
        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)

        process = self._new_process(
            target=self._entry_points.download_entry_point,
            args=(
                DOWNLOAD_PROCESS_ID,
                self._process_message_queue,
                child_pipe_connection,
                self._disk_lock,
                self._download_bandwidth_semaphore,
                self.num_processes_launched,
            ),
            kwargs={
                "nsfw": bridge_data.nsfw,
                "allow_lora": bridge_data.allow_lora,
                "allow_controlnet": bridge_data.allow_controlnet,
                "allow_sdxl_controlnet": bridge_data.allow_sdxl_controlnet,
                "fetch_needs": bridge_data.auxiliary_fetch_needs,
                "purge_loras": bridge_data.purge_loras_on_download,
                "amd_gpu": self._amd_gpu,
                "directml": self._directml,
                "rate_limit_kbps": bridge_data.download_rate_limit_kbps,
                "paused": bridge_data.downloads_paused,
                "max_parallel_downloads": bridge_data.download_max_parallel_downloads,
                "per_host_concurrency": bridge_data.download_per_host_concurrency,
                "connections_per_file": bridge_data.download_connections_per_file,
                "priority_policy": bridge_data.download_priority_policy,
            },
        )
        process.start()

        self._download_process_info = HordeProcessInfo(
            mp_process=process,
            pipe_connection=pipe_connection,
            process_id=DOWNLOAD_PROCESS_ID,
            process_type=HordeProcessType.DOWNLOAD,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            capabilities=WorkerCapability(0),
        )
        self._register_owned(self._download_process_info)
        self.num_processes_launched += 1
        logger.info("Started background download process")

    def request_downloads(
        self,
        model_names: list[str],
        *,
        download_aux: bool = False,
        desired_image_models: list[str] | None = None,
    ) -> None:
        """Ask the download process to ensure the given image models are present on disk.

        ``desired_image_models``, when given, is the authoritative configured image-model set: the
        download process prunes any queued/in-flight download not in it (so a config edit that removes a
        model stops it downloading). A reconcile-only request (a removal with nothing new to fetch) is
        still sent, hence this does not short-circuit when only ``desired_image_models`` is set.
        """
        if self._download_process_info is None:
            logger.warning("Cannot request downloads: no download process is running")
            return
        if not model_names and not download_aux and desired_image_models is None:
            return
        self._download_process_info.safe_send_message(
            HordeDownloadControlMessage(
                model_names=list(model_names),
                download_aux=download_aux,
                desired_image_models=desired_image_models,
            ),
        )

    def request_aux_prefetch(self, entries: list[AuxPrefetchEntry], pins: list[AuxModelRef]) -> None:
        """Ask the download process to prefetch a popped job's LoRAs/TIs and apply the eviction-pin set.

        A no-op when no download process is running or there is nothing to fetch. Pins ride along on every
        request so the still-referenced auxiliary files stay protected from eviction while their jobs wait to
        dispatch; a request is therefore sent whenever there are entries, even if the pin set is unchanged.
        """
        if self._download_process_info is None:
            logger.warning("Cannot request aux prefetch: no download process is running")
            return
        if not entries:
            return
        self._download_process_info.safe_send_message(
            HordeAuxPrefetchControlMessage(entries=entries, pins=pins),
        )

    def request_aux_pin_update(self, pins: list[AuxModelRef]) -> None:
        """Send a pins-only eviction update (no entries) to the download process.

        The edge-triggered companion to :meth:`request_aux_prefetch`: pins normally ride on entry-bearing
        requests, so between pops a completed job's files would stay pinned until the next fetch. This lets the
        coordinator push the current pin set the moment it changes, including shrinking it to empty once no
        tracked job references any auxiliary file. A no-op when no download process is running. The caller
        coalesces on change, so this is never sent for an unchanged set.
        """
        if self._download_process_info is None:
            return
        self._download_process_info.safe_send_message(
            HordeAuxPrefetchControlMessage(entries=[], pins=pins),
        )

    def set_download_controls(
        self,
        *,
        paused: bool | None = None,
        rate_limit_kbps: int | None = None,
        max_parallel_downloads: int | None = None,
        per_host_concurrency: int | None = None,
        connections_per_file: int | None = None,
        priority_policy: DownloadPriorityPolicy | None = None,
    ) -> None:
        """Forward live download controls (pause/bandwidth/parallelism/queue order) to the download process.

        Used by both the config-reload path and the supervisor pause/resume/rate/order commands. A ``None``
        argument leaves that control unchanged; ``rate_limit_kbps`` of 0 (or negative) clears the cap.
        No-op if no download process is running, or if every argument is ``None``.
        """
        if self._download_process_info is None:
            return
        controls = (
            paused,
            rate_limit_kbps,
            max_parallel_downloads,
            per_host_concurrency,
            connections_per_file,
            priority_policy,
        )
        if all(arg is None for arg in controls):
            return
        self._download_process_info.safe_send_message(
            HordeDownloadControlMessage(
                model_names=[],
                download_aux=False,
                set_paused=paused,
                set_rate_limit_kbps=rate_limit_kbps,
                set_max_parallel_downloads=max_parallel_downloads,
                set_per_host_concurrency=per_host_concurrency,
                set_connections_per_file=connections_per_file,
                set_priority_policy=priority_policy,
            ),
        )

    def set_download_gating(
        self,
        *,
        nsfw: bool | None = None,
        allow_lora: bool | None = None,
        allow_controlnet: bool | None = None,
        allow_sdxl_controlnet: bool | None = None,
        fetch_needs: AuxiliaryFetchNeeds | None = None,
        purge_loras: bool | None = None,
    ) -> None:
        """Forward changed download-gating flags to the download process, applied live (no restart).

        These gate which auxiliary categories the download process fetches (and the nsfw/purge behaviour of
        the default-LoRa pass). They were once construction-time only, so a change to them restarted the
        process; the download process now applies them live and re-arms its one-shot aux pass when a category
        is newly enabled. A ``None`` argument leaves that flag unchanged; a no-op if no download process is
        running or every argument is ``None``.
        """
        if self._download_process_info is None:
            return
        gating = (nsfw, allow_lora, allow_controlnet, allow_sdxl_controlnet, fetch_needs, purge_loras)
        if all(arg is None for arg in gating):
            return
        self._download_process_info.safe_send_message(
            HordeDownloadControlMessage(
                model_names=[],
                download_aux=False,
                set_nsfw=nsfw,
                set_allow_lora=allow_lora,
                set_allow_controlnet=allow_controlnet,
                set_allow_sdxl_controlnet=allow_sdxl_controlnet,
                set_fetch_needs=fetch_needs,
                set_purge_loras=purge_loras,
            ),
        )

    def broadcast_reload_model_database(self) -> None:
        """Tell every subprocess to reload its model managers' references from disk (no download).

        Sent after the parent refreshes the on-disk reference, or after the download process reports
        new LoRa/TI availability, so inference and download subprocesses pick up the changes live
        without a restart. Subprocesses never download references; they only re-read the parent's files.
        """
        message = HordeControlMessage(control_flag=HordeControlFlag.RELOAD_MODEL_DATABASE)
        for process_info in self._process_map.get_inference_processes():
            process_info.safe_send_message(message)
        # The post-processing lane resolves upscalers and face fixers from the same references, so a model
        # the download process just placed is visible to it only after it reloads too.
        for process_info in self._process_map.get_post_process_processes():
            process_info.safe_send_message(message)
        if self._download_process_info is not None:
            self._download_process_info.safe_send_message(message)

    def end_download_process(self) -> None:
        """Stop the background download process, if running."""
        if self._download_process_info is None:
            return
        with contextlib.suppress(BrokenPipeError):
            self._download_process_info.safe_send_message(
                HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS),
            )
        try:
            self._join_while_draining(self._download_process_info.mp_process, timeout=1.0)
            if self._download_process_info.mp_process.is_alive():
                self._signal_child_between_frames(self._download_process_info.mp_process)
        except Exception as e:
            logger.debug(f"Failed to stop download process: {e}")
        if self._download_process_info.mp_process.is_alive():
            logger.error(
                "Download process remained alive after its shutdown kill; retaining it for the exit backstop."
            )
            return
        self._forget_owned(self._download_process_info)
        self._download_process_info = None

    def reap_all_processes_for_shutdown(self) -> bool:
        """Signal, kill if necessary, and reap every child before the worker interpreter exits.

        The normal drain sends lane-specific ``END_PROCESS`` messages over several control-loop ticks. This
        final pass deliberately covers the complete process map plus the out-of-map download child, so a new
        lane or an interrupted earlier send cannot leave a non-daemon multiprocessing child for Python's
        unbounded interpreter-exit finalizer to join. All children receive their graceful signal first, then
        share one bounded join deadline; stragglers are killed and joined once more.

        The status queue is drained while the deadline runs. A child's interpreter exit joins the feeder thread
        of every queue it has put to, and that thread cannot finish until the pipe has taken its buffered
        bytes; the pipe holds a few kilobytes, and the control loop that normally reads it is parked in this
        method. Left undrained, a child that has already left its main loop and reported ``PROCESS_ENDED``
        sits in interpreter exit until the deadline kills it. What is drained is discarded: the map is cleared
        below and nothing acts on a message from a child the worker is exiting past.

        Returns:
            True only when every known child was confirmed dead and its ownership record was removed.
        """
        process_infos = list(self._process_map.values())
        if self._download_process_info is not None:
            process_infos.append(self._download_process_info)

        for process_info in process_infos:
            process_info.end_intended = True
            with contextlib.suppress(BrokenPipeError, EOFError, OSError, ValueError):
                process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))

        join_deadline = time.monotonic() + ALL_PROCESS_SHUTDOWN_REAP_GRACE_SECONDS
        for process_info in process_infos:
            try:
                while True:
                    self._discard_status_queue_backlog()
                    remaining = join_deadline - time.monotonic()
                    process_info.mp_process.join(
                        timeout=min(_SHUTDOWN_REAP_DRAIN_INTERVAL_SECONDS, max(0.0, remaining)),
                    )
                    if remaining <= 0.0 or not process_info.mp_process.is_alive():
                        break
            except Exception as join_error:  # noqa: BLE001 - teardown must continue across every child
                logger.debug(f"Failed to join process {process_info.process_id} during shutdown: {join_error}")

        for process_info in process_infos:
            try:
                if process_info.mp_process.is_alive():
                    logger.warning(
                        f"Process {process_info.process_id} ({process_info.process_type.name}) did not exit "
                        "gracefully; killing it before worker exit.",
                    )
                    process_info.mp_process.kill()
                    process_info.mp_process.join(timeout=ALL_PROCESS_SHUTDOWN_KILL_JOIN_SECONDS)
            except Exception as kill_error:  # noqa: BLE001 - retain ownership so the atexit backstop can retry
                logger.error(f"Failed to kill and reap process {process_info.process_id}: {kill_error}")

        survivors = [process_info for process_info in process_infos if process_info.mp_process.is_alive()]
        survivor_ids = {id(process_info) for process_info in survivors}
        for process_info in process_infos:
            if id(process_info) not in survivor_ids:
                self._forget_owned(process_info)

        if survivors:
            logger.error(
                "Worker teardown could not reap child process(es): "
                + ", ".join(f"{info.process_id}/{info.process_type.name}" for info in survivors),
            )
            return False

        self._process_map.clear()
        self._horde_model_map.root.clear()
        self._download_process_info = None
        self._kill_owned_outside_the_map()
        self.neutralize_message_queue_feeder()
        return True

    def _kill_owned_outside_the_map(self) -> None:
        """Kill every child still in the owned-PID registry, then clear it, once the map's children are reaped.

        A record left at this point belongs to a child the map no longer holds, such as a replaced child whose
        kill failed. Clearing the registry without killing it would drop the only record of that process, and
        a front end that drives the main loop directly never runs the atexit backstop to catch it later.
        """
        if self._owned_registry is None:
            return
        killed = self._owned_registry.kill_all_owned()
        if killed:
            logger.warning(f"Killed {len(killed)} owned child process(es) no longer in the process map: {killed}")
        self._owned_registry.clear()

    def restart_download_process(self) -> None:
        """Stop and restart the download process (a hard reset that re-reads the current bridge data).

        The download-gating flags (nsfw / allow_lora / allow_controlnet / allow_post_processing / purge) are
        now applied live via :meth:`set_download_gating`, so a config change to them no longer needs this.
        It remains for the cases that genuinely need a fresh process (e.g. a structural restart).
        """
        self.end_download_process()
        self.start_download_process()

    def _compute_cpu_thread_cap(self) -> int | None:
        """Compute each GPU-bearing child's startup share of the host CPU threads.

        Every child sizes its OpenMP/MKL pools to the whole machine by default, so a fleet of them
        oversubscribes the host several times over. The host is not idle while the GPU works: SDE samplers
        drive their torchsde Brownian-tree noise on it every step, and an off-GPU safety check is pure CPU
        work queued behind them, so the oversubscription costs sampling throughput and starves safety. The
        host is divided evenly among the children that compete for it (the planned inference slots, the
        safety process, and one per enabled lane), with a floor of two threads so a small host still leaves
        each child a usable pool.

        A worker with a single inference slot has nothing to divide, so it keeps the untouched defaults.
        The result is cached once during lifecycle construction: thread-pool environment variables are read
        at child import time and cannot be changed coherently in children that are already running, so later
        topology refreshes must not give replacement children a different share from their surviving peers.
        """
        if self._max_inference_processes <= 1:
            return None
        host_threads = os.cpu_count()
        if host_threads is None:
            return None
        enabled_lanes = sum(
            1
            for lane_enabled in (
                self.post_process_lane_enabled(),
                self.vae_lane_enabled(),
                self._component_lane_enabled(),
            )
            if lane_enabled
        )
        gpu_children = self._max_inference_processes + 1 + enabled_lanes
        return max(2, host_threads // gpu_children)

    def _device_for_new_process(self) -> int:
        """Pick the card a newly-spawned inference process should run on.

        Fills each driven card up to its ``target_process_count`` (lowest index first), so the initial
        spawn distributes processes across cards in proportion to their per-card config. When every card is
        already at target (e.g. a runtime scale-up beyond the configured count) it falls back to the lowest
        index. On a single-GPU host this is always that one card.
        """
        if not self._card_runtimes:
            return 0
        counts: dict[int, int] = {}
        for process_info in self._process_map.values():
            if process_info.process_type is HordeProcessType.INFERENCE:
                counts[process_info.device_index] = counts.get(process_info.device_index, 0) + 1
        for pending in self._pending_gpu_starts.values():
            if pending.process_type is HordeProcessType.INFERENCE:
                counts[pending.device_index] = counts.get(pending.device_index, 0) + 1
        for index in sorted(self._card_runtimes):
            if counts.get(index, 0) < self._card_runtimes[index].target_process_count:
                return index
        return min(self._card_runtimes)

    def start_auxiliary_lanes(self) -> None:
        """Start every auxiliary lane that is enabled, wanted and not already running.

        The lanes ride the same readiness gates as the inference pool (their models live in the same on-disk
        cache), and an alchemy-only worker needs them without any inference process, so they are one
        bring-up of their own. Each start is a no-op when its lane is disabled or already up.
        """
        self.start_post_process_processes()
        self.start_component_processes()
        self.start_vae_lane_processes()
        self.start_utilities_processes()

    def start_inference_processes(self) -> None:
        """Start the auxiliary lanes, then the inference processes configured across every driven card."""
        self.start_auxiliary_lanes()
        if not self.process_type_wanted(HordeProcessType.INFERENCE):
            return

        pending_inference_starts = sum(
            1 for pending in self._pending_gpu_starts.values() if pending.process_type is HordeProcessType.INFERENCE
        )
        num_processes_to_start = (
            self._max_inference_processes - self._process_map.num_inference_processes() - pending_inference_starts
        )

        if num_processes_to_start < 0:
            logger.critical(
                f"There are already {self._process_map.num_inference_processes()} inference processes running, but "
                f"max_inference_processes is set to {self._max_inference_processes}",
            )
            raise ValueError("num_processes_to_start cannot be less than 0")

        for i in range(num_processes_to_start):
            # Allocate through the shared helper (lowest free slot from 1 upward) so the reserved safety slot
            # 0 is never taken and ids stay stable across scale cycles. A ``len(map)``-based id would grab 0
            # when the inference pool starts before the safety pool, colliding with the safety process.
            pid = self._allocate_inference_pid()
            started = self._request_inference_process_start(
                pid,
                device_index=self._device_for_new_process(),
                reason="initial inference pool start",
            )

            if started:
                logger.info(f"Started inference process (id: {pid})")
            else:
                logger.info(f"Deferred inference process start (id: {pid})")

            if i == 0 and started:
                time.sleep(4)

    def _start_inference_process(self, pid: int, *, device_index: int = 0) -> HordeProcessInfo:
        """Starts an inference process.

        :param pid: process ID to assign to the process
        :param device_index: stable index of the GPU this process is assigned to (0 on a single-GPU host)
        :return: The new HordeProcessInfo
        """
        bridge_data = self._runtime_config.bridge_data
        # A card whose index is not in the plan (e.g. an unexpected device_index) falls back to the lowest
        # configured card so a spawn never fails on a missing key; single-GPU always resolves to card 0.
        card = self._card_runtimes.get(device_index) or self._card_runtimes[min(self._card_runtimes)]
        # Log contract: analysis/log_signatures.py (inference_lane_started).
        logger.info(f"Starting inference process on PID {pid} (device {card.device_index})")
        vram_heavy_models = any_offered_model_wants_whole_card(card.config.image_models_to_load)

        # DirectML has no env-var device mask (unlike CUDA/ROCm/XPU); a process is pinned to a DirectML
        # adapter only by its ``--directml=N`` comfy arg. When this worker drives several DirectML cards
        # (mask_kind 'directml'), each process must target its own adapter index. The legacy explicit
        # ``--directml=N`` flag stays authoritative as a single-device selection: when it is set
        # (self._directml is not None) it is passed through unchanged for every process.
        directml_index = self._directml
        if card.mask_kind == "directml" and self._directml is None:
            directml_index = card.device_index

        # Under the clearance lease each child owns its own clearance handshake: the parent creates the child's
        # clearance semaphore held-empty (its single permit acquired now, so the child blocks until the parent
        # clears it) and a done semaphore the child signals on release, wraps them in a picklable proxy shared
        # into the child by spawn inheritance, and registers it with the card's controller so the parent can
        # grant and observe this child specifically. Three shared floats beside them store the device free each
        # grant was admitted against, the time of the reading behind it, and the activation reserve its window was
        # priced with. When the lease is disabled no proxy is created and the child gets None. Under two-phase
        # clearance the child also gets a stage semaphore, held empty the same way, with its own set of figures,
        # so its weight upload can be granted ahead of its sample window. Without one the child's stage view is
        # None and hordelib loads inside the sample permit.
        gpu_sampling_lease: ClearanceLeaseProxy | None = None
        if self._gpu_sampling_lease_enabled:
            clearance_semaphore = BoundedSemaphore_MultiProcessing(1, ctx=self._ctx)
            clearance_semaphore.acquire(block=False)  # hold it empty: the child waits for the parent's grant
            done_semaphore = Semaphore(0, ctx=self._ctx)
            stage_semaphore = None
            staged_device_free = None
            staged_sampling_reserve = None
            staged_device_free_at = None
            if self._gpu_sampling_lease_two_phase:
                stage_semaphore = BoundedSemaphore_MultiProcessing(1, ctx=self._ctx)
                stage_semaphore.acquire(block=False)
                staged_device_free = self._ctx.Value("d", math.nan)
                staged_sampling_reserve = self._ctx.Value("d", math.nan)
                staged_device_free_at = self._ctx.Value("d", math.nan)
            gpu_sampling_lease = ClearanceLeaseProxy(
                clearance=clearance_semaphore,
                done=done_semaphore,
                cleared_device_free=self._ctx.Value("d", math.nan),
                stage=stage_semaphore,
                staged_device_free=staged_device_free,
                cleared_sampling_reserve=self._ctx.Value("d", math.nan),
                staged_sampling_reserve=staged_sampling_reserve,
                cleared_device_free_at=self._ctx.Value("d", math.nan),
                staged_device_free_at=staged_device_free_at,
            )
            self._clearance_proxy_registrar(card.device_index, pid, gpu_sampling_lease)

        pipe_connection, child_pipe_connection = self._ctx.Pipe(duplex=True)
        process = self._new_process(
            target=self._entry_points.inference_entry_point,
            args=(
                pid,
                self._process_message_queue,
                child_pipe_connection,
                card.inference_semaphore,
                self._disk_lock,
                card.vae_decode_semaphore,
                self.num_processes_launched,
            ),
            kwargs={
                "device_index": card.device_index,
                "accelerator_kind": card.mask_kind,
                "amd_gpu": self._amd_gpu,
                "directml": directml_index,
                "vram_heavy_models": vram_heavy_models,
                "dry_run_skip_inference": bridge_data.dry_run_skip_inference,
                "dry_run_inference_delay": bridge_data.dry_run_inference_delay,
                "gpu_sampling_lease": gpu_sampling_lease,
                # An alchemist-only worker (no image models configured, e.g. a CPU install) must not
                # treat an empty image-model database as a fatal error in the child.
                "expect_image_models": bool(card.config.image_models_to_load),
                "legacy_comfy_vram_unload": bridge_data.legacy_comfy_vram_unload,
                "cpu_thread_cap": self._child_cpu_thread_cap,
            },
        )
        process.start()
        process_info = HordeProcessInfo(
            mp_process=process,
            pipe_connection=pipe_connection,
            process_id=pid,
            process_type=HordeProcessType.INFERENCE,
            last_process_state=HordeProcessState.PROCESS_STARTING,
            process_launch_identifier=self.num_processes_launched,
            device_index=card.device_index,
        )
        self._process_map[pid] = process_info
        self._register_owned(process_info)
        self._book_gpu_start(process_info)
        self.num_processes_launched += 1
        return process_info

    def _allocate_inference_pid(self) -> int:
        """Return the lowest inference process id not currently in use.

        Allocation starts at 1: slot ``SAFETY_PROCESS_ID`` (0) is reserved for the safety process by
        convention, so an inference process never occupies it even when the inference pool starts before the
        safety pool. Slot ids are reused once freed, so this stays stable across scale-down/scale-up cycles
        (a ``len(map)``-based scheme would collide after removing a non-last slot). The download process lives
        outside the map at its own reserved id, so it never participates here.
        """
        used = set(self._process_map.keys())
        used.update(
            pending.process_id
            for pending in self._pending_gpu_starts.values()
            if pending.process_type is HordeProcessType.INFERENCE and pending.process_id is not None
        )
        pid = SAFETY_PROCESS_ID + 1
        while pid in used:
            pid += 1
        return pid

    def refresh_max_inference_processes(self) -> None:
        """Recompute the worker-wide inference-process ceiling from the current per-card targets and publish it.

        The ceiling is summed once at construction; call this after the shared ``card_runtimes`` targets are
        changed at runtime (a slot retired or restored, the CPU-only cap) so the worker-wide scale bound and
        every cached copy of it agree with the new plan. The copies are updated through the one listener
        (:meth:`set_max_inference_processes_listener`), so no reader recomputes the sum on its own.
        """
        self._max_inference_processes = sum(card.target_process_count for card in self._card_runtimes.values())
        if self._max_inference_processes_listener is not None:
            self._max_inference_processes_listener(self._max_inference_processes)

    def resize_card_target(self, device_index: int, target_count: int) -> None:
        """Replace a drained card's target after its concurrency gates have been resized."""
        card = self._card_runtimes[device_index]
        self._card_runtimes[device_index] = replace(card, target_process_count=target_count)
        self._retired_inference_slots_by_device.pop(device_index, None)
        self._retired_slot_room_since_by_device.pop(device_index, None)
        self.refresh_max_inference_processes()
        self.scale_inference_processes(target_count, device_index=device_index)

    def set_max_inference_processes_listener(self, listener: Callable[[int], None]) -> None:
        """Register a callback for ceiling updates from :meth:`refresh_max_inference_processes`."""
        self._max_inference_processes_listener = listener

    def cap_inference_targets(self, *, per_card_limit: int) -> bool:
        """Mutate each card's inference target down to at most ``per_card_limit``, refreshing the ceiling.

        Each card keeps the smaller of its current target and the limit, so a card whose slot was retired is
        not raised back to the limit by the cap: its target already reflects that the card could not start the
        lane. The retired-slot record is kept, and :meth:`restore_retired_inference_slots` stands down for as
        long as the reason for the cap (a runtime CPU-only build) holds.

        Returns:
            True if any card's target was lowered.
        """
        lowered = False
        for index, card in list(self._card_runtimes.items()):
            if card.target_process_count > per_card_limit:
                self._card_runtimes[index] = replace(card, target_process_count=per_card_limit)
                lowered = True
        if lowered:
            self.refresh_max_inference_processes()
        return lowered

    def scale_inference_processes(
        self,
        target_count: int,
        *,
        device_index: int | None = None,
        protected_model: str | None = None,
        pressure_shortfall_mb: float | None = None,
        spared_process_id: int | None = None,
    ) -> int:
        """Grow or shrink the running inference processes toward ``target_count``.

        Growth spawns fresh processes (bounded by the launched-process ceiling). Shrink ends idle
        processes, preferring ones not holding a model needed by queued work, and removes them from
        the process map; busy processes are never killed, so the effective count may not reach the
        target in one call. Used by the benchmark to stage processes on demand and as a memory/VRAM
        pressure lever.

        Args:
            target_count: The desired inference-process count for the scoped pool.
            device_index: When given, grow/shrink only that card's pool toward ``target_count``; new
                processes spawn on that card and only idle processes on that card are stopped (the per-card
                lever a whole-card residency uses to reduce one card's live contexts on a multi-GPU host).
                When None, the worker-wide pool, bounded by the launched-process ceiling (the single-GPU /
                benchmark behaviour, unchanged).
            protected_model: When set, this shrink is a whole-card residency collapsing to sole residency
                for that model, so the usual "spare any process whose model is queued" protection is dropped:
                whole-card residency means the heavy head owns the card and the queued siblings deliberately
                wait (their models reload once the head drains, see
                :meth:`InferenceScheduler._restore_siblings_after_whole_card`). Only the residency holder (the
                process the head is staged/resident on) is spared; otherwise a sibling holding a model queued
                *behind* the head pins the count above the target and the residency can never converge, wedging
                the queue. Busy processes are still never killed (the victim selection skips them), so live work
                is unaffected. The one exception is a sibling that holds only a completed preload, which is
                stoppable. The preload predicts a dispatch, and the held residency withholds that dispatch, so the
                sibling holds a context on the card for nothing the residency can use. Leave None for the ordinary
                benchmark / pressure shrink.
            pressure_shortfall_mb: When set, choose the smallest idle victim that can plausibly clear this
                RAM shortfall before falling back to the usual first eligible victim. This keeps a small RAM
                dip from tearing down a much larger model-holding process when a smaller idle context suffices.
            spared_process_id: A slot the caller has already committed to and this shrink may not take,
                excluded from victim selection alongside every busy process. ``protected_model`` cannot cover
                it: a head that is not staged anywhere yet has no lane carrying its model, so the empty idle
                slot chosen to load it into is a legal victim of the very scale-down its own residency ordered.
                Leave None when the caller holds no slot.

        Returns:
            The number of inference processes after scaling (scoped to ``device_index`` when given).
        """
        if device_index is None:
            ceiling = self._max_inference_processes
            current = self._process_map.num_loaded_inference_processes()
        else:
            card = self._card_runtimes.get(device_index)
            ceiling = card.target_process_count if card is not None else self._max_inference_processes
            current = self._process_map.num_loaded_inference_processes(device_index=device_index)
        current += sum(
            1
            for pending in self._pending_gpu_starts.values()
            if pending.process_type is HordeProcessType.INFERENCE
            and (device_index is None or pending.device_index == device_index)
        )
        target = max(0, min(target_count, ceiling))

        if target > current:
            for _ in range(target - current):
                pid = self._allocate_inference_pid()
                new_process_device = device_index if device_index is not None else self._device_for_new_process()
                started = self._request_inference_process_start(
                    pid,
                    device_index=new_process_device,
                    reason="inference scale-up",
                )
                if started:
                    logger.info(f"Scaled up: started inference process {pid}")
                else:
                    logger.info(f"Scale-up deferred inference process {pid}")
        elif target < current:
            if protected_model is not None:
                disallowed = self._whole_card_protected_processes(protected_model, device_index)
            else:
                disallowed = self.get_processes_with_model_for_queued_job()
                if device_index is not None:
                    # Confine the shrink to this card: every inference process on another card is off-limits, so
                    # only an idle process on the target card can be the victim.
                    disallowed = disallowed + self._other_card_inference_processes(device_index)
            if spared_process_id is not None and spared_process_id not in disallowed:
                disallowed = [*disallowed, spared_process_id]
            for _ in range(current - target):
                victim = self._select_inference_process_to_scale_down(
                    disallowed_processes=disallowed,
                    pressure_shortfall_mb=pressure_shortfall_mb,
                    preloaded_siblings_stoppable=protected_model is not None,
                )
                if victim is None:
                    logger.debug("Scale down: no idle inference process available to stop right now")
                    break
                self._end_inference_process(victim)
                self._process_map.retire_process(victim, "inference scale-down")
                logger.info(f"Scaled down: stopped inference process {victim.process_id}")

        return self._process_map.num_loaded_inference_processes(device_index=device_index)

    def _select_inference_process_to_scale_down(
        self,
        *,
        disallowed_processes: list[int],
        pressure_shortfall_mb: float | None,
        preloaded_siblings_stoppable: bool = False,
    ) -> HordeProcessInfo | None:
        """Choose an idle inference process to stop for scale-down.

        Under RAM pressure, prefer the smallest eligible resident context whose reported RSS can clear the
        shortfall. If no eligible process has a sufficient report, fall back to the existing first-eligible
        behavior so ordinary scale-down semantics stay unchanged.

        Args:
            disallowed_processes: Process ids no victim may be taken from.
            pressure_shortfall_mb: The RAM shortfall to clear, or None for an ordinary shrink.
            preloaded_siblings_stoppable: Treat a process that holds only a completed preload as idle. A
                whole-card residency's shrink sets it, since the preload predicts a dispatch the held residency
                withholds and the process holds a context on the card for nothing the residency can use. The
                generic and RAM-pressure shrinks leave it False, so a preload's dispatch is never raced.
        """
        if pressure_shortfall_mb is None or pressure_shortfall_mb <= 0:
            return self._process_map._get_first_inference_process_to_kill(
                disallowed_processes=disallowed_processes,
                preloaded_siblings_stoppable=preloaded_siblings_stoppable,
            )

        shortfall_bytes = pressure_shortfall_mb * 1024 * 1024
        candidates: list[HordeProcessInfo] = []
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if process_info.process_id in disallowed_processes:
                continue
            if process_info.is_process_busy() and not (
                preloaded_siblings_stoppable and process_info.holds_only_a_preload()
            ):
                continue
            # Execution ownership outlives the child's idle report on the disaggregated path: the sampler
            # is pinned and owns the job while it waits for the encode lane, so an owned slot is serving.
            if process_info.current_inference_job() is not None:
                continue
            if process_info.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED):
                continue
            if process_info.ram_usage_bytes >= shortfall_bytes:
                candidates.append(process_info)

        if candidates:
            return min(candidates, key=lambda process_info: process_info.ram_usage_bytes)
        return self._process_map._get_first_inference_process_to_kill(
            disallowed_processes=disallowed_processes,
            preloaded_siblings_stoppable=preloaded_siblings_stoppable,
        )

    def _other_card_inference_processes(self, device_index: int) -> list[int]:
        """Return inference processes pinned to a card other than ``device_index`` (off-limits for a scoped shrink)."""
        return [
            p.process_id
            for p in self._process_map.values()
            if p.process_type is HordeProcessType.INFERENCE and p.device_index != device_index
        ]

    def _whole_card_protected_processes(self, whole_card_model: str, device_index: int | None) -> list[int]:
        """Return the processes a whole-card convergence shrink must spare: the residency holder, plus other cards.

        The residency holder is whichever inference process the heavy head is staged or resident on (its
        ``loaded_horde_model_name`` is ``whole_card_model``; a ``PRELOADED_MODEL`` head sets that name). Unlike
        :meth:`get_processes_with_model_for_queued_job`, an idle sibling holding some *other* queued model is
        deliberately left stoppable: collapsing to sole residency is the whole point, and that sibling's
        queued job waits and reloads after the head drains. When ``device_index`` is set the shrink is scoped
        to one card, so every inference process on another card is also off-limits.
        """
        protected = [
            p.process_id
            for p in self._process_map.values()
            if p.process_type is HordeProcessType.INFERENCE and p.loaded_horde_model_name == whole_card_model
        ]
        if device_index is not None:
            protected += self._other_card_inference_processes(device_index)
        return protected

    def end_inference_processes(
        self,
        force: bool = False,
    ) -> None:
        """End any inference processes above the configured limit, or all of them if shutting down."""
        if force:
            if not self._state.shutting_down:
                logger.error("Forcing inference processes to end without shutting down")

            for process in self._process_map.get_inference_processes():
                self._end_inference_process(process)

        if len(self._job_tracker.jobs_pending_inference) > 0 and len(
            self._job_tracker.jobs_pending_inference,
        ) != len(self._job_tracker.jobs_in_progress):
            return

        processes_with_model_for_queued_job: list[int] = self.get_processes_with_model_for_queued_job()

        if (
            self._state.shutting_down
            and len(self._job_tracker.jobs_pending_inference) == 0
            and len(self._job_tracker.jobs_in_progress) == 0
        ):
            processes_with_model_for_queued_job = []

        process_info = self._process_map._get_first_inference_process_to_kill(
            disallowed_processes=processes_with_model_for_queued_job,
        )

        if process_info is not None:
            self._end_inference_process(process_info)

    def _end_inference_process(self, process_info: HordeProcessInfo, *, join_deadline: float | None = None) -> None:
        """Ends an inference process.

        Signals the child to end, then reaps it: joins against a grace, killing and reaping a straggler that
        does not exit in time. The grace is longer when not shutting down (a busy child mid-sampling deserves a
        few seconds to yield the GPU and exit cleanly, delivering what it has queued, rather than being killed).
        When ``join_deadline`` is a monotonic timestamp, the reap joins
        against that shared batch deadline instead, so a pool rebuild can end its victims in parallel under one
        bounded budget rather than a serial per-slot grace.
        """
        self._signal_inference_process_end(process_info)
        self._reap_inference_process(process_info, join_deadline=join_deadline)

    def _signal_inference_process_end(self, process_info: HordeProcessInfo) -> None:
        """Mark the end as intended and ask the child to exit, without waiting for it.

        Split from the reap so a batch of victims can be signalled first (a parallel head start) and reaped
        together. Idempotent: re-signalling an already-ending or already-dead child is a caught no-op.
        """
        # Mark the end as supervisor-intended *before* doing anything else, so the crash reaper does not
        # mistake this slot's imminent exit for an unexpected death and try to "recover" (and re-count) it.
        process_info.end_intended = True
        self._process_map.on_process_ending(process_id=process_info.process_id)
        if process_info.loaded_horde_model_name is not None:
            self._horde_model_map.expire_entry(process_info.loaded_horde_model_name)

        try:
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
        except BrokenPipeError:
            if not self._state.shutting_down:
                logger.debug(f"Process {process_info.process_id} control channel vanished")

    def _broadcast_inference_end_request(self, process_info: HordeProcessInfo) -> None:
        """Ask a child to begin exiting without touching its tracked state, for a parallel batch head start.

        Deliberately lighter than :meth:`_signal_inference_process_end`: it marks the end intended and sends
        END_PROCESS, but does *not* run the ``on_process_ending`` bookkeeping (which nulls the slot's in-flight
        job reference). That lets a whole batch be nudged toward exit up front while each slot's job is still
        captured and requeued by its own :meth:`_replace_inference_process` pass afterward. Best-effort: a child
        already gone is a caught no-op.
        """
        process_info.end_intended = True
        try:
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
        except BrokenPipeError:
            if not self._state.shutting_down:
                logger.debug(f"Process {process_info.process_id} control channel vanished")

    def _reap_inference_process(self, process_info: HordeProcessInfo, *, join_deadline: float | None = None) -> None:
        """Wait a bounded grace for a signalled child to exit, then kill and reap a straggler.

        The grace is the time remaining until ``join_deadline`` when one is given (a shared batch budget),
        otherwise the single-end grace: brief while shutting down, several seconds otherwise.
        """
        if join_deadline is not None:
            grace = max(0.0, join_deadline - time.monotonic())
        elif self._state.shutting_down:
            grace = INFERENCE_SHUTDOWN_END_GRACE_SECONDS
        else:
            grace = INFERENCE_END_GRACE_SECONDS

        try:
            self._join_while_draining(process_info.mp_process, grace)
            if process_info.mp_process.is_alive():
                self._signal_child_between_frames(process_info.mp_process)
        except Exception as e:
            logger.error(f"Failed to kill process {process_info.process_id}: {e}")

        self._forget_owned(process_info)
        self._action_ledger.record(
            LedgerEventType.PROCESS_ENDED,
            process_id=process_info.process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
        )

        if not self._state.shutting_down:
            logger.info(f"Ended inference process {process_info.process_id}")

    def _request_channel_drain(self) -> None:
        """Ask the status queue's reader to drain now, when the parent has registered one."""
        if self._channel_drain_requester is not None:
            self._channel_drain_requester()

    def _join_while_draining(self, mp_process: ChildProcessHandle, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for a signalled child to exit, keeping the status queue drained.

        A child's interpreter exit joins its status-queue feeder thread, which cannot finish while its frames
        wait behind a full pipe, and the control loop that normally drains that pipe is held by this wait.
        Undrained, a child that has left its main loop sits in exit until the grace runs out, and the kill
        that follows lands on a feeder stalled mid-frame with the queue's shared writer lock held. So the wait
        is cut into short joins, each preceded by a drain request; the next tick handles what the reader took.
        """
        bounded_timeout = max(0.0, timeout)
        slices = max(1, math.ceil(bounded_timeout / _END_PATH_DRAIN_INTERVAL_SECONDS))
        for _ in range(slices):
            self._request_channel_drain()
            mp_process.join(timeout=bounded_timeout / slices)
            if not mp_process.is_alive():
                return

    def _signal_child_between_frames(self, mp_process: ChildProcessHandle, *, terminate: bool = False) -> None:
        """Kill (or terminate) a child and join it briefly, holding the status queue's writer lock throughout.

        On POSIX every multiprocessing child writes its frames under that one lock. A child killed while its
        feeder thread holds it leaves it held for good: every other writer, including each child spawned
        afterwards, blocks before its next frame while the parent reads an empty queue. With the lock held by
        the parent the child is between frames when the signal lands, and the join keeps it held until the
        child is gone. The image-utilities lane's handle stops a process that never writes to the queue, so it
        is signalled without the lock.
        """
        signal_child = mp_process.terminate if terminate else mp_process.kill
        writes_held = (
            self._status_queue_writes_held() if isinstance(mp_process, BaseProcess) else contextlib.nullcontext()
        )
        with writes_held:
            signal_child()
            mp_process.join(timeout=KILL_CONFIRM_JOIN_SECONDS)

    @contextlib.contextmanager
    def _status_queue_writes_held(self) -> Iterator[None]:
        """Context manager that holds the status queue's writer lock, when the queue has one.

        A writer holding the lock is finishing one frame, which needs room in the pipe, so the reader is asked
        to drain between attempts. Past :data:`STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS` the body runs without
        the lock: a lock held that long is not going to be released, so the channel is already lost and its
        silence rule escalates.
        """
        writer_lock = _status_queue_writer_lock(self._process_message_queue)
        if writer_lock is None:
            yield
            return
        acquired = self._acquire_status_queue_writer_lock(writer_lock)
        try:
            yield
        finally:
            if acquired:
                writer_lock.release()

    def _acquire_status_queue_writer_lock(self, writer_lock: Lock_MultiProcessing) -> bool:
        """Return whether the writer lock was taken within its bound, requesting a drain before each attempt."""
        deadline = time.monotonic() + STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS
        while True:
            self._request_channel_drain()
            remaining = deadline - time.monotonic()
            if writer_lock.acquire(timeout=max(0.0, min(_END_PATH_DRAIN_INTERVAL_SECONDS, remaining))):
                return True
            if remaining <= 0.0:
                logger.warning(
                    "The status queue's writer lock was not released within "
                    f"{STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS:.0f}s although the queue was being drained, so its "
                    "holder will not release it (most likely a writer died holding it). Ending the child without it.",
                )
                return False

    def _end_replaced_children(self, process_type: HordeProcessType) -> None:
        """End the OS process of every child of ``process_type`` in the map, ahead of retiring their entries.

        Retiring a map entry only forgets the child, so a replaced child that is not ended here outlives its
        replacement and, since no teardown path looks outside the map, the parent as well. A child still in
        ``PROCESS_STARTING`` has not reached its control loop and cannot read ``END_PROCESS``, so it is
        terminated outright. One past startup was sent ``END_PROCESS`` when the replacement began and gets the
        same end grace an inference slot does. A straggler is killed. Only a child confirmed dead leaves the
        owned-PID registry, so one the kill could not end is still reaped by the exit backstop.
        """
        for process_info in [p for p in self._process_map.values() if p.process_type is process_type]:
            self._end_replaced_child(process_info)

    def _end_replaced_child(self, process_info: HordeProcessInfo) -> None:
        """End one replaced child's OS process; see :meth:`_end_replaced_children`."""
        process_info.end_intended = True
        mp_process = process_info.mp_process
        grace = INFERENCE_SHUTDOWN_END_GRACE_SECONDS if self._state.shutting_down else INFERENCE_END_GRACE_SECONDS
        try:
            if mp_process.is_alive():
                if process_info.last_process_state == HordeProcessState.PROCESS_STARTING:
                    self._signal_child_between_frames(mp_process, terminate=True)
                self._join_while_draining(mp_process, grace)
                if mp_process.is_alive():
                    self._signal_child_between_frames(mp_process)
            else:
                mp_process.join(timeout=0)
            still_alive = mp_process.is_alive()
        except Exception as e:  # noqa: BLE001 - a failed reap must not stop the replacement
            logger.error(
                f"Failed to end replaced {process_info.process_type.name} process {process_info.process_id} "
                f"(os pid {process_info.os_pid}): {type(e).__name__} {e}",
            )
            return

        if still_alive:
            logger.error(
                f"Replaced {process_info.process_type.name} process {process_info.process_id} (os pid "
                f"{process_info.os_pid}) is still alive after a kill; it stays owned so the exit backstop reaps it.",
            )
            return

        self._forget_owned(process_info)
        self._action_ledger.record(
            LedgerEventType.PROCESS_ENDED,
            process_id=process_info.process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
            detail={"process_type": process_info.process_type.name},
        )

    def end_safety_processes(self) -> None:
        """Ask every safety process to end, after the work it is running returns.

        The child stays in the owned-PID registry until a reap confirms it dead (the replacement's
        :meth:`_end_replaced_children`, or the shutdown reap), so one that ignores the request is still found
        by the exit backstop.

        A process running a safety check or a CLIP alchemy form is skipped (:meth:`_safety_end_waits_for_work`).
        This is the one end-request site for every placement move, onto the GPU and off it, so the wait covers
        both directions. The replacement machine calls this again on each later tick while the process is loaded
        and has not been sent an end request.
        """
        for process_info in self._process_map.get_stoppable_safety_processes():
            if self._safety_end_waits_for_work(process_info):
                continue
            # Mark the end as supervisor-intended before sending the command so the crash reaper does not
            # treat the child's expected exit as a safety-pool crash.
            process_info.end_intended = True
            process_info.safe_send_message(HordeControlMessage(control_flag=HordeControlFlag.END_PROCESS))
            self._process_map.on_process_ending(process_id=process_info.process_id)

            logger.info(f"Ended safety process {process_info.process_id}")

    def _safety_end_waits_for_work(self, process_info: HordeProcessInfo) -> bool:
        """Return whether the end request to this safety process waits for the work it is running.

        An end request discards the work in flight, so a move waits for a safety check
        (:meth:`JobTracker.is_current_safety_attempt`) or a CLIP alchemy form
        (:meth:`set_in_flight_form_ages_provider`) running on the process. Neither flow sends new work while
        :attr:`safety_replacement_armed` is set, so a move waits only for the work already running.

        Each piece of work holds the end until it returns or until ``process_timeout`` has passed since its
        dispatch, and work past that is treated as wedged. A check can release the end sooner, because the orphan
        sweep requeues it after its grace whether or not the process is alive. On the GPU that grace
        (``ORPHAN_SAFETY_GRACE_SECONDS``, 45 s) is below every ``process_timeout`` default. A dead process or a
        shutdown is not waited on, since a dead process cannot deliver and a shutdown drains the safety backlog.
        """
        if self._state.shutting_down or not process_info.is_process_alive():
            return False
        timeout_seconds = self._runtime_config.bridge_data.process_timeout
        # Each entry is the work, its age since dispatch, and what recovers it if the process is ended first.
        running_work: list[tuple[str, float, str]] = []
        running_check = self._running_safety_check(process_info)
        if running_check is not None:
            running_work.append(
                (
                    f"safety check of job {running_check.job_id}",
                    max(0.0, time.time() - running_check.current_stage_since),
                    "The orphan sweep re-checks the job.",
                ),
            )
        form_ages = self._in_flight_form_ages_provider(process_info.process_id, process_info.process_launch_identifier)
        for form_id, age_seconds in form_ages.items():
            running_work.append(
                (f"alchemy form {form_id}", age_seconds, "The form is faulted back to the horde."),
            )
        held_work = frozenset(work for work, age_seconds, _ in running_work if age_seconds <= timeout_seconds)
        if not held_work:
            for work, age_seconds, recovery in running_work:
                logger.warning(
                    f"Safety process {process_info.process_id} has run the {work} for {age_seconds:.0f}s, past "
                    f"process_timeout ({timeout_seconds}s). Ending it without that result. {recovery}",
                )
            self._safety_end_deferred_work = frozenset()
            return False
        if held_work != self._safety_end_deferred_work:
            self._safety_end_deferred_work = held_work
            logger.info(
                f"Safety process {process_info.process_id} is running the {', '.join(sorted(held_work))}. Ending it "
                f"after that work returns, or after process_timeout ({timeout_seconds}s) if it does not.",
            )
        return True

    def _running_safety_check(self, process_info: HordeProcessInfo) -> TrackedJob | None:
        """Return the job whose current safety attempt runs on this process launch, if any."""
        for tracked in self._job_tracker.tracked_jobs():
            if self._job_tracker.is_current_safety_attempt(
                tracked.job_id,
                process_id=process_info.process_id,
                process_launch_identifier=process_info.process_launch_identifier,
            ):
                return tracked
        return None

    @property
    def safety_replacement_armed(self) -> bool:
        """Whether a safety replacement is armed and free to act on the next control-loop tick.

        The safety orchestrator reads this to hold new checks, and the alchemy dispatcher to hold new CLIP forms.
        Work sent to a process the replacement is about to end would delay the end by one more piece of work, and a
        backlog would keep delaying it. A replacement parked by recovery does not act, so the live process keeps
        serving through the park.
        """
        return self._safety_processes_should_be_replaced and not self._automatic_replacement_is_parked()

    @property
    def is_safety_gpu_paused(self) -> bool:
        """Whether the safety process is being forced off-GPU by runtime resource governance."""
        return self._safety_gpu_paused

    @property
    def safety_pause_owner(self) -> PauseOwner | None:
        """Return the request that initiated the current safety off-GPU placement, if any."""
        return self._safety_gpu_pause_owner

    @property
    def safety_placement_transition_pending(self) -> bool:
        """Whether safety is rebuilding or an intentional placement rebuild has not yet proved readiness.

        A placement flip during either an ordinary recovery or its own readiness interval would chain another
        intentional replacement onto unfinished work. That both churns a healthy slow-starting process and lets
        successive placement requests manufacture the same suppression window used to bound crash-on-start
        recovery. Callers must retain their desired placement and re-ask after readiness instead.
        """
        return bool(
            self._safety_processes_should_be_replaced
            or self._safety_processes_ending
            or self._safety_replacement_intentional_until_ready
        )

    @property
    def safety_gpu_pause_count(self) -> int:
        """How many reconciled safety-off-GPU placement changes this lifecycle manager initiated."""
        return self._safety_gpu_pause_count

    @property
    def safety_gpu_restore_count(self) -> int:
        """How many reconciled safety-on-GPU placement changes this lifecycle manager initiated."""
        return self._safety_gpu_restore_count

    @property
    def safety_permitted_card_indices(self) -> frozenset[int]:
        """The driven cards whose effective config permits hosting the on-GPU safety process."""
        return safety_permitted_card_indices(self._card_runtimes)

    @property
    def safety_on_gpu_permitted(self) -> bool:
        """Whether any driven card permits an on-GPU safety process.

        The worker-wide answer to "may safety sit on a GPU at all": false means it runs off-GPU exactly as a
        globally disabled ``safety_on_gpu`` does. Every placement and VRAM-accounting decision reads this
        rather than the global flag, so a card that withholds the permission is never charged for (or handed)
        a safety context.
        """
        return bool(self.safety_permitted_card_indices)

    @property
    def safety_gpu_placement_actionable(self) -> bool:
        """Whether an off-GPU safety pause can still change anything.

        True while some card permits safety on-GPU, and also while a card is still hosting it after that
        permission was withdrawn by a config reload: the pause is the actuator that gets it off that card.
        """
        return self.safety_on_gpu_permitted or self._safety_pinned_card is not None

    def set_desired_safety_card(self, device_index: int | None) -> None:
        """Record the driven card the safety process should pin to when it next (re)spawns on-GPU.

        Pushed by the scheduler's headroom-aware placement identity each control cycle. Takes effect only at
        the next safety bring-up (spawn or the re-promotion respawn), never migrating a live process; a value
        that is not a driven card index (or None) falls back to the lowest-index card at spawn time.

        Args:
            device_index: The chosen card's stable index, or None for the lowest-index default.
        """
        self._desired_safety_card = device_index

    def set_standing_floor_provider(self, provider: Callable[[int], float | None]) -> None:
        """Register the source of each card's standing foreign floor (MB) for the structural-shortfall check.

        The scheduler's :meth:`InferenceScheduler.current_foreign_floor_mb`, the floor its achievable ceiling
        subtracts: the learned foreign floor, or the managed text backend's footprint on its card when larger.
        None while neither is known. Until registered no shortfall is structural.
        """
        self._standing_floor_mb_provider = provider

    def set_gpu_start_booking(self, booking: Callable[[int, float], None]) -> None:
        """Register the call that books an admitted GPU start's context, given its process id and the context (MB).

        The scheduler's :meth:`InferenceScheduler.book_gpu_start`. Until registered nothing is booked.
        """
        self._gpu_start_booking = booking

    def set_outstanding_reservations_mb_provider(self, provider: Callable[[int], float]) -> None:
        """Register the source of each card's outstanding reservations (MB), which the GPU start gate nets out.

        The scheduler's :meth:`InferenceScheduler.gpu_start_outstanding_reservations_mb`, the figure the arbiter
        prices the card's admissions against. Until registered nothing is outstanding.
        """
        self._outstanding_reservations_mb_provider = provider

    def set_safety_card_chooser(self, chooser: Callable[[], int | None]) -> None:
        """Register the headroom-aware safety card choice a supervised safety rebuild re-runs.

        The scheduler's placement identity, the same one it pushes through :meth:`set_desired_safety_card`
        while safety is off-GPU. Until registered a rebuild keeps the recorded pin.
        """
        self._safety_card_chooser = chooser

    def _place_rebuilt_safety_afresh(self) -> None:
        """Re-run the headroom chooser for a supervised safety rebuild instead of keeping the previous pin.

        A rebuild is a fresh placement. The scheduler refreshes the desired card only while safety is off-GPU,
        so the pin recorded before safety was placed would otherwise stand, even when that card has since
        filled with a tenant the reclaim ladder cannot evict. The chooser honours per-card ``safety_on_gpu``
        permission, and the bring-up still applies the pause flags, so whole-card residency is unchanged. With
        one card the chooser can only name that card, so the historical fixed pin (None) is kept and the spawn
        stays byte-identical.
        """
        self._safety_rebuild_places_afresh = False
        chooser = self._safety_card_chooser
        if chooser is None or len(self._card_runtimes) <= 1:
            return
        self._desired_safety_card = chooser()

    def safety_gpu_card_index(self) -> int | None:
        """Return the device the on-GPU safety process occupies, or None when safety is off-GPU.

        Truthful "which card is safety on" signal: None while safety is paused off-GPU (residency or the
        runtime placement policy) or came up cpu_only, else the card it was pinned to at its last spawn.
        """
        if self._safety_gpu_paused:
            return None
        return self._safety_pinned_card

    @property
    def safety_residency_fixed(self) -> bool:
        """Whether safety's place on its card is fixed, so nothing may move it off for memory.

        True only on a worker driving more than one card while the safety process is live on a card whose
        effective config still permits it. A second card means the memory a demotion would return is never
        the only place a model can run: the work that wanted it seats on a sibling instead, and the round
        trip costs the whole safety rebuild plus the window in which the worker has no on-GPU classifier.
        A single card keeps the demote/restore policy, which is its only way to make room at all.

        The permission term is what keeps a config reload's withdrawal actionable
        (:meth:`demote_safety_from_unpermitted_card`): a card that no longer permits safety does not hold a
        fixed residency, so that path can still get the process off it. The rule is
        :func:`safety_residency_is_fixed`.
        """
        return safety_residency_is_fixed(self._card_runtimes, self.safety_gpu_card_index())

    def demote_safety_from_unpermitted_card(self) -> bool:
        """Move safety off-GPU when the card hosting it no longer permits an on-GPU safety process.

        ``safety_on_gpu`` is a per-card permission, and a config reload can withdraw it from the card the
        safety process is pinned to. The pause is the one actuator that ends an on-GPU safety process, so
        this routes the withdrawal through it rather than adding a second path; the bring-up that follows
        re-reads the permission, which is what keeps safety off the GPU until some card grants it again.

        Returns:
            True if a pause was initiated for this reason.
        """
        pinned_card = self._safety_pinned_card
        if pinned_card is None or pinned_card in self.safety_permitted_card_indices:
            return False
        logger.info(
            f"Card {pinned_card} no longer permits an on-GPU safety process (safety_on_gpu is off in its "
            "effective config), so the safety process is moving off it.",
        )
        return self.pause_safety_on_gpu(owner=PauseOwner.RUNTIME_SAFETY_PLACEMENT)

    def pause_safety_on_gpu(self, *, owner: PauseOwner) -> bool:
        """Move safety off-GPU for one reconciled resource-governance request.

        A no-op when safety is not configured on-GPU, is already paused, another intentional safety
        placement rebuild has not reached readiness, or safety's residency is fixed
        (:attr:`safety_residency_fixed`). Otherwise records the initiating request and triggers the
        existing replacement state machine, which ends the on-GPU process and brings a cpu_only one up over the
        next few control-loop ticks. Refusing to flip during an open readiness window prevents back-to-back
        placement requests from chaining intentional replacements.

        The fixed-residency refusal is the backstop under the scheduler's own gates rather than a duplicate of
        them: it is the single actuator that ends an on-GPU safety process, so denying it here means no caller
        can demote a fixed residency by any path, present or added later.

        Args:
            owner: The request that caused the scheduler's sole placement reconciler to choose CPU safety.

        Returns:
            True if a pause was initiated, False if it was already paused or not applicable.
        """
        if (
            not self.safety_gpu_placement_actionable
            or self._safety_gpu_paused
            or self.safety_placement_transition_pending
        ):
            return False
        if self.safety_residency_fixed:
            logger.debug(
                f"{_pause_owner_phrase(owner)}: refused, the safety process's residency on card "
                f"{self.safety_gpu_card_index()} is fixed while this worker drives more than one card.",
            )
            return False
        self._safety_gpu_paused = True
        self._safety_gpu_pause_owner = owner
        self._safety_gpu_pause_count += 1
        self._safety_replacement_intentional = True
        self._initiate_safety_replacement()
        logger.info(f"{_pause_owner_phrase(owner)}: moving the safety process off-GPU to free its VRAM context.")
        # Safety no longer holds a card, so any disclosed co-tenancy is over and a later one is a fresh edge.
        self._note_auxiliary_lane_safety_sharing()
        return True

    def restore_safety_on_gpu(self, *, owner: PauseOwner) -> bool:
        """Bring safety back on-GPU after every reconciled pause request and veto has cleared.

        A no-op when safety is not paused, the caller does not name the request that initiated the pause, or the
        preceding placement rebuild has not reached readiness. The scheduler reconciler retains later requests
        without transferring ownership, then passes the recorded owner only once no request remains.

        The restore is a request. A CPU safety process running a check or a CLIP form is ended once that work
        returns, bounded per piece of work as :meth:`_safety_end_waits_for_work` states, and no new work is sent to
        it meanwhile.

        Args:
            owner: The request recorded when the current pause began.

        Returns:
            True if a restore was initiated, False if it was not paused.
        """
        if (
            not self._safety_gpu_paused
            or self._safety_gpu_pause_owner is not owner
            or self.safety_placement_transition_pending
        ):
            return False
        self._safety_gpu_paused = False
        self._safety_gpu_pause_owner = None
        self._safety_gpu_restore_count += 1
        self._safety_replacement_intentional = True
        self._initiate_safety_replacement()
        logger.info(f"{_pause_owner_phrase(owner)}: restoring the safety process to the GPU.")
        return True

    @property
    def is_post_process_gpu_paused(self) -> bool:
        """Whether the dedicated post-processing lane is being held off-GPU for a whole-card job."""
        return self._post_process_gpu_paused

    @property
    def is_utilities_gpu_paused(self) -> bool:
        """Whether the image-utilities lane is being held off-GPU for a starved head."""
        return self._utilities_gpu_paused

    @property
    def utilities_pause_owner(self) -> PauseOwner | None:
        """Which initiator holds the image-utilities lane's off-GPU pause (None when it is not paused)."""
        return self._utilities_pause_owner

    @property
    def post_process_pause_owner(self) -> PauseOwner | None:
        """Which initiator holds the post-processing lane's off-GPU pause (None when it is not paused).

        The liveness floor for pending post-processing work reads this: a residency-owned pause has a live
        restore path (the residency completion loop), so waiting for it is safe, but a reclaim-ladder-owned
        pause must not suppress the patience clock, since its restore is not guaranteed within the window (a
        card stuck saturated may never recover) and a stranded job must age out to the raw-image fallback.
        """
        return self._post_process_pause_owner

    @property
    def post_process_paused_at(self) -> float | None:
        """The monotonic instant the post-processing lane's current off-GPU pause was taken (None when running).

        The stranded-lane backstop measures its debounce from this, so a pause taken on a card that has been
        healthy for a long time is not reversed on the next tick.
        """
        return self._post_process_gpu_paused_at if self._post_process_gpu_paused else None

    @property
    def utilities_paused_at(self) -> float | None:
        """The monotonic instant the image-utilities lane's current off-GPU pause was taken (None when running)."""
        return self._utilities_gpu_paused_at if self._utilities_gpu_paused else None

    @property
    def post_process_gpu_pause_count(self) -> int:
        """How many whole-card residency post-processing-lane off-GPU pauses this manager initiated."""
        return self._post_process_gpu_pause_count

    @property
    def post_process_gpu_restore_count(self) -> int:
        """How many whole-card residency post-processing-lane restores this manager initiated."""
        return self._post_process_gpu_restore_count

    def pause_post_process_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Stop the dedicated post-processing lane so its CUDA context and models free for a whole-card model.

        A no-op (returns False) when the lane is not enabled or is already paused. Otherwise records ``owner``
        as the pause holder (so only its restore path clears it), sets the override (which suppresses the
        per-tick restart in :meth:`start_post_process_processes`) and triggers the lane replacement state
        machine to end the running process; the intentional flag keeps that teardown out of the crash-recovery
        count. Unlike safety, the lane does not come back cpu_only (post-processing on CPU is impractically
        slow): it stays stopped until :meth:`restore_post_process_off_gpu` is called by the same owner. Any
        post-processing job in flight on the lane is recorded known-lost so the recovery coordinator requeues it
        (bounded), then reports a no-image fault if the lane cannot return a result.

        Args:
            owner: The subsystem initiating the pause; only this owner's restore path clears it.

        Returns:
            True if a pause was initiated, False if it was already paused or the lane is not enabled.
        """
        if not self.post_process_lane_enabled() or self._post_process_gpu_paused:
            return False
        self._post_process_gpu_paused = True
        self._post_process_pause_owner = owner
        self._post_process_gpu_paused_at = time.monotonic()
        self._post_process_gpu_pause_count += 1
        if self._process_map.num_post_process_processes() > 0:
            self._post_process_replacement_intentional = True
            self._initiate_post_process_replacement()
        logger.info(
            f"{_pause_owner_phrase(owner)}: stopping the post-processing lane to free its VRAM context.",
        )
        return True

    def restore_post_process_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Restart the dedicated post-processing lane after its pausing owner has released the device.

        A no-op (returns False) when the lane is not currently paused, or when ``owner`` is not the initiator
        that holds the pause (a foreign owner must not lift another's hold). Otherwise clears the override and
        starts the lane directly: no recurring hook exists to bring it back otherwise. The bring-up callers
        (:meth:`start_inference_processes` via the download coordinator) are one-shot latches, and the
        replacement state machine consumed its flag during the pause, when its final start call was suppressed
        by the pause gate, so without this call the lane would stay down for the rest of the session and every
        post-processing job would queue against a lane that never returns.

        Args:
            owner: The subsystem requesting the restore; it must match the owner that initiated the pause.

        Returns:
            True if a restore was initiated, False if it was not paused or is held by a different owner.
        """
        if not self._post_process_gpu_paused or self._post_process_pause_owner is not owner:
            return False
        self._post_process_gpu_paused = False
        self._post_process_pause_owner = None
        self._post_process_gpu_restore_count += 1
        logger.info(f"{_pause_owner_phrase(owner)}: restarting the post-processing lane after releasing the card.")
        self.start_post_process_processes()
        return True

    def pause_utilities_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Stop the image-utilities lane so its CUDA context frees for a starved head.

        A no-op (returns False) when the lane is not enabled, is already paused, or is not live. Otherwise
        records ``owner`` as the pause holder (so only its restore path clears it), sets the override that
        suppresses the per-tick restart in :meth:`start_utilities_processes`, and triggers the lane's
        replacement state machine to end the service subprocess; the intentional flag keeps that teardown out
        of the crash-recovery count. Callers offer this only while the lane is idle (the arbiter's rung is
        gated on an idle lane), so no strip is stranded by it.

        Args:
            owner: The subsystem initiating the pause; only this owner's restore path clears it.

        Returns:
            True if a pause was initiated, False otherwise.
        """
        if not self.utilities_process_enabled() or self._utilities_gpu_paused:
            return False
        if self._process_map.num_utilities_processes() == 0:
            return False
        self._utilities_gpu_paused = True
        self._utilities_pause_owner = owner
        self._utilities_gpu_paused_at = time.monotonic()
        self._utilities_gpu_pause_count += 1
        self._utilities_replacement_intentional = True
        self._initiate_utilities_replacement()
        logger.info(f"{_pause_owner_phrase(owner)}: stopping the image-utilities lane to free its VRAM context.")
        return True

    def restore_utilities_off_gpu(self, *, owner: PauseOwner) -> bool:
        """Lift ``owner``'s pause on the image-utilities lane, starting the lane only if a job needs it.

        A no-op (returns False) when the lane is not paused or ``owner`` is not the holder. Otherwise the pause
        is cleared and True is returned whether or not the lane starts, so the owner's restore obligation is
        discharged either way. The lane starts here when :meth:`utilities_lane_demand` holds. Without demand it
        stays down, and the per-tick :meth:`reconcile_utilities_demand` starts it when a job arrives that needs
        it.

        Args:
            owner: The subsystem requesting the restore; it must match the owner that initiated the pause.
        """
        if not self._utilities_gpu_paused or self._utilities_pause_owner is not owner:
            return False
        self._utilities_gpu_paused = False
        self._utilities_pause_owner = None
        self._utilities_gpu_restore_count += 1
        if self.utilities_lane_demand() is None:
            if not self._utilities_left_down_logged:
                self._utilities_left_down_logged = True
                # Log contract: analysis/log_signatures.py (service_lane_left_down).
                logger.info(
                    f"{_pause_owner_phrase(owner)}: leaving the image-utilities lane down until a job needs it.",
                )
            return True
        logger.info(f"{_pause_owner_phrase(owner)}: restarting the image-utilities lane after releasing the card.")
        self.start_utilities_processes()
        return True

    def _initiate_safety_replacement(self) -> None:
        """Flag the safety pool for replacement so the control loop's state machine restarts it.

        Setting this flag is the trigger; `_replace_all_safety_process` (run each control-loop tick)
        then ends, deletes, and restarts the safety process across the next few ticks. The only other
        place this flag is set requires a *running* safety process and an in-flight job, so without
        this a safety process that wedges or dies during startup would never be recovered: it would
        sit pinned at PROCESS_STARTING while the stuck-detection logged a misleading "replacing it"
        forever without doing anything.
        """
        self._safety_processes_should_be_replaced = True

    def _reap_if_crashed(self, process_info: HordeProcessInfo) -> bool:
        """Recover a child that has already exited (crash, sys.exit, segfault) instead of waiting on a timer.

        A dead child sends no further messages, so the state-timeout checks in `replace_hung_processes`
        would otherwise leave it pinned at its last reported state forever. Detecting the exit directly
        lets us restart it promptly and log the exit code so the cause is visible.

        Recovery is gated on *intent*, not on the last reported state. A child reaches ``PROCESS_ENDED``
        both when the parent asked it to (shutdown/scale-down/replacement) and when it caught a fatal
        error and exited via its own graceful shutdown path, for example a ``PRELOAD_MODEL`` handler
        that raised, which sets the child's end flag and emits ``PROCESS_ENDED`` indistinguishably from
        an intended end (an observed soak wedge: process died mid-preload, reported ``PROCESS_ENDED``,
        and was never replaced, stranding the popped job forever). Keying off intent rather than state
        lets us recover that case while still leaving a genuinely intended end alone.

        Returns:
            True if the process was found dead and a replacement was initiated.
        """
        if process_info.end_intended:
            return False
        if process_info.mp_process.is_alive():
            return False

        exit_code = process_info.mp_process.exitcode
        ended_itself = exit_code == 0 and process_info.last_process_state in (
            HordeProcessState.PROCESS_ENDING,
            HordeProcessState.PROCESS_ENDED,
        )
        if ended_itself:
            # A clean exit the parent never asked for: the child hit a terminal condition and chose its own
            # graceful shutdown. Naming it as such (rather than "exited unexpectedly") points the operator at
            # the child's log, where the terminating error was recorded, instead of implying a hard crash.
            logger.error(
                f"{process_info} ended itself without a parent request (exitcode=0) while "
                f"{process_info.last_process_state.name}; the terminating error is in the child's own log; "
                f"recovering",
            )
        else:
            logger.error(
                f"{process_info} exited unexpectedly (exitcode={exit_code}) while "
                f"{process_info.last_process_state.name}; recovering",
            )
        if process_info.process_type in self._service_lane_start_gates:
            if process_info.last_process_state is HordeProcessState.PROCESS_STARTING:
                self._record_lane_start_failure(process_info, exit_code)
            elif _service_lane_reported_ready(process_info):
                # The per-tick readiness check misses a child that reported ready and died between two ticks.
                # Clearing the gate here keeps its replacement counted as a recovery.
                self._service_lane_start_gates[process_info.process_type].observe_ready()
        if process_info.process_type == HordeProcessType.SAFETY:
            self._last_safety_child_ever_reported = process_info.has_ever_reported
            self._safety_child_failure_in_streak = True
            self._initiate_safety_replacement()
            self._replace_all_safety_process()
        elif process_info.process_type == HordeProcessType.POST_PROCESS:
            self._initiate_post_process_replacement()
            self._replace_all_post_process_process()
        elif process_info.process_type == HordeProcessType.COMPONENT:
            self._initiate_component_replacement()
            self._replace_all_component_process()
        elif process_info.process_type == HordeProcessType.VAE_LANE:
            self._initiate_vae_lane_replacement()
            self._replace_all_vae_lane_process()
        elif process_info.process_type == HordeProcessType.UTILITIES:
            self._initiate_utilities_replacement()
            self._replace_all_utilities_process()
        elif process_info.process_type == HordeProcessType.INFERENCE:
            self._replace_inference_process(process_info)
        return True

    def _replace_all_safety_process(self) -> None:
        """Replace all of the safety processes.

        The end and delete steps always proceed; only the respawn observes the consecutive-failure backoff, so
        a pool that cannot start stops churning while a hung child is still torn down promptly.
        """
        if self._automatic_replacement_is_parked() or not self._safety_processes_should_be_replaced:
            return

        if not self._safety_processes_ending:
            # Enter the ending phase on the first call regardless of whether a process is currently
            # loaded. A safety process that died while still PROCESS_STARTING is never "loaded", so the
            # old ``num_loaded > 0`` guard left ``_safety_processes_ending`` unset; the restart branch
            # below (gated on that flag) then never fired, leaving the worker without safety forever.
            # Setting the flag here covers both the normal end->delete->start flow and a startup crash.
            self._safety_processes_ending = True
            if self._process_map.num_loaded_safety_processes() > 0:
                self.end_safety_processes()
            return

        if self._loaded_process_awaits_an_end_request(HordeProcessType.SAFETY):
            self.end_safety_processes()
            return

        if self._process_map.num_loaded_safety_processes() == 0 and self._process_map.num_safety_processes() > 0:
            self._end_replaced_children(HordeProcessType.SAFETY)
            self._process_map.delete_safety_processes()

        if (
            self._safety_processes_ending
            and self._process_map.num_loaded_safety_processes() == 0
            and self._process_map.num_safety_processes() == 0
        ):
            if not self._safety_start_gate.start_allowed(time.time()):
                return
            if self._safety_rebuild_places_afresh:
                self._place_rebuilt_safety_afresh()
            self.start_safety_processes()
            self._safety_processes_ending = False
            self._safety_processes_should_be_replaced = False
            self._record_safety_start_failure()
            if self._safety_replacement_is_suppressed():
                # A deliberate whole-card pause/restore cycle, not a crash: keep it out of the recovery
                # count and the crash-loop breaker so a burst of whole-card jobs is not mistaken for a
                # safety crash loop (which would trip save-our-ship). Keep suppressing replacements until
                # the new safety process reaches readiness; startup churn before then is still part of the
                # same placement change, not a recovered crash.
                self._safety_replacement_intentional = False
                self._safety_replacement_intentional_until_ready = True
            else:
                self._safety_replacement_intentional = False
                self._safety_replacement_intentional_until_ready = False
                self._count_process_recovery(lane=HordeProcessType.SAFETY, reason=None)
                self._record_safety_recovery()

    def _safety_replacement_is_suppressed(self) -> bool:
        """Whether this completed rebuild belongs to an intentional window that may still absorb it.

        An intentional window is a placement change (a whole-card pause/restore, a supervised rebuild) whose
        own churn is not a crash loop, so it is kept out of the recovery count. It is closed by a safety
        process reaching readiness, which a pool that cannot start never does, so the suppression is
        additionally bounded by ``SAFETY_INTENTIONAL_WINDOW_MAX_UNREADY_REBUILDS`` attempts. Past the bound
        the window no longer describes a placement change and its rebuilds are counted like any other, so a
        pool respawning inside an open window still reaches the crash-loop breaker.
        """
        if not (self._safety_replacement_intentional or self._safety_replacement_intentional_until_ready):
            return False
        self._safety_intentional_window_rebuilds += 1
        return self._safety_intentional_window_rebuilds <= SAFETY_INTENTIONAL_WINDOW_MAX_UNREADY_REBUILDS

    def _record_safety_start_failure(self) -> None:
        """Count this rebuild against the consecutive-start-failure streak and arm the respawn backoff.

        The streak counts rebuilds since a safety process last reached readiness, so it measures a pool that
        cannot initialise at all rather than one that came up, served, and later died. It is reset by
        :meth:`_observe_safety_pool_readiness` when readiness is observed. The backoff is
        armed from the same streak so a pool failing repeatedly stops respawning at reap speed, while the
        first respawn after a lone crash stays immediate.
        """
        self._safety_start_gate.record_start_failure(time.time())
        if self._safety_start_gate.consecutive_start_failures == SAFETY_CRASH_LOOP_MAX_START_FAILURES:
            if self._last_safety_child_ever_reported is None:
                ipc_evidence = "no safety child has been reaped, so the failure is not in a reaped child"
            elif self._last_safety_child_ever_reported:
                ipc_evidence = "the last child reported to the parent before dying (it got past its own startup)"
            else:
                ipc_evidence = "the last child never reported to the parent (it died before its message loop)"
            if self._safety_child_failure_in_streak:
                verdict = (
                    "Treating the pool as unable to start: safety sits on every job's path, so recovery "
                    "escalates rather than respawning it indefinitely."
                )
            else:
                verdict = (
                    "Not treating the pool as unable to start: no child died or had to be reaped across "
                    "these rebuilds, so they are parent-initiated placement churn rather than a failing pool."
                )
            logger.critical(
                f"The safety pool has been rebuilt {self._safety_start_gate.consecutive_start_failures} "
                "consecutive times "
                f"without one reaching readiness; {ipc_evidence}. {verdict}",
            )

    def _observe_safety_pool_readiness(self) -> None:
        """Observe safety-pool readiness and clear what an unready pool accumulates.

        Readiness is the one fact that ends both the intentional window's count suppression and the
        consecutive-start-failure streak: the pool proved it can initialise, so whatever churn preceded it
        was recovered rather than futile. It also clears the respawn backoff, so a pool that comes back is
        not held off by the delay its previous failures armed.
        """
        if self._safety_processes_should_be_replaced or self._process_map.num_loaded_safety_processes() == 0:
            return
        initiated_at = self._safety_start_initiated_at
        if initiated_at is not None:
            self._safety_start_initiated_at = None
            self._record_safety_readiness_latency(time.time() - initiated_at)
        self._safety_replacement_intentional_until_ready = False
        self._safety_intentional_window_rebuilds = 0
        self._safety_start_gate.observe_ready()
        self._safety_child_failure_in_streak = False

    def _record_safety_readiness_latency(self, seconds: float) -> None:
        """Fold one measured spawn-to-readiness interval into the average placement policy prices flips from."""
        if seconds <= 0:
            return
        previous = self._safety_readiness_latency_seconds
        if previous is None:
            self._safety_readiness_latency_seconds = seconds
            return
        self._safety_readiness_latency_seconds = (
            1 - SAFETY_READINESS_LATENCY_ALPHA
        ) * previous + SAFETY_READINESS_LATENCY_ALPHA * seconds

    def safety_readiness_latency_seconds(self) -> float:
        """Return how long one safety placement flip costs in safety unavailability, in seconds.

        Measured from the launch of a safety start to the first readiness the pool proves after it, averaged
        across the session's starts. Bounded below by :data:`SAFETY_READINESS_LATENCY_FLOOR_SECONDS` (nothing
        has been timed yet, or this host is faster than the floor and the policy should still not treat a flip
        as free) and above by :data:`SAFETY_READINESS_LATENCY_CEILING_SECONDS`.

        Callers use it as the actuation cost a placement flip must be justified against, so the evidence a flip
        demands scales with what the flip costs on the host it runs on rather than a fixed number of cycles.
        """
        measured = self._safety_readiness_latency_seconds
        if measured is None:
            return SAFETY_READINESS_LATENCY_FLOOR_SECONDS
        return min(max(measured, SAFETY_READINESS_LATENCY_FLOOR_SECONDS), SAFETY_READINESS_LATENCY_CEILING_SECONDS)

    def _record_safety_recovery(self) -> None:
        """Record that the safety pool was just rebuilt, pruning the history to the crash-loop window."""
        now = time.time()
        self._safety_recovery_history = [
            t for t in self._safety_recovery_history if now - t <= CRASH_LOOP_WINDOW_SECONDS
        ]
        self._safety_recovery_history.append(now)

    @property
    def safety_pool_failing(self) -> bool:
        """Whether the safety pool has been rebuilt too many times recently (its crash-loop signal).

        The equivalent of inference-slot quarantine for the safety pool: True when a safety process has
        had to be rebuilt more than ``SAFETY_CRASH_LOOP_MAX`` times within the crash-loop window (e.g. it
        crashes on every start), which the recovery supervisor escalates instead of rebuilding forever.
        """
        now = time.time()
        recent = [t for t in self._safety_recovery_history if now - t <= CRASH_LOOP_WINDOW_SECONDS]
        return len(recent) > SAFETY_CRASH_LOOP_MAX

    @property
    def safety_pool_start_failing(self) -> bool:
        """Whether consecutive safety rebuilds have failed to reach readiness (its rate-independent signal).

        The companion to :attr:`safety_pool_failing`, which can only see rebuilds that coincide inside the
        crash-loop window. A deterministic start failure costs a full cold start per attempt, so its rebuilds
        can arrive spaced wider than that window and age out before they accumulate; the streak is evidence
        the pool cannot initialise at all, whatever its spacing.
        """
        return self._safety_start_gate.consecutive_start_failures >= SAFETY_CRASH_LOOP_MAX_START_FAILURES

    @property
    def safety_pool_failure_evidence_seen(self) -> bool:
        """Whether a safety child has failed on its own account since the pool last reached readiness.

        The rebuild counters cannot tell a failing pool from placement churn on their own: a pause/restore
        cycle ends its child on the parent's own request, and enough of those in a row look identical to a pool
        that cannot keep a child alive. A child that died, or that had to be reaped for outstaying a state, is
        the evidence that distinguishes them; both count, since a child wedged in its own startup never exits
        and would otherwise leave a real failure loop invisible. A consumer that escalates on the crash-loop
        verdict requires this before acting on it.
        """
        return self._safety_child_failure_in_streak

    @property
    def safety_rebuild_is_deliberate(self) -> bool:
        """Whether the safety pool is being rebuilt on purpose and has shown no sign of failing.

        True from a placement move or supervised rebuild until its replacement reaches readiness. A child
        that dies or is reaped inside that window, or a start-failure streak, ends it, because the rebuild is
        then a failing pool whatever began it.
        """
        rebuild_intended = self._safety_replacement_intentional or self._safety_replacement_intentional_until_ready
        return rebuild_intended and not self._safety_child_failure_in_streak and not self.safety_pool_start_failing

    def _release_held_primitives(self, process_info: HordeProcessInfo) -> None:
        """Release every shared primitive a replaced inference child might still be holding.

        A child acquires the inference/VAE/sampling semaphores and the disk lock inside its own
        process, so a child that dies or hangs leaves them held; the parent must release on its behalf
        or that concurrency is lost for the lifetime of the worker (one orphaned inference permit at
        ``max_threads=1`` wedges everything). We deliberately do not infer which primitives are held
        from the last state the parent recorded: a child can crash after acquiring but before the
        parent processes the matching state-change message, and that exact race is what wedged the
        worker before. Releasing unconditionally is safe because every one of these is bounded (the
        semaphores are BoundedSemaphores, a Lock is bound to one), so releasing one the child did not
        hold raises ValueError, which we swallow as a harmless no-op rather than inflating a limit.

        The GPU denoise clearance lease is not among these blind-released primitives: each child owns its own
        per-process clearance/done semaphores (its :class:`ClearanceLeaseProxy`), which die with the process,
        so there is no shared permit for a dead child to strand and nothing for the parent to release on its
        behalf. Its reconciliation is a state discard handed to the card's clearance controller (the grant's
        owner), so a replaced child's grant slot reopens without a compensating release.
        """
        # Release the dead child's own card's GPU semaphores (single-GPU = the one card), plus the shared
        # disk lock. A child with an unknown device falls back to the lowest configured card.
        card = self._card_runtimes.get(process_info.device_index) or self._card_runtimes[min(self._card_runtimes)]
        candidates: list[tuple[str, InferenceGate | Lock_MultiProcessing]] = [
            ("inference_semaphore", card.inference_semaphore),
            ("disk_lock", self._disk_lock),
            ("vae_decode_semaphore", card.vae_decode_semaphore),
        ]
        if self._gpu_sampling_lease_enabled:
            # The clearance grant is per-child state, not a shared permit: discard it in the controller rather
            # than blind-release anything (the child's own semaphores die with it).
            self._clearance_child_replaced_notifier(card.device_index, process_info.process_id)

        released: list[str] = []
        for name, primitive in candidates:
            try:
                primitive.release()
                released.append(name)
            except ValueError:
                # Not held by the dead child; the bounded primitive rejected the spurious release.
                pass

        if released:
            self._action_ledger.record(
                LedgerEventType.SEMAPHORE_RELEASED,
                process_id=process_info.process_id,
                os_pid=process_info.os_pid,
                detail={"released": ", ".join(released)},
            )
            logger.debug(
                f"Released primitives possibly held by replaced process {process_info.process_id}: "
                f"{', '.join(released)}",
            )

    def set_model_quarantine_handler(self, handler: Callable[[str], None]) -> None:
        """Register the callback invoked with a model name the moment that model becomes quarantined.

        Every feed site (a child-reported load failure, a native crash during preload, the stuck-step
        watchdog) reaches the same downstream through this one handler, so the backlog sweep that hands the
        model's remaining jobs back to the horde cannot depend on which evidence tripped the quarantine.
        """
        self._on_model_quarantined = handler

    def record_model_incident(
        self,
        model_name: str,
        kind: ModelIncidentKind,
        *,
        reported_by_process_id: int | None = None,
        job_id: str | None = None,
    ) -> bool:
        """Record that ``model_name`` killed an inference process this way; return whether it is quarantined.

        Keyed on the *model*, not the slot: a deterministically-poison checkpoint is re-dispatched
        round-robin across fresh slots, so without a per-model counter no single slot's crash-loop breaker
        ever trips and the bad model burns the whole pool down. Once a model crosses its kind's threshold
        within ``MODEL_INCIDENT_WINDOW_SECONDS`` it is taken out of rotation (see
        :meth:`is_model_load_quarantined`) and the quarantine handler is called once.

        Args:
            model_name: The model implicated in the loss.
            kind: Which kind of incident this is; each kind counts against its own threshold.
            reported_by_process_id: Set only when a child explicitly reported the failure from that slot.
                The process->model mapping is then remembered so the imminent slot replacement labels the
                recovery a model-load failure rather than a process crash, and keeps it out of the slot
                breakers. A crash or a hang carries no such report, so it leaves the mapping alone and takes
                the ordinary slot bookkeeping.
            job_id: The job the incident happened on, where the site knows it. Hangs are counted per
                distinct job (see :func:`count_model_incidents`), so an unknown id is never merged with
                another unknown one.

        Returns:
            Whether the model is quarantined after this incident.
        """
        if not model_name or not model_name.strip():
            # There is no model here to hold responsible, so counting the incident would build a quarantine
            # against an identity no job can name and no load can clear. Once in the quarantine set it would
            # also come off the pop offer and be refused at preload forever. Refuse it outright; the failure is
            # still handled by whatever site reported it. Surfaced once, since the condition repeats.
            if not self._blank_model_identity_warned:
                self._blank_model_identity_warned = True
                logger.warning(
                    f"Ignoring a {kind.value} incident reported against a blank model name (got "
                    f"{model_name!r}, job {job_id}); a blank name identifies no model, so nothing is counted "
                    "and nothing can be quarantined for it.",
                )
            return False

        now = time.time()
        if reported_by_process_id is not None:
            self._recent_load_failure_by_process[reported_by_process_id] = (model_name, now)
        prior = self._model_incident_history.get(model_name, [])
        recent = [entry for entry in prior if now - entry.at <= MODEL_INCIDENT_WINDOW_SECONDS]
        recent.append(ModelIncident(kind=kind, at=now, job_id=job_id))
        self._model_incident_history[model_name] = recent

        if model_name in self._quarantined_models:
            return True

        of_kind = count_model_incidents(recent, kind)
        if of_kind < MODEL_INCIDENT_QUARANTINE_THRESHOLDS[kind]:
            return False

        self._quarantined_models.add(model_name)
        logger.error(
            f"Model {model_name} caused {of_kind} {kind.value} incident(s) within "
            f"{MODEL_INCIDENT_WINDOW_SECONDS:.0f}s; quarantining it (its jobs will be reissued, it will not "
            "be preloaded, and it will not be advertised in pops) to stop it churning the inference pool.",
        )
        if self._on_model_quarantined is not None:
            self._on_model_quarantined(model_name)
        return True

    def is_model_load_quarantined(self, model_name: str | None) -> bool:
        """Whether ``model_name`` has been quarantined for repeatedly killing the slots it is dispatched to."""
        return model_name is not None and model_name in self._quarantined_models

    def quarantined_models(self) -> frozenset[str]:
        """The set of models currently quarantined for repeated load failures or sampler hangs."""
        return frozenset(self._quarantined_models)

    def model_has_crashed_a_child_natively(self, model_name: str | None) -> bool:
        """Whether ``model_name`` has crashed an inference child natively while staged or sampling this session.

        A native crash is never classified as a resource failure, so clearance reads this to stop such a model
        sampling unpriced at its lease-acquire timeout. It is evidence for that one rule and never feeds the
        quarantine.
        """
        return model_name is not None and model_name in self._models_that_crashed_a_child_natively

    def _take_recent_load_failure_for_process(self, process_id: int) -> str | None:
        """Pop and return the model this process most recently failed to load, if that failure is fresh.

        Used by the slot-replacement path to tell a clean exit after a reported load failure apart from a
        genuine process crash/hang, so the recovery is labelled and counted correctly. Bounded to the
        crash-loop window so a stale prior failure cannot mislabel an unrelated later crash.
        """
        entry = self._recent_load_failure_by_process.pop(process_id, None)
        if entry is None:
            return None
        model_name, when = entry
        if time.time() - when > CRASH_LOOP_WINDOW_SECONDS:
            return None
        return model_name

    def record_inference_lane_outcome(self, outcome: InferenceLaneOutcome) -> None:
        """Fold one finished job into its process's fault streak, and flag the process when the streak trips.

        A CUDA context fault flags the process at once. Other faults flag it at
        ``INFERENCE_LANE_FAULT_STREAK_THRESHOLD`` consecutive faults spanning
        ``INFERENCE_LANE_FAULT_STREAK_MIN_MODELS`` models, and a success clears the streak. The replacement runs
        from :meth:`replace_hung_processes`, which the control loop calls after draining child messages and before
        the next dispatch, so no job reaches a flagged process.
        """
        streak = self._inference_lane_fault_streaks.get(outcome.process_id)
        if streak is None or streak.launch_identifier != outcome.launch_identifier:
            streak = _InferenceLaneFaultStreak(launch_identifier=outcome.launch_identifier)
            self._inference_lane_fault_streaks[outcome.process_id] = streak
        if not outcome.faulted:
            streak.faults = 0
            streak.resource_faults = 0
            streak.models.clear()
            return

        streak.faults += 1
        if outcome.resource_failure:
            streak.resource_faults += 1
        if outcome.model:
            streak.models.add(outcome.model)
        if outcome.process_id in self._inference_lanes_due_replacement:
            return

        if outcome.cuda_context_fault:
            reason = INFERENCE_LANE_CUDA_CONTEXT_FAULT_REASON
            # Log contract: analysis/log_signatures.py (inference_lane_cuda_context_fault).
            logger.warning(
                f"Inference process {outcome.process_id} failed a job on {outcome.model} with a CUDA runtime error "
                "and will be replaced.",
            )
        elif (
            streak.faults >= INFERENCE_LANE_FAULT_STREAK_THRESHOLD
            and len(streak.models) >= INFERENCE_LANE_FAULT_STREAK_MIN_MODELS
        ):
            reason = f"fault streak: {streak.faults} consecutive faults across {len(streak.models)} models"
            # Log contract: analysis/log_signatures.py (inference_lane_fault_streak).
            logger.warning(
                f"Inference process {outcome.process_id} faulted {streak.faults} jobs in a row across "
                f"{len(streak.models)} models ({', '.join(sorted(streak.models))}), {streak.resource_faults} of them "
                "resource/OOM faults, and will be replaced.",
            )
        else:
            return
        self._inference_lanes_due_replacement[outcome.process_id] = (outcome.launch_identifier, reason)

    def _replace_faulting_inference_lanes(self) -> bool:
        """Replace each slot the lane-fault streak flagged while that launch is still live, and say whether any was."""
        replaced = False
        for process_id, (launch_identifier, reason) in list(self._inference_lanes_due_replacement.items()):
            del self._inference_lanes_due_replacement[process_id]
            process_info = self._process_map.get(process_id)
            if (
                process_info is None
                or process_info.process_type != HordeProcessType.INFERENCE
                or process_info.process_launch_identifier != launch_identifier
            ):
                continue
            self._replace_inference_process(process_info, lane_fault_reason=reason)
            replaced = True
        return replaced

    def _record_slot_recovery(self, process_id: int) -> int:
        """Record a replacement of the given slot and return how many happened within the window."""
        now = time.time()
        recent = [t for t in self._slot_recovery_history.get(process_id, []) if now - t <= CRASH_LOOP_WINDOW_SECONDS]
        recent.append(now)
        self._slot_recovery_history[process_id] = recent
        return len(recent)

    def reset_recovery_counter(self) -> None:
        """Zero the cumulative recovery/slowdown counters at a benchmark level boundary.

        The warm benchmark worker reuses one process pool across levels. These counters are otherwise
        only ever incremented, so without this every level after the first genuine recovery would
        inherit that level's count and read as having recovered itself. This mirrors
        ``WorkerRunMetrics.reset`` (which clears the per-level crash-event list); the slot-recovery
        *history* backing the crash-loop breaker is deliberately left intact so a genuine crash loop
        spanning levels is still caught.
        """
        self._num_process_recoveries = 0
        self._num_lane_start_failures = 0
        self._last_process_recovery_time = None
        self._last_process_recovery_lane = None
        self._num_slowdown_events = 0
        self._paging_victim_replacements = 0

    def _record_start_failure(self, process_info: HordeProcessInfo) -> int:
        """Track consecutive replacements that never advanced past PROCESS_STARTING; return the streak.

        A replacement while still in ``PROCESS_STARTING`` means the slot died (or was killed) before it
        ever became job-capable, so it never proved it can initialise. These are counted consecutively
        and the streak resets the moment a slot is replaced from any later state (it did initialise, then
        failed differently). Unlike :meth:`_record_slot_recovery`, this is independent of how long each
        failed start took, so a slow but deterministic crash-on-start is still caught.
        """
        process_id = process_info.process_id
        if process_info.last_process_state == HordeProcessState.PROCESS_STARTING:
            streak = self._slot_consecutive_start_failures.get(process_id, 0) + 1
            self._slot_consecutive_start_failures[process_id] = streak
            return streak
        self._slot_consecutive_start_failures.pop(process_id, None)
        return 0

    def _quarantine_inference_slot(self, process_info: HordeProcessInfo, reason: str) -> None:
        """Take a crash-looping (or crash-on-start) inference slot out of the pool instead of respawning it.

        The slot has tripped one of the circuit breakers (too many replacements in the window, or too
        many consecutive failures before reaching readiness), so respawning it would just repeat the
        loop and keep starving the worker. Its OS process was already ended by the caller, and the
        caller already recorded the recovery event; here we only drop it from the process map and
        remember it so it is not silently refilled. The lost capacity is surfaced via
        ``num_slots_quarantined`` so the higher-level recovery supervisor (Phase 5) can escalate when
        too much capacity is lost.
        """
        self._quarantined_inference_slots.add(process_info.process_id)
        self._pending_gpu_starts.pop(
            self._pending_gpu_start_key(HordeProcessType.INFERENCE, process_info.process_id),
            None,
        )
        self._num_slots_quarantined += 1
        self._process_map.retire_process(process_info, f"inference slot quarantined: {reason}")
        self._action_ledger.record(
            LedgerEventType.PROCESS_QUARANTINED,
            process_id=process_info.process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
            reason=reason,
        )
        logger.critical(
            f"Inference slot {process_info.process_id} quarantined ({reason}); not respawning it.",
        )

    def rebuild_inference_pool(self, *, reason: str) -> None:
        """Rebuild the inference pool in place: replace live slots and revive quarantined ones.

        The recovery supervisor's soft reset uses this to give a wedged worker (e.g. every slot
        quarantined by the crash-loop breaker) a clean start without restarting the parent process or
        detaching the TUI. The crash-loop history is cleared first: this is a deliberate, supervised
        rebuild, not the unbounded respawn loop the breaker guards against, so prior replacements must
        not immediately re-quarantine the fresh slots.
        """
        logger.error(f"Soft reset: rebuilding inference pool ({reason}).")
        self._slot_recovery_history.clear()
        self._slot_consecutive_start_failures.clear()

        revived = sorted(self._quarantined_inference_slots)
        self._quarantined_inference_slots.clear()

        live = [p for p in self._process_map.values() if p.process_type == HordeProcessType.INFERENCE]
        # Nudge every victim toward exit first (a parallel head start), then reap them against one shared
        # deadline inside each replacement. A busy child mid-sampling then exits cleanly during the batch
        # window instead of being killed mid-put, which is what tears a frame on the shared status queue; the
        # single budget keeps the whole reset prompt rather than paying a serial per-slot grace.
        for process_info in live:
            self._broadcast_inference_end_request(process_info)
        end_deadline = time.monotonic() + SOFT_RESET_POOL_END_GRACE_SECONDS
        for process_info in live:
            self._replace_inference_process(
                process_info,
                intentional_reason=f"soft reset: {reason}",
                recovery_requeue=True,
                end_join_deadline=end_deadline,
            )

        for slot_id in revived:
            if slot_id not in self._process_map:
                self._request_inference_process_start(
                    slot_id,
                    device_index=self._device_for_new_process(),
                    reason=f"soft reset revive: {reason}",
                )

        self._action_ledger.record(
            LedgerEventType.PROCESS_REPLACED,
            reason=f"soft reset: {reason}",
            detail={"rebuilt_live": len(live), "revived_quarantined": len(revived)},
        )

    def rebuild_safety_pool(self, *, reason: str) -> None:
        """Force the safety pool to be rebuilt (arm + replace), used by the recovery supervisor's soft reset.

        This is a deliberate, supervised rebuild (the soft reset cycles *both* pools to give a wedged
        worker a clean start), not a safety crash. So, mirroring ``rebuild_inference_pool``, it clears the
        safety crash-loop history and marks the replacement intentional: the rebuilt safety pool is not
        counted as a process recovery and does not feed the safety crash-loop breaker. Otherwise a single
        soft reset whose wedge was the *inference* pool double-counts as two recoveries (the healthy safety
        pool being collateral), and the soft reset could be re-triggered immediately by its own stale
        safety history.

        The start-failure streak, the intentional-window count, and the respawn backoff are cleared with it,
        for the same reason and with the same bound: a supervised rebuild is a fresh attempt, and if the pool
        still cannot start its rebuilds re-accumulate from zero. For the same reason the respawn re-runs the
        headroom card choice rather than keeping the previous pin (:meth:`_place_rebuilt_safety_afresh`).
        """
        logger.error(f"Soft reset: rebuilding safety pool ({reason}).")
        self._safety_rebuild_places_afresh = True
        self._safety_recovery_history.clear()
        self._safety_start_gate.reset()
        self._safety_intentional_window_rebuilds = 0
        self._safety_child_failure_in_streak = False
        self._safety_replacement_intentional = True
        self._initiate_safety_replacement()
        self._replace_all_safety_process()

    def _looks_like_oom_kill(self, process_info: HordeProcessInfo) -> bool:
        """Whether a dead slot was SIGKILLed by the OS OOM-killer rather than crashing on its own.

        The fingerprint is a ``SIGKILL`` exit (``exitcode == -9``) while system RAM is below its danger
        floor: the kernel reaps the largest process to relieve memory pressure, so the slot vanishes with
        no exception and no fault ``info`` for the ordinary classifier to read. The low-RAM check is what
        distinguishes this from the worker's own hang-kill (also ``-9``) on a healthy host: when RAM is fine
        a ``-9`` stays an ordinary crash/hang. Never raises: a floor that does not read as a number, or any
        error, reads False and leaves the slot on its ordinary crash path.
        """
        raw_exitcode = getattr(process_info.mp_process, "exitcode", None)
        if raw_exitcode != -9:
            return False
        try:
            bridge_data = self._runtime_config.bridge_data
            pause = bridge_data.ram_pressure_pause_percent
            min_free = bridge_data.ram_pressure_min_free_mb
            pause_pct = float(pause) if isinstance(pause, (int, float)) and not isinstance(pause, bool) else 85.0
            min_free_mb = (
                float(min_free) if isinstance(min_free, (int, float)) and not isinstance(min_free, bool) else 1024.0
            )
            vm = psutil.virtual_memory()
            available_mb = vm.available / (1024 * 1024)
            floor_mb = ram_pressure_floor_mb(
                vm.total / (1024 * 1024),
                pause_percent=pause_pct,
                min_free_mb=min_free_mb,
            )
            return available_mb < floor_mb
        except Exception as e:
            logger.debug(f"OOM-kill check failed: {type(e).__name__} {e}")
            return False

    @staticmethod
    def _deliberate_replacement_reason(
        *,
        intentional_reclaim: bool,
        intentional_reason: str | None,
    ) -> str | None:
        """Name the parent's own reason for replacing a slot, or None when the slot crashed or hung.

        The single definition of what makes a replacement deliberate, so the job faulted by one is attributed
        with the same reason the replacement itself is logged and ledgered under.
        """
        if intentional_reclaim:
            return "idle process cycled to reclaim RAM"
        return intentional_reason

    def _replace_inference_process(
        self,
        process_info: HordeProcessInfo,
        *,
        intentional_reclaim: bool = False,
        intentional_reason: str | None = None,
        resource_fault_reason: str | None = None,
        recovery_requeue: bool = False,
        end_join_deadline: float | None = None,
        allow_while_recovery_parked: bool = False,
        preload_deadline_exceeded: bool = False,
        sampler_overtime_reap: bool = False,
        lane_fault_reason: str | None = None,
    ) -> None:
        """Replace an inference process (because it crashed, hung, timed out, or by deliberate request).

        Frees any shared GPU/disk primitives the dead child may still hold (state-independently; see
        ``_release_held_primitives``), faults its in-flight job, then either respawns the slot or, if
        the slot has been replaced too many times in a short window, quarantines it (crash-loop
        circuit breaker) so a permanently-broken slot cannot spin in an unbounded respawn loop.

        Args:
            process_info: The slot to replace.
            intentional_reclaim: When True, this is a *deliberate* cycle of a healthy idle slot to return
                allocator-retained RAM to the OS, not a crash or hang. The crash bookkeeping is then
                skipped: it is not logged as a recovery, not counted in ``_num_process_recoveries``, and
                not fed to the crash-loop / start-failure breakers (which would otherwise quarantine a
                perfectly healthy slot under sustained RAM pressure, since reclaim-cycles of one slot can
                exceed ``CRASH_LOOP_MAX_REPLACEMENTS`` within the window).
            intentional_reason: When set, this is some *other* deliberate replacement of a healthy slot
                (e.g. the maintenance-mode pool reload), labelled with this reason. It takes the same
                no-crash-bookkeeping path as ``intentional_reclaim``: labelling a deliberate reload
                "crashed or hung" both pollutes the recovery diagnostics and feeds a
                phantom crash into the recovery count and crash-loop breaker. Ignored if
                ``intentional_reclaim`` is also set.
            resource_fault_reason: When set, this is a hang recovery whose cause is a VRAM-resource
                condition (the paged-slowdown watchdog), so the in-flight job is faulted as a resource
                failure. That routes it to the bounded degraded/isolated retry (which clears the device for
                it) rather than a plain re-dispatch onto another over-committed slot. Unlike the intentional
                paths this still takes the full crash/recovery bookkeeping (it *is* a recovery).
            recovery_requeue: When True, this replacement is part of a save-our-ship pool rebuild, so a
                requeued in-flight job is a retry the recovery cycle granted. Marking it lets the same
                cycle's give-up leave the job queued for a dispatch opportunity instead of terminally
                faulting the retry it just granted.
            end_join_deadline: A shared monotonic reap deadline for a batched pool rebuild. When set, this
                slot's end joins against that one budget rather than the per-slot grace, so a whole batch of
                victims already sent END_PROCESS can be reaped in parallel under a single bounded window.
            allow_while_recovery_parked: Permit an explicit operator-requested replacement while automatic
                lifecycle recovery is parked. Shutdown also overrides the park without this flag.
            preload_deadline_exceeded: When True, the slot is being reaped for outstaying ``preload_timeout``
                in ``PRELOADING_MODEL``, so the model it was loading earns a load-failure incident even
                though the child is still alive. Only the preload-window watchdog sets this: a bulk
                replacement that happens to catch a slot mid-preload is no evidence against its model.
            sampler_overtime_reap: When True, the stuck-step watchdog is reaping this slot for running past
                the final-step overtime ceiling, so the in-flight job is faulted terminally instead of
                requeued. The solver is deterministic: a payload that asks for more iterations than the
                doubled schedule allows asks for them again on whichever slot picks it up next, and the
                second burn only shadows the queue until the job misses the horde's dispatch deadline
                anyway. Faulting immediately hands it back for reissue on another worker. Only the
                overtime branch sets this; a mid-run stuck-step reap keeps the ordinary retry.
            lane_fault_reason: When set, the lane-fault streak flagged this live slot (a CUDA context fault, or
                consecutive faults across models). It takes the full recovery bookkeeping, crash-loop breaker
                included, so a slot that keeps breaking is quarantined like one that keeps crashing, and the
                recovery is labelled with this reason.
        """
        if self._automatic_replacement_is_parked() and not allow_while_recovery_parked:
            return
        bridge_data = self._runtime_config.bridge_data
        logger.debug(f"Replacing {process_info}")
        # Fault the job *this* process was working on. It must be taken from process_info, never by
        # scanning the whole map for "the first process holding any in-flight job": a scan could fault
        # an unrelated (often healthy) process's job and can leave this dying process's actual job stuck in
        # INFERENCE_IN_PROGRESS with no owner, wedging the head of the queue indefinitely.
        # The orphaned-job watchdog in the manager is the backstop for any in-progress job that still
        # ends up without an owner; this is the primary, correct path.
        job_to_remove = process_info.current_inference_job()
        if job_to_remove is not None and job_to_remove not in self._job_tracker.jobs_lookup:
            job_to_remove = None

        self._release_held_primitives(process_info)

        if process_info.loaded_horde_model_name is not None:
            self._horde_model_map.expire_entry(process_info.loaded_horde_model_name)
        # Also clear any entry still pointing at this slot by id. When a child reports PROCESS_ENDING
        # before we replace it, on_process_ending already nulled loaded_horde_model_name, so the line
        # above is a no-op and a stale LOADING entry would otherwise pin the model as "resident" on the
        # dead slot, starving the pending job of any re-preload (the soak re-dispatch wedge).
        expired_by_pid = self._horde_model_map.expire_entries_for_process(process_info.process_id)
        if expired_by_pid:
            logger.debug(
                f"Expired model-map entries {expired_by_pid} stranded on dead process {process_info.process_id}",
            )
        # Drop the dead/recycled slot's component residency alongside its model-map entries, so a checkpoint
        # stranded on a gone process never keeps widening the staged-model offer nor the eviction candidate set.
        if self._component_residency_map is not None:
            self._component_residency_map.expire_process(process_info.process_id)

        if job_to_remove is not None:
            # A slot crash/hang mid-job is retryable: the job is requeued to a fresh slot (bounded by
            # max_inference_attempts) rather than faulted outright. The crash gives no resource signal, so
            # it takes the ordinary retry, not the degraded path. The final-step overtime reap is the one
            # exception: that verdict is about the payload, which would burn the next slot identically.
            fault_reason = resource_fault_reason
            if fault_reason is None and sampler_overtime_reap:
                fault_reason = SAMPLER_OVERTIME_FAULT_REASON
            self._job_tracker.handle_job_fault_now(
                faulted_job=job_to_remove,
                process_info=process_info,
                process_timeout=bridge_data.process_timeout,
                retryable=not sampler_overtime_reap,
                is_resource_failure=resource_fault_reason is not None,
                fault_reason=fault_reason,
                recovery_requeue=recovery_requeue,
                deliberate_replacement_reason=self._deliberate_replacement_reason(
                    intentional_reclaim=intentional_reclaim,
                    intentional_reason=intentional_reason,
                ),
            )

        if intentional_reclaim or intentional_reason is not None:
            # A healthy slot is being replaced *deliberately*, not because it crashed or hung: either to
            # return allocator-retained RAM to the OS (the model unload freed the model, but only a respawn
            # reclaims the pages), or for an operational reload such as the maintenance-mode pool refresh.
            # Either way this skips the recovery diagnostics, the process_recoveries count, and the
            # crash-loop / start-failure breakers entirely, so a deliberate replacement is never mistaken
            # for (or accumulated toward) a crash.
            reason = self._deliberate_replacement_reason(
                intentional_reclaim=intentional_reclaim,
                intentional_reason=intentional_reason,
            )
            assert reason is not None
            if intentional_reclaim:
                logger.info(
                    f"Cycling idle process {process_info.process_id} to reclaim "
                    f"{process_info.ram_usage_bytes} bytes of unreleased RAM.",
                )
            else:
                logger.info(
                    f"Replacing process {process_info.process_id} ({reason}); deliberate, not a crash or hang.",
                )
            self._action_ledger.record(
                LedgerEventType.PROCESS_REPLACED,
                process_id=process_info.process_id,
                os_pid=process_info.os_pid,
                launch_identifier=process_info.process_launch_identifier,
                reason=reason,
                detail={
                    "last_state": process_info.last_process_state.name,
                    "ram_usage_bytes": process_info.ram_usage_bytes,
                },
            )
            self._end_inference_process(process_info, join_deadline=end_join_deadline)
            self._process_map.retire_process(process_info, reason)
            self._request_inference_process_start(
                process_info.process_id,
                device_index=process_info.device_index,
                reason=reason,
            )
            return

        failed_model = self._take_recent_load_failure_for_process(process_info.process_id)
        if lane_fault_reason is not None:
            # A slot flagged by its own job results is itself faulty, whatever load failure it reported earlier.
            failed_model = None
        if failed_model is not None:
            # The slot reported it could not load this model, then exited cleanly (its backend may be in an
            # indeterminate state). The fault belongs to the *model*, not the slot, so this is labelled a
            # model-load failure (not the misleading "crashed or hung") and is deliberately kept out of
            # the slot crash-loop/start-failure breakers: those count *slot* sickness, and feeding a poison
            # model's failures into them would quarantine a perfectly healthy slot. The model itself is
            # quarantined by record_model_incident once it crosses the threshold.
            will_quarantine = False
            quarantine_reason = ""
            recovery_reason = f"inference process replaced (failed to load model {failed_model})"
        elif self._looks_like_oom_kill(process_info):
            # A SIGKILL (exitcode -9) while system RAM is critically low is the kernel OOM-killer, not the
            # slot crashing: labelling it "crashed or hung" both misleads the post-mortem and feeds the
            # per-slot crash-loop breaker, which would quarantine a healthy slot for a host-wide memory
            # problem no slot teardown can fix. So it is labelled an OS OOM kill and kept out of the slot
            # breakers, the same way a poison-model load failure is; the RAM-pressure governor and pop
            # throttle address the cause. The job still faults retryable (a resource failure earns a retry).
            will_quarantine = False
            quarantine_reason = ""
            recovery_reason = "inference process replaced (likely OS OOM-killed; system RAM critically low)"
        else:
            # A child that dies natively while preloading (an access violation reading a bad checkpoint, say)
            # never gets to report PRELOADING_FAILED, so the model would escape the per-model counter entirely
            # and keep being dispatched. A child still alive but reaped for outstaying its preload window is
            # the same evidence: it never finishes the load and never reports the failure either. Attribute
            # both to the model being loaded. The slot bookkeeping below still runs: unlike a reported load
            # failure the slot really did die or wedge, and the slot breakers remain the backstop for a slot
            # that fails on every model.
            preloading_model = process_info.loaded_horde_model_name
            if (
                preloading_model is not None
                and process_info.last_process_state is HordeProcessState.PRELOADING_MODEL
                and (preload_deadline_exceeded or not process_info.mp_process.is_alive())
            ):
                self.record_model_incident(preloading_model, ModelIncidentKind.LOAD_FAILURE)
            crash_exitcode = process_info.mp_process.exitcode
            if (
                process_info.loaded_horde_model_name is not None
                and process_info.last_process_state
                in (HordeProcessState.INFERENCE_PRIMED, HordeProcessState.INFERENCE_STARTING)
                and isinstance(crash_exitcode, int)
                and crash_exitcode != 0
            ):
                self._models_that_crashed_a_child_natively.add(process_info.loaded_horde_model_name)
            replacements_in_window = self._record_slot_recovery(process_info.process_id)
            consecutive_start_failures = self._record_start_failure(process_info)
            crash_looped = replacements_in_window > CRASH_LOOP_MAX_REPLACEMENTS
            crash_on_start = consecutive_start_failures >= CRASH_LOOP_MAX_START_FAILURES
            will_quarantine = crash_looped or crash_on_start
            if not will_quarantine:
                quarantine_reason = ""
                recovery_reason = (
                    f"inference process replaced ({lane_fault_reason})"
                    if lane_fault_reason is not None
                    else "inference process replaced (crashed or hung)"
                )
            elif crash_on_start:
                quarantine_reason = (
                    f"crash on start: {consecutive_start_failures} consecutive failures before reaching readiness"
                )
                recovery_reason = f"inference slot quarantined ({quarantine_reason})"
            else:
                quarantine_reason = (
                    f"crash loop: {replacements_in_window} replacements within {CRASH_LOOP_WINDOW_SECONDS:.0f}s"
                )
                recovery_reason = f"inference slot quarantined ({quarantine_reason})"
        # Record the recovery while the process info still reflects the faulted state: ending the
        # process first overwrites last_process_state with PROCESS_ENDING and loses that diagnostic.
        self._log_recovery_diagnostics(process_info, recovery_reason)
        raw_exitcode = getattr(process_info.mp_process, "exitcode", None)
        exitcode = raw_exitcode if isinstance(raw_exitcode, int) else None
        detail: dict[str, str | int | float | bool | None] = {
            "last_state": process_info.last_process_state.name,
            "exitcode": exitcode,
        }
        # A nonzero exit means the child actually crashed (vs. a hang, exitcode None): lift the why from
        # its startup-crash file into the ledger so the structured record explains itself even when the
        # per-subprocess human logs are not kept. Only on a real crash, to avoid attributing a stale crash.
        if exitcode not in (0, None):
            crash_signature = read_last_startup_crash(f"inference_{process_info.process_id}")
            if crash_signature is not None:
                detail["crash_signature"] = crash_signature
                self._surface_environment_fatal_crash(crash_signature)
        self._action_ledger.record(
            LedgerEventType.PROCESS_REPLACED,
            process_id=process_info.process_id,
            os_pid=process_info.os_pid,
            launch_identifier=process_info.process_launch_identifier,
            job_id=str(job_to_remove.id_) if job_to_remove is not None else None,
            reason=recovery_reason,
            detail=detail,
        )
        self._notify_process_recovery(process_info, recovery_reason)

        self._end_inference_process(process_info, join_deadline=end_join_deadline)
        self._count_process_recovery(
            lane=process_info.process_type,
            reason=recovery_reason,
            process_id=process_info.process_id,
            device_index=process_info.device_index,
        )

        if will_quarantine:
            self._quarantine_inference_slot(process_info, quarantine_reason)
            return

        self._process_map.retire_process(process_info, recovery_reason)
        self._request_inference_process_start(
            process_info.process_id,
            device_index=process_info.device_index,
            reason=recovery_reason,
        )

    def _surface_environment_fatal_crash(self, crash_signature: str) -> None:
        """Name the host-environment cause (and remedy) behind a child crash, once per cause.

        See :data:`ENVIRONMENT_FATAL_CRASH_MARKERS` for why: the breakers and the recovery ladder bound
        the respawns but narrate only the mechanism, leaving the actual cause buried in a per-slot
        startup log.
        """
        for marker, remedy in ENVIRONMENT_FATAL_CRASH_MARKERS:
            if marker not in crash_signature or marker in self._reported_environment_fatal_markers:
                continue
            self._reported_environment_fatal_markers.add(marker)
            logger.critical(f"Worker child processes are crashing on a host-environment failure: {remedy}")

    def get_processes_with_model_for_queued_job(self) -> list[int]:
        """Get the processes that have the model for any queued job."""
        processes_with_model_for_queued_job: list[int] = []

        queued_models = {job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None}
        in_progress_models = {job.model for job in self._job_tracker.jobs_in_progress if job.model is not None}

        for p in self._process_map.values():
            if (
                p.loaded_horde_model_name in queued_models
                or p.loaded_horde_model_name in in_progress_models
                or p.last_process_state == HordeProcessState.PRELOADED_MODEL
            ):
                processes_with_model_for_queued_job.append(p.process_id)

        return processes_with_model_for_queued_job

    def _hard_kill_processes(
        self,
        inference: bool = True,
        safety: bool = True,
        all_: bool = True,
    ) -> None:
        """Kill all processes immediately."""
        process_infos = list(self._process_map.values())
        # The downloader deliberately lives outside ProcessMap, but a whole-worker hard stop must still
        # include it or os._exit can orphan that child after killing only the GPU/service lanes.
        if all_ and self._download_process_info is not None:
            process_infos.append(self._download_process_info)

        for process_info in process_infos:
            if (
                (inference and process_info.process_type == HordeProcessType.INFERENCE)
                or (safety and process_info.process_type == HordeProcessType.SAFETY)
                or (all_)
            ):
                try:
                    # Mark the end as intended before the signal lands, exactly as the graceful end paths
                    # do. ``_reap_if_crashed`` keys on this flag alone, so a kill that skipped it reads as
                    # an unexpected exit and can spawn replacements for processes the worker is stopping.
                    process_info.end_intended = True
                    process_info.mp_process.kill()
                    process_info.mp_process.join(1)
                except Exception as e:
                    logger.error(f"Failed to kill process {process_info}: {e}")

        self._process_map.clear()
        self._horde_model_map.root.clear()
        if all_:
            self._download_process_info = None
        self._kill_owned_outside_the_map()
        self.neutralize_message_queue_feeder()

    def _discard_status_queue_backlog(self) -> None:
        """Take and drop whatever the children have put on the status queue since the control loop last read it.

        Bounded by what is readable now: an ``empty()`` that reads True ends it, and so does a read that finds
        nothing, so a queue double that answers neither can only be read a fixed number of times.
        """
        for _ in range(_SHUTDOWN_REAP_DRAIN_LIMIT):
            try:
                if self._process_message_queue.empty():
                    return
                self._process_message_queue.get(block=False)
            except QueueEmpty:
                return
            except Exception as drain_error:  # noqa: BLE001 - teardown must continue across every child
                logger.debug(f"Failed to drain the status queue during shutdown: {type(drain_error).__name__}")
                return

    def neutralize_message_queue_feeder(self) -> None:
        """Abandon buffered puts on every parent-owned child-facing queue so interpreter exit cannot wedge.

        A parent-owned cross-process ``Queue`` spins up a ``QueueFeederThread`` in the parent (the status
        queue is fed both directly and through the in-parent image-utilities lane adapter). Once the parent
        stops draining at teardown, a feeder mid-send toward a child whose read end is already gone blocks in
        ``_send_bytes`` forever, and multiprocessing's atexit ``_finalize_join`` then joins it with no timeout,
        hanging the whole exit until an external watchdog force-kills the tree. Detaching each feeder (the
        buffered bytes are never read again once the parent is exiting) and closing each queue makes the exit
        bounded. Every parent-created child-facing queue is neutralized, not just the status queue, so a queue
        added later cannot reintroduce the wedge. Idempotent and best-effort: teardown must never raise here,
        and one queue failing to close must not skip the rest.
        """
        for queue in self._child_facing_queues:
            try:
                queue.cancel_join_thread()
                queue.close()
            except Exception as e:  # noqa: BLE001 - shutdown must proceed even if the queue is already torn down
                logger.debug(f"Failed to neutralize a child-facing queue feeder: {type(e).__name__}: {e}")

    def _check_and_replace_process(
        self,
        process_info: HordeProcessInfo,
        timeout: float,
        state: HordeProcessState,
        error_message: str,
        *,
        use_state_duration: bool = False,
    ) -> bool:
        """Check if a process has been stuck in a state for too long and replace it if it has.

        Returns:
            True if the process was replaced, False otherwise
        """
        now = time.time()
        if use_state_duration:
            time_elapsed = now - process_info.last_process_state_started_at
        else:
            time_elapsed = now - process_info.last_received_timestamp
            time_elapsed = min(time_elapsed, now - process_info.last_heartbeat_timestamp)

        if time_elapsed > timeout and process_info.last_process_state == state:
            startup_crash = (
                self._startup_crash_for_launch(process_info) if state is HordeProcessState.PROCESS_STARTING else None
            )
            startup_crash_clause = f" (startup crash: {startup_crash})" if startup_crash is not None else ""
            logger.error(f"{process_info} {error_message}, replacing it{startup_crash_clause}")
            self._action_ledger.record(
                LedgerEventType.TIMEOUT_DETECTED,
                process_id=process_info.process_id,
                os_pid=process_info.os_pid,
                launch_identifier=process_info.process_launch_identifier,
                reason=error_message,
                detail={
                    "state": state.name,
                    "elapsed_s": round(time_elapsed, 1),
                    "timeout_s": timeout,
                    "elapsed_source": "state_duration" if use_state_duration else "message_or_heartbeat_silence",
                },
            )
            if process_info.process_type == HordeProcessType.SAFETY:
                self._log_recovery_diagnostics(process_info, error_message)
                # A child the parent had to reap for outstaying a state failed on its own account, exactly as
                # one that died does. Recording that keeps a child wedged in its own startup (which never
                # exits, so the reap path never sees it) reaching the futility verdict.
                self._safety_child_failure_in_streak = True
                # Arm the replacement before driving it: `_replace_all_safety_process` no-ops unless the
                # flag is set, so omitting this (the historical bug) made the safety branch a silent no-op.
                self._initiate_safety_replacement()
                self._replace_all_safety_process()
            if process_info.process_type == HordeProcessType.POST_PROCESS:
                # A lane reaped silent mid-post-processing means the upscaler/face-fixer peak could not be
                # hosted (or the pass wedged). Feed the feature-level circuit breaker so a run of these
                # disables post-processing before the worker keeps faulting into forced-maintenance.
                if state == HordeProcessState.POST_PROCESSING:
                    self._job_tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.VRAM_OVERCOMMIT)
                self._initiate_post_process_replacement()
                self._replace_all_post_process_process()
            if process_info.process_type == HordeProcessType.UTILITIES:
                # The utilities lane reaches this the same way any other lane does (it can be stuck starting
                # or silent while idle), and it has the same end -> delete -> start machine behind the
                # ``_initiate_*`` flag, so it is driven here exactly as the crash reaper drives it. Without
                # this branch the timeout was recorded and announced while nothing was replaced.
                self._initiate_utilities_replacement()
                self._replace_all_utilities_process()
            if process_info.process_type == HordeProcessType.INFERENCE:
                self._replace_inference_process(
                    process_info,
                    preload_deadline_exceeded=state is HordeProcessState.PRELOADING_MODEL,
                )
            return True
        return False

    def _grade_running_inference(self) -> None:
        """Grade in-flight inference against its expected sampling time, escalating notices for slow jobs.

        The hard kill remains the ``inference_step_timeout`` in :meth:`replace_hung_processes`; this adds
        the softer, evidence-based rungs below it (a job measurably slower than its signature's expected
        time) so a slowdown is logged, audited, and counted toward the recovery-supervisor severity
        before the watchdog resorts to replacing the slot. A job with no expected time (cold start) is
        skipped, so this never fires on an uncalibrated worker.

        Sampling time is measured from the first sampling step (``current_first_step_at``), not from
        dispatch: the pre-sampling work a job's features make legitimate (cold VRAM load, aux/ControlNet
        download, prompt encode, hires/post-processing framing) emits no step, so grading it against the
        sampling-only expectation would mislabel a heavy or cold job as a hang candidate. A slot that has
        not yet emitted a step is therefore left to the first-step grace, not graded here.
        """
        now = time.time()
        for process_info in self._process_map.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if process_info.last_process_state != HordeProcessState.INFERENCE_STARTING:
                continue
            first_step_at = process_info.current_first_step_at
            expected = process_info.current_job_expected_sampling_seconds
            if first_step_at is None or expected is None or expected <= 0:
                continue

            elapsed = now - first_step_at
            ratio = elapsed / expected
            level = 2 if ratio >= SLOWDOWN_WARN_RATIO else 1 if ratio >= SLOWDOWN_NOTICE_RATIO else 0
            if level <= process_info.current_job_slowdown_level:
                continue
            process_info.current_job_slowdown_level = level

            owned_job = process_info.current_inference_job()
            job_id = str(owned_job.id_) if owned_job is not None else None
            if level >= 2:
                self._num_slowdown_events += 1
                # Include the residency snapshot: a slowdown this severe on a small-VRAM card is usually
                # the over-commit thrash (weights spilling to system RAM), so capturing which models were
                # resident and the device-wide free VRAM at this moment is the key live diagnostic.
                logger.warning(
                    f"Inference on process {process_info.process_id} is {ratio:.1f}x its expected sampling time "
                    f"({elapsed:.0f}s vs ~{expected:.0f}s); watching for a hang. "
                    f"{self._process_map.residency_snapshot()}",
                )
                self._action_ledger.record(
                    LedgerEventType.SLOWDOWN_DETECTED,
                    process_id=process_info.process_id,
                    os_pid=process_info.os_pid,
                    launch_identifier=process_info.process_launch_identifier,
                    job_id=job_id,
                    reason=f"{ratio:.1f}x expected sampling time",
                    detail={"elapsed_s": round(elapsed, 1), "expected_s": round(expected, 1)},
                )
            else:
                logger.info(
                    f"Inference on process {process_info.process_id} is running slower than expected "
                    f"({ratio:.1f}x ~{expected:.0f}s); not yet a concern.",
                )

    def _replace_if_paged_and_slow(
        self,
        process_info: HordeProcessInfo,
        paging_victims: dict[int, float],
        now: float,
    ) -> bool:
        """Replace a crawling sampler as the last reclaim rung once a card is wedged over the paging cliff.

        The silence-based hang watchdog cannot see this failure mode: when WDDM demotes a card's VRAM to
        system memory, the sampling job keeps emitting steps at seconds-per-iteration pace, so every step
        refreshes the heartbeat and the silence timeout never trips. The card is effectively lost for minutes
        while the job limps to completion. This kill is the terminal rung of the reclaim ladder, reached only
        after every softer rung has failed, and it gates on device-level truth rather than per-PID attribution:

        - The device has been continuously SATURATED (device-free below the hard floor) for at least
          :data:`SATURATION_KILL_MIN_SECONDS`.
        - The verified reclaim ladder has exhausted itself on that card without relieving it
          (``saturation_unresolved``): idle-model unload, cache release, lane pause, and safety off-GPU all ran
          and the card is still over the cliff.
        - This slot is crawling: its per-step floor tripped (steps each running several times their expected
          pace) or its whole-job elapsed grade reached WARN.

        The per-PID PDH paging-victim map is deliberately NOT a gate. The measured LRU physics make it
        structurally unsatisfiable here: WDDM demotes the least-recently-touched allocator, so the process that
        goes slow (the active sampler) and the process whose shared memory grows (the idle squatter) are
        usually different pids, and requiring the slow slot's own pid to appear in the victim set almost never
        held. The map is retained only as a logging hint. Because the ladder is exhausted and the card is still
        SATURATED, the crawling sampler is the last thing left to give the card back. The killed job faults as a
        resource fault, so it earns the single degraded, isolated retry (``RETRY_DEGRADED``) that clears the
        card for it rather than a plain re-dispatch onto another over-committed slot. The crawl signals reset at
        the next job boundary, so one replacement per (slot, job) is guaranteed; the recovery debounce in
        :meth:`replace_hung_processes` further prevents re-entry while the fresh slot spins up. Returns True when
        the slot was replaced.
        """
        if process_info.process_type != HordeProcessType.INFERENCE:
            return False
        # Confine to a slot that is actually sampling. The crawl signals are only cleared on the next job's
        # dispatch, so a slot that finished a slow job and is now idle can still carry them; without this guard,
        # saturation lingering into that gap would reap a healthy idle slot.
        if process_info.last_process_state != HordeProcessState.INFERENCE_STARTING:
            return False
        # The crawl signals are latched while sampling and outlive it. A slot past its last step is decoding,
        # and replacing it discards an image that is about to return.
        if not is_reported_mid_sample(process_info):
            return False

        device_index = process_info.device_index
        saturated_seconds = self._device_saturation_duration_provider(device_index)
        if saturated_seconds < SATURATION_KILL_MIN_SECONDS:
            return False
        if not self._saturation_unresolved_provider(device_index):
            return False
        # The saturation episode is debounced and stays open for a sample or two after the card recovers. A
        # softer rung or a sibling's unload may have just returned the memory, so the latest reading has to be
        # under the hard floor as well.
        reading = self._device_reading_provider(device_index)
        if reading is not None and reading.is_device_wide and reading.free_mb >= hard_floor_mb(reading.total_mb):
            return False

        crawling = (
            process_info.current_job_per_step_floor_tripped
            or process_info.current_job_slowdown_level >= SLOWDOWN_WARN_LEVEL
        )
        if not crawling:
            return False

        os_pid = process_info.os_pid
        expected = process_info.current_job_expected_sampling_seconds
        first_step_at = process_info.current_first_step_at
        ratio = (now - first_step_at) / expected if (first_step_at is not None and expected) else float("nan")
        model = process_info.loaded_horde_model_name
        owned_job = process_info.current_inference_job()
        job_id = str(owned_job.id_) if owned_job is not None else None
        # PDH per-PID attribution is hint-only now: surface the slot's shared figure if it happens to appear,
        # but never gate on it.
        shared_hint_mb = paging_victims.get(os_pid) if os_pid is not None else None

        reason = (
            f"device {device_index} SATURATED {saturated_seconds:.0f}s with the reclaim ladder exhausted and "
            f"this slot crawling ({ratio:.1f}x expected sampling time); replacing to reclaim the card"
        )
        logger.warning(
            f"Inference slot {process_info.process_id} (pid {os_pid}, model {model}) is the last reclaim rung: "
            f"device {device_index} has been SATURATED for {saturated_seconds:.0f}s, every softer reclaim rung "
            f"is exhausted, and the slot is crawling at {ratio:.1f}x its expected sampling time. Replacing it to "
            "reclaim the card."
            + (f" (shared-VRAM hint {shared_hint_mb:.0f}MB)" if shared_hint_mb is not None else ""),
        )
        self._action_ledger.record(
            LedgerEventType.TIMEOUT_DETECTED,
            process_id=process_info.process_id,
            os_pid=os_pid,
            launch_identifier=process_info.process_launch_identifier,
            job_id=job_id,
            reason=reason,
            detail={
                "slowdown_ratio": round(ratio, 2),
                "saturated_seconds": round(saturated_seconds, 1),
                "per_step_floor_tripped": process_info.current_job_per_step_floor_tripped,
            },
        )
        self._paging_victim_replacements += 1
        self._replace_inference_process(process_info, resource_fault_reason=reason)
        return True

    def _effective_first_step_timeout(
        self,
        bridge_data: reGenBridgeData,
        process_info: HordeProcessInfo,
        first_step_timeout: int,
    ) -> int:
        """Widen the pre-first-step grace for a clearance-held child so the parent never kills what it holds.

        Under the GPU denoise clearance lease a dispatched child sits in ``INFERENCE_PRIMED`` emitting no step
        beat until the parent clears it into its load-and-sample window, which the parent may legitimately hold
        while it evicts VRAM to make room. That silent wait is not a hang, so a child that has not yet taken a
        step gets its first-step grace extended by the larger of one lease-acquire window (the child
        self-degrades into unpriced sampling by then, resuming heartbeats) and the time the clearance gate has
        actually withheld this child's job. The measured figure matters because a hold can re-arm across lease
        attempts and outlast a single window, and a watchdog that only budgets one window then reaps a healthy
        child the parent itself was holding. The widening tracks only parent-attributed held time (a child
        wedged after its grant still runs out its unwidened grace), and the structural-queue-wedge recovery
        supervisor remains the backstop for a hold that never resolves. Applies only to a pre-first-step
        primed child under the lease; a sampling child or the no-lease path is unchanged.
        """
        if (
            bridge_data.gpu_sampling_lease_enabled
            and process_info.last_process_state == HordeProcessState.INFERENCE_PRIMED
            and process_info.last_current_step is None
        ):
            held_seconds = self._clearance_held_seconds(process_info.process_id)
            return int(first_step_timeout + max(CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS, held_seconds))
        return first_step_timeout

    def _effective_inference_step_timeout(self, bridge_data: reGenBridgeData, process_info: HordeProcessInfo) -> int:
        """Per-step hang timeout for a slot, widened when it is doing legitimate heartbeat-silent heavy work.

        The flat ``inference_step_timeout`` was calibrated for a light job on an uncontended device. On a
        multi-process worker it false-kills healthy jobs in two ways the live logs show: a single sampling
        step stretched past it by co-residence contention, and a feature phase (hires second pass, VAE
        decode, post-processing setup) that runs inside ``INFERENCE_STARTING`` and emits no step beat for
        far longer than a step. Neither is a hang. This widens the per-step grace, up to
        ``contended_step_timeout`` (floored at ``inference_step_timeout``), only when there is positive
        evidence of such work, so a light single job keeps the tight timeout and a genuinely wedged slot is
        still reaped once it has been continuously silent past the (bounded) grace.

        Precedence, all floored at the base per-step timeout:

        - An over-budget / exclusive admit keeps its dedicated ``overbudget_step_timeout`` (a heavy model
          streaming weights through VRAM every step), unchanged from before and taking priority.
        - The full ``contended_step_timeout`` is granted when the last heartbeat was a
          ``PIPELINE_STATE_CHANGE`` (a heavy non-step phase is running), the slot has been graded
          contention-slowed (``current_job_slowdown_level``), or the job's signature is feature-heavy.
        - Otherwise the grace scales with the job's expected sampling work (heavier job, longer legitimate
          silences), bounded by ``contended_step_timeout``.
        """
        base = bridge_data.inference_step_timeout
        job = process_info.current_inference_job()
        if job is None:
            return base

        if self._job_tracker.is_admitted_over_budget(job) or self._job_tracker.is_admitted_exclusive(job):
            overbudget = bridge_data.overbudget_step_timeout
            if not isinstance(overbudget, int) or isinstance(overbudget, bool):
                return base
            return max(base, overbudget)

        contended = bridge_data.contended_step_timeout
        if not isinstance(contended, int) or isinstance(contended, bool):
            return base
        ceiling = max(base, contended)

        if process_info.last_heartbeat_type == HordeHeartbeatType.PIPELINE_STATE_CHANGE:
            return ceiling
        if process_info.current_job_slowdown_level >= 1:
            return ceiling
        if _job_is_feature_heavy(process_info):
            return ceiling

        expected = process_info.current_job_expected_sampling_seconds
        if isinstance(expected, (int, float)) and not isinstance(expected, bool) and expected > 0:
            scaled = math.ceil(expected * STEP_TIMEOUT_WORK_FACTOR)
            return max(base, min(ceiling, scaled))
        return base

    def _begin_recovery_cooldown(self, replaced: HordeProcessInfo, launches_before: set[int]) -> None:
        """Open the recovery cooldown and note which other launches were already running.

        The cooldown keeps the startup and pool watchdogs off a replacement while it boots. A launch that was
        running before the recovery is not booting, and its inference watchdogs keep the deadlines it had.
        ``launches_before`` is read before the replacement, which puts the new launch in the map.
        """
        self._recently_recovered = True
        self._launches_running_at_recovery = launches_before - {replaced.process_launch_identifier}

    def _replace_if_wedged_mid_inference(
        self,
        process_info: HordeProcessInfo,
        first_step_timeout: int,
        stuck_step_limit: int | None,
    ) -> bool:
        """Replace a slot that is silent past its step timeout or repeats one sampling step, and say whether it was.

        Both watchdogs read the slot's own clocks, so they are also sound for a launch that was running when
        another slot was recovered.
        """
        bridge_data = self._runtime_config.bridge_data
        if self._process_map.is_stuck_on_inference(
            process_info.process_id,
            self._effective_inference_step_timeout(bridge_data, process_info),
            self._effective_first_step_timeout(bridge_data, process_info, first_step_timeout),
        ):
            logger.error(f"{process_info} seems to be stuck mid inference, replacing it")
            self._action_ledger.record(
                LedgerEventType.TIMEOUT_DETECTED,
                process_id=process_info.process_id,
                os_pid=process_info.os_pid,
                launch_identifier=process_info.process_launch_identifier,
                reason="stuck mid inference (no step progress within inference_step_timeout)",
            )
            self._replace_inference_process(process_info)
            return True
        if stuck_step_limit is not None and self._process_map.is_stuck_on_nonadvancing_step(
            process_info.process_id,
            effective_stuck_step_repeat_limit(stuck_step_limit, process_info),
        ):
            # Captured before the replacement clears the slot's sampling position, since it decides
            # whether the in-flight job is retried or handed straight back to the horde.
            overtime_reap = is_sampling_at_final_step(process_info)
            if overtime_reap:
                overtime_reason = (
                    f"past the doubled ceiling its {process_info.last_total_steps}-step schedule earns for a "
                    f"legitimate adaptive-solver overshoot; faulting the job without retry"
                )
            else:
                overtime_reason = f"past the configured limit of {stuck_step_limit}"
            logger.error(
                f"Inference slot {process_info.process_id} is stuck on a non-advancing sampling step "
                f"(reported step {process_info.last_current_step}/{process_info.last_total_steps} without "
                f"advancing {process_info.nonadvancing_step_repeats} times, {overtime_reason}); treating the "
                f"generation as wedged and replacing it (stuck-step watchdog).",
            )
            hung_model = process_info.loaded_horde_model_name
            # Captured before the replacement, which clears the slot's execution ownership: the quarantine
            # counter needs to know which job hung so repeated kills of one job cannot look like a
            # pattern across jobs.
            owned_job = process_info.current_inference_job()
            hung_job_id = str(owned_job.id_) if owned_job is not None else None
            self._action_ledger.record(
                LedgerEventType.TIMEOUT_DETECTED,
                process_id=process_info.process_id,
                os_pid=process_info.os_pid,
                launch_identifier=process_info.process_launch_identifier,
                reason="stuck on a non-advancing sampling step (stuck-step watchdog)",
                detail={"model": hung_model},
            )
            self._replace_inference_process(process_info, sampler_overtime_reap=overtime_reap)
            # Attribute the hang to the model that was sampling. A checkpoint that cannot finish a
            # generation here kills whichever slot it lands on, and those kills round-robin across slots,
            # so the per-slot breaker never sees them; only the per-model counter can stop the storm.
            # Recorded after the replacement so the quarantine sweep also catches the job this slot was
            # holding, whatever the replacement did with it.
            if hung_model is not None:
                self.record_model_incident(
                    hung_model,
                    ModelIncidentKind.SAMPLER_HANG,
                    job_id=hung_job_id,
                )
            return True
        return False

    def replace_hung_processes(self) -> bool:
        """Replaces processes that haven't checked in since `process_timeout` seconds in bridgeData."""
        import threading

        if self._automatic_replacement_is_parked():
            return False

        bridge_data = self._runtime_config.bridge_data

        def timed_unset_recently_recovered() -> None:
            time.sleep(bridge_data.inference_step_timeout)
            self._recently_recovered = False

        now = time.time()
        self._observe_safety_pool_readiness()
        self._observe_service_lane_readiness()
        any_started_pending = self.drain_pending_gpu_starts() > 0
        self.restore_retired_inference_slots()

        # A live inference slot that has advanced past PROCESS_STARTING has proven it can initialise,
        # so clear any consecutive crash-on-start streak it accrued. Only slots that never get past
        # startup keep accumulating toward the crash-on-start breaker in `_replace_inference_process`.
        for live_process in self._process_map.values():
            if (
                live_process.process_type == HordeProcessType.INFERENCE
                and live_process.last_process_state != HordeProcessState.PROCESS_STARTING
            ):
                self._slot_consecutive_start_failures.pop(live_process.process_id, None)

        # Soft, evidence-based slowdown grading runs every tick (cheap, no side effects beyond logging
        # and audit) regardless of the recovery debounce below, which only gates hard replacement.
        self._grade_running_inference()

        any_replaced = False

        # Definitive crashes (the OS process has exited) are reaped immediately, even right after
        # another recovery. A dead child sends no further messages, so deferring its reap behind the
        # recent-recovery debounce would wedge the worker for the debounce window on every burst of
        # crashes (e.g. a replacement that also dies). Unbounded respawns are prevented by the
        # crash-loop circuit breaker in `_replace_inference_process`, not by this debounce.
        # Snapshot the values: recovering a process can mutate the map (safety end/delete/restart).
        for process_info in list(self._process_map.values()):
            if self._reap_if_crashed(process_info):
                any_replaced = True
        # A slot flagged by the lane-fault streak is replaced as definitively as a crashed one, ahead of the
        # recovery debounce: the evidence is already in hand, and a fresh process is the only remedy.
        if self._replace_faulting_inference_lanes():
            any_replaced = True

        if any_replaced:
            self._recently_recovered = True
            threading.Thread(
                target=timed_unset_recently_recovered,
                name="process-recovery-cooldown",
                daemon=True,
            ).start()

        # The first sampling step (which trails the cold model-load/encode work) gets a longer grace than
        # a steady step; is_stuck_on_inference floors this at the per-step timeout, so a config value
        # below it is harmless.
        first_step_timeout = bridge_data.inference_first_step_timeout

        # A slot stuck repeating one sampling step is not silent (it keeps heart-beating), so the
        # silence-based timeout above cannot catch it; the child forwards a non-advancing-repeat count
        # that this limit reaps on instead. Guard the type so a mocked config in tests cannot misfire.
        stuck_step_limit = bridge_data.inference_stuck_step_repeat_limit
        if not isinstance(stuck_step_limit, int) or isinstance(stuck_step_limit, bool):
            stuck_step_limit = None

        # The hang/timeout heuristics below are debounced: a just-replaced process is still spinning
        # up and would otherwise trip the startup / all-processes-timed-out checks before it reports in.
        # A launch that was already running at the recovery is not spinning up, so its inference watchdogs
        # still run, one replacement a pass.
        if self._recently_recovered:
            for process_info in list(self._process_map.values()):
                if process_info.process_launch_identifier not in self._launches_running_at_recovery:
                    continue
                if self._replace_if_wedged_mid_inference(process_info, first_step_timeout, stuck_step_limit):
                    self._launches_running_at_recovery.discard(process_info.process_launch_identifier)
                    any_replaced = True
                    threading.Thread(
                        target=timed_unset_recently_recovered,
                        name="process-recovery-cooldown",
                        daemon=True,
                    ).start()
                    break
            return any_replaced or any_started_pending

        # The parent's freshest WDDM paging attribution (os_pid -> shared MB), empty when there is no
        # current verdict. Read once so every slot is judged against the same snapshot this tick.
        paging_victims = self._wddm_paging_victims_provider(WDDM_PAGING_VICTIM_MAX_AGE_SECONDS)

        # Read once so every condition this tick is judged against the same verdict. Freshness matters as
        # much as the flag: a pool whose slots are all wedged silences the popper, which freezes the flag at
        # its last value, so the raw flag alone would disable the only remedy for that wedge.
        no_jobs_evidence_fresh = self._state.pop_no_jobs_evidence_fresh(now)

        launches_before = {process_info.process_launch_identifier for process_info in self._process_map.values()}
        inference_watchdogs_open = True

        for process_info in list(self._process_map.values()):
            replaced = False
            if inference_watchdogs_open:
                replaced = self._replace_if_paged_and_slow(process_info, paging_victims, now)
                if not replaced:
                    replaced = self._replace_if_wedged_mid_inference(
                        process_info, first_step_timeout, stuck_step_limit
                    )
            if replaced:
                # Ending a child blocks this loop for seconds while the others keep running. Their inference
                # clocks here are then older than messages already queued. The inference watchdogs close for
                # the rest of the pass, and the next pass judges the other slots after the control loop has
                # applied those messages.
                any_replaced = True
                inference_watchdogs_open = False
                self._begin_recovery_cooldown(process_info, launches_before)
                continue
            # (timeout, state, message, use_state_duration, suppressed_by_fresh_no_jobs_evidence). Only
            # the idle condition is about work arriving, so only it is excused while the horde is known
            # to have nothing: a slot that cannot finish starting, preloading, or post-processing is
            # broken whatever the horde is sending.
            conditions: list[tuple[float, HordeProcessState, str, bool, bool]] = [
                (
                    bridge_data.preload_timeout,
                    HordeProcessState.PRELOADING_MODEL,
                    "seems to be stuck preloading a model",
                    False,
                    False,
                ),
                (
                    bridge_data.preload_timeout,
                    HordeProcessState.PROCESS_STARTING,
                    "seems to be stuck starting",
                    False,
                    False,
                ),
                (
                    bridge_data.post_process_timeout + (3 * bridge_data.max_batch),
                    HordeProcessState.POST_PROCESSING,
                    "seems to be stuck post processing",
                    False,
                    False,
                ),
                (
                    bridge_data.post_process_timeout + (3 * bridge_data.max_batch),
                    HordeProcessState.ALCHEMY_STARTING,
                    "seems to be stuck running an alchemy form",
                    True,
                    False,
                ),
                (
                    bridge_data.process_timeout,
                    HordeProcessState.WAITING_FOR_JOB,
                    "seems to be stuck idle (silent) while there is work to do",
                    False,
                    True,
                ),
            ]

            for timeout, state, error_message, use_state_duration, suppressed_when_no_jobs in conditions:
                if suppressed_when_no_jobs and no_jobs_evidence_fresh:
                    continue
                if self._check_and_replace_process(
                    process_info,
                    timeout,
                    state,
                    error_message,
                    use_state_duration=use_state_duration,
                ):
                    any_replaced = True
                    self._begin_recovery_cooldown(process_info, launches_before)

        if no_jobs_evidence_fresh:
            return any_replaced or any_started_pending

        # ``all(...)`` over an empty map is vacuously True, which would falsely declare "all processes
        # unresponsive" whenever no inference/safety process is running yet: during the startup
        # download-and-scan window and, deliberately, throughout download-only mode. Require at least one
        # process to exist before the all-timed-out verdict can hold, and never declare it while the worker
        # is explicitly held for downloads (it runs no inference by design; the hold is the authority that
        # this is intentional, not a wedge; it is cleared on go-live / start).
        all_processes_timed_out = (
            bool(self._process_map)
            and not self._state.downloads_only_hold
            and all(
                ((now - process_info.last_received_timestamp) > bridge_data.process_timeout)
                for process_info in self._process_map.values()
            )
        )

        shutdown_timed_out = self._state.shutting_down and (now - self._state.shutting_down_time) > (60 * 5)

        if (all_processes_timed_out and not (no_jobs_evidence_fresh or self._recently_recovered)) or (
            shutdown_timed_out
        ):
            if not self._hung_processes_detected:
                self._hung_processes_detected = True
                self._hung_processes_detected_time = now

            last_detected_delta = now - self._hung_processes_detected_time

            if last_detected_delta < 20:
                return any_started_pending

            self._job_tracker._purge_jobs()

            if bridge_data.exit_on_unhandled_faults or self._state.shutting_down:
                logger.error("All processes have been unresponsive for too long, exiting.")

                self._abort_callback()
                if bridge_data.exit_on_unhandled_faults:
                    logger.error("Exiting due to exit_on_unhandled_faults being enabled")

                return True

            logger.error("All processes have been unresponsive for too long, attempting to recover.")
            self._recently_recovered = True

            for process_info in self._process_map.values():
                if process_info.process_type == HordeProcessType.INFERENCE:
                    self._replace_inference_process(process_info)
                    self._any_replaced = True

            threading.Thread(
                target=timed_unset_recently_recovered,
                name="process-recovery-cooldown",
                daemon=True,
            ).start()
        else:
            self._hung_processes_detected = False

        if any_replaced:
            threading.Thread(
                target=timed_unset_recently_recovered,
                name="process-recovery-cooldown",
                daemon=True,
            ).start()

        return any_replaced or any_started_pending

    @property
    def safety_processes_should_be_replaced(self) -> bool:
        """Whether the safety processes should be replaced."""
        return self._safety_processes_should_be_replaced

    @safety_processes_should_be_replaced.setter
    def safety_processes_should_be_replaced(self, value: bool) -> None:
        self._safety_processes_should_be_replaced = value
