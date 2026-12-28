"""A mapping of process IDs to HordeProcessInfo objects."""

from __future__ import annotations

import collections
import statistics
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import override

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from horde_sdk.ai_horde_api.fields import GenerationID
from hordelib.metrics import DownloadEvent, JobPhaseMetrics
from loguru import logger
from pydantic import ConfigDict

from horde_worker_regen.process_management._internal.util import throttled_log_level
from horde_worker_regen.process_management.fd_limits import (
    FD_HEADROOM_WARN_FRACTION,
    descriptor_headroom_fraction,
)
from horde_worker_regen.process_management.ipc.messages import (
    TERMINAL_PROCESS_STATES,
    HeldComponentSnapshot,
    HordeControlFlag,
    HordeHeartbeatType,
    HordeProcessState,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType, WorkerCapability
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo, LoadCompletionSample

MEMORY_REPORT_LOG_INTERVAL_SECONDS = 30.0
"""Seconds between DEBUG-level memory-report lines per process; reports in between are logged at TRACE.

Every process reports its footprint several times a second, so the unthrottled line is one of the
highest-volume emissions in the log while carrying no per-report forensic value: the current figures
are always available from the process map and the full series remains in the TRACE log.
"""

_CONTEXT_ONLY_WITH_DEVICE_MEMORY_TYPES = frozenset({HordeProcessType.SAFETY, HordeProcessType.UTILITIES})
"""Process types whose CUDA context exists only while they hold device memory of their own.

Safety can be placed on the CPU, and the utilities service initialises CUDA without creating a context until an
operation runs on the card. Both report a zero allocator reservation in that state."""


def _holds_device_context(process_info: HordeProcessInfo) -> bool:
    """Return whether a reporting process holds a CUDA context on its card."""
    if process_info.process_type not in _CONTEXT_ONLY_WITH_DEVICE_MEMORY_TYPES:
        return True
    device_memory_mb = (process_info.process_reserved_mb or 0) + (process_info.process_aimdo_mb or 0)
    return device_memory_mb > 0


_EXPECTED_PROCESS_STATE_SOURCES: dict[HordeProcessState, frozenset[HordeProcessState]] = {
    HordeProcessState.DOWNLOAD_COMPLETE: frozenset({HordeProcessState.DOWNLOADING_MODEL}),
    HordeProcessState.PRELOADED_MODEL: frozenset({HordeProcessState.PRELOADING_MODEL}),
    HordeProcessState.PRELOADING_MODEL: frozenset(
        {
            HordeProcessState.WAITING_FOR_JOB,
            HordeProcessState.JOB_RECEIVED,
            HordeProcessState.DOWNLOAD_COMPLETE,
            HordeProcessState.INFERENCE_COMPLETE,
            HordeProcessState.INFERENCE_FAILED,
            HordeProcessState.UNLOADED_MODEL_FROM_RAM,
            HordeProcessState.UNLOADED_MODEL_FROM_VRAM,
            HordeProcessState.PRELOADED_MODEL,
        },
    ),
    HordeProcessState.INFERENCE_PRIMED: frozenset(
        {
            HordeProcessState.WAITING_FOR_JOB,
            HordeProcessState.JOB_RECEIVED,
            HordeProcessState.PRELOADING_MODEL,
            HordeProcessState.PRELOADED_MODEL,
            HordeProcessState.INFERENCE_COMPLETE,
            HordeProcessState.UNLOADED_MODEL_FROM_RAM,
            HordeProcessState.UNLOADED_MODEL_FROM_VRAM,
        },
    ),
    # Normally reached by the first-step upgrade from INFERENCE_PRIMED; the other predecessors remain
    # allowed because stage lanes (disaggregated sample, text-encode) and the simulator emit
    # INFERENCE_STARTING directly as a busy marker without passing through PRIMED.
    HordeProcessState.INFERENCE_STARTING: frozenset(
        {
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.WAITING_FOR_JOB,
            HordeProcessState.JOB_RECEIVED,
            HordeProcessState.PRELOADING_MODEL,
            HordeProcessState.PRELOADED_MODEL,
            HordeProcessState.INFERENCE_COMPLETE,
            HordeProcessState.UNLOADED_MODEL_FROM_RAM,
            HordeProcessState.UNLOADED_MODEL_FROM_VRAM,
        },
    ),
    HordeProcessState.INFERENCE_COMPLETE: frozenset(
        {
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.INFERENCE_STARTING,
        },
    ),
    HordeProcessState.INFERENCE_FAILED: frozenset(
        {
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.INFERENCE_STARTING,
            HordeProcessState.JOB_RECEIVED,
        },
    ),
    HordeProcessState.POST_PROCESSING: frozenset(
        {
            HordeProcessState.WAITING_FOR_JOB,
            HordeProcessState.POST_PROCESSING_COMPLETE,
            HordeProcessState.POST_PROCESSING_FAILED,
        },
    ),
    HordeProcessState.POST_PROCESSING_COMPLETE: frozenset({HordeProcessState.POST_PROCESSING}),
    HordeProcessState.POST_PROCESSING_FAILED: frozenset({HordeProcessState.POST_PROCESSING}),
    HordeProcessState.EVALUATING_SAFETY: frozenset({HordeProcessState.WAITING_FOR_JOB}),
    HordeProcessState.SAFETY_FAILED: frozenset({HordeProcessState.EVALUATING_SAFETY}),
}
"""Expected previous states for selected process states.

States absent from this table (idle/teardown states and download/unload starts) may be
entered from anywhere; child processes are authoritative about their own state, so an
unexpected transition is logged and applied. Divergence here usually means the
parent's optimistic bookkeeping and the child's reality have drifted apart. The one refusal
is a live state reported after one of ``TERMINAL_PROCESS_STATES``, which
:meth:`ProcessMap.on_process_state_change` drops.
"""

_REPORT_REORDER_WINDOW_SECONDS = 30.0
"""How much older than the held sample a memory report may be and still be read as a reordered report.

A child's interval reporter and its main thread both send reports, so a sample taken earlier can be queued
later. A report older than the held one by more than this is read as a wall clock that stepped back, and is
accepted so the lane's figures do not freeze."""

_RETIRED_LAUNCH_TTL_SECONDS = 300.0
"""How long intentionally retired process launches are kept for late IPC-message matching."""

_MAX_RETIRED_LAUNCHES = 256
"""Hard cap for the retired-launch tombstone registry."""


@dataclass(frozen=True)
class RetiredProcessLaunch:
    """A bounded tombstone for an intentionally retired child-process launch."""

    process_id: int
    process_launch_identifier: int
    process_type: HordeProcessType
    reason: str
    retired_at: float


_RECENT_VRAM_LOAD_SAMPLES = 16
"""How many recent RAM-to-VRAM weight-load durations are kept per card. Long enough that one anomalous upload
does not move the median, short enough that the figure tracks the models the worker is currently serving."""


class ProcessMap(dict[int, HordeProcessInfo]):
    """A mapping of process IDs to HordeProcessInfo objects.

    There are a number of helper methods on this class for querying the state of processes, such as how many are
    busy, how many are doing inference, etc. In addition, there are a number of methods for updating the state of
    processes based on messages received from them, such as heartbeats, memory reports, and process state changes.

    See `on_heartbeat`, `on_memory_report`, `on_process_state_change`, `on_last_job_reference_change`, and
    `on_model_load_state_change` for more details on how the process map is updated based on messages from processes.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        initial: Mapping[int, HordeProcessInfo] | Iterable[tuple[int, HordeProcessInfo]] | None = None,
    ) -> None:
        """Initialize the process map and its retired-launch tombstone registry."""
        super().__init__()
        # Cumulative per-type launch tally. The active map is emptied by teardown (and by a pool rebuild),
        # so "did this run ever start an inference/safety child" cannot be answered from live membership;
        # it is a historical question and is answered from this counter, which no removal decrements.
        self._launch_counts: dict[HordeProcessType, int] = {}
        if initial is not None:
            # ``dict.update`` does not route through ``__setitem__``, so the initial entries are tallied here.
            self.update(initial)
            for process_info in self.values():
                self._launch_counts[process_info.process_type] = (
                    self._launch_counts.get(process_info.process_type, 0) + 1
                )
        self._retired_launches: dict[tuple[int, int], RetiredProcessLaunch] = {}
        # Inference process ids reserved as the pinned sampler of an in-flight disaggregated job. A pinned
        # sampler is booked for that job from the moment the scheduler routes it (in place of START_INFERENCE)
        # until its sampling finishes; while reserved it is skipped by the availability finders so the
        # scheduler cannot dispatch a second (monolithic or disaggregated) job onto it. Unlike a monolithic
        # dispatch, no child message marks the pin, so this parent-side set is the sole booking record.
        self._disaggregation_reserved_process_ids: set[int] = set()
        # Recently observed RAM-to-VRAM weight-load durations per card, newest last. Fed from each finished
        # job's metrics; the clearance lease sizes its handoff window from the median so the incoming child's
        # upload is timed against what uploads on this card actually cost.
        self._recent_vram_load_seconds: dict[int, collections.deque[float]] = {}

    @override
    def __setitem__(self, process_id: int, process_info: HordeProcessInfo) -> None:
        """Install a process launch, tallying it against its type's cumulative launch count."""
        if self.get(process_id) is not process_info:
            self._launch_counts[process_info.process_type] = self._launch_counts.get(process_info.process_type, 0) + 1
        super().__setitem__(process_id, process_info)

    def num_processes_ever_started(self, process_type: HordeProcessType) -> int:
        """Return how many launches of this process type this map has held, including removed ones."""
        return self._launch_counts.get(process_type, 0)

    def reserve_for_disaggregation(self, process_id: int) -> None:
        """Reserve an inference process as a pinned disaggregation sampler (skipped by availability finders)."""
        self._disaggregation_reserved_process_ids.add(process_id)

    def release_disaggregation_reservation(self, process_id: int) -> None:
        """Release a disaggregation sampler reservation, returning the process to the available pool."""
        self._disaggregation_reserved_process_ids.discard(process_id)

    def is_reserved_for_disaggregation(self, process_id: int) -> bool:
        """Whether the process is currently pinned as an in-flight disaggregated job's sampler."""
        return process_id in self._disaggregation_reserved_process_ids

    def process_running_job(self, job: ImageGenerateJobPopResponse) -> HordeProcessInfo | None:
        """The inference process currently dispatched the given in-flight job, if any.

        Matches on typed execution ownership so a preload attribution cannot make an overlap gate read model
        preparation as a running job.
        """
        job_id = job.id_
        for process_info in self.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            referenced = process_info.current_inference_job()
            if referenced is not None and referenced.id_ == job_id:
                return process_info
        return None

    def retire_process(self, process_info: HordeProcessInfo, reason: str) -> HordeProcessInfo | None:
        """Remove a process from the active map and remember its launch for late IPC messages.

        Args:
            process_info: The process launch being intentionally removed from active scheduling state.
            reason: Short reason recorded with the tombstone for diagnostics.

        Returns:
            The removed process info, or None if the active map no longer contains that process id.
        """
        self._prune_retired_launches()
        key = (process_info.process_id, process_info.process_launch_identifier)
        self._retired_launches[key] = RetiredProcessLaunch(
            process_id=process_info.process_id,
            process_launch_identifier=process_info.process_launch_identifier,
            process_type=process_info.process_type,
            reason=reason,
            retired_at=time.time(),
        )
        self._prune_retired_launches()
        return self.pop(process_info.process_id, None)

    def get_retired_launch(
        self,
        process_id: int,
        process_launch_identifier: int,
    ) -> RetiredProcessLaunch | None:
        """Return the retired launch matching this exact process id and launch id, if still retained."""
        self._prune_retired_launches()
        return self._retired_launches.get((process_id, process_launch_identifier))

    def is_retired_launch(self, process_id: int, process_launch_identifier: int) -> bool:
        """Return whether the given process id/launch id pair was intentionally retired."""
        return self.get_retired_launch(process_id, process_launch_identifier) is not None

    def is_launch_active(self, process_id: int, process_launch_identifier: int) -> bool:
        """Return whether this exact process launch is the one currently occupying its slot.

        A launch stops being active once it is replaced (crash recovery installs a new, higher launch
        identifier under a fresh pid) or removed (scale-down, quarantine). Callers holding a reference to
        work that was dispatched to a now-dead launch use this to detect that its result will never
        arrive, since results only ever come from the exact launch the work was sent to.
        """
        info = self.get(process_id)
        return info is not None and info.process_launch_identifier == process_launch_identifier

    def _prune_retired_launches(self) -> None:
        """Prune expired tombstones and enforce the registry size cap."""
        now = time.time()
        expired_keys = [
            key
            for key, retired in self._retired_launches.items()
            if now - retired.retired_at > _RETIRED_LAUNCH_TTL_SECONDS
        ]
        for key in expired_keys:
            self._retired_launches.pop(key, None)

        overflow = len(self._retired_launches) - _MAX_RETIRED_LAUNCHES
        if overflow <= 0:
            return

        oldest_keys = sorted(self._retired_launches, key=lambda key: self._retired_launches[key].retired_at)
        for key in oldest_keys[:overflow]:
            self._retired_launches.pop(key, None)

    def on_heartbeat(
        self,
        process_id: int,
        heartbeat_type: HordeHeartbeatType,
        *,
        percent_complete: int | None = None,
        current_step: int | None = None,
        total_steps: int | None = None,
        iterations_per_second: float | None = None,
        nonadvancing_step_repeats: int = 0,
    ) -> None:
        """Update the heartbeat for the given process ID.

        Args:
            process_id (int): The ID of the process to update.
            heartbeat_type (HordeHeartbeatType): The type of the heartbeat.
            percent_complete (int | None, optional): The percentage of the job that has been completed, \
                if applicable. Defaults to None.
            current_step (int | None, optional): The current sampling step, if applicable (carried by \
                pipeline-state beats at the final step as well as by step beats). Defaults to None.
            total_steps (int | None, optional): The total sampling steps, if applicable. Defaults to None.
            iterations_per_second (float | None, optional): The instantaneous sampling rate, \
                if applicable. Defaults to None.
            nonadvancing_step_repeats (int, optional): The child's running count of consecutive \
                progress reports at the same sampling step without advancing. Defaults to 0.
        """
        self[process_id].last_heartbeat_delta = time.time() - self[process_id].last_heartbeat_timestamp
        self[process_id].last_received_timestamp = time.time()
        self[process_id].last_heartbeat_timestamp = time.time()
        self[process_id].last_heartbeat_type = heartbeat_type
        if heartbeat_type == HordeHeartbeatType.INFERENCE_STEP:
            self[process_id].heartbeats_inference_steps += 1
        else:
            self[process_id].heartbeats_inference_steps = 0

        self[process_id].last_heartbeat_percent_complete = percent_complete
        # The child sends its authoritative running count on every heartbeat (0 while advancing), so
        # store it verbatim rather than re-deriving it here from the (step-less) post-completion beats.
        self[process_id].nonadvancing_step_repeats = nonadvancing_step_repeats

        if heartbeat_type == HordeHeartbeatType.INFERENCE_STEP:
            if self[process_id].current_first_step_at is None:
                # First sampling step of this job: the slot has finished its one-time pre-sampling work,
                # so start the clock the graded-slowdown monitor measures sampling time against.
                self[process_id].current_first_step_at = time.time()
                # The slot has crossed from staging (INFERENCE_PRIMED) into the denoise loop; report the
                # narrowed sampling state so "Sampling" means actually sampling, not waiting for the lease.
                if self[process_id].last_process_state == HordeProcessState.INFERENCE_PRIMED:
                    self[process_id].last_process_state = HordeProcessState.INFERENCE_STARTING
                    self[process_id].last_process_state_started_at = time.time()
            self[process_id].last_iterations_per_second = iterations_per_second

        # Step counts are taken from any beat with a real position, including beats outside INFERENCE_STEP.
        # A sampler saturated at the final step reports that position on pipeline-state beats, and the
        # stuck-step watchdog can only grant the final-step overtime allowance if the parent's view of the
        # position is the true one rather than the last advancing step.
        if current_step is not None:
            self[process_id].last_current_step = current_step
            self[process_id].last_total_steps = total_steps

    def on_process_ending(self, process_id: int) -> None:
        """Update the process map when a process has ended.

        Args:
            process_id (int): The ID of the process that has ended.
        """
        self[process_id].last_process_state = HordeProcessState.PROCESS_ENDING
        self[process_id].last_process_state_started_at = time.time()
        self[process_id].loaded_horde_model_name = None
        self[process_id].loaded_horde_model_baseline = None
        self[process_id].end_launch_job_references()
        # A dead process's device weights go with it, so it can no longer be a retained resident the
        # retention static fit charges or the dispatch path evicts.
        self[process_id].clear_retained_resident()
        # An ending lane does not serve the unloads still queued on its pipe, and its device memory goes with it.
        self[process_id].vram_unloads_outstanding = 0
        # An ending lane does not read the pipe again, and a dead one is not selected, so the mark for the unit of
        # work it held is no longer needed.
        self[process_id].clear_utilities_work()
        self[process_id].batch_amount = 1

        # Drop this slot's last VRAM/RAM sample. A dead process reports nothing further, so its final
        # pre-death figure would otherwise persist in get_free_vram_mb()/RAM accounting and either keep
        # counting freed VRAM as "used" (under-counting headroom) or, once the device reclaims it,
        # over-state headroom. Zeroing total_vram_mb also drops the slot from get_free_vram_mb()'s
        # reporting set until its replacement re-reports real numbers.
        self[process_id].ram_usage_bytes = 0
        self[process_id].ram_private_bytes = None
        self[process_id].vram_usage_mb = 0
        self[process_id].total_vram_mb = 0
        # A dead process's context and allocator reservation are reclaimed by the OS, so drop its last
        # per-process attribution: leaving it would keep charging freed VRAM against the committed ledger.
        self[process_id].process_reserved_mb = None
        self[process_id].process_allocated_mb = None
        self[process_id].process_peak_reserved_mb = None
        self[process_id].process_aimdo_mb = None
        self[process_id].report_sampled_at = None
        # Its unload history goes with its last sample: the pair is only meaningful together, and the
        # replacement starts with neither.
        self[process_id].last_ram_unload_requested_at = None

        self.reset_heartbeat_state(process_id)

        self[process_id].last_received_timestamp = time.time()

    def on_utilities_work_result(self, process_id: int) -> None:
        """Mutate the lane's entry to clear its unit of work when a result from its current launch arrives.

        Each alchemy, annotation and strip result handler calls this before it handles the result.
        A result for work the parent already wrote off still means the lane's control thread is reading again. A
        result from any other lane type is a no-op, since only an image-utilities lane is marked.

        Args:
            process_id: The ID of the process whose result arrived, already matched to its current launch.
        """
        process_info = self.get(process_id)
        if process_info is not None:
            process_info.clear_utilities_work()

    def on_memory_report(
        self,
        process_id: int,
        ram_usage_bytes: int,
        vram_usage_mb: int | None = 0,
        total_vram_mb: int | None = 0,
        open_fds: int | None = None,
        fd_soft_limit: int | None = None,
        process_reserved_mb: int | None = None,
        process_allocated_mb: int | None = None,
        process_peak_reserved_mb: int | None = None,
        process_aimdo_mb: int | None = None,
        report_sampled_at: float | None = None,
        held_components: list[HeldComponentSnapshot] | None = None,
        ram_private_bytes: int | None = None,
        ram_private_peak_bytes: int | None = None,
    ) -> None:
        """Update the memory usage for the given process ID.

        Args:
            process_id (int): The ID of the process to update.
            ram_usage_bytes (int): The amount of RAM used by this process.
            ram_private_bytes (int | None): Unique/private working-set bytes, or None when unavailable.
            ram_private_peak_bytes (int | None): The private peak of a model load this report completes; it \
                records the report as the process's load-completion sample.
            vram_usage_mb (int): The amount of VRAM used by this process.
            total_vram_mb (int): The total amount of VRAM available to this process.
            open_fds (int | None): Open descriptors/handles the process reported, or None if unavailable.
            fd_soft_limit (int | None): The process's soft ``RLIMIT_NOFILE`` ceiling, or None if unbounded.
            process_reserved_mb (int | None): This process's own committed device memory (MB) from the torch \
                allocator (excludes its CUDA context), or None off-GPU. The honest per-process VRAM charge.
            process_allocated_mb (int | None): This process's own live (in-use) device memory (MB), or None.
            process_peak_reserved_mb (int | None): This process's peak reserved device memory (MB) over the \
                last report interval, or None.
            process_aimdo_mb (int | None): This process's device memory (MB) in the engine's direct-IO \
                weight pool, captured only if that (currently inert) subsystem is initialised, else 0; or None \
                off-GPU. Disjoint from ``process_reserved_mb``.
            report_sampled_at (float | None): Wall-clock epoch when the child sampled these figures, or None \
                (older children). Used to age the process's contribution for staleness-aware VRAM reconciliation.
            held_components (list[HeldComponentSnapshot] | None): The component-cache entries the process \
                reported holding resident in RAM, or None when it carries no component cache. A None report \
                leaves any prior residency untouched (None means no data, not an empty cache).
        """
        process_info = self[process_id]
        process_info.ram_usage_bytes = ram_usage_bytes
        process_info.ram_private_bytes = ram_private_bytes
        if ram_private_peak_bytes is not None:
            settled_bytes = ram_private_bytes if ram_private_bytes is not None else ram_usage_bytes
            process_info.load_completion_sample = LoadCompletionSample(
                process_launch_identifier=process_info.process_launch_identifier,
                model=process_info.loaded_horde_model_name,
                sampled_at=report_sampled_at,
                private_bytes=settled_bytes,
                peak_private_bytes=max(ram_private_peak_bytes, settled_bytes),
            )
        if held_components is not None:
            process_info.held_components = held_components
        held_sampled_at = process_info.report_sampled_at
        reordered = (
            report_sampled_at is not None
            and held_sampled_at is not None
            and 0.0 < held_sampled_at - report_sampled_at <= _REPORT_REORDER_WINDOW_SECONDS
        )
        if not reordered:
            # A sample taken before the held one describes the device as it was, for example before an unload
            # the held sample already reflects. Its device figures are dropped and the rest of the report stands.
            process_info.vram_usage_mb = vram_usage_mb or 0
            process_info.total_vram_mb = total_vram_mb or 0
            process_info.process_reserved_mb = process_reserved_mb
            process_info.process_allocated_mb = process_allocated_mb
            process_info.process_peak_reserved_mb = process_peak_reserved_mb
            process_info.process_aimdo_mb = process_aimdo_mb
            process_info.report_sampled_at = report_sampled_at
        process_info.open_fds = open_fds
        process_info.fd_soft_limit = fd_soft_limit

        process_info.last_received_timestamp = time.time()

        self._warn_on_low_descriptor_headroom(process_info)

        logger.log(
            throttled_log_level(f"process_map.memory_report:{process_id}", MEMORY_REPORT_LOG_INTERVAL_SECONDS),
            f"Process {process_id} memory report: "
            f"ram: {ram_usage_bytes} vram: {vram_usage_mb} total vram: {total_vram_mb} "
            f"fds: {open_fds}/{fd_soft_limit}",
        )

    def _warn_on_low_descriptor_headroom(self, process_info: HordeProcessInfo) -> None:
        """Warn once when a process crosses the descriptor-headroom threshold, re-arming when it recovers.

        A file-descriptor leak (the classic case being PyTorch's ``file_descriptor`` tensor-sharing
        strategy) climbs toward the process's ``RLIMIT_NOFILE`` ceiling and ends in ``EMFILE``, from which
        the slot faults every job while still heart-beating. Surfacing the climb at ``WARNING`` while the
        slot is still serving turns that silent poisoning into an early, named signal. The warning latches
        (rising edge) so it does not spam every report, and re-arms only after usage falls well clear of the
        threshold, so a value hovering at the line does not flap.
        """
        fraction = descriptor_headroom_fraction(process_info.open_fds, process_info.fd_soft_limit)
        if fraction is None:
            return
        if fraction >= FD_HEADROOM_WARN_FRACTION:
            if not process_info.fd_headroom_warned:
                process_info.fd_headroom_warned = True
                logger.warning(
                    f"Process {process_info.process_id} "
                    f"({process_info.loaded_horde_model_name or 'no model loaded'}) is nearing its "
                    f"file-descriptor ceiling: {process_info.open_fds}/{process_info.fd_soft_limit} "
                    f"({fraction * 100:.0f}% in use). A descriptor leak ends in EMFILE ('Too many open "
                    f"files'), which faults every job on the slot until it is recycled.",
                )
        elif process_info.fd_headroom_warned and fraction < FD_HEADROOM_WARN_FRACTION * 0.9:
            process_info.fd_headroom_warned = False
            logger.info(
                f"Process {process_info.process_id} file-descriptor headroom recovered: "
                f"{process_info.open_fds}/{process_info.fd_soft_limit} ({fraction * 100:.0f}% in use).",
            )

    def on_job_metrics(self, process_id: int, phase_metrics: JobPhaseMetrics) -> None:
        """Record a finished job's metrics snapshot for the given process ID."""
        process_info = self[process_id]
        process_info.last_job_metrics = phase_metrics
        process_info.last_received_timestamp = time.time()

        if phase_metrics.vram_used_high_water_mb is not None:
            process_info.vram_used_high_water_mb = max(
                process_info.vram_used_high_water_mb,
                phase_metrics.vram_used_high_water_mb,
            )
        if phase_metrics.ram_used_high_water_mb is not None:
            process_info.ram_used_high_water_mb = max(
                process_info.ram_used_high_water_mb,
                phase_metrics.ram_used_high_water_mb,
            )

        for model_load in phase_metrics.model_loads:
            # Only the GPU upload is kept: it is the part of a load the clearance handoff hides inside an
            # outgoing sampler's tail. A job that found its weights resident reports no such phase.
            if model_load.phase != "ram_to_vram" or model_load.duration_seconds <= 0.0:
                continue
            samples = self._recent_vram_load_seconds.setdefault(
                process_info.device_index,
                collections.deque(maxlen=_RECENT_VRAM_LOAD_SAMPLES),
            )
            samples.append(model_load.duration_seconds)

    def recent_vram_load_seconds(self, device_index: int) -> float | None:
        """Median of recently observed RAM-to-VRAM weight-load seconds on a card, or None when none observed.

        The measured answer to "how long will the next child take to get its weights onto this card", used to
        size the clearance lease's handoff window. None until at least one job on the card has paid an upload.
        """
        samples = self._recent_vram_load_seconds.get(device_index)
        if not samples:
            return None
        return statistics.median(samples)

    def on_download_metrics(self, process_id: int, events: list[DownloadEvent]) -> None:
        """Record ad-hoc download events reported by the given process ID."""
        self[process_id].cumulative_download_events.extend(events)
        self[process_id].last_received_timestamp = time.time()

    def on_process_state_change(self, process_id: int, new_state: HordeProcessState) -> bool:
        """Update the process state for the given process ID.

        Unexpected transitions (per ``_EXPECTED_PROCESS_STATE_SOURCES``) are logged but
        still applied, since the reporting process is the source of truth for its own state.

        A live state reported for an entry that is already ending or ended is refused, for every lane type. A
        replacement is a new entry, so a live state there is stale, and applying it lets the ended launch count as
        a loaded lane that is never deleted. The entry keeps the terminal state and timestamps.

        Args:
            process_id (int): The ID of the process to update.
            new_state (HordeProcessState): The new state of the process.

        Returns:
            True if the state was applied, False if it was refused.
        """
        old_state = self[process_id].last_process_state
        if old_state in TERMINAL_PROCESS_STATES and new_state not in TERMINAL_PROCESS_STATES:
            logger.warning(
                f"Process {process_id} reported {new_state.name} after {old_state.name}. "
                f"Dropped the stale state and kept {old_state.name}.",
            )
            return False

        expected_sources = _EXPECTED_PROCESS_STATE_SOURCES.get(new_state)
        if expected_sources is not None and old_state != new_state and old_state not in expected_sources:
            logger.warning(
                f"Process {process_id} made an unexpected state transition: {old_state.name} -> {new_state.name}",
            )

        now = time.time()
        if old_state != new_state:
            self[process_id].last_process_state_started_at = now
        self[process_id].last_process_state = new_state
        self[process_id].last_received_timestamp = now

        if (
            new_state == HordeProcessState.INFERENCE_COMPLETE
            or new_state == HordeProcessState.INFERENCE_FAILED
            or new_state == HordeProcessState.PRELOADED_MODEL
            or new_state == HordeProcessState.WAITING_FOR_JOB
        ):
            self.reset_heartbeat_state(process_id)
        return True

    def note_liveness_report(self, process_id: int) -> None:
        """Record that a process reported in without telling the parent anything new.

        A repeated state report carries no information about *what* the child is doing, but it is proof the
        child is alive and still driving its own loop, which is what the silence-based watchdogs measure. A
        booting child in particular cannot heartbeat (its main loop has not started) and cannot change state,
        so without this its whole cold start reads as one unbroken silence.
        """
        self[process_id].last_received_timestamp = time.time()

    def on_last_job_reference_change(
        self,
        process_id: int,
        last_job_referenced: ImageGenerateJobPopResponse | None,
    ) -> None:
        """Update the job reference for the given process ID.

        Args:
            process_id (int): The ID of the process to update.
            last_job_referenced (ImageGenerateJobPopResponse | None): The last job referenced by this process.
        """
        if last_job_referenced is not None and (last_job_referenced != self[process_id].last_job_referenced):
            logger.trace(f"Resetting heartbeat for process {process_id}")
            self[process_id].last_heartbeat_delta = 0
            self[process_id].last_heartbeat_timestamp = time.time()
            self[process_id].heartbeats_inference_steps = 0

        self[process_id].last_job_referenced = last_job_referenced
        self[process_id].last_received_timestamp = time.time()

    def on_model_load_state_change(
        self,
        process_id: int,
        horde_model_name: str | None,
        horde_model_baseline: KNOWN_IMAGE_GENERATION_BASELINE | str | None = None,
        last_job_referenced: ImageGenerateJobPopResponse | None = None,
    ) -> None:
        """Update the model load state for the given process ID.

        While a preload is outstanding on the lane, a report about a different model does not change the lane's
        model name, which records the lane's commitment to the preloaded model. The child reads its control pipe in
        order, so that report is the reply to an earlier command, the unload of the previous model, and the load
        queued behind it is still on. The caller updates the model map entry for the reported model as usual.

        Args:
            process_id (int): The ID of the process to update.
            horde_model_name (str): The name of the horde model to update.
            horde_model_baseline (KNOWN_IMAGE_GENERATION_BASELINE): The baseline of the horde model to update.
            last_job_referenced (ImageGenerateJobPopResponse | None, optional): The last job referenced by this \
                 process. Defaults to None.
        """
        process_info = self[process_id]
        # Recorded before the commitment check, so the preload's booking sets the lane to the preloaded model.
        if last_job_referenced is not None:
            if (
                process_info.last_job_referenced is not None
                and last_job_referenced != process_info.last_job_referenced
            ):
                logger.trace(f"Resetting heartbeat for process {process_id}")
                self.reset_heartbeat_state(process_id)
            process_info.record_preload_intent(last_job_referenced)

        if horde_model_name is not None:
            process_info.recently_unloaded_from_ram = False
        process_info.forget_release_cache_request()
        process_info.last_received_timestamp = time.time()

        preload_intent = process_info.preload_job_intent
        if (
            process_info.last_control_flag == HordeControlFlag.PRELOAD_MODEL
            and preload_intent is not None
            and preload_intent.job.model != horde_model_name
        ):
            return

        process_info.loaded_horde_model_name = horde_model_name
        process_info.loaded_horde_model_baseline = horde_model_baseline

    def on_model_load_failed(self, process_id: int, horde_model_name: str) -> None:
        """Drop the lane's record of the model it was loading, because the lane reported that load failed.

        A lane record holds a model name only after a load report said the lane holds the model or is loading it, and a
        failed load means it holds neither. Dispatch and the preload gate read this record, so a record left
        holding the refused model's name sends its jobs straight back to the lane as resident, past the host admission
        a cold load goes through.

        The child reports its previous model unloaded from RAM before it reports the new load, and that report
        already cleared the lane's residency, so only the load's own record is dropped here. A record holding
        another model's name is kept: a failure reported before any load began (a blank name) leaves the previous
        model in place.

        Args:
            process_id (int): The ID of the process that reported the failure.
            horde_model_name (str): The model whose load failed.
        """
        if self[process_id].loaded_horde_model_name != horde_model_name:
            return
        self[process_id].loaded_horde_model_name = None
        self[process_id].loaded_horde_model_baseline = None
        self[process_id].last_received_timestamp = time.time()

    def reconcile_reported_os_pid(self, process_id: int, reported_os_pid: int | None) -> None:
        """Adopt a child's self-reported ``os.getpid()`` as the authoritative OS pid for per-PID telemetry.

        The parent captures ``os_pid`` from the ``mp_process.pid`` spawn handle at launch, which is wrong when
        the interpreter runs behind a launcher-stub ``python.exe``: the handle is the stub's pid while the real
        interpreter (and its CUDA context) live in a grandchild, so PDH paging attribution and the NVML per-PID
        lookups keyed on the handle pid miss entirely. The child self-reports its real pid on every message;
        this overwrites the handle-derived value the first time they differ so per-PID telemetry addresses the
        process that actually holds the GPU context. A None report (an older child) leaves the handle value.
        """
        if reported_os_pid is None or process_id not in self:
            return
        process_info = self[process_id]
        if process_info.os_pid != reported_os_pid:
            logger.debug(
                f"Process {process_id} self-reported os_pid {reported_os_pid} "
                f"(handle-derived was {process_info.os_pid}); adopting the child-reported pid for per-PID "
                "telemetry.",
            )
            process_info.os_pid = reported_os_pid

    def note_vram_materialized(self, process_id: int) -> None:
        """Stamp the monotonic time the parent observed this process materialize VRAM.

        The LIFO ranking key for the reclaim ladder. Called on a VRAM-materializing event (a model reported
        LOADED_IN_VRAM, a GPU process spawned), so the reclaim engine can reclaim the most-recently-
        materialized tenant first.

        A slot reporting weights back in VRAM has also outlived any unload the parent sent it: the command was
        served (or superseded by this load), so the outstanding-unload flag is retired here. Left standing it
        would make the slot permanently ineligible for reclaim, since both the ladder's candidate set and the
        unload actuator read that flag as an unload already in flight.
        """
        process_info = self[process_id]
        process_info.vram_materialized_monotonic = time.monotonic()
        # A fresh materialization is a new tenancy, so whatever the previous unload refused to give back is no
        # longer what this slot is holding; the refusal stops describing it and must not keep it out of reclaim.
        process_info.vram_unload_refused = False
        if process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
            process_info.last_control_flag = None

    def on_vram_unload_refused(
        self,
        process_id: int,
    ) -> None:
        """Record that this slot's last VRAM unload left its weights on the device.

        The child judges the unload by what the device still holds rather than by having issued the command,
        and a backend that could not drop a model a live reference still pins reports the refusal here. Two
        things follow. The slot keeps reading as VRAM-resident, so the ledger is not told about room the card
        does not have. And the outstanding-unload flag is deliberately left standing: every reclaim candidate
        set and the unload actuator already read it as a reason to pass this slot over, so the ladder
        escalates to its next rung instead of asking the same question of the same refusal every tick. Only a
        genuine re-materialization, a verified clear, or the slot's death retires it.

        Args:
            process_id (int): The ID of the process whose unload was not honoured.
        """
        process_info = self[process_id]
        if not process_info.vram_unload_refused:
            logger.warning(
                f"Process {process_id} still holds its weights on the device after an unload; keeping it "
                "recorded as VRAM-resident and passing it over for reclaim.",
            )
        process_info.vram_unload_refused = True

    def on_model_vram_clear(
        self,
        process_id: int,
    ) -> None:
        """Drop this slot's retained residency because its device weights are gone.

        Reached from every report that the slot's model left VRAM: the unload the parent commanded, and
        the child's report that the backend freed weights a retention grant covered. The record is a
        parent-side prediction made at dispatch, and three paths act on it (the retention static fit
        charges it, the dispatch admission gate holds a load behind it, same-model routing sends a
        successor to the slot), so a record left standing over an empty device misprices and misroutes
        for the rest of the session.

        Clearing the in-flight grant with it is what makes this hold against a report that arrives while
        a job is still settling: the settle resolves the grant into the retained record, so clearing only
        the record would let the settle put it straight back.

        Args:
            process_id (int): The ID of the process whose device weights were returned.
        """
        self[process_id].clear_retained_resident()
        self[process_id].vram_unload_refused = False
        self[process_id].forget_release_cache_request()

    def retire_ownership_of_ended_jobs(
        self, in_progress_job_ids: set[GenerationID]
    ) -> list[tuple[int, GenerationID | None]]:
        """Retire every inference ownership whose job is no longer in progress.

        Returns:
            list[tuple[int, GenerationID | None]]: One ``(process_id, job_id)`` pair per retired ownership.

        A lane owning an attempt accepts no job, so an ownership left behind by a path that ended its job
        without a result (a fault, a timeout) would otherwise hold the lane for the rest of its launch.

        Args:
            in_progress_job_ids (set[GenerationID]): IDs of the jobs the tracker holds in progress.
        """
        freed: list[tuple[int, GenerationID | None]] = []
        for process_id, process_info in self.items():
            job = process_info.current_inference_job()
            if job is None or job.id_ in in_progress_job_ids:
                continue
            process_info.retire_inference_ownership(job)
            freed.append((process_id, job.id_))
        return freed

    def on_model_ram_clear(self, process_id: int) -> None:
        """Update the model load state for the given process ID.

        The launch's inference ownership is kept: a job dispatched alongside its preload is still queued
        behind that preload's unload, so a child's ``UNLOADED_MODEL_FROM_RAM`` report says nothing about the
        job ending. A parent-initiated unload keeps it too (:meth:`HordeProcessInfo.clear_job_references`):
        a stale idle report can make a lane that owns a job look like an idle resident. Ownership ends with
        its job or its launch.

        Args:
            process_id (int): The ID of the process to update.
        """
        self[process_id].loaded_horde_model_name = None
        self[process_id].loaded_horde_model_baseline = None
        self[process_id].preload_job_intent = None
        # A model gone from RAM is certainly gone from the device, so no retained residency survives it, and
        # a refusal to give the device back cannot outlive the weights it was about.
        self[process_id].clear_retained_resident()
        self[process_id].vram_unload_refused = False
        self[process_id].forget_release_cache_request()
        self[process_id].recently_unloaded_from_ram = True
        # The reclaim path judges whether an unload actually returned RAM by comparing the slot's next
        # memory report against this stamp; a reading older than it predates the unload entirely.
        self[process_id].last_ram_unload_requested_at = time.time()
        self[process_id].last_received_timestamp = time.time()
        # The model left VRAM, so it no longer has a materialization time; the next materialization restamps.
        self[process_id].vram_materialized_monotonic = None

    def reset_heartbeat_state(self, process_id: int) -> None:
        """Reset the heartbeat state for the given process ID.

        Args:
            process_id (int): The ID of the process to update.
        """
        logger.trace(f"Resetting heartbeat for process {process_id}")
        self[process_id].last_heartbeat_delta = 0
        self[process_id].last_heartbeat_timestamp = time.time()
        self[process_id].heartbeats_inference_steps = 0
        self[process_id].last_heartbeat_percent_complete = None
        # Sampling progress is job-scoped: clear it on reset so a finished job's final step/it-s do not
        # linger and get rendered over an idle process (these are only ever set by INFERENCE_STEP beats).
        self[process_id].last_current_step = None
        self[process_id].last_total_steps = None
        self[process_id].last_iterations_per_second = None
        self[process_id].current_first_step_at = None
        self[process_id].nonadvancing_step_repeats = 0
        # The per-step floor crawl detector is job-scoped like the slowdown grade: clear its streak and the
        # tripped flag at every job boundary so a fresh job starts from a clean slate.
        self[process_id].consecutive_slow_per_steps = 0
        self[process_id].current_job_per_step_floor_tripped = False

    def delete_safety_processes(self) -> None:
        """Clear all safety processes."""
        processes_to_delete = []
        for p in self.values():
            if p.process_type == HordeProcessType.SAFETY:
                processes_to_delete.append(p)

        for process_info in processes_to_delete:
            logger.debug(f"Deleting safety process {process_info.process_id} from process map")
            self.retire_process(process_info, "safety process replacement")

    def is_stuck_on_inference(
        self,
        process_id: int,
        inference_step_timeout: int,
        first_step_timeout: int | None = None,
    ) -> bool:
        """Return true if a process is in inference but has shown no progress within the timeout.

        ``last_heartbeat_timestamp`` advances on every heartbeat the slot emits (including the
        PRELOAD_MODEL heartbeats it sends while staged in ``PRELOADED_MODEL``) and on every
        INFERENCE_STEP, so once the slot enters ``INFERENCE_STARTING`` the wall-clock gap since it is the
        time the slot has gone silent with no sampling progress. Measuring that gap live
        (rather than the previously-used ``last_heartbeat_delta``, which freezes at its last computed
        value the instant heartbeats stop arriving) catches a true hang where the child simply goes
        silent. It also catches a slot wedged *before* its first step (hung at 0%, having never
        emitted an INFERENCE_STEP): the old heartbeat-type and ``percent_complete < 1`` gates gave
        that case a free pass, which is exactly the 0%-hang gap this overhaul closes.

        The first sampling step is special: before it arrives (``last_current_step is None``, cleared at
        every job boundary) the slot is still doing one-time pre-sampling work (streaming a large model's
        components through VRAM, the initial prompt encode) that is legitimately far slower than a
        steady step. When a ``first_step_timeout`` is supplied it governs that pre-first-step window so a
        slow cold start is not mistaken for a hang; the tighter per-step timeout applies once at least one
        step has been observed.
        """
        process_info = self[process_id]
        # INFERENCE_PRIMED is the pre-first-step staging window (the slot dispatched, streaming a model
        # through VRAM / encoding the prompt / waiting for the lease); INFERENCE_STARTING is the denoise
        # loop. Both must be watched: a slot wedged in PRIMED never emits a step, which is the 0%-hang the
        # first_step_timeout branch below is meant to catch.
        if process_info.last_process_state not in (
            HordeProcessState.INFERENCE_PRIMED,
            HordeProcessState.INFERENCE_STARTING,
        ):
            return False

        timeout = inference_step_timeout
        if first_step_timeout is not None and process_info.last_current_step is None:
            timeout = max(inference_step_timeout, first_step_timeout)

        return (time.time() - process_info.last_heartbeat_timestamp) > timeout

    def is_stuck_on_nonadvancing_step(self, process_id: int, repeat_limit: int) -> bool:
        """Return true if a sampling slot keeps reporting the same step without ever advancing.

        This is the wedge :meth:`is_stuck_on_inference` is blind to. There, a hung child goes *silent*
        and the heartbeat-silence gap catches it. Here the child is not silent: the underlying ComfyUI
        generation loops on a single step (in practice the final one, which a healthy job reports exactly
        once), so the child keeps receiving identical progress callbacks and keeps emitting heartbeats.
        Every heartbeat refreshes ``last_heartbeat_timestamp``, so the silence gap never grows and the
        slot sits in ``INFERENCE_STARTING`` forever, holding VRAM and a queue slot while never returning
        a result. The child counts those non-advancing reports and forwards the running count; once it
        crosses ``repeat_limit`` the generation is wedged and the slot must be reaped despite its liveness.

        This is a plain comparison against whatever ceiling the caller has decided applies. The policy
        that picks it (in particular the wider ceiling a legitimate final-step overshoot earns) lives with
        the watchdog, in
        :func:`~horde_worker_regen.process_management.lifecycle.process_lifecycle.effective_stuck_step_repeat_limit`.
        """
        process_info = self[process_id]
        if process_info.last_process_state != HordeProcessState.INFERENCE_STARTING:
            return False
        return process_info.nonadvancing_step_repeats >= repeat_limit

    def get_capable_processes(self, capability: WorkerCapability) -> list[HordeProcessInfo]:
        """Return all processes declaring the given capability.

        Job routing keys on capabilities, not process types; new job kinds (alchemy now,
        audio/video later) dispatch through this rather than growing per-type query methods.
        """
        return [p for p in self.values() if capability in p.capabilities]

    def get_first_available(
        self,
        capability: WorkerCapability,
        disallowed_processes: list[int] | None = None,
        *,
        device_index: int | None = None,
    ) -> HordeProcessInfo | None:
        """Return the first process with the capability that can accept a job, or None.

        Processes without a loaded model are preferred (cheapest to (re)target). An image-utilities lane is
        skipped while it holds a unit of work (:meth:`HordeProcessInfo.holds_utilities_work`) or once its process
        is dead. The adapter of a lane that stopped itself does not read its pipe again, and its entry keeps the
        last live state until the crash reaper runs, so a send to it would block the parent's main loop.

        Args:
            capability: The worker capability the process must have.
            disallowed_processes: Process ids to skip.
            device_index: When given, only consider processes pinned to that card (so a multi-GPU preload
                can target a chosen card); when None, any card.
        """
        disallowed = disallowed_processes or []
        requires_live_process = capability is WorkerCapability.IMAGE_UTILITIES

        for p in self.get_capable_processes(capability):
            if device_index is not None and p.device_index != device_index:
                continue
            if self.is_reserved_for_disaggregation(p.process_id):
                continue
            if requires_live_process and not p.is_process_alive():
                continue
            if (
                p.last_process_state in (HordeProcessState.WAITING_FOR_JOB, HordeProcessState.PRELOADED_MODEL)
                and p.loaded_horde_model_name is None
                and not p.holds_utilities_work()
                and p.process_id not in disallowed
            ):
                return p

        for p in self.get_capable_processes(capability):
            if device_index is not None and p.device_index != device_index:
                continue
            if self.is_reserved_for_disaggregation(p.process_id):
                continue
            if requires_live_process and not p.is_process_alive():
                continue
            if p.can_accept_job() and p.process_id not in disallowed:
                return p

        return None

    def get_free_vram_mb(self, *, device_index: int | None = None) -> float | None:
        """Return the most conservative free VRAM (MB) across GPU-reporting child processes, or None.

        Child processes report ``vram_usage_mb``/``total_vram_mb`` computed as
        ``torch_total - torch_free`` and ``torch_total``, so ``total - usage`` is the
        device-wide free VRAM at sample time. A device-pinned (masked) child sees only its own card as
        ``cuda:0``, so its report is that card's free VRAM; the minimum across reporting processes is used
        as a conservative estimate. Returns None when no GPU-bearing child has reported VRAM yet
        (cold start, CPU-only deployment, or a disabled GPU lane).

        Args:
            device_index: When given, restrict to reporting processes pinned to that card so the figure is
                that card's free VRAM (the per-card budget on a multi-GPU host); when None, the most
                conservative figure across every card (the single-GPU / worker-wide reading).
        """
        free_values = [
            p.total_vram_mb - p.vram_usage_mb
            for p in self.values()
            if p.total_vram_mb > 0 and (device_index is None or p.device_index == device_index)
        ]
        if not free_values:
            return None
        return float(min(free_values))

    def get_reported_total_vram_mb(self, *, device_index: int | None = None) -> float | None:
        """Return the device's total VRAM (MB) as reported by GPU-bearing child processes, or None.

        Children report ``total_vram_mb`` (``torch_total``); a masked child reports its own card's total, so
        the max across reporting processes is the (per-card, when filtered) device total. None until a
        GPU-bearing process has reported (cold start, CPU-only deployment, or a disabled GPU lane). Used by
        the streaming forecast to derive ComfyUI's inference reserve and the free VRAM achievable under sole
        residency.

        Args:
            device_index: When given, restrict to processes pinned to that card (the per-card total on a
                multi-GPU host); when None, the max across every card.
        """
        totals = [
            p.total_vram_mb
            for p in self.values()
            if p.total_vram_mb > 0 and (device_index is None or p.device_index == device_index)
        ]
        if not totals:
            return None
        return float(max(totals))

    def committed_ledger_processes(self, device_index: int | None = None) -> list[HordeProcessInfo]:
        """Return the GPU processes whose footprint the committed-VRAM ledger charges (a shared predicate).

        A process is counted when it has reported a ``process_reserved_mb`` (a GPU-bearing process that has
        sent at least one VRAM-inclusive memory report), holds a CUDA context, and has not entered its terminal
        shutdown states. :meth:`committed_vram_mb`, :meth:`oldest_committed_report_age_seconds`, and the
        scheduler's idle-context residency capture all key on this exact set so the ledger sum, its staleness
        assessment, and the per-context marginal derivation can never disagree about which tenants make it up.

        A safety process moved to the CPU, and the utilities service before it runs an operation on the card,
        report a zero reservation without holding a context. Such a process is no tenant until it reports
        device memory of its own. An inference, post-processing, VAE or component lane creates its context when
        it reads the device, so its zero reservation (a fresh or fully emptied allocator) still marks a tenant.
        """
        processes: list[HordeProcessInfo] = []
        for process_info in self.values():
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_reserved_mb is None:
                continue
            if process_info.last_process_state in (
                HordeProcessState.PROCESS_ENDING,
                HordeProcessState.PROCESS_ENDED,
            ):
                continue
            if not _holds_device_context(process_info):
                continue
            processes.append(process_info)
        return processes

    def committed_vram_mb(self, *, context_constant_mb: float, device_index: int | None = None) -> float:
        """Return the device VRAM (MB) attributable to this worker: the sum of every live GPU process's footprint.

        A process that reports no device memory and holds no context is not summed (see
        :meth:`committed_ledger_processes`), since the context charge is for a CUDA context the process holds
        and a CPU-placed safety process or an idle utilities service holds none.

        Each live GPU process's device footprint is ``context_constant_mb + process_reserved_mb +
        process_aimdo_mb`` (the fixed CUDA-context overhead, plus the process's own byte-exact allocator
        reservation from ``torch.cuda.memory_reserved``, plus any weights held in the engine's direct-IO pool
        the torch allocator cannot see). The aimdo term is inert (0) in the current embedding because nothing
        initialises that subsystem, so weights are counted by ``process_reserved_mb``; it is kept as a
        disjoint, future-proof complement, so summing the two never double-counts. Summed over the live
        GPU-bearing processes, this is the *exact committed device memory attributable to the worker*, the
        ledger arithmetic that is the ONLY way to see an over-commit coming on Windows/WDDM (where the driver
        silently spills to host RAM without ever failing an allocation or showing pressure in
        ``mem_get_info``). It deliberately excludes the shared device baseline (OS/desktop/other apps), which
        is attributable to no worker process; the drift reconciliation adds the baseline back at device level.

        The context constant is resolved by the caller via
        :func:`~horde_worker_regen.process_management.resources.resource_budget.platform_context_constant_mb`
        (measured marginal when available, else the platform seed).

        Args:
            context_constant_mb: The per-process CUDA-context VRAM charge (MB) to add for each live process.
            device_index: When given, sum only processes pinned to that card; when None, sum every card.
        """
        total = 0.0
        for process_info in self.committed_ledger_processes(device_index):
            total += (
                context_constant_mb + (process_info.process_reserved_mb or 0) + (process_info.process_aimdo_mb or 0)
            )
        return total

    def oldest_committed_report_age_seconds(self, *, now: float, device_index: int | None = None) -> float | None:
        """Return the oldest memory-report age (seconds) among the committed ledger's contributors, or None.

        Ages each contributing process's last VRAM-inclusive report against ``now`` and returns the maximum
        (the least-fresh tenant). Returns None when no process currently contributes to the ledger (nothing to
        age). A contributor that has never had a ``report_sampled_at`` (an older child) is treated as
        maximally stale (``inf``): its contribution cannot be dated, so the ledger it is part of cannot be
        trusted as current. The reconciler uses this to treat a stale ledger as an UNKNOWN, incomparable
        tenant rather than reconciling a device anchor against figures a process may have moved far past.

        Args:
            now: The wall-clock epoch (``time.time()``) to age reports against.
            device_index: When given, consider only processes pinned to that card; when None, every card.
        """
        contributors = self.committed_ledger_processes(device_index)
        if not contributors:
            return None
        ages = [(now - p.report_sampled_at) if p.report_sampled_at is not None else float("inf") for p in contributors]
        return max(ages)

    def residency_snapshot(self, *, measured_device_free_mb: float | None = None) -> str:
        """One-line 'which model is resident on which inference slot' summary, for over-commit diagnostics.

        ``vram_usage_mb`` from the memory reports is *device-wide* used (children compute
        ``torch_total - torch_free``), not a per-slot figure, so this reports the per-slot resident model
        and state plus the single device-wide free VRAM. Logged when an over-commit is admitted or a
        slowdown is graded, so a live log shows the residency at the moment free VRAM ran out.

        ``measured_device_free_mb`` is the parent's own device-level reading (NVML), reported beside the
        child-derived figure when a caller has one. The two disagree in exactly the regime these lines are
        read in: under WDDM demand-paging the child's torch view counts paged-out blocks as free and has
        been seen overstating the card by gigabytes, so a snapshot carrying only that figure argues the
        card had room when it did not.
        """
        parts: list[str] = []
        for process_id, process_info in sorted(self.items()):
            if process_info.process_type not in {
                HordeProcessType.INFERENCE,
                HordeProcessType.POST_PROCESS,
                HordeProcessType.VAE_LANE,
            }:
                continue
            if process_info.process_type == HordeProcessType.POST_PROCESS:
                parts.append(f"#{process_id}:post-process[{process_info.last_process_state.name}]")
            elif process_info.process_type == HordeProcessType.VAE_LANE:
                parts.append(f"#{process_id}:vae-lane[{process_info.last_process_state.name}]")
            else:
                model = process_info.loaded_horde_model_name or "-"
                parts.append(f"#{process_id}:{model}[{process_info.last_process_state.name}]")
        # The leading figure stays the tightest card so log parsers keep one number; a multi-card host also
        # names each card's own reading, since a single figure cannot say which card is short.
        free = self.get_free_vram_mb()
        free_str = f"{free:.0f}" if free is not None else "?"
        reporting_cards = sorted({p.device_index for p in self.values() if p.total_vram_mb > 0})
        per_card_str = ""
        if len(reporting_cards) > 1:
            per_card = []
            for index in reporting_cards:
                card_free = self.get_free_vram_mb(device_index=index)
                per_card.append(f"card{index}={card_free:.0f}MB" if card_free is not None else f"card{index}=?")
            per_card_str = f" ({', '.join(per_card)})"
        measured_str = (
            "" if measured_device_free_mb is None else f" measured_device_free_vram={measured_device_free_mb:.0f}MB"
        )
        slots_str = ", ".join(parts) if parts else "none"
        return f"slots=[{slots_str}] device_free_vram={free_str}MB{per_card_str}{measured_str}"

    def num_inference_processes(self) -> int:
        """Return the number of inference processes."""
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.INFERENCE:
                count += 1
        return count

    def num_loaded_inference_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of inference processes that haven't been ended.

        Args:
            device_index: When given, count only processes pinned to that card (the per-card live-context
                count the residency forecast reasons about on a multi-GPU host); when None, count across
                every card.
        """
        count = 0
        for p in self.values():
            if (
                p.process_type == HordeProcessType.INFERENCE
                and p.last_process_state != HordeProcessState.PROCESS_ENDING
                and p.last_process_state != HordeProcessState.PROCESS_ENDED
                and (device_index is None or p.device_index == device_index)
            ):
                count += 1
        return count

    def num_available_inference_processes(self) -> int:
        """Return the number of inference processes that can actually accept a job.

        Keyed on ``can_accept_job()`` (the same predicate the scheduler dispatches against), not on the
        looser ``not is_process_busy()``. The two disagree at the edges: ``not is_process_busy()`` counts
        a dead, ending, failed, or just-unloaded slot (none of which can take a job) as available, and
        omits a ``PRELOADED_MODEL`` slot (which can). Reporting those as capacity is the phantom-capacity
        trap, so this mirrors ``can_accept_job()`` exactly.
        """
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.INFERENCE and p.can_accept_job():
                count += 1
        return count

    def num_starting_processes(self) -> int:
        """Return the number of processes that are currently starting."""
        count = 0
        for p in self.values():
            if p.last_process_state == HordeProcessState.PROCESS_STARTING:
                count += 1
        return count

    def num_starting_processes_alive(self) -> int:
        """Return the number of processes that are booting *and* demonstrably alive.

        Unlike :meth:`num_starting_processes`, a slot counts here only when its OS process is still alive
        (``is_process_alive()``): a child that died mid-boot still reports ``PROCESS_STARTING`` until it is
        reaped, but it is not booting capacity. Callers that treat a live boot as a reason to wait (rather
        than escalate) must use this liveness-aware count so a dead boot is not mistaken for one in flight.
        """
        count = 0
        for p in self.values():
            if p.last_process_state == HordeProcessState.PROCESS_STARTING and p.is_process_alive():
                count += 1
        return count

    def num_starting_inference_processes(self) -> int:
        """Return the number of *inference* slots that are currently starting.

        Narrower than :meth:`num_starting_processes` for the callers whose question is "is capacity for the
        pending inference queue on its way": only an inference slot can take that work, so a safety or
        service-lane child booting is not an answer to it. Those children are cycled by remedies of their
        own, and reading their boots as inference capacity arriving lets a remedy that runs on a cadence
        keep resetting a wedge clock indefinitely.
        """
        count = 0
        for p in self.values():
            if p.process_type != HordeProcessType.INFERENCE:
                continue
            if p.last_process_state == HordeProcessState.PROCESS_STARTING:
                count += 1
        return count

    def get_inference_processes(self) -> list[HordeProcessInfo]:
        """Return a list of all inference processes."""
        return [p for p in self.values() if p.process_type == HordeProcessType.INFERENCE]

    def get_post_process_processes(self) -> list[HordeProcessInfo]:
        """Return a list of all post-processing lane processes."""
        return [p for p in self.values() if p.process_type == HordeProcessType.POST_PROCESS]

    def get_first_available_inference_process(
        self,
        disallowed_processes: list[int] | None = None,
        *,
        device_index: int | None = None,
    ) -> HordeProcessInfo | None:
        """Return the first available inference process, or None if there are none available.

        Args:
            disallowed_processes: Process ids to skip.
            device_index: When given, only consider processes pinned to that card (a multi-GPU preload
                targeting a chosen card); when None, any card.
        """
        return self.get_first_available(WorkerCapability.IMAGE_GEN, disallowed_processes, device_index=device_index)

    def _get_first_inference_process_to_kill(
        self,
        disallowed_processes: list[int] | None = None,
        *,
        preloaded_siblings_stoppable: bool = False,
    ) -> HordeProcessInfo | None:
        """Return the first inference process eligible to be killed, or None if there are none.

        Used during shutdown and by the scale-down victim selection.

        Args:
            disallowed_processes: Process ids to skip.
            preloaded_siblings_stoppable: Treat a process that holds only a completed preload (no dispatched job)
                as idle. A whole-card residency's shrink sets it, since the preload predicts a dispatch the held
                residency withholds and the process holds a context on the card for nothing the residency can
                use. Every other caller leaves it False, so a preload's dispatch is never raced.
        """
        if disallowed_processes is None:
            disallowed_processes = []

        for p in self.values():
            if p.process_type != HordeProcessType.INFERENCE:
                continue

            if p.process_id in disallowed_processes:
                continue

            if p.is_process_busy() and not (preloaded_siblings_stoppable and p.holds_only_a_preload()):
                continue

            # A slot that owns a dispatched job is serving it even while its child still reports idle:
            # a disaggregated sampler is pinned and granted ownership before the sample stage is sent, so
            # it sits in WAITING_FOR_JOB through the encode lane. Ownership spans exactly that window.
            if p.current_inference_job() is not None:
                continue

            # Already ending or ended; the pipe is already closing; do not re-target.
            if p.last_process_state in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED):
                continue

            return p

        return None

    def get_safety_process(self) -> HordeProcessInfo | None:
        """Return the safety process."""
        for p in self.values():
            if p.process_type == HordeProcessType.SAFETY:
                return p
        return None

    def num_safety_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of safety processes.

        Args:
            device_index: When given, count only safety processes pinned to that card, so a per-card
                residency forecast charges the safety CUDA context only against the card it actually sits
                on (the worker runs a single safety process pinned to the first configured card); when None,
                count across every card.
        """
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.SAFETY and (device_index is None or p.device_index == device_index):
                count += 1
        return count

    def num_loaded_safety_processes(self) -> int:
        """Return the number of safety processes that are loaded."""
        count = 0
        for p in self.values():
            if (
                p.process_type == HordeProcessType.SAFETY
                and p.last_process_state != HordeProcessState.PROCESS_STARTING
                and p.last_process_state != HordeProcessState.PROCESS_ENDING
                and p.last_process_state != HordeProcessState.PROCESS_ENDED
            ):
                count += 1

        return count

    def get_first_available_safety_process(self) -> HordeProcessInfo | None:
        """Return the first available safety process, or None if there are none available."""
        for p in self.values():
            if p.process_type == HordeProcessType.SAFETY and p.last_process_state == HordeProcessState.WAITING_FOR_JOB:
                return p
        return None

    def has_serving_safety_process(self) -> bool:
        """Return whether a live safety process is past its startup, whether idle or evaluating a check.

        The OS process is consulted as well as the reported state, because a child that died mid-check keeps
        its last busy state until the lifecycle manager reaps it.
        """
        return any(
            p.process_type == HordeProcessType.SAFETY
            and p.last_process_state != HordeProcessState.PROCESS_STARTING
            and p.is_process_alive()
            for p in self.values()
        )

    def get_stoppable_safety_processes(self) -> list[HordeProcessInfo]:
        """Return safety processes that can be sent an end command.

        This is deliberately broader than ``get_first_available_safety_process``. Dispatch and job-popping
        need a safety process that can accept work; lifecycle teardown needs any live safety process that
        has not already entered its terminal shutdown states.
        """
        return [
            p
            for p in self.values()
            if p.process_type == HordeProcessType.SAFETY
            and p.last_process_state not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
        ]

    def get_post_process_process(self) -> HordeProcessInfo | None:
        """Return the dedicated post-processing process."""
        for p in self.values():
            if p.process_type == HordeProcessType.POST_PROCESS:
                return p
        return None

    def num_post_process_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of dedicated post-processing processes.

        Args:
            device_index: When given, count only post-processing processes pinned to that card, so a
                per-card residency forecast charges the lane's CUDA context only against the card it
                actually sits on; when None, count across every card.
        """
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.POST_PROCESS and (
                device_index is None or p.device_index == device_index
            ):
                count += 1
        return count

    def num_loaded_post_process_processes(self) -> int:
        """Return the number of dedicated post-processing processes that are loaded."""
        count = 0
        for p in self.values():
            if (
                p.process_type == HordeProcessType.POST_PROCESS
                and p.last_process_state != HordeProcessState.PROCESS_STARTING
                and p.last_process_state != HordeProcessState.PROCESS_ENDING
                and p.last_process_state != HordeProcessState.PROCESS_ENDED
            ):
                count += 1

        return count

    def get_first_available_post_process_process(self) -> HordeProcessInfo | None:
        """Return the first available dedicated post-processing process, or None if none are available."""
        for p in self.values():
            if (
                p.process_type == HordeProcessType.POST_PROCESS
                and p.last_process_state == HordeProcessState.WAITING_FOR_JOB
            ):
                return p
        return None

    def get_stoppable_post_process_processes(self) -> list[HordeProcessInfo]:
        """Return dedicated post-processing processes that can be sent an end command.

        Deliberately broader than ``get_first_available_post_process_process``: dispatch needs a process
        that can accept work; lifecycle teardown needs any live process that has not already entered its
        terminal shutdown states.
        """
        return [
            p
            for p in self.values()
            if p.process_type == HordeProcessType.POST_PROCESS
            and p.last_process_state not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
        ]

    def delete_post_process_processes(self) -> None:
        """Clear all dedicated post-processing processes."""
        processes_to_delete = [p for p in self.values() if p.process_type == HordeProcessType.POST_PROCESS]

        for process_info in processes_to_delete:
            logger.debug(f"Deleting post-process process {process_info.process_id} from process map")
            self.retire_process(process_info, "post-process process replacement")

    def get_component_process(self) -> HordeProcessInfo | None:
        """Return the dedicated component lane process, or None if it is not running."""
        for p in self.values():
            if p.process_type == HordeProcessType.COMPONENT:
                return p
        return None

    def num_component_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of dedicated component lane processes (0 or 1).

        Args:
            device_index: When given, count only the component lane if it is pinned to that card, so a
                per-card residency teardown gate waits only on the lane that actually sits on its card;
                when None, count across every card.
        """
        return sum(
            1
            for p in self.values()
            if p.process_type == HordeProcessType.COMPONENT
            and (device_index is None or p.device_index == device_index)
        )

    def num_loaded_component_processes(self) -> int:
        """Return the number of component lane processes past startup and not yet shutting down."""
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.COMPONENT and p.last_process_state not in (
                HordeProcessState.PROCESS_STARTING,
                HordeProcessState.PROCESS_ENDING,
                HordeProcessState.PROCESS_ENDED,
            ):
                count += 1
        return count

    def get_stoppable_component_processes(self) -> list[HordeProcessInfo]:
        """Return component lane processes that can be sent an end command (any not already shutting down)."""
        return [
            p
            for p in self.values()
            if p.process_type == HordeProcessType.COMPONENT
            and p.last_process_state not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
        ]

    def delete_component_processes(self) -> None:
        """Clear all dedicated component lane processes."""
        processes_to_delete = [p for p in self.values() if p.process_type == HordeProcessType.COMPONENT]
        for process_info in processes_to_delete:
            logger.debug(f"Deleting component lane process {process_info.process_id} from process map")
            self.retire_process(process_info, "component lane replacement")

    def get_first_available_vae_lane_process(self) -> HordeProcessInfo | None:
        """Return the first available dedicated VAE lane process, or None if none are available."""
        for p in self.values():
            if (
                p.process_type == HordeProcessType.VAE_LANE
                and p.last_process_state == HordeProcessState.WAITING_FOR_JOB
            ):
                return p
        return None

    def num_vae_lane_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of dedicated VAE lane processes.

        Args:
            device_index: When given, count only VAE lane processes pinned to that card, so a per-card
                residency forecast charges the lane's CUDA context only against the card it actually sits
                on; when None, count across every card.
        """
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.VAE_LANE and (
                device_index is None or p.device_index == device_index
            ):
                count += 1
        return count

    def num_loaded_vae_lane_processes(self) -> int:
        """Return the number of dedicated VAE lane processes that are loaded."""
        count = 0
        for p in self.values():
            if (
                p.process_type == HordeProcessType.VAE_LANE
                and p.last_process_state != HordeProcessState.PROCESS_STARTING
                and p.last_process_state != HordeProcessState.PROCESS_ENDING
                and p.last_process_state != HordeProcessState.PROCESS_ENDED
            ):
                count += 1

        return count

    def get_stoppable_vae_lane_processes(self) -> list[HordeProcessInfo]:
        """Return dedicated VAE lane processes that can be sent an end command.

        Deliberately broader than ``get_first_available_vae_lane_process``: dispatch needs a process that
        can accept work; lifecycle teardown needs any live process that has not already entered its terminal
        shutdown states.
        """
        return [
            p
            for p in self.values()
            if p.process_type == HordeProcessType.VAE_LANE
            and p.last_process_state not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
        ]

    def delete_vae_lane_processes(self) -> None:
        """Clear all dedicated VAE lane processes."""
        processes_to_delete = [p for p in self.values() if p.process_type == HordeProcessType.VAE_LANE]

        for process_info in processes_to_delete:
            logger.debug(f"Deleting VAE lane process {process_info.process_id} from process map")
            self.retire_process(process_info, "VAE lane replacement")

    def num_utilities_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of dedicated image-utilities lane processes.

        Args:
            device_index: When given, count only utilities processes pinned to that card; when None, count
                across every card.
        """
        count = 0
        for p in self.values():
            if p.process_type == HordeProcessType.UTILITIES and (
                device_index is None or p.device_index == device_index
            ):
                count += 1
        return count

    def num_loaded_utilities_processes(self) -> int:
        """Return the number of image-utilities lane processes past startup and not yet shutting down."""
        count = 0
        for p in self.values():
            if (
                p.process_type == HordeProcessType.UTILITIES
                and p.last_process_state != HordeProcessState.PROCESS_STARTING
                and p.last_process_state != HordeProcessState.PROCESS_ENDING
                and p.last_process_state != HordeProcessState.PROCESS_ENDED
            ):
                count += 1
        return count

    def get_stoppable_utilities_processes(self) -> list[HordeProcessInfo]:
        """Return image-utilities lane processes that can be sent an end command.

        Any live process that has not already entered its terminal shutdown states; lifecycle teardown
        needs this broader set than a can-accept-work finder would.
        """
        return [
            p
            for p in self.values()
            if p.process_type == HordeProcessType.UTILITIES
            and p.last_process_state not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
        ]

    def delete_utilities_processes(self) -> None:
        """Clear all dedicated image-utilities lane processes."""
        processes_to_delete = [p for p in self.values() if p.process_type == HordeProcessType.UTILITIES]

        for process_info in processes_to_delete:
            logger.debug(f"Deleting image utilities process {process_info.process_id} from process map")
            self.retire_process(process_info, "image utilities lane replacement")

    def get_process_by_horde_model_name(
        self,
        horde_model_name: str,
        *,
        include_reserved: bool = False,
    ) -> HordeProcessInfo | None:
        """Return a process that has the given horde model loaded, or None if there is none.

        A process pinned as an in-flight disaggregated job's sampler is skipped by default: dispatch selection
        and the orchestrator's crash re-resolution both use this, and neither may steal a sampler already booked
        for another job. ``include_reserved=True`` includes pinned lanes, for residency and pricing queries that
        must know a model's weights are resident even on a lane no job may be dispatched onto yet (the caller
        must not then dispatch onto the returned process without its own can-accept-job check).
        """
        for p in self.values():
            if p.loaded_horde_model_name == horde_model_name and (
                include_reserved or not self.is_reserved_for_disaggregation(p.process_id)
            ):
                return p
        return None

    def get_processes_by_horde_model_name(
        self,
        horde_model_name: str,
        *,
        allowed_cards: set[int] | None = None,
        include_reserved: bool = False,
    ) -> list[HordeProcessInfo]:
        """Return every process that has the given horde model loaded (a model may be resident on >1 card).

        On a multi-GPU host the same model can be loaded on processes pinned to different cards, so this
        returns all such processes rather than the first. ``allowed_cards``, when given, restricts the result
        to processes whose pinned ``device_index`` is in that set (the dispatch router passes the job's
        eligible cards). Pinned disaggregation-sampler lanes are excluded by default and included only for
        residency/pricing queries via ``include_reserved=True``. Single-GPU callers get a one- or zero-element
        list mirroring :meth:`get_process_by_horde_model_name`.
        """
        return [
            p
            for p in self.values()
            if p.loaded_horde_model_name == horde_model_name
            and (allowed_cards is None or p.device_index in allowed_cards)
            and (include_reserved or not self.is_reserved_for_disaggregation(p.process_id))
        ]

    def num_busy_processes(self) -> int:
        """Return the number of processes that are actively engaged in a task.

        This does not include processes which are starting up or shutting down, or in a faulted state.
        """
        count = 0
        for p in self.values():
            if p.is_process_busy():
                count += 1
        return count

    def num_busy_with_inference(self, *, device_index: int | None = None) -> int:
        """Return the number of processes committed to an inference job (staging or sampling).

        Counts both INFERENCE_PRIMED (dispatched, staging its pipeline, holding VRAM) and
        INFERENCE_STARTING (sampling), because a primed slot has already committed the card to a job for
        coresidency and admission purposes even before the first step.

        Args:
            device_index: When given, count only processes pinned to that card; when None, count across
                every card.
        """
        count = 0
        for p in self.values():
            if p.process_type != HordeProcessType.INFERENCE:
                continue
            if device_index is not None and p.device_index != device_index:
                continue
            if p.last_process_state in (
                HordeProcessState.INFERENCE_PRIMED,
                HordeProcessState.INFERENCE_STARTING,
            ):
                count += 1
        return count

    def has_inference_in_progress(self) -> bool:
        """Whether a live inference slot is running a job worker-wide (dispatched/staging or sampling).

        True while a slot is either staging a dispatched job (INFERENCE_PRIMED) or in the denoise loop
        (INFERENCE_STARTING) on a process still alive. This is the "the worker is making forward progress
        on a job" fact the deadlock clear and the wedge assessment both key on, kept in one place so they
        cannot drift apart. Deliberately narrower than ``is_process_busy`` (which also counts
        PROCESS_STARTING / preloading / downloading a not-yet-dispatched model): a slot merely starting or
        loading a model is not yet running a job and must keep the anti-flap guard. A primed slot IS
        running a dispatched job, so it must count, otherwise a staging window (all slots dispatched but
        none stepping yet) would read as all-cards-idle and could trip a false queue-deadlock verdict.
        Worker-wide on purpose: the queue-deadlock premise is itself all-cards-idle, so any one card
        running a job is enough to disprove it.
        """
        for process_info in self.values():
            if process_info.process_type != HordeProcessType.INFERENCE:
                continue
            if not process_info.is_process_alive():
                continue
            if process_info.last_process_state in (
                HordeProcessState.INFERENCE_PRIMED,
                HordeProcessState.INFERENCE_STARTING,
            ):
                return True
        return False

    def num_busy_with_post_processing(self, *, device_index: int | None = None) -> int:
        """Return the number of dedicated post-processing processes actively working a job.

        Args:
            device_index: When given, count only processes pinned to that card; when None, count across
                every card.
        """
        count = 0
        for p in self.values():
            if p.last_process_state != HordeProcessState.POST_PROCESSING:
                continue
            if device_index is not None and p.device_index != device_index:
                continue
            count += 1
        return count

    def reserved_mb_for_type(self, process_type: HordeProcessType, device_index: int | None) -> float:
        """Sum the measured device reservation (MB) of a process type's live processes on a card."""
        total_mb = 0.0
        for process_info in self.values():
            if process_info.process_type != process_type:
                continue
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_reserved_mb is not None:
                total_mb += float(process_info.process_reserved_mb)
        return total_mb

    def card_inference_load(self, device_index: int) -> int:
        """Count a card's inference processes currently busy: the least-loaded routing tie-breaker."""
        return sum(
            1
            for p in self.values()
            if p.process_type == HordeProcessType.INFERENCE and p.device_index == device_index and p.is_process_busy()
        )

    def reserved_by_pid(self, device_index: int | None) -> dict[int, float]:
        """The live GPU processes' measured allocator reservation (MB) keyed by process id, for a card.

        The figure the planned-reserve overlay decays each entry against (a planned charge shrinks as its
        target's reservation materialises). Keyed by :attr:`HordeProcessInfo.process_id`, matching the id the
        planned entries are registered under.
        """
        reserved: dict[int, float] = {}
        for process_info in self.values():
            if device_index is not None and process_info.device_index != device_index:
                continue
            if process_info.process_reserved_mb is None:
                continue
            reserved[process_info.process_id] = float(process_info.process_reserved_mb)
        return reserved

    def bare_context_total_mb(
        self,
        *,
        device_used_mb: float,
        baseline_mb: float,
        device_index: int | None,
    ) -> tuple[float, int] | None:
        """Decompose a truthful device-used reading into the tenants' bare-context total and their count.

        The worker-attributable bare-context total is truthful device-used minus the shared device baseline
        minus every committed-ledger tenant's byte-exact allocator reservation: what remains is only the
        context costs (the one-time CUDA runtime plus one context each), the exact quantity the overhead
        model's marginal derivation is defined over. Charging anything else (the baseline, resident weights,
        another tenant's reservation) into that residual multiplies it across the process count and prices
        the card into a phantom over-commit. Keyed on the committed ledger's tenant set so the marginal
        derivation and the ledger can never disagree about who holds a context. Returns None when the card
        has no ledger tenants; the residual may be negative (a baseline estimate that absorbed context cost),
        which the capture path skips and the invalidation path clamps toward zero.
        """
        tenants = self.committed_ledger_processes(device_index)
        if not tenants:
            return None
        reserved_sum_mb = sum(
            (process_info.process_reserved_mb or 0.0) + (process_info.process_aimdo_mb or 0.0)
            for process_info in tenants
        )
        return device_used_mb - baseline_mb - reserved_sum_mb, len(tenants)

    def num_preloading_processes(self, *, device_index: int | None = None) -> int:
        """Return the number of processes that are preloading models.

        Args:
            device_index: When given, count only processes pinned to that card. The preload-serialization
                gate is per-card on a multi-GPU host: one card loading a checkpoint must not block a load
                onto a different, idle card (separate VRAM, independent of each other's disk-read spike).
        """
        count = 0
        for p in self.values():
            if device_index is not None and p.device_index != device_index:
                continue
            if p.last_process_state == HordeProcessState.PRELOADING_MODEL:
                count += 1
        return count

    def num_preloaded_processes(self) -> int:
        """Return the number of processes that have preloaded models."""
        count = 0
        for p in self.values():
            if p.last_process_state == HordeProcessState.PRELOADED_MODEL:
                count += 1
        return count

    @override
    def __repr__(self) -> str:
        """Return a string representation of the process map."""
        base_string = "Processes: "
        for string in self.get_process_info_strings():
            base_string += string

        return base_string

    @staticmethod
    def _held_components_suffix(process_info: HordeProcessInfo) -> str:
        """Return a compact ``held N comp ~X MB`` suffix for a process's residency, or empty when none.

        Summarises the process's reported component-cache residency (count and summed approximate RAM) for
        the console status line. Empty for a process with no reported residency, so a line without a cache is
        unchanged.
        """
        parts: list[str] = []
        held = process_info.held_components
        if held:
            total_mb = sum(entry.approx_ram_mb for entry in held)
            parts.append(f"held {len(held)} comp ~{round(total_mb)} MB")
        # The process's own device reservation is what an admission hold is netted against and what an
        # unload command is expected to return, so a status line that omits it cannot explain either.
        if process_info.process_reserved_mb is not None:
            allocated = process_info.process_allocated_mb
            live = f" ({allocated} live)" if allocated is not None else ""
            parts.append(f"vram {process_info.process_reserved_mb} MB reserved{live}")
        if not parts:
            return ""
        return f" <fg #7b7d7d>{' | '.join(parts)}</>"

    def get_process_info_strings(self) -> list[str]:
        """Return a list of strings containing information about each process."""
        info_strings = []
        current_time = time.time()
        for process_id, process_info in self.items():
            if process_info.process_type == HordeProcessType.INFERENCE:
                time_passed_seconds = round((current_time - process_info.last_received_timestamp), 2)
                safe_last_control_flag = (
                    process_info.last_control_flag.name if process_info.last_control_flag is not None else None
                )

                process_state_detail = process_info.last_process_state.name

                if (
                    process_info.last_heartbeat_percent_complete is not None
                    and process_info.last_job_referenced is not None
                ):
                    # Log contract: analysis/log_signatures.py (status_sampling_state).
                    process_state_detail = (
                        f"{process_info.last_heartbeat_percent_complete}% of "
                        f"{process_info.last_job_referenced.payload.ddim_steps} steps "
                        f"using {process_info.last_job_referenced.payload.sampler_name}"
                    )
                    if process_info.last_job_referenced.payload.n_iter > 1:
                        process_state_detail += f" ({process_info.last_job_referenced.payload.n_iter}x batch)"

                horde_model_name_and_baseline = (
                    f"<u>{process_info.loaded_horde_model_name}</u> {process_info.loaded_horde_model_baseline})"
                    if process_info.loaded_horde_model_name is not None
                    else "No model loaded"
                )
                last_heartbeat_delta_now = round((current_time - process_info.last_heartbeat_timestamp), 2)
                # Log contract: analysis/log_signatures.py (status_inference_lane).
                info_strings.append(
                    (
                        f"Process {process_id} ({process_state_detail}) "
                        f"({horde_model_name_and_baseline}) "
                        f"<fg #7b7d7d>[last message: {time_passed_seconds} secs ago: {safe_last_control_flag} "
                        f"heartbeat delta: {last_heartbeat_delta_now}]</>"
                        f"{self._held_components_suffix(process_info)}"
                    ),
                    # f"ram: {process_info.ram_usage_bytes} vram: {process_info.vram_usage_mb} ",
                )

            else:
                # Log contract: analysis/log_signatures.py (status_aux_lane).
                info_strings.append(
                    f"Process {process_id}: ({process_info.process_type.name}) "
                    f"{process_info.last_process_state.name} "
                    f"{self._held_components_suffix(process_info)}",
                )

        return info_strings

    def all_waiting_for_job(self) -> bool:
        """Return true if all processes are waiting for a job."""
        return all(
            p.last_process_state in [HordeProcessState.WAITING_FOR_JOB, HordeProcessState.PRELOADED_MODEL]
            for p in self.values()
        )
