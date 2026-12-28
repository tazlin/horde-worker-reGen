"""Contains the base class for all processes, and additional helper types used by processes."""

from __future__ import annotations

import abc
import contextlib
import enum
import os
import queue
import signal
import sys
import threading
import time
from abc import abstractmethod
from collections.abc import Iterator
from enum import auto

try:
    from multiprocessing.connection import PipeConnection as Connection  # type: ignore
except Exception:
    from multiprocessing.connection import Connection  # type: ignore
from multiprocessing.synchronize import Lock

import psutil
from loguru import logger

from horde_worker_regen.process_management._internal._aliased_types import ProcessQueue
from horde_worker_regen.process_management.fd_limits import descriptor_soft_limit, open_descriptor_count
from horde_worker_regen.process_management.ipc.messages import (
    HeldComponentSnapshot,
    HordeControlFlag,
    HordeControlMessage,
    HordeHeartbeatType,
    HordeJobMetricsMessage,
    HordeProcessHeartbeatMessage,
    HordeProcessMemoryMessage,
    HordeProcessState,
    HordeProcessStateChangeMessage,
    PipelineStageTag,
    SamplingWindow,
    UnsupportedControlMessageError,
)
from horde_worker_regen.utils.private_memory import private_ram_usage_bytes

MEMORY_REPORT_INTERVAL_SECONDS = 5.0
"""The cadence (seconds) at which a child's reporter thread samples and sends its memory report.

Module-level because the parent reasons about the age of what a child reported: a reading is only evidence
about a state change the parent commanded once at least one interval has passed since the command. Kept here,
in the torch-free process base module, so the orchestrator can import it without pulling torch in.
"""


class HordeProcessType(enum.Enum):
    """The type of process. This distinguishes between inference, safety, and potentially other process types.

    Process *type* is a lifecycle concept (which entry point, restart policy); job routing is
    driven by :class:`WorkerCapability` instead.
    """

    INFERENCE = auto()
    SAFETY = auto()
    DOWNLOAD = auto()
    """A background model-downloading process; serves no jobs and lives outside the process map."""
    TEXT_BACKEND = auto()
    """An external text-inference program the worker launches and supervises over HTTP.

    Not a worker child in the IPC sense: it has no pipe and no message protocol, so it lives outside the
    process map behind the ``TextBackendSupervisor`` in ``lifecycle/text_backend_supervisor.py``. The
    member exists so the owned-PID registry and lifecycle logs name it consistently."""
    POST_PROCESS = auto()
    """A dedicated post-processing process that keeps the upscaler/face-fixer models resident and runs the
    post-processing phase of image jobs (and the graph-backed alchemy forms) off the inference processes."""
    COMPONENT = auto()
    """A dedicated component lane: the stable producer of shared VAE/text-encoder weights. It serves no jobs;
    it holds a hot-set of canonical components resident and publishes them so inference processes adopt one
    copy instead of each loading their own. See ``workers/component_lane_process.py``."""
    VAE_LANE = auto()
    """A dedicated VAE lane: the disaggregated pipeline's VAE-encode/decode stage. Operationally a
    post-processing-style lane (holds a hordelib backend, serves jobs with results-known-lost semantics,
    pauses/restores off-GPU during whole-card windows, reports ``POST_PROCESSING`` state), but distinct from
    ``POST_PROCESS`` so a busy post-processing lane can never block a critical-path VAE stage and its
    co-residency charge (the tiled-decode spike) stays honest. See ``workers/vae_lane_process.py``."""
    UTILITIES = auto()
    """A dedicated image-utilities lane: the ``horde_image_utilities`` capability service in its own venv.

    Unlike every other type, this process is not a multiprocessing spawn: it is an out-of-venv subprocess
    (``python -m horde_image_utilities``) bridged by a parent-side adapter that speaks the standard IPC
    message vocabulary on its behalf, so the lifecycle, process map, and TUI treat it as an ordinary child.
    It holds the annotator/background-removal stack away from the worker's main environment and answers over
    loopback HTTP. See ``lifecycle/utilities_adapter.py``."""

    @property
    def display_name(self) -> str:
        """The lane's name in the words an operator uses for it.

        The enum names are lifecycle vocabulary (``VAE_LANE``, ``POST_PROCESS``); a surface that tells a
        reader which lane something happened to needs the words the docs and the dashboard use instead.
        """
        return _PROCESS_TYPE_DISPLAY_NAMES[self]


_PROCESS_TYPE_DISPLAY_NAMES: dict[HordeProcessType, str] = {
    HordeProcessType.INFERENCE: "inference slot",
    HordeProcessType.SAFETY: "safety",
    HordeProcessType.DOWNLOAD: "download",
    HordeProcessType.TEXT_BACKEND: "text backend",
    HordeProcessType.POST_PROCESS: "post-processing",
    HordeProcessType.COMPONENT: "component lane",
    HordeProcessType.VAE_LANE: "VAE lane",
    HordeProcessType.UTILITIES: "image utilities",
}
"""Operator-facing name per process type, backing :attr:`HordeProcessType.display_name`."""


ALLOCATOR_CACHE_CAPABLE_PROCESS_TYPES: frozenset[HordeProcessType] = frozenset(
    {
        HordeProcessType.INFERENCE,
        HordeProcessType.SAFETY,
        HordeProcessType.POST_PROCESS,
        HordeProcessType.COMPONENT,
        HordeProcessType.VAE_LANE,
        HordeProcessType.UTILITIES,
    },
)
"""Process types whose control dispatch implements ``RELEASE_ALLOCATOR_CACHE``.

A sender that fans the flag out across the process map (rather than targeting one known lane) must filter
on this set: a control flag delivered outside its receiver's dispatch contract is a routing error the
receiver drops instead of acting on, so the send accomplishes nothing and pollutes the child's log."""


class WorkerCapability(enum.Flag):
    """What kinds of work a process can be dispatched.

    Dispatch decisions key on capabilities rather than process types, so new job kinds
    (alchemy today; audio/video later) add a flag and a handler instead of a process type.
    """

    IMAGE_GEN = enum.auto()
    """Image generation jobs (the inference hot path)."""
    SAFETY_EVAL = enum.auto()
    """Post-generation safety evaluation."""
    ALCHEMY_GRAPH = enum.auto()
    """Graph-backed alchemy forms: upscalers, facefixers."""
    ALCHEMY_CLIP = enum.auto()
    """CLIP-stack alchemy forms: caption, interrogation, nsfw."""
    IMAGE_UTILITIES = enum.auto()
    """Out-of-venv image utilities: ControlNet annotation and background removal (the utilities lane)."""


DEFAULT_CAPABILITIES: dict[HordeProcessType, WorkerCapability] = {
    HordeProcessType.INFERENCE: WorkerCapability.IMAGE_GEN,
    HordeProcessType.SAFETY: WorkerCapability.SAFETY_EVAL | WorkerCapability.ALCHEMY_CLIP,
    HordeProcessType.POST_PROCESS: WorkerCapability.ALCHEMY_GRAPH,
    HordeProcessType.DOWNLOAD: WorkerCapability(0),
    HordeProcessType.COMPONENT: WorkerCapability(0),
    HordeProcessType.VAE_LANE: WorkerCapability(0),
    HordeProcessType.UTILITIES: WorkerCapability.IMAGE_UTILITIES,
}
"""The capabilities each process type declares by default."""


class HordeProcess(abc.ABC):
    """The base class for all sub-processes."""

    process_id: int
    """The ID of the process. This is not the same as the process PID."""
    process_type: HordeProcessType
    """The type of process. This distinguishes between inference, safety, and potentially other process types."""
    process_message_queue: ProcessQueue
    """The queue the main process uses to receive messages from all worker processes."""
    pipe_connection: Connection  # FIXME # TODO - this could be a Queue?
    """Receives `HordeControlMessage`s from the main process."""

    disk_lock: Lock
    """A lock used to prevent multiple processes from accessing disk at the same time."""

    process_launch_identifier: int
    """The unique identifier for this launch."""

    _loop_interval: float = 0.02
    """The time to sleep between each loop iteration."""

    _end_process: bool = False
    """Whether the process should end soon."""

    _memory_report_interval: float = MEMORY_REPORT_INTERVAL_SECONDS
    """The cadence (seconds) of the dedicated reporter thread's interval memory report."""

    _periodic_report_includes_vram: bool = False
    """Whether the interval-driven memory report should sample VRAM.

    GPU-bearing processes (inference, the post-process/VAE/component lanes, and the safety process when it
    holds models on the GPU) set this True so the main process keeps a fresh device-wide free-VRAM figure and
    per-process allocator attribution to budget against. A process with no GPU allocator to read leaves it
    False. When True, the reporter thread still withholds the VRAM read until the device context is already
    initialised (see :meth:`_offthread_vram_sampling_ready`), so the thread never triggers the device init.
    """

    _last_sent_process_state: HordeProcessState = HordeProcessState.PROCESS_STARTING
    """The last process state that was sent to the main process."""

    _reports_held_components: bool = False
    """Whether the interval memory report should attach the component-cache residency snapshot.

    Set True only by a process whose hordelib backend is actually loaded (a non-dry-run inference process or
    VAE/component lane), so the snapshot read touches hordelib solely where it is already resident. Every
    other process (the fakes, the safety/download processes, any dry-run lane) leaves it False and never
    imports hordelib on the memory-report path, keeping the report torch-free where no cache exists."""

    _held_components_read_failed_logged: bool = False
    """Whether the one-shot debug line for a failed component-residency read has already been emitted."""

    def get_vram_usage_mb(self) -> int:
        """Return ``torch_total - torch_free`` (mem_get_info): device-wide used on Linux, per-process view on Windows.

        The platform semantics are load-bearing and differ:

        - **On Linux**, ``mem_get_info`` is device-wide from any process, so this is a true whole-device used
          reading that conflates the shared device baseline (OS/desktop/other apps), every process's fixed
          context overhead, all resident model weights, and any in-flight activation peak. Its correct
          consumer is the parent's free-VRAM computation (``total - used`` gives device-wide free).
        - **On Windows/WDDM**, ``mem_get_info`` is a *per-process view*: the process sees roughly its own
          baseline plus context plus usage and is blind to siblings' usage. This figure is therefore NOT
          device truth on Windows and must never be treated as such, nor read as a device-wide free.

        On neither platform is this a valid *per-process charge*: on Linux it includes the whole device
        baseline and every sibling's VRAM (folding the shared baseline into one context, see the
        baseline-vs-marginal contract in ``scheduling/context_overhead_model``); on Windows it still bundles
        this process's own baseline and context with its usage. The honest per-process charge is
        ``process_reserved_mb`` (see :meth:`get_process_vram_stats`) plus the platform context constant, and
        the truthful device-wide figure on Windows comes only from the parent-side NVML device-total-used read.

        Device-wide free (rather than comfy's ``get_free_memory``, which adds back this process's reclaimable
        torch cache and so under-counts usage and over-states free) is used deliberately: an inflated free
        here is exactly what lets the scheduler admit a heavy model co-resident that then streams, and only
        the device-wide figure correctly attributes VRAM held by other (including leaked) processes that the
        per-process comfy number hides.
        """
        from hordelib.api import get_torch_device_free_vram_mb, get_torch_total_vram_mb

        return get_torch_total_vram_mb() - get_torch_device_free_vram_mb()

    @contextlib.contextmanager
    def periodic_heartbeat(
        self,
        *,
        heartbeat_type: HordeHeartbeatType = HordeHeartbeatType.PIPELINE_STATE_CHANGE,
        interval_seconds: float = 5.0,
    ) -> Iterator[None]:
        """Emit heartbeats while a blocking child operation owns the process loop.

        Model calls are synchronous and can spend minutes inside one backend operation, where the ordinary
        process loop cannot publish liveness. The heartbeat is observational only: state-duration watchdogs
        still bound an operation that remains alive but never completes.
        """
        stop = threading.Event()

        def _report() -> None:
            while not stop.wait(interval_seconds):
                self.send_heartbeat_message(heartbeat_type=heartbeat_type)

        self.send_heartbeat_message(heartbeat_type=heartbeat_type)
        reporter = threading.Thread(
            target=_report,
            name=f"process-{self.process_id}-operation-heartbeat",
            daemon=True,
        )
        reporter.start()
        try:
            yield
        finally:
            stop.set()
            reporter.join(timeout=max(0.1, interval_seconds))

    def get_process_vram_stats(self) -> tuple[int, int, int, int] | None:
        """Return this process's own ``(allocated_mb, reserved_mb, peak_reserved_mb, aimdo_mb)``, or None off-GPU.

        Byte-exact, platform-independent, sibling-independent per-process attribution. The first three come
        from the torch allocator (``memory_reserved`` excludes the CUDA context); reading resets the
        allocator's peak counter, so ``peak_reserved_mb`` is the high-water since the previous report.
        ``aimdo_mb`` is the disjoint complement the torch allocator cannot see: the engine's direct-IO weight
        pool captured *if* that subsystem is initialised. It is inert (always 0) in the current embedding
        because nothing calls its native init, so weights normally live in the torch caching allocator and are
        counted by ``reserved_mb``. None when there is no GPU allocator to read, so the memory report simply
        omits the fields.
        """
        from hordelib.api import get_process_vram_stats

        stats = get_process_vram_stats(reset_peak=True)
        if stats is None:
            return None
        return stats.allocated_mb, stats.reserved_mb, stats.peak_reserved_mb, stats.aimdo_mb

    def get_vram_total_mb(self) -> int:
        """Return the total MB of VRAM available on the GPU."""
        from hordelib.api import get_torch_total_vram_mb

        return get_torch_total_vram_mb()

    def __init__(
        self,
        process_id: int,
        process_message_queue: ProcessQueue,
        pipe_connection: Connection,
        disk_lock: Lock,
        process_launch_identifier: int,
        device_index: int = 0,
    ) -> None:
        """Initialise the process.

        Args:
            process_id (int): The ID of the process. This is not the same as the process PID.
            process_message_queue (ProcessQueue): The queue the main process uses to receive messages from all worker \
                processes.
            pipe_connection (Connection): Receives `HordeControlMessage`s from the main process.
            disk_lock (Lock): A lock used to prevent multiple processes from accessing disk at the same time.
            process_launch_identifier (int): The unique identifier for this launch.
            device_index (int, optional): The stable index of the GPU this process is pinned to, reported \
                back on memory messages so the parent can attribute VRAM per card. Defaults to 0.
        """
        self.process_id = process_id
        self.process_message_queue = process_message_queue
        self.pipe_connection = pipe_connection
        self.disk_lock = disk_lock
        self.process_launch_identifier = process_launch_identifier
        self.device_index = device_index

        self._control_inbox: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._control_reader_stop = threading.Event()
        self._control_reader_thread: threading.Thread | None = None

        self._memory_reporter_stop = threading.Event()
        self._memory_reporter_thread: threading.Thread | None = None

        self.send_process_state_change_message(
            process_state=HordeProcessState.PROCESS_STARTING,
            info="Process starting",
        )

    def _start_control_pipe_reader(self) -> None:
        """Start a daemon thread that drains the control pipe into an in-memory inbox.

        The main loop handles a preload (and its blocking aux-model download) synchronously, so without
        this it stops calling ``recv()`` for the whole download. The parent's ``safe_send_message`` is a
        blocking ``pipe_connection.send()``; once the OS pipe buffer to a non-draining child fills, that
        send blocks the parent's *entire* control loop, which then stops publishing supervisor snapshots
        and the dashboard ages into a false "Worker Unresponsive". Draining on a dedicated thread keeps
        the pipe readable at all times so the parent can never wedge on a busy child. Messages are only
        *handled* on the main loop (see :meth:`receive_and_handle_control_messages`); this thread never
        touches model/GPU state. The download process already does this (its ``_control_loop``); this
        brings the inference and safety processes to parity.
        """
        if self._control_reader_thread is not None:
            return
        thread = threading.Thread(
            target=self._control_pipe_reader_loop,
            name=f"horde-control-reader-{self.process_id}",
            daemon=True,
        )
        self._control_reader_thread = thread
        thread.start()

    def _control_pipe_reader_loop(self) -> None:
        """Block on the control pipe and forward each message to the inbox until told to stop."""
        while not self._control_reader_stop.is_set():
            try:
                # Poll with a timeout so the thread can observe the stop event between messages rather
                # than blocking forever in recv() after the main loop has decided to exit.
                if not self.pipe_connection.poll(0.1):
                    continue
                message = self.pipe_connection.recv()
            except (EOFError, OSError):
                # Parent gone / pipe closed: ask the main loop to exit, then stop draining.
                self._end_process = True
                return
            # Quiesce the side-thread status writer the instant an end is requested, even while the main loop
            # is still busy mid-operation and has not yet drained the inbox. That closes the window in which the
            # memory reporter keeps putting onto the shared status queue right up to a kill, where a put caught
            # mid-frame is what leaves a torn frame on the queue the whole process tree shares.
            if isinstance(message, HordeControlMessage) and message.control_flag == HordeControlFlag.END_PROCESS:
                self._memory_reporter_stop.set()
            self._control_inbox.put(message)

    def _start_memory_reporter_thread(self) -> None:
        """Start a daemon thread that emits the interval memory report independent of the main loop.

        The interval report must keep flowing while the main loop is blocked for the whole duration of a
        GPU operation (a 20-150s sample). If it rode the main loop, every report the parent held would be an
        idle-boundary snapshot taken *after* post-job cleanup (torch reserved back near the CUDA-context
        floor), so the multi-GB mid-job working set would be systematically invisible and the parent's
        committed-VRAM ledger would read far below the device's true usage. A dedicated thread samples on
        ``_memory_report_interval`` regardless of what the main thread is doing, so the parent sees the live
        working set.

        Safety contract: this thread reads *only* observational statistics and never touches model or GPU
        compute state. ``torch.cuda.memory_allocated/reserved/max_reserved`` are lock-protected allocator
        bookkeeping reads, safe from any thread; ``torch.cuda.mem_get_info`` is a CUDA runtime query, safe to
        call cross-thread *once the context is initialised* because a CUDA context is per-process (not
        per-thread), so any thread's query hits the same shared context without disturbing the main thread's
        compute stream. The thread never calls ``empty_cache`` and never mutates any model. The one thing it
        must not do is *initialise* the device: ``mem_get_info`` and ``reset_peak_memory_stats`` lazily create
        the context on the calling thread when none exists, and doing that off the main thread is the hazard.
        So VRAM sampling is gated on :meth:`_offthread_vram_sampling_ready`, which reports readiness only once
        the main thread has already initialised the device; until then the thread reports RAM/FDs and omits
        the VRAM fields.
        """
        if self._memory_reporter_thread is not None:
            return
        thread = threading.Thread(
            target=self._memory_reporter_loop,
            name=f"horde-memory-reporter-{self.process_id}",
            daemon=True,
        )
        self._memory_reporter_thread = thread
        thread.start()

    def _memory_reporter_loop(self) -> None:
        """Emit an interval memory report on the reporter thread until told to stop.

        Sends an immediate first report on start (matching the old main-loop behaviour of reporting soon
        after startup), then one per ``_memory_report_interval``. Any exception in a single sample is
        swallowed and logged so a transient failure never kills the thread and silences all future reports.
        """
        while not self._memory_reporter_stop.is_set():
            try:
                include_vram = self._periodic_report_includes_vram and self._offthread_vram_sampling_ready()
                self.send_memory_report_message(include_vram=include_vram)
            except Exception as e:
                logger.error(f"Memory reporter thread failed to send a report: {type(e).__name__} {e}")
            self._memory_reporter_stop.wait(self._memory_report_interval)

    def _offthread_vram_sampling_ready(self) -> bool:
        """Whether the reporter thread may sample device VRAM without itself triggering a device init.

        The reporter thread must never be the first caller to touch the device: ``mem_get_info`` and the
        allocator peak reset both lazily create the CUDA context on the calling thread, and doing that off
        the main thread is the hazard. This defers to hordelib's readiness predicate, which reads only the
        runtime's already-initialised flag (it never creates a context) and returns True once the main thread
        has initialised the device. Overridable so a simulation subprocess whose VRAM getters are synthetic
        (no torch) can report without the real device gate.

        Imports the predicate from ``hordelib.utils.torch_memory`` directly rather than the ``hordelib.api``
        facade: the reporter thread also runs in the safety process, which must never trigger a ComfyUI
        import, and that module is the single, ComfyUI-free source of accelerator truth.
        """
        from hordelib.utils.torch_memory import offthread_vram_sampling_ready

        return offthread_vram_sampling_ready()

    def send_process_state_change_message(
        self,
        process_state: HordeProcessState,
        info: str,
        time_elapsed: float | None = None,
        *,
        vram_unload_served: bool = False,
    ) -> None:
        """Send a process state change message to the main process.

        Args:
            process_state (HordeProcessState): The state of the process.
            info (str): Information about the process.
            time_elapsed (float | None, optional): The time elapsed during the last operation, if applicable. \
                Defaults to None.
            vram_unload_served (bool, optional): Whether this report ends one served VRAM unload command.

        """
        message = HordeProcessStateChangeMessage(
            process_state=process_state,
            process_id=self.process_id,
            process_launch_identifier=self.process_launch_identifier,
            reported_os_pid=os.getpid(),
            info=info,
            time_elapsed=time_elapsed,
            vram_unload_served=vram_unload_served,
        )
        self.process_message_queue.put(message)
        self._last_sent_process_state = process_state

    _heartbeat_limit_interval_seconds: float = 1.0
    _last_heartbeat_time: float = 0.0
    _last_heartbeat_type: HordeHeartbeatType = HordeHeartbeatType.OTHER

    _IDLE_HEARTBEAT_STATES: frozenset[HordeProcessState] = frozenset(
        {
            HordeProcessState.WAITING_FOR_JOB,
            HordeProcessState.INFERENCE_COMPLETE,
            HordeProcessState.ALCHEMY_COMPLETE,
            HordeProcessState.PRELOADED_MODEL,
        },
    )
    """States in which it is safe to emit a liveness heartbeat: alive and looping, but not mid-job."""

    def send_heartbeat_message(
        self,
        heartbeat_type: HordeHeartbeatType,
        *,
        process_warning: str | None = None,
        percent_complete: int | None = None,
        current_step: int | None = None,
        total_steps: int | None = None,
        iterations_per_second: float | None = None,
        nonadvancing_step_repeats: int = 0,
    ) -> None:
        """Send a heartbeat message to the main process, indicating that the process is still alive.

        Note that this will only send a heartbeat message if the last heartbeat was sent more than
        `_heartbeat_limit_interval_seconds` ago or if the heartbeat type has changed. A type change is
        always forwarded immediately (it is a meaningful transition); only repeated same-type heartbeats
        inside the window are throttled.
        """
        if (heartbeat_type == self._last_heartbeat_type) and (
            time.time() - self._last_heartbeat_time
        ) < self._heartbeat_limit_interval_seconds:
            return

        message = HordeProcessHeartbeatMessage(
            process_id=self.process_id,
            process_launch_identifier=self.process_launch_identifier,
            reported_os_pid=os.getpid(),
            info="Heartbeat",
            time_elapsed=None,
            heartbeat_type=heartbeat_type,
            process_warning=process_warning,
            percent_complete=percent_complete,
            current_step=current_step,
            total_steps=total_steps,
            iterations_per_second=iterations_per_second,
            nonadvancing_step_repeats=nonadvancing_step_repeats,
        )
        self.process_message_queue.put(message)

        self._last_heartbeat_type = heartbeat_type
        self._last_heartbeat_time = time.time()

    def _maybe_send_idle_heartbeat(self) -> None:
        """Emit a throttled liveness heartbeat while idle so the dashboard's heartbeat stays fresh.

        Without this an idle process never refreshes its heartbeat timestamp and reads as unresponsive
        in the live view; the safety process is the worst case, sitting in ``WAITING_FOR_JOB`` between
        checks that are each over in milliseconds. Restricted to idle states and gated by an explicit
        interval check (the heartbeat throttle only gates *type changes*) so it never interleaves with
        the ``INFERENCE_STEP`` stream that hung-process detection relies on.
        """
        if self._last_sent_process_state not in self._IDLE_HEARTBEAT_STATES:
            return
        if time.time() - self._last_heartbeat_time < self._heartbeat_limit_interval_seconds:
            return
        self.send_heartbeat_message(HordeHeartbeatType.OTHER)

    @abstractmethod
    def cleanup_for_exit(self) -> None:
        """Cleanup and exit the process."""

    def send_memory_report_message(
        self,
        include_vram: bool = False,
        ram_private_peak_bytes: int | None = None,
        *,
        clearance_wait_entry: bool = False,
        clearance_wait_job_id: str | None = None,
    ) -> bool:
        """Send a memory report message to the main process.

        Args:
            include_vram (bool, optional): Whether to include VRAM usage in the message. Defaults to False.
            ram_private_peak_bytes (int | None, optional): The private-RAM peak of a load this report completes.
            clearance_wait_entry (bool, optional): Whether the report is the job's encode boundary.
            clearance_wait_job_id (str | None, optional): The job of that boundary, or None.
        """
        process = psutil.Process()
        private_bytes = private_ram_usage_bytes(process)
        message = HordeProcessMemoryMessage(
            process_id=self.process_id,
            process_launch_identifier=self.process_launch_identifier,
            reported_os_pid=os.getpid(),
            info="Memory report",
            time_elapsed=None,
            ram_usage_bytes=process.memory_info().rss,
            ram_private_bytes=private_bytes,
            ram_private_peak_bytes=ram_private_peak_bytes,
            open_fds=open_descriptor_count(),
            fd_soft_limit=descriptor_soft_limit(),
            device_index=self.device_index,
            sampled_at=time.time(),
            clearance_wait_entry=clearance_wait_entry,
            clearance_wait_job_id=clearance_wait_job_id,
        )

        try:
            if include_vram:
                message.vram_usage_mb = self.get_vram_usage_mb()
                message.vram_total_mb = self.get_vram_total_mb()
                process_stats = self.get_process_vram_stats()
                if process_stats is not None:
                    (
                        message.process_allocated_mb,
                        message.process_reserved_mb,
                        message.process_peak_reserved_mb,
                        message.process_aimdo_mb,
                    ) = process_stats
        except Exception as e:
            logger.error(f"Failed to get VRAM usage: {e}")
            return False

        message.held_components = self._collect_held_components()
        self._attach_restore_stats(message)

        self.process_message_queue.put(message)
        return True

    def _attach_restore_stats(self, message: HordeProcessMemoryMessage) -> None:
        """Attach this process's cumulative component-restore counters to *message*, best effort.

        Gated and guarded exactly like :meth:`_collect_held_components`: a process with no loaded backend
        never imports hordelib, and a read that fails leaves the fields None so the report still carries
        the memory figures it was sent for.
        """
        if not self._reports_held_components:
            return
        try:
            from hordelib.api import component_restore_stats

            stats = component_restore_stats()
            message.components_marked = stats.marked
            message.components_restored = stats.restored
            message.components_restored_mb = stats.restored_bytes / (1024 * 1024)
        except Exception as e:
            logger.debug(f"Could not read component restore stats: {type(e).__name__} {e}")

    def _collect_held_components(self) -> list[HeldComponentSnapshot] | None:
        """Snapshot the component cache's resident entries for the memory report, or None when unavailable.

        Best effort by design, mirroring :meth:`send_stage_job_metrics_message`: it reads only observational
        state and any failure returns None (logged once at debug) rather than disturbing the report. The
        hordelib import is lazy and gated on :attr:`_reports_held_components`, so a process with no loaded
        backend (a fake, a dry-run lane, the CPU-only safety/download processes) never imports hordelib here
        and simply reports None.
        """
        if not self._reports_held_components:
            return None
        try:
            from hordelib.api import held_components

            return [
                HeldComponentSnapshot(
                    kind=str(snapshot.kind),
                    identity=snapshot.identity,
                    approx_ram_mb=snapshot.approx_ram_mb,
                    # Read defensively: a worker can be running against an installed hordelib older than
                    # the residue indicator, and losing the whole residency report over a missing optional
                    # field would cost the parent its view of what every lane holds.
                    mutated=getattr(snapshot, "mutated", False),
                )
                for snapshot in held_components()
            ]
        except Exception as e:
            if not self._held_components_read_failed_logged:
                logger.debug(f"Could not read component residency for the memory report: {type(e).__name__} {e}")
                self._held_components_read_failed_logged = True
            return None

    def evict_held_components(self, identities: list[str]) -> None:
        """Evict the named component-cache entries from RAM (a targeted, partial reclaim), never faulting.

        Best effort: an identity the cache does not hold is skipped (hordelib's ``evict_identities`` ignores
        misses), so a raced eviction is harmless, and any failure is logged at debug rather than raised. Gated
        on :attr:`_reports_held_components` so a process without a loaded backend (a fake, a dry-run lane, a
        CPU-only process) treats the request as a no-op and never imports hordelib.
        """
        if not identities:
            return
        if not self._reports_held_components:
            logger.debug(f"Ignoring EVICT_COMPONENTS for {len(identities)} identity(ies): no component cache here")
            return
        try:
            from hordelib.api import evict_components

            evicted = evict_components(identities)
            logger.info(f"Evicted {evicted} of {len(identities)} requested component(s) from RAM under pressure")
        except Exception as e:
            logger.debug(f"Component eviction request failed: {type(e).__name__} {e}")

    def restore_held_components(self, identities: list[str]) -> bool:
        """Restore the named component-cache entries to their loaded state; report whether any were.

        The reclaim action below a VRAM unload: the components keep their pristine weights in host RAM and
        give up their device-memory claim, so a later job for the same model re-uploads rather than
        re-reading from disk. Best effort on the same terms as :meth:`evict_held_components`: an identity
        the cache does not hold is skipped, a process without a loaded backend treats it as a no-op and
        never imports hordelib, and any failure is logged at debug rather than raised.

        The returned flag exists because restoring alone reclaims nothing the device can see. Releasing a
        component's weights returns their blocks to the torch caching allocator, which holds them as
        reserved-but-unused rather than handing them back, so the card's free memory is unchanged until the
        allocator cache is released. Callers act on a True return by doing exactly that, which is what
        turns the restore into reclaim the parent's arbiter can measure.
        """
        if not identities:
            return False
        if not self._reports_held_components:
            logger.debug(f"Ignoring RESTORE_COMPONENTS for {len(identities)} identity(ies): no component cache here")
            return False
        try:
            from hordelib.api import restore_components

            restored = restore_components(identities)
            logger.info(f"Restored {restored} of {len(identities)} requested component(s) to their loaded state")
            return restored > 0
        except Exception as e:
            logger.debug(f"Component restore request failed: {type(e).__name__} {e}")
            return False

    def send_stage_job_metrics_message(
        self, job_id: str, *, stage: PipelineStageTag | None = None, sampling_window: SamplingWindow | None = None
    ) -> None:
        """Drain hordelib's per-job metrics collector after a stage and forward the snapshot, stage-tagged.

        A disaggregated lane runs one pipeline stage of a job, so draining the collector here attributes
        that stage's model-load events (disk->RAM, RAM->VRAM) to ``stage`` for the parent's run metrics.
        Best effort by design: a metrics failure must never fault a stage that otherwise succeeded, and the
        snapshot is sent even in dry-run (empty) so the message flow is identical with and without a backend.
        """
        try:
            from hordelib.api import get_metrics_collector

            self.process_message_queue.put(
                HordeJobMetricsMessage(
                    process_id=self.process_id,
                    process_launch_identifier=self.process_launch_identifier,
                    info=f"Stage metrics for {job_id}",
                    job_id=job_id,
                    stage=stage,
                    phase_metrics=get_metrics_collector().snapshot_and_reset_job(),
                    sampling_window=sampling_window,
                ),
            )
        except Exception as e:
            logger.warning(f"Failed to send stage job metrics: {type(e).__name__} {e}")

    @abstractmethod
    def _receive_and_handle_control_message(self, message: HordeControlMessage) -> None:
        """Receive and handle a control message from the main process.

        Args:
            message (HordeControlMessage): The message to handle.
        """

    def receive_and_handle_control_messages(self) -> None:
        """Handle any control messages the reader thread has drained from the main process."""
        while True:
            try:
                message = self._control_inbox.get_nowait()
            except queue.Empty:
                return

            if not isinstance(message, HordeControlMessage):
                logger.critical(f"Received unexpected message type: {type(message).__name__}")
                continue

            if message.control_flag == HordeControlFlag.END_PROCESS:
                self._end_process = True
                logger.info("Received end process message")
                return

            try:
                self._receive_and_handle_control_message(message)
            except UnsupportedControlMessageError as e:
                # A routing error on the parent's side: no handler ran, so this process's state is intact.
                # Dropping the message keeps the process alive; ending it would convert a sender bug into a
                # crash-restart loop for a healthy child.
                logger.error(f"Dropped a control message this process does not support: {e}")
            except Exception as e:
                logger.error(f"Failed to handle control message: {type(e).__name__} {e}")
                # A supported handler failed mid-action, so the process state is unknown: exit and let the
                # parent recover a fresh process.
                self._end_process = True

    def worker_cycle(self) -> None:
        """Do any process specific handling after messages have been received and handled.

        Override this to implement any process specific logic.
        """
        return

    def main_loop(self) -> None:
        """Start the main loop of the process."""
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        self._start_control_pipe_reader()
        self._start_memory_reporter_thread()

        while not self._end_process:
            time.sleep(self._loop_interval)
            self.receive_and_handle_control_messages()
            self.worker_cycle()
            self._maybe_send_idle_heartbeat()

        self._control_reader_stop.set()
        self._memory_reporter_stop.set()

        # We escaped the loop, so the process is ending
        self.send_process_state_change_message(
            process_state=HordeProcessState.PROCESS_ENDING,
            info="Process ending",
        )

        self.cleanup_for_exit()

        logger.info("Process ended")
        self.send_process_state_change_message(
            process_state=HordeProcessState.PROCESS_ENDED,
            info="Process ended",
        )

        # We are exiting, so send a final memory report
        self.send_memory_report_message(include_vram=False)

        # Exit the process (we expect to be a child process)
        sys.exit(0)


_signals_caught = 0


def signal_handler(sig: int, frame: object) -> None:
    """Handle a signal.

    This will exit the process gracefully if the process has only received one signal,
    or exit immediately if the process has received two signals.
    """
    global _signals_caught
    if _signals_caught >= 2:
        logger.warning("Received second signal, exiting immediately")
        sys.exit(0)

    logger.info("Received signal, exiting gracefully")
    _signals_caught += 1
