"""Tests for ProcessLifecycleManager."""

from __future__ import annotations

import multiprocessing
import sys
import threading
import time
from collections.abc import Iterator
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Lock as Lock_MultiProcessing
from unittest.mock import Mock

import pytest
from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

from horde_worker_regen.process_management.config.worker_state import (
    POP_NO_JOBS_EVIDENCE_WINDOW_SECONDS,
    WorkerState,
)
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger
from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeHeartbeatType,
    HordeProcessState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker
from horde_worker_regen.process_management.lifecycle import process_lifecycle as process_lifecycle_module
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    SAFETY_CRASH_LOOP_MAX_START_FAILURES,
    SAFETY_READINESS_LATENCY_CEILING_SECONDS,
    SAFETY_READINESS_LATENCY_FLOOR_SECONDS,
    ModelIncidentKind,
    PauseOwner,
    ProcessLifecycleManager,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.lifecycle.recovery_supervisor import RecoverySupervisor
from horde_worker_regen.process_management.lifecycle.worker_recovery_coordinator import (
    RecoveryDisposition,
    WorkerRecoveryCoordinator,
)
from horde_worker_regen.process_management.models.aux_prefetch_coordinator import AuxPrefetchCoordinator
from horde_worker_regen.process_management.process_manager import HordeWorkerProcessManager
from horde_worker_regen.process_management.resources.admission_identity import admission_margin_mb
from horde_worker_regen.process_management.resources.device_free_governor import GovernorState
from horde_worker_regen.process_management.resources.device_memory_source import (
    DeviceMemoryReading,
    DeviceMemorySourceKind,
    ReadingProvenance,
)
from horde_worker_regen.process_management.resources.reclaim_ladder import LadderCandidates
from horde_worker_regen.process_management.resources.resource_budget import CommittedReserveLedger
from tests.process_management.conftest import (
    device_wide_reading_provider,
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_process_info,
    make_test_card_runtimes,
    make_test_runtime_config,
    make_testable_process_manager,
    track_popped_job_async,
)
from tests.process_management.lifecycle.test_utilities_lifecycle import (
    _START_FAILURE_RUN_SECONDS,
    _TICK_SECONDS,
    _expected_start_delays,
    _FrozenTime,
)
from tests.process_management.regressions.test_inference_start_retirement_repro import (
    _CARD_TOTAL_MB as _RETIREMENT_CARD_TOTAL_MB,
)
from tests.process_management.regressions.test_inference_start_retirement_repro import (
    _STALLED_CARD,
    _bring_up_the_pool,
    _Cards,
    _retirement_events,
    _two_card_lifecycle,
)


def _make_plm(
    *,
    process_map: ProcessMap | None = None,
    job_tracker: JobTracker | None = None,
    ctx: object | None = None,
    device_free_mb_provider: object | None = None,
    device_total_vram_mb_provider: object | None = None,
    device_governor_state_provider: object | None = None,
    gpu_start_context_mb_provider: object | None = None,
    device_indices: tuple[int, ...] = (0,),
) -> ProcessLifecycleManager:
    """Helper to build a PLM with mostly-mocked dependencies."""
    bridge_data = Mock()
    bridge_data.image_models_to_load = ["stable_diffusion"]
    bridge_data.max_threads = 1
    bridge_data.enable_pipeline_disaggregation = False
    bridge_data.safety_on_gpu = False
    bridge_data.process_timeout = 120
    bridge_data.inference_step_timeout = 60
    bridge_data.inference_first_step_timeout = 120
    bridge_data.inference_stuck_step_repeat_limit = 20
    bridge_data.preload_timeout = 120
    bridge_data.download_timeout = 120
    bridge_data.post_process_timeout = 60
    bridge_data.max_batch = 1
    bridge_data.exit_on_unhandled_faults = False

    return ProcessLifecycleManager(
        ctx=ctx if ctx is not None else multiprocessing.get_context("spawn"),  # type: ignore[arg-type]
        process_map=process_map or ProcessMap({}),
        horde_model_map=Mock(),
        job_tracker=job_tracker or JobTracker(),
        process_message_queue=Mock(),
        card_runtimes=make_test_card_runtimes(
            device_indices=device_indices,
            target_process_count=2,
            config=bridge_data,
        ),
        disk_lock=Mock(),
        download_bandwidth_semaphore=Mock(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        max_safety_processes=1,
        amd_gpu=False,
        directml=None,
        abort_callback=Mock(),
        state=WorkerState(),
        device_reading_provider=(
            None
            if device_free_mb_provider is None
            else device_wide_reading_provider(
                device_free_mb_provider,  # type: ignore[arg-type]
                device_total_vram_mb_provider,  # type: ignore[arg-type]
            )
        ),
        device_governor_state_provider=device_governor_state_provider,  # type: ignore[arg-type]
        gpu_start_context_mb_provider=gpu_start_context_mb_provider,  # type: ignore[arg-type]
    )


def _record_load_failure(plm: ProcessLifecycleManager, process_id: int, model_name: str) -> bool:
    """Record a child-reported load failure of ``model_name`` on ``process_id``; return the quarantine state."""
    from horde_worker_regen.process_management.lifecycle.process_lifecycle import ModelIncidentKind

    return plm.record_model_incident(
        model_name,
        ModelIncidentKind.LOAD_FAILURE,
        reported_by_process_id=process_id,
    )


def _make_exiting_process_info(
    process_id: int,
    process_type: HordeProcessType,
    *,
    exits_gracefully: bool,
) -> HordeProcessInfo:
    """Build a process double whose join observes graceful exit or the later kill."""
    process_info = make_mock_process_info(
        process_id,
        model_name=None,
        process_type=process_type,
    )
    alive = True
    killed = False

    def is_alive() -> bool:
        return alive

    def join(timeout: float | None = None) -> None:
        nonlocal alive
        if exits_gracefully or killed:
            alive = False

    def kill() -> None:
        nonlocal killed
        killed = True

    process_info.mp_process.is_alive.side_effect = is_alive
    process_info.mp_process.join.side_effect = join
    process_info.mp_process.kill.side_effect = kill
    return process_info


class TestFinalShutdownReap:
    """Final worker teardown must prove every in-map lane and the downloader dead."""

    def test_reap_covers_vae_and_out_of_map_download_process(self) -> None:
        """All child roles are signalled and removed after their graceful exits are joined."""
        vae_process = _make_exiting_process_info(4, HordeProcessType.VAE_LANE, exits_gracefully=True)
        download_process = _make_exiting_process_info(5, HordeProcessType.DOWNLOAD, exits_gracefully=True)
        process_map = ProcessMap({4: vae_process})
        process_lifecycle = _make_plm(process_map=process_map)
        process_lifecycle._download_process_info = download_process

        assert process_lifecycle.reap_all_processes_for_shutdown() is True

        assert len(process_map) == 0
        assert process_lifecycle.download_process_info is None
        vae_process.pipe_connection.send.assert_called()  # type: ignore[attr-defined]
        download_process.pipe_connection.send.assert_called()  # type: ignore[attr-defined]
        vae_process.mp_process.kill.assert_not_called()
        download_process.mp_process.kill.assert_not_called()

    def test_reap_kills_and_joins_a_graceful_shutdown_straggler(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A lane that ignores END_PROCESS is killed and reaped before teardown reports success."""
        monkeypatch.setattr(process_lifecycle_module, "ALL_PROCESS_SHUTDOWN_REAP_GRACE_SECONDS", 0.0)
        vae_process = _make_exiting_process_info(4, HordeProcessType.VAE_LANE, exits_gracefully=False)
        process_map = ProcessMap({4: vae_process})
        process_lifecycle = _make_plm(process_map=process_map)

        assert process_lifecycle.reap_all_processes_for_shutdown() is True

        vae_process.mp_process.kill.assert_called_once()
        assert vae_process.mp_process.join.call_count == 2
        assert len(process_map) == 0

    def test_reap_drains_the_status_queue_while_it_waits(self) -> None:
        """A child cannot finish exiting while its last messages sit in a pipe nobody reads.

        The child's interpreter exit joins the status queue's feeder thread, which blocks once the pipe is full,
        so the reap must keep taking messages off the queue for as long as it waits on a child.
        """
        vae_process = _make_exiting_process_info(4, HordeProcessType.VAE_LANE, exits_gracefully=True)
        process_lifecycle = _make_plm(process_map=ProcessMap({4: vae_process}))
        status_queue = Mock()
        status_queue.empty.side_effect = [False, False, True]
        process_lifecycle._process_message_queue = status_queue

        assert process_lifecycle.reap_all_processes_for_shutdown() is True

        assert status_queue.get.call_count == 2
        status_queue.get.assert_called_with(block=False)

    def test_hard_kill_includes_out_of_map_download_process(self) -> None:
        """The terminal backstop must not orphan the downloader when it force-exits the parent."""
        download_process = _make_exiting_process_info(5, HordeProcessType.DOWNLOAD, exits_gracefully=False)
        process_lifecycle = _make_plm()
        process_lifecycle._download_process_info = download_process

        process_lifecycle._hard_kill_processes()

        download_process.mp_process.kill.assert_called_once()
        download_process.mp_process.join.assert_called_once_with(1)
        assert process_lifecycle.download_process_info is None

    def test_hard_kill_marks_the_end_as_intended_so_the_reaper_leaves_the_dead_alone(self) -> None:
        """A killed child must read as an intended end, not as a crash to recover from.

        The crash reaper keys on intent alone, so a kill that left the flag unset would have the dead
        children looking like unexpected exits and would spawn replacements for a worker on its way down.
        """
        inference = _make_exiting_process_info(1, HordeProcessType.INFERENCE, exits_gracefully=False)
        safety = _make_exiting_process_info(2, HordeProcessType.SAFETY, exits_gracefully=False)
        process_lifecycle = _make_plm(process_map=ProcessMap({1: inference, 2: safety}))
        process_lifecycle._replace_inference_process = Mock()  # type: ignore[method-assign]
        process_lifecycle._replace_all_safety_process = Mock()  # type: ignore[method-assign]

        process_lifecycle._hard_kill_processes()

        assert inference.end_intended is True
        assert safety.end_intended is True
        assert process_lifecycle._reap_if_crashed(inference) is False
        assert process_lifecycle._reap_if_crashed(safety) is False
        process_lifecycle._replace_inference_process.assert_not_called()
        process_lifecycle._replace_all_safety_process.assert_not_called()


class _ExitFlushingChild:
    """A child handle that can finish exiting only once the parent has drained the status queue.

    Stands in for a child whose interpreter exit joins its status-queue feeder thread: the feeder cannot write
    the child's last frames until the parent takes what the pipe already holds, so every join leaves the child
    alive until a drain has been requested.
    """

    def __init__(self, drain_requests: list[float]) -> None:
        self._drain_requests = drain_requests
        self.alive = True
        self.pid = 4242
        self.exitcode: int | None = None
        self.terminate = Mock()
        self.kill = Mock(side_effect=self._killed)

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float | None = None) -> None:
        if self.alive and self._drain_requests:
            self.alive = False
            self.exitcode = 0

    def _killed(self) -> None:
        self.alive = False
        self.exitcode = -9


def _draining_plm(process_map: ProcessMap | None = None) -> tuple[ProcessLifecycleManager, list[float]]:
    """Build a lifecycle whose drain requests are recorded, as the parent's dispatcher would receive them."""
    drain_requests: list[float] = []
    process_lifecycle = _make_plm(process_map=process_map)
    process_lifecycle.set_channel_drain_requester(lambda: drain_requests.append(time.monotonic()))
    return process_lifecycle, drain_requests


class TestEndPathsDrainTheStatusQueueWhileTheyWait:
    """A live end path keeps the status queue drained while it holds the control loop waiting on a child.

    A child that has left its main loop cannot finish exiting until its last frames are written, and the
    control loop that drains the pipe is the one waiting. Left undrained, the child is killed when its grace
    runs out, with its feeder thread stalled mid-frame holding the queue's shared writer lock; on POSIX every
    writer after it, including every replacement child, then blocks before its first frame.
    """

    @pytest.mark.parametrize("shared_deadline", [False, True], ids=["single-end-grace", "pool-rebuild-deadline"])
    def test_an_ended_inference_child_exits_on_its_own(self, shared_deadline: bool) -> None:
        """Both the single slot end and a pool rebuild's shared deadline drain while they join."""
        child_info = make_mock_process_info(3, model_name=None)
        process_lifecycle, drain_requests = _draining_plm(ProcessMap({3: child_info}))
        child = _ExitFlushingChild(drain_requests)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child
        join_deadline = (
            time.monotonic() + process_lifecycle_module.SOFT_RESET_POOL_END_GRACE_SECONDS if shared_deadline else None
        )

        process_lifecycle._end_inference_process(child_info, join_deadline=join_deadline)

        child.kill.assert_not_called()
        assert child.exitcode == 0, "the child could not finish exiting and was killed"

    def test_a_replaced_service_lane_child_exits_on_its_own(self) -> None:
        """A safety child past startup, ended by its lane's replacement, is joined with the queue drained."""
        child_info = make_mock_process_info(0, model_name=None, process_type=HordeProcessType.SAFETY)
        process_lifecycle, drain_requests = _draining_plm(ProcessMap({0: child_info}))
        child = _ExitFlushingChild(drain_requests)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child

        process_lifecycle._end_replaced_child(child_info)

        child.kill.assert_not_called()
        assert child.exitcode == 0, "the child could not finish exiting and was killed"

    def test_a_restarted_download_process_exits_on_its_own(self) -> None:
        """The download child writes availability reports to the same queue, so its end drains too."""
        download_info = make_mock_process_info(5, model_name=None, process_type=HordeProcessType.DOWNLOAD)
        process_lifecycle, drain_requests = _draining_plm()
        child = _ExitFlushingChild(drain_requests)
        download_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child
        process_lifecycle._download_process_info = download_info

        process_lifecycle.end_download_process()

        child.kill.assert_not_called()
        assert child.exitcode == 0, "the child could not finish exiting and was killed"
        assert process_lifecycle.download_process_info is None

    def test_the_manager_routes_end_path_drains_to_its_dispatcher(self) -> None:
        """The parent registers its dispatcher's non-blocking drain request with the lifecycle."""
        manager = make_testable_process_manager()

        assert manager._process_lifecycle._channel_drain_requester == manager._message_dispatcher.request_channel_drain


@pytest.fixture
def posix_shaped_status_queue() -> Iterator[tuple[object, Lock_MultiProcessing]]:
    """A real status queue carrying a cross-process writer lock, as CPython builds it on POSIX.

    Windows builds the queue without one, so the lock is attached here to give every platform the shape the
    guarded kill exists for.
    """
    context = multiprocessing.get_context("spawn")
    status_queue = context.Queue()
    writer_lock = context.Lock()
    status_queue._wlock = writer_lock  # pyrefly: ignore[missing-attribute] - the stdlib keeps the lock private
    yield status_queue, writer_lock
    status_queue.close()


def _lock_observing_child(writer_lock: Lock_MultiProcessing) -> tuple[Mock, list[bool]]:
    """A multiprocessing child double that dies on kill or terminate, recording whether the parent held the lock.

    The parent is the test's own thread, so "held by the parent" is the lock's own record of its holder being
    the calling thread. A lock held by another writer, or by nobody, reads False.
    """
    held_by_parent: list[bool] = []
    alive = [True]

    def observe_and_die() -> None:
        held_by_parent.append(writer_lock._semlock._is_mine())  # pyrefly: ignore[missing-attribute]
        alive[0] = False

    child = Mock(spec=BaseProcess)
    child.is_alive.side_effect = lambda: alive[0]
    child.kill.side_effect = observe_and_die
    child.terminate.side_effect = observe_and_die
    child.pid = 4243
    child.exitcode = None
    return child, held_by_parent


class TestEndPathSignalsHoldTheStatusQueueWriterLock:
    """A kill or terminate on a live end path lands while the parent holds the status queue's writer lock.

    On POSIX every writer takes that one lock around each frame. A process killed while its feeder thread holds
    it leaves it held, and every other child's next frame, and every replacement's first, then blocks for good.
    With the parent holding the lock the victim cannot be inside a frame when it dies.
    """

    def test_an_inference_straggler_is_killed_under_the_lock(
        self,
        posix_shaped_status_queue: tuple[object, Lock_MultiProcessing],
    ) -> None:
        """The soft-reset path: a victim still alive at the shared deadline is killed with the lock held."""
        status_queue, writer_lock = posix_shaped_status_queue
        child_info = make_mock_process_info(3, model_name=None)
        process_lifecycle = _make_plm(process_map=ProcessMap({3: child_info}))
        process_lifecycle._process_message_queue = status_queue  # pyrefly: ignore[bad-assignment]
        child, held_by_parent = _lock_observing_child(writer_lock)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child

        process_lifecycle._end_inference_process(child_info, join_deadline=time.monotonic())

        assert held_by_parent == [True], "the straggler was killed without the parent holding the writer lock"
        assert writer_lock.acquire(block=False), "the end path kept the writer lock after the child was gone"
        writer_lock.release()

    @pytest.mark.parametrize(
        ("state", "signal_name"),
        [(HordeProcessState.PROCESS_STARTING, "terminate"), (HordeProcessState.WAITING_FOR_JOB, "kill")],
        ids=["starting-child-terminated", "straggler-killed"],
    )
    def test_a_replaced_service_lane_child_is_signalled_under_the_lock(
        self,
        posix_shaped_status_queue: tuple[object, Lock_MultiProcessing],
        monkeypatch: pytest.MonkeyPatch,
        state: HordeProcessState,
        signal_name: str,
    ) -> None:
        """The safety rebuild's end: a starting child's terminate and a straggler's kill both hold the lock."""
        monkeypatch.setattr(process_lifecycle_module, "INFERENCE_END_GRACE_SECONDS", 0.0)
        status_queue, writer_lock = posix_shaped_status_queue
        child_info = make_mock_process_info(0, model_name=None, state=state, process_type=HordeProcessType.SAFETY)
        process_lifecycle = _make_plm(process_map=ProcessMap({0: child_info}))
        process_lifecycle._process_message_queue = status_queue  # pyrefly: ignore[bad-assignment]
        child, held_by_parent = _lock_observing_child(writer_lock)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child

        process_lifecycle._end_replaced_child(child_info)

        getattr(child, signal_name).assert_called_once()
        assert held_by_parent == [True], f"the {signal_name} landed without the parent holding the writer lock"

    def test_a_kill_waits_for_a_writer_to_finish_its_frame(
        self,
        posix_shaped_status_queue: tuple[object, Lock_MultiProcessing],
    ) -> None:
        """A writer mid-frame keeps the lock until the drained pipe takes the frame; the kill comes after that.

        The writer here releases only once a drain has been requested, as a feeder blocked on a full pipe does.
        """
        status_queue, writer_lock = posix_shaped_status_queue
        drain_requested = threading.Event()
        writer_holds_the_lock = threading.Event()

        def writer_mid_frame() -> None:
            with writer_lock:
                writer_holds_the_lock.set()
                drain_requested.wait(timeout=10.0)

        writer = threading.Thread(target=writer_mid_frame, daemon=True)
        writer.start()
        assert writer_holds_the_lock.wait(timeout=5.0)
        child_info = make_mock_process_info(3, model_name=None)
        process_lifecycle = _make_plm(process_map=ProcessMap({3: child_info}))
        process_lifecycle._process_message_queue = status_queue  # pyrefly: ignore[bad-assignment]
        process_lifecycle.set_channel_drain_requester(drain_requested.set)
        child, held_by_parent = _lock_observing_child(writer_lock)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child

        process_lifecycle._end_inference_process(child_info, join_deadline=time.monotonic())
        writer.join(timeout=5.0)

        assert not writer.is_alive(), "the writer never finished its frame"
        assert held_by_parent == [True], (
            "the kill landed while another writer was mid-frame, or with nobody holding the writer lock"
        )

    def test_a_lock_that_is_never_released_does_not_keep_the_child_alive(
        self,
        posix_shaped_status_queue: tuple[object, Lock_MultiProcessing],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A lock orphaned by a writer that died holding it bounds the wait; the child is still killed."""
        monkeypatch.setattr(process_lifecycle_module, "STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS", 0.2)
        status_queue, writer_lock = posix_shaped_status_queue
        child_info = make_mock_process_info(3, model_name=None)
        process_lifecycle = _make_plm(process_map=ProcessMap({3: child_info}))
        process_lifecycle._process_message_queue = status_queue  # pyrefly: ignore[bad-assignment]
        child, _held_by_parent = _lock_observing_child(writer_lock)
        child_info.mp_process = child  # pyrefly: ignore[bad-assignment] - a handle double for the child

        assert writer_lock.acquire(block=False)
        try:
            started = time.monotonic()
            process_lifecycle._end_inference_process(child_info, join_deadline=time.monotonic())
            elapsed = time.monotonic() - started
        finally:
            writer_lock.release()

        child.kill.assert_called_once()
        assert elapsed < 5.0, f"ending the child waited {elapsed:.1f}s on a lock that was never going to be released"

    def test_a_handle_that_is_not_a_multiprocessing_child_is_signalled_without_waiting(
        self,
        posix_shaped_status_queue: tuple[object, Lock_MultiProcessing],
    ) -> None:
        """The image-utilities lane's handle stops a process that never writes to the queue, so no lock wait."""
        status_queue, writer_lock = posix_shaped_status_queue
        child_info = make_mock_process_info(
            8,
            model_name=None,
            state=HordeProcessState.PROCESS_STARTING,
            process_type=HordeProcessType.UTILITIES,
        )
        process_lifecycle = _make_plm(process_map=ProcessMap({8: child_info}))
        process_lifecycle._process_message_queue = status_queue  # pyrefly: ignore[bad-assignment]
        handle = Mock()
        handle.is_alive.side_effect = lambda: not handle.terminate.called
        child_info.mp_process = handle  # pyrefly: ignore[bad-assignment] - a handle double for the lane

        assert writer_lock.acquire(block=False)
        try:
            started = time.monotonic()
            process_lifecycle._end_replaced_child(child_info)
            elapsed = time.monotonic() - started
        finally:
            writer_lock.release()

        handle.terminate.assert_called_once()
        assert elapsed < process_lifecycle_module.STATUS_QUEUE_WRITER_LOCK_TIMEOUT_SECONDS


class TestRecoveryParkLifecycleQuiescence:
    """A recovery park suspends automatic child churn until the coordinator's bounded re-probe."""

    @pytest.mark.parametrize(
        ("parked", "shutting_down", "replacement_expected"),
        [
            (True, False, False),
            (False, False, True),
            (True, True, True),
        ],
        ids=["parked", "ordinary-recovery", "shutdown-overrides-park"],
    )
    def test_crashed_inference_child_reaping_obeys_worker_posture(
        self,
        parked: bool,
        shutting_down: bool,
        replacement_expected: bool,
    ) -> None:
        """Crash detection is quiescent only for a running, parked worker.

        The shutdown arm is a control for lifecycle precedence: a signal received during a recovery park must
        still be able to drive the lifecycle manager's hard-timeout abort path.
        """
        process_info = make_mock_process_info(1, state=HordeProcessState.WAITING_FOR_JOB)
        process_info.mp_process = Mock()
        process_info.mp_process.is_alive.return_value = False
        process_info.mp_process.exitcode = 1
        lifecycle = _make_plm(process_map=ProcessMap({1: process_info}))
        # Replacement clears its debounce on a helper thread. A zero test timeout keeps that thread from
        # extending the test process lifetime; the assertion concerns whether replacement begins, not debounce.
        lifecycle._runtime_config.bridge_data.inference_step_timeout = 0
        lifecycle._state.recovery_parked = parked
        lifecycle._state.shutting_down = shutting_down
        lifecycle._replace_inference_process = Mock()  # type: ignore[method-assign]

        replaced = lifecycle.replace_hung_processes()

        if replacement_expected:
            lifecycle._replace_inference_process.assert_called_once_with(process_info)
        else:
            assert replaced is False
            lifecycle._replace_inference_process.assert_not_called()

    @pytest.mark.parametrize(
        ("replacement_method", "state_prefix", "start_method"),
        [
            ("_replace_all_safety_process", "safety_processes", "start_safety_processes"),
            ("_replace_all_post_process_process", "post_process_processes", "start_post_process_processes"),
            ("_replace_all_component_process", "component_processes", "start_component_processes"),
            ("_replace_all_vae_lane_process", "vae_lane_processes", "start_vae_lane_processes"),
            ("_replace_all_utilities_process", "utilities_processes", "start_utilities_processes"),
        ],
        ids=["safety", "post-process", "component", "vae", "utilities"],
    )
    @pytest.mark.parametrize("parked", [True, False], ids=["parked", "active"])
    def test_service_lane_replacement_state_machines_obey_park(
        self,
        replacement_method: str,
        state_prefix: str,
        start_method: str,
        parked: bool,
    ) -> None:
        """Every automatically maintained service lane shares the same recovery-park boundary."""
        lifecycle = _make_plm()
        lifecycle._state.recovery_parked = parked
        setattr(lifecycle, f"_{state_prefix}_should_be_replaced", True)
        setattr(lifecycle, f"_{state_prefix}_ending", True)
        start = Mock()
        setattr(lifecycle, start_method, start)

        getattr(lifecycle, replacement_method)()

        if parked:
            start.assert_not_called()
            assert getattr(lifecycle, f"_{state_prefix}_should_be_replaced") is True
            assert getattr(lifecycle, f"_{state_prefix}_ending") is True
        else:
            start.assert_called_once()
            assert getattr(lifecycle, f"_{state_prefix}_should_be_replaced") is False
            assert getattr(lifecycle, f"_{state_prefix}_ending") is False

    @pytest.mark.parametrize(
        ("replacement_method", "state_prefix", "process_type"),
        [
            ("_replace_all_safety_process", "safety_processes", HordeProcessType.SAFETY),
            ("_replace_all_post_process_process", "post_process_processes", HordeProcessType.POST_PROCESS),
            ("_replace_all_component_process", "component_processes", HordeProcessType.COMPONENT),
            ("_replace_all_vae_lane_process", "vae_lane_processes", HordeProcessType.VAE_LANE),
            ("_replace_all_utilities_process", "utilities_processes", HordeProcessType.UTILITIES),
        ],
        ids=["safety", "post-process", "component", "vae", "utilities"],
    )
    def test_a_lane_that_finishes_starting_during_its_replacement_is_ended(
        self,
        replacement_method: str,
        state_prefix: str,
        process_type: HordeProcessType,
    ) -> None:
        """A lane that was starting when its replacement began, and has loaded since, is told to end.

        The ending phase sends an end request only to a loaded process, so a starting one is sent nothing. If
        it reports ready before the next tick it is loaded, and the branch that removes a process that never
        loaded passes it over. With no end request it would hold the card for good, and whatever ordered the
        replacement (a whole-card pause among them) would wait on it without end.
        """
        lifecycle = _make_plm()
        lane = make_mock_process_info(
            1,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=process_type,
        )
        lifecycle._process_map[1] = lane
        start = Mock()
        setattr(lifecycle, f"start_{state_prefix}", start)
        # The state the first tick leaves behind for a lane that was still starting: ending, nothing sent.
        setattr(lifecycle, f"_{state_prefix}_should_be_replaced", True)
        setattr(lifecycle, f"_{state_prefix}_ending", True)
        assert lane.end_intended is False

        getattr(lifecycle, replacement_method)()

        assert lane.end_intended is True
        assert lane.last_process_state is HordeProcessState.PROCESS_ENDING
        start.assert_not_called()

    @pytest.mark.parametrize("parked", [True, False], ids=["parked-before-signal", "ordinary-shutdown"])
    def test_hard_shutdown_timeout_reaches_abort_callback(self, parked: bool) -> None:
        """The five-minute drain timeout remains terminal even if shutdown began from a recovery park."""
        lifecycle = _make_plm()
        lifecycle._abort_callback = Mock()
        lifecycle._state.recovery_parked = parked
        lifecycle._state.shutting_down = True
        lifecycle._state.shutting_down_time = time.time() - (5 * 60 + 1)
        lifecycle._hung_processes_detected = True
        lifecycle._hung_processes_detected_time = time.time() - 21

        assert lifecycle.replace_hung_processes() is True
        lifecycle._abort_callback.assert_called_once()


def test_inference_child_is_created_from_the_injected_context() -> None:
    """Children must be spawned via the injected context, not the process-global multiprocessing.Process.

    Using the global default would fork on POSIX, killing any child that touches CUDA after the parent
    initialized it ("Cannot re-initialize CUDA in forked subprocess").
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345

    plm = _make_plm(ctx=fake_ctx)
    plm._start_inference_process(0)

    fake_ctx.Process.assert_called_once()


def test_inference_replacement_defers_start_until_gpu_headroom_recovers() -> None:
    """A reclaim replacement kills the old slot but does not respawn into a pressured card."""
    free_mb = 500.0
    governor_state = GovernorState.PRESSURE

    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_process = Mock()
    fake_process.pid = 22222
    fake_process.is_alive.return_value = True
    fake_ctx.Process.return_value = fake_process

    old_process = make_mock_process_info(
        2,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.INFERENCE,
    )
    old_process.ram_usage_bytes = 12 * 1024 * 1024 * 1024
    process_map = ProcessMap({2: old_process})
    plm = _make_plm(
        ctx=fake_ctx,
        process_map=process_map,
        device_free_mb_provider=lambda _device_index: free_mb,
        device_total_vram_mb_provider=lambda _device_index: 24_564.0,
        device_governor_state_provider=lambda _device_index: governor_state,
        gpu_start_context_mb_provider=lambda: 243.0,
    )

    plm._replace_inference_process(old_process, intentional_reclaim=True)

    assert 2 not in process_map
    assert plm.has_pending_inference_starts() is True
    fake_ctx.Process.assert_not_called()

    free_mb = 4_000.0
    governor_state = GovernorState.HEALTHY

    assert plm.drain_pending_gpu_starts() == 1
    assert 2 in process_map
    assert process_map[2].last_process_state == HordeProcessState.PROCESS_STARTING
    fake_ctx.Process.assert_called_once()


def test_pending_inference_start_is_recoverable_capacity_during_backoff() -> None:
    """Save-our-ship should not treat bounded deferred starts as an unrecoverable pool."""
    bridge_data = Mock()
    bridge_data.max_threads = 2
    lifecycle = Mock()
    lifecycle.has_pending_inference_starts.return_value = True
    lifecycle.pending_gpu_starts_backing_off.return_value = True
    lifecycle.quarantined_inference_slots = frozenset({1, 2})

    dispatcher = Mock()
    dispatcher.get_deadlock_snapshot.return_value.indicates_structural_wedge.return_value = False
    scheduler = Mock()
    scheduler.whole_card_residency_grace_active.return_value = False
    scheduler.whole_card_governor_defer_active.return_value = False
    scheduler.heavy_head_load_grace_active.return_value = False
    scheduler.ram_reclaim_cycle_grace_active.return_value = False
    scheduler.dispatch_hold_liveness_active.return_value = False

    coordinator = WorkerRecoveryCoordinator(
        state=WorkerState(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        job_tracker=JobTracker(),
        process_map=ProcessMap({}),
        process_lifecycle=lifecycle,
        message_dispatcher=dispatcher,
        inference_scheduler=scheduler,
        action_ledger=ActionLedger(),
        reserve_ledger=CommittedReserveLedger(),
        bridge_data_provider=lambda: bridge_data,
        max_inference_processes_provider=lambda: 2,
        terminal_recovery_callback=lambda: RecoveryDisposition.RESTART_PROCESS,
    )

    assert coordinator.is_inference_capacity_available() is True
    assert coordinator.is_inference_pool_unrecoverable() is False


def test_a_worker_that_plans_no_inference_process_has_no_unrecoverable_pool() -> None:
    """With no slot planned, none quarantined is not "every slot quarantined", which would escalate to a reset."""
    bridge_data = Mock()
    bridge_data.max_threads = 1
    lifecycle = Mock()
    lifecycle.has_pending_inference_starts.return_value = False
    lifecycle.pending_gpu_starts_backing_off.return_value = False
    lifecycle.quarantined_inference_slots = frozenset()

    coordinator = WorkerRecoveryCoordinator(
        state=WorkerState(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        job_tracker=JobTracker(),
        process_map=ProcessMap({}),
        process_lifecycle=lifecycle,
        message_dispatcher=Mock(),
        inference_scheduler=Mock(),
        action_ledger=ActionLedger(),
        reserve_ledger=CommittedReserveLedger(),
        bridge_data_provider=lambda: bridge_data,
        max_inference_processes_provider=lambda: 0,
        terminal_recovery_callback=lambda: RecoveryDisposition.RESTART_PROCESS,
    )

    assert coordinator.is_inference_pool_unrecoverable() is False


def _coordinator_over_lost_slots(
    *,
    quarantined: frozenset[int],
    retired: int,
    live_ceiling: int,
) -> WorkerRecoveryCoordinator:
    """Build a coordinator whose lifecycle reports these lost slots against a ceiling retirement already lowered."""
    bridge_data = Mock()
    bridge_data.max_threads = 1
    lifecycle = Mock()
    lifecycle.has_pending_inference_starts.return_value = False
    lifecycle.pending_gpu_starts_backing_off.return_value = False
    lifecycle.quarantined_inference_slots = quarantined
    lifecycle.num_inference_slots_retired = retired

    return WorkerRecoveryCoordinator(
        state=WorkerState(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        job_tracker=JobTracker(),
        process_map=ProcessMap({}),
        process_lifecycle=lifecycle,
        message_dispatcher=Mock(),
        inference_scheduler=Mock(),
        action_ledger=ActionLedger(),
        reserve_ledger=CommittedReserveLedger(),
        bridge_data_provider=lambda: bridge_data,
        max_inference_processes_provider=lambda: live_ceiling,
        terminal_recovery_callback=lambda: RecoveryDisposition.RESTART_PROCESS,
    )


def test_retired_and_quarantined_slots_together_make_the_pool_unrecoverable() -> None:
    """Two planned lanes, one retired and the other quarantined: no slot is left to serve on."""
    coordinator = _coordinator_over_lost_slots(quarantined=frozenset({2}), retired=1, live_ceiling=1)

    assert coordinator.is_inference_pool_unrecoverable() is True


def test_a_retired_slot_beside_a_serving_lane_is_not_an_unrecoverable_pool() -> None:
    """The pair: with the other lane still serving, a retirement alone loses only the retired slot."""
    coordinator = _coordinator_over_lost_slots(quarantined=frozenset(), retired=1, live_ceiling=1)

    assert coordinator.is_inference_pool_unrecoverable() is False


def test_inference_pids_never_take_the_reserved_safety_slot() -> None:
    """Inference process ids are allocated from 1 upward; slot 0 is reserved for the safety process.

    Allocation must skip 0 even when the map is empty (the inference pool can start before the safety pool),
    and must keep returning the lowest free slot at or above 1 as processes come and go.
    """
    plm = _make_plm(process_map=ProcessMap({}))
    assert plm._allocate_inference_pid() == 1, "the first inference process must not take the reserved safety slot 0"

    plm._process_map[1] = make_mock_process_info(1, process_type=HordeProcessType.INFERENCE)
    assert plm._allocate_inference_pid() == 2

    # Even with the safety process resident at slot 0, allocation stays in the inference range.
    plm._process_map[0] = make_mock_process_info(0, process_type=HordeProcessType.SAFETY)
    assert plm._allocate_inference_pid() == 2


def test_safety_process_takes_slot_zero_without_clobbering_inference() -> None:
    """The safety process claims the reserved slot 0, never an existing inference process's id.

    Inference and safety start on independent on-disk gates, so on a multi-GPU host the inference processes
    can register first (in the inference range 1..N). The safety process must still land on the reserved slot
    0 rather than overwriting an inference slot, so no card is stranded.
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345

    # Two inference processes already occupy slots 1 and 2 (the multi-GPU inference-first ordering).
    process_map = ProcessMap(
        {
            1: make_mock_process_info(1, process_type=HordeProcessType.INFERENCE, device_index=0),
            2: make_mock_process_info(2, process_type=HordeProcessType.INFERENCE, device_index=1),
        },
    )
    plm = _make_plm(process_map=process_map, ctx=fake_ctx)

    plm.start_safety_processes()

    assert process_map.num_inference_processes() == 2, "an inference slot was clobbered by the safety process"
    assert process_map.num_safety_processes() == 1
    assert process_map[1].process_type is HordeProcessType.INFERENCE
    assert process_map[2].process_type is HordeProcessType.INFERENCE
    safety_ids = [pid for pid, info in process_map.items() if info.process_type is HordeProcessType.SAFETY]
    assert safety_ids == [0], "the safety process must occupy the reserved slot 0"


def test_non_spawn_context_is_rejected_on_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fork (or forkserver) context must fail loudly outside tests rather than crash-loop every child."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("AI_HORDE_TESTING", raising=False)

    fork_ctx = Mock()
    fork_ctx.get_start_method.return_value = "fork"

    with pytest.raises(RuntimeError, match="spawn"):
        _make_plm(ctx=fork_ctx)


class TestModelLoadFailureQuarantine:
    """A model that deterministically fails to load is quarantined, instead of churning the process pool."""

    def test_quarantines_only_after_threshold(self) -> None:
        """A model is quarantined only after the configured failure threshold."""
        from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
            MODEL_LOAD_FAILURE_QUARANTINE_THRESHOLD,
        )

        plm = _make_plm()
        model = "Z-Image-Turbo"
        # Each failure lands on a different slot, mirroring the round-robin re-dispatch that the per-slot
        # crash-loop breaker cannot catch.
        for attempt in range(1, MODEL_LOAD_FAILURE_QUARANTINE_THRESHOLD):
            assert _record_load_failure(plm, attempt, model) is False
            assert plm.is_model_load_quarantined(model) is False
        assert _record_load_failure(plm, 99, model) is True
        assert plm.is_model_load_quarantined(model) is True
        assert model in plm.quarantined_models()

    def test_distinct_models_do_not_pool_failures(self) -> None:
        """Failures for different models are counted independently."""
        plm = _make_plm()
        # Two different models each failing under the threshold must not combine to a quarantine.
        _record_load_failure(plm, 1, "model_a")
        _record_load_failure(plm, 2, "model_b")
        assert plm.is_model_load_quarantined("model_a") is False
        assert plm.is_model_load_quarantined("model_b") is False

    def test_none_model_is_never_quarantined(self) -> None:
        """A missing model name is never treated as a quarantine candidate."""
        plm = _make_plm()
        assert plm.is_model_load_quarantined(None) is False

    def test_load_failure_reap_is_labelled_and_skips_slot_breaker(self) -> None:
        """A reported load failure labels the recovery as a model-load failure and spares the slot breaker.

        The fault is the model's, not the slot's, so a poison model must not quarantine a healthy slot.
        """
        from horde_worker_regen.process_management.lifecycle.process_lifecycle import CRASH_LOOP_MAX_REPLACEMENTS

        plm = _make_plm()
        # Don't touch real OS processes; only the recovery-classification logic is under test.
        plm._end_inference_process = Mock()  # type: ignore[method-assign]
        plm._start_inference_process = Mock()  # type: ignore[method-assign]
        captured: list[str] = []
        plm.set_process_recovery_observer(lambda _info, reason: captured.append(reason))

        # Many consecutive load-failure replacements of the SAME slot must never trip its crash-loop breaker.
        for _ in range(CRASH_LOOP_MAX_REPLACEMENTS + 2):
            process_info = make_mock_process_info(
                3,
                model_name=None,
                state=HordeProcessState.PROCESS_ENDED,
            )
            process_info.mp_process = Mock(is_alive=Mock(return_value=False), exitcode=0)
            _record_load_failure(plm, 3, "Z-Image-Turbo")
            plm._replace_inference_process(process_info)

        assert captured, "a recovery should have been reported"
        assert all("failed to load model" in reason for reason in captured)
        assert 3 not in plm._quarantined_inference_slots
        # The slot's crash-loop counter must be untouched: load failures are the model's fault, not the slot's.
        assert plm._slot_recovery_history.get(3, []) == []


class TestStuckOnNonAdvancingStep:
    """The stuck-step watchdog reaps a slot looping on one sampling step, which silence cannot catch.

    Reproduces the live wedge: an inference slot whose ComfyUI generation loops on the final step keeps
    receiving identical progress callbacks and keeps emitting heartbeats, so ``last_heartbeat_timestamp``
    stays fresh and the silence-based hang watchdog never fires. The slot sits in ``INFERENCE_STARTING``
    indefinitely, holding VRAM and a queue slot while never returning a result. The fix reaps it once the
    child-forwarded non-advancing-repeat count crosses the configured limit.
    """

    def _starting_slot(
        self,
        *,
        repeats: int,
        current_step: int | None = 24,
        total_steps: int | None = 25,
    ) -> HordeProcessInfo:
        """An INFERENCE_STARTING slot with a fresh heartbeat (not silent) and the given repeat count."""
        proc = make_mock_process_info(1, model_name="m", state=HordeProcessState.INFERENCE_STARTING)
        now = time.time()
        # Fresh liveness on every clock the silence watchdog reads, so only the repeat count can reap it.
        proc.last_heartbeat_timestamp = now
        proc.last_received_timestamp = now
        proc.last_process_state_started_at = now
        proc.last_current_step = current_step
        proc.last_total_steps = total_steps
        proc.nonadvancing_step_repeats = repeats
        return proc

    def test_wedged_slot_is_reaped_despite_fresh_heartbeats(self) -> None:
        """A non-silent slot past the repeat limit is replaced (the bug: it never was)."""
        proc = self._starting_slot(repeats=21)
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_called_once_with(proc, sampler_overtime_reap=False)

    def test_slot_below_the_limit_is_left_alone(self) -> None:
        """A stray duplicate report (under the limit) is not a wedge and must not be reaped."""
        proc = self._starting_slot(repeats=2)
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()

    def test_idle_slot_with_a_stale_count_is_not_reaped(self) -> None:
        """The count only reaps a slot that is actually sampling (INFERENCE_STARTING), not an idle one."""
        proc = self._starting_slot(repeats=20)
        proc.last_process_state = HordeProcessState.WAITING_FOR_JOB
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()


class TestFinalStepOvertimeAllowance:
    """A sampler saturated at its last step gets a wider repeat ceiling than one looping mid-run.

    An error-controlled solver decides its own iteration count and legitimately runs past the nominal
    schedule; the backend clamps its reported position at the total, so every overtime iteration arrives
    as another report of the final step while real work continues. Reaping those at the flat configured
    limit kills healthy jobs, so the ceiling at the final step becomes twice the step count. A generation
    that has actually stopped doing work emits nothing at all, which the silence-based timeout catches.
    """

    _CONFIGURED_LIMIT = 20
    _TOTAL_STEPS = 22

    def _saturated_slot(self, *, repeats: int) -> HordeProcessInfo:
        """A slot heart-beating at its final step (N/N) with the given non-advancing repeat count."""
        proc = make_mock_process_info(1, model_name="m", state=HordeProcessState.INFERENCE_STARTING)
        now = time.time()
        proc.last_heartbeat_timestamp = now
        proc.last_received_timestamp = now
        proc.last_process_state_started_at = now
        proc.last_current_step = self._TOTAL_STEPS
        proc.last_total_steps = self._TOTAL_STEPS
        proc.nonadvancing_step_repeats = repeats
        return proc

    def _run_watchdog(self, proc: HordeProcessInfo) -> Mock:
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        replace = Mock()
        plm._replace_inference_process = replace  # type: ignore[method-assign]
        plm.replace_hung_processes()
        return replace

    @pytest.mark.parametrize("repeats", [21, 30, 43])
    def test_overtime_at_the_final_step_is_not_reaped(self, repeats: int) -> None:
        """Past the configured limit but within twice the step count, the overshoot is left to finish."""
        replace = self._run_watchdog(self._saturated_slot(repeats=repeats))

        replace.assert_not_called()

    def test_overtime_past_twice_the_step_count_is_reaped(self) -> None:
        """Beyond the doubled ceiling the overshoot is no longer explainable and the slot is replaced."""
        proc = self._saturated_slot(repeats=2 * self._TOTAL_STEPS)

        replace = self._run_watchdog(proc)

        replace.assert_called_once_with(proc, sampler_overtime_reap=True)

    def test_the_reaped_overtime_still_charges_the_model(self) -> None:
        """The wider ceiling changes when a hang is called, not whether the model is held responsible."""
        proc = self._saturated_slot(repeats=2 * self._TOTAL_STEPS)
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]

        plm.replace_hung_processes()

        assert len(plm._model_incident_history["m"]) == 1
        assert plm._model_incident_history["m"][0].kind is ModelIncidentKind.SAMPLER_HANG

    def test_a_mid_run_repeat_loop_keeps_the_configured_limit(self) -> None:
        """A step the schedule has already passed has no legitimate reason to repeat, so nothing widens."""
        proc = self._saturated_slot(repeats=self._CONFIGURED_LIMIT)
        proc.last_current_step = 10

        replace = self._run_watchdog(proc)

        replace.assert_called_once_with(proc, sampler_overtime_reap=False)

    @pytest.mark.parametrize("total_steps", [0, None])
    def test_an_unknown_step_count_falls_back_to_the_configured_limit(self, total_steps: int | None) -> None:
        """With no usable schedule there is nothing to double, so the configured limit stands."""
        proc = self._saturated_slot(repeats=self._CONFIGURED_LIMIT)
        proc.last_total_steps = total_steps

        replace = self._run_watchdog(proc)

        replace.assert_called_once_with(proc, sampler_overtime_reap=False)


def test_empty_process_map_is_not_declared_all_unresponsive() -> None:
    """With no inference/safety process running, the hung-detector must not fire (``all([])`` is True).

    During the startup download-and-scan window, and throughout download-only mode, the process map is
    legitimately empty. The all-timed-out verdict over an empty map is vacuously True, which previously
    declared "all processes unresponsive" and tried to recover nothing.
    """
    plm = _make_plm(process_map=ProcessMap({}))

    plm.replace_hung_processes()

    assert plm._hung_processes_detected is False


def test_broadcast_reload_model_database_targets_inference_post_process_and_download() -> None:
    """The reload broadcast reaches every inference process, the post-processing lane and the download process.

    The post-processing lane resolves upscalers and face fixers from the same references, so a model the
    download process just placed becomes usable there only through this broadcast.
    """
    from horde_worker_regen.process_management.ipc.messages import HordeControlFlag, HordeControlMessage

    process_map = ProcessMap({})
    inf0 = make_mock_process_info(0)
    inf1 = make_mock_process_info(1)
    post_process = make_mock_process_info(2, process_type=HordeProcessType.POST_PROCESS, model_name=None)
    safety = make_mock_process_info(3, process_type=HordeProcessType.SAFETY, model_name=None)
    process_map[0] = inf0
    process_map[1] = inf1
    process_map[2] = post_process
    process_map[3] = safety

    plm = _make_plm(process_map=process_map)
    download_info = make_mock_process_info(9000, process_type=HordeProcessType.DOWNLOAD, model_name=None)
    plm._download_process_info = download_info

    plm.broadcast_reload_model_database()

    safety.pipe_connection.send.assert_not_called()  # type: ignore
    for proc in (inf0, inf1, post_process, download_info):
        proc.pipe_connection.send.assert_called_once()  # type: ignore
        sent = proc.pipe_connection.send.call_args.args[0]  # pyrefly: ignore
        assert isinstance(sent, HordeControlMessage)
        assert sent.control_flag == HordeControlFlag.RELOAD_MODEL_DATABASE


def test_init_stores_references() -> None:
    """Test that the constructor properly stores references to its dependencies."""
    plm = _make_plm()
    assert plm.num_processes_launched == 0
    assert plm._num_process_recoveries == 0
    assert plm._safety_processes_should_be_replaced is False
    assert plm._safety_processes_ending is False
    assert plm._recently_recovered is False
    assert plm._hung_processes_detected is False
    assert plm._hung_processes_detected_time == 0.0


def test_reset_recovery_counter_zeroes_count_but_keeps_crash_loop_history() -> None:
    """The level-boundary reset zeroes the cumulative counter without forgetting the crash-loop window.

    The warm benchmark worker reuses one pool across levels, so the per-level recovery count must
    reset; but the slot-recovery history that backs the crash-loop breaker must survive so a genuine
    crash loop spanning levels is still caught.
    """
    plm = _make_plm()
    plm._num_process_recoveries = 3
    plm._slot_recovery_history = {1: [time.time()]}

    plm.reset_recovery_counter()

    assert plm._num_process_recoveries == 0
    assert plm._slot_recovery_history == {1: [pytest.approx(plm._slot_recovery_history[1][0])]}


def test_intentional_reclaim_is_not_counted_as_a_crash_recovery() -> None:
    """Cycling a healthy idle slot to reclaim RAM must not feed the crash bookkeeping.

    The RAM budget cycles an idle, model-less process to return allocator-retained RAM to the OS. That
    is a deliberate reclaim, not a crash or hang, so it must not bump ``process_recoveries`` or the
    per-slot crash-loop history; otherwise sustained RAM pressure (3 reclaim-cycles of one slot within
    the window) would spuriously quarantine a perfectly healthy slot.
    """
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]

    idle = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
    idle.ram_usage_bytes = 5 * 1024 * 1024 * 1024
    plm._process_map[1] = idle

    plm._replace_inference_process(idle, intentional_reclaim=True)

    assert plm._num_process_recoveries == 0
    assert plm._slot_recovery_history.get(1, []) == []
    plm._start_inference_process.assert_called_once_with(1, device_index=0)


def test_maintenance_reload_is_not_counted_or_labelled_as_a_crash() -> None:
    """A deliberate maintenance-mode pool reload must not masquerade as a crash recovery.

    When the horde forces the worker into maintenance, the manager reloads every (healthy, idle) inference
    slot. That is an operational replacement, not a crash or hang: it must not bump ``process_recoveries``,
    must not feed the per-slot crash-loop history, and must be labelled with its real reason in the ledger
    rather than the misleading "crashed or hung" that would make a routine maintenance episode look like a
    crash storm in the recovery diagnostics.
    """
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]
    plm._action_ledger = Mock()

    healthy = make_mock_process_info(1, model_name="stable_diffusion", state=HordeProcessState.WAITING_FOR_JOB)
    plm._process_map[1] = healthy

    plm._replace_inference_process(healthy, intentional_reason="maintenance-mode pool reload")

    assert plm._num_process_recoveries == 0
    assert plm._slot_recovery_history.get(1, []) == []
    plm._start_inference_process.assert_called_once_with(1, device_index=0)
    ledger_reason = plm._action_ledger.record.call_args.kwargs["reason"]
    assert ledger_reason == "maintenance-mode pool reload"
    assert "crashed or hung" not in ledger_reason


def test_crash_replacement_still_counts_as_a_recovery() -> None:
    """The ordinary (crash/hang) replacement path must still record a recovery and crash-loop history.

    Guards the intentional-reclaim carve-out against over-reach: a real crash replacement keeps feeding
    the breakers it always did.
    """
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]

    crashed = make_mock_process_info(1, model_name=None, state=HordeProcessState.INFERENCE_STARTING)
    plm._process_map[1] = crashed

    plm._replace_inference_process(crashed)

    assert plm._num_process_recoveries == 1
    assert len(plm._slot_recovery_history.get(1, [])) == 1


def test_a_crash_replacement_reaches_the_event_ring_with_its_slot_and_reason() -> None:
    """The count and the event come from one place, so a dashboard's feed and its total cannot disagree.

    The inference site is the one that knows which slot on which card was replaced and why, and all three
    ride the event; a whole service lane rebuilt elsewhere has none of them and says so with None.
    """
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]
    recorded: list[tuple[WorkerEventKind, dict[str, object]]] = []
    plm.set_event_sink(lambda kind, **fields: recorded.append((kind, fields)))

    crashed = make_mock_process_info(1, model_name=None, state=HordeProcessState.INFERENCE_STARTING)
    plm._process_map[1] = crashed

    plm._replace_inference_process(crashed)

    assert plm._num_process_recoveries == 1
    assert len(recorded) == 1
    kind, fields = recorded[0]
    assert kind is WorkerEventKind.PROCESS_RECOVERED
    assert (fields["process_id"], fields["device_index"]) == (1, 0)
    assert fields["detail"], "the site's own recovery reason rides the event"


def test_an_intentional_replacement_reaches_neither_the_count_nor_the_ring() -> None:
    """A deliberate pool reload is not a recovery, so it must not appear as one in either place."""
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]
    plm._action_ledger = Mock()
    recorded: list[WorkerEventKind] = []
    plm.set_event_sink(lambda kind, **_fields: recorded.append(kind))

    healthy = make_mock_process_info(1, model_name="stable_diffusion", state=HordeProcessState.WAITING_FOR_JOB)
    plm._process_map[1] = healthy

    plm._replace_inference_process(healthy, intentional_reason="maintenance-mode pool reload")

    assert plm._num_process_recoveries == 0
    assert recorded == []


def test_get_processes_with_model_for_queued_job_empty() -> None:
    """If there are no processes or no jobs pending inference, the result should be empty."""
    plm = _make_plm()
    result = plm.get_processes_with_model_for_queued_job()
    assert result == []


async def test_get_processes_with_model_for_queued_job_matches() -> None:
    """If there is a waiting process with the needed model, it should be returned."""
    process_map = ProcessMap({})
    job_tracker = JobTracker()

    proc = Mock()
    proc.process_id = 0
    proc.loaded_horde_model_name = "stable_diffusion"
    proc.last_process_state = HordeProcessState.WAITING_FOR_JOB
    process_map[0] = proc

    queued_job = Mock()
    queued_job.id_ = "queued-job"
    queued_job.model = "stable_diffusion"
    await track_popped_job_async(job_tracker, queued_job)

    plm = _make_plm(process_map=process_map, job_tracker=job_tracker)
    result = plm.get_processes_with_model_for_queued_job()

    assert 0 in result


def test_get_processes_with_model_for_queued_job_preloaded() -> None:
    """If there is a preloaded process with the needed model, it should be returned."""
    process_map = ProcessMap({})

    proc = Mock()
    proc.process_id = 1
    proc.loaded_horde_model_name = "some_other_model"
    proc.last_process_state = HordeProcessState.PRELOADED_MODEL
    process_map[1] = proc

    plm = _make_plm(process_map=process_map)
    result = plm.get_processes_with_model_for_queued_job()

    assert 1 in result


def _silent_sampling_slot(process_id: int, *, launch_identifier: int) -> HordeProcessInfo:
    """A slot in the denoise loop whose last beat is far older than any step timeout."""
    proc = make_mock_process_info(process_id, model_name="model", state=HordeProcessState.INFERENCE_STARTING)
    proc.process_launch_identifier = launch_identifier
    proc.last_heartbeat_type = HordeHeartbeatType.INFERENCE_STEP
    proc.last_current_step = 3
    proc.last_total_steps = 8
    proc.last_heartbeat_timestamp = time.time() - 10_000
    proc.last_received_timestamp = time.time()
    return proc


def _replaced_process_ids(plm: ProcessLifecycleManager) -> list[int]:
    return [call.args[0].process_id for call in plm._replace_inference_process.call_args_list]  # type: ignore[attr-defined]


def test_a_pass_replaces_one_silent_slot_and_leaves_the_other_for_a_fresh_pass() -> None:
    """Ending a slot blocks the parent, so every other slot's clock in the same pass is older than its messages.

    A second slot that resumed during the block would still read as silent. One replacement ends the pass, and
    the next pass judges the rest after the control loop has applied what arrived.
    """
    first = _silent_sampling_slot(1, launch_identifier=11)
    second = _silent_sampling_slot(2, launch_identifier=12)
    plm = _make_plm(process_map=ProcessMap({1: first, 2: second}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    plm.replace_hung_processes()

    assert _replaced_process_ids(plm) == [1]


def test_recovery_rechecks_sibling_progress_after_blocking_retirement() -> None:
    """A sibling whose progress arrived while the first slot was being ended is not replaced on the next pass."""
    first = _silent_sampling_slot(1, launch_identifier=11)
    second = _silent_sampling_slot(2, launch_identifier=12)
    plm = _make_plm(process_map=ProcessMap({1: first, 2: second}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    plm.replace_hung_processes()
    second.last_heartbeat_timestamp = time.time()
    plm.replace_hung_processes()

    assert _replaced_process_ids(plm) == [1]


def test_recovery_cooldown_preserves_other_launch_silence_deadline() -> None:
    """A second slot that stays silent is replaced on the next pass, inside the cooldown of the first recovery.

    The cooldown covers a replacement while it boots. A launch that was already running when the recovery
    happened keeps the deadline it had.
    """
    first = _silent_sampling_slot(1, launch_identifier=11)
    second = _silent_sampling_slot(2, launch_identifier=12)
    plm = _make_plm(process_map=ProcessMap({1: first, 2: second}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    plm.replace_hung_processes()
    assert plm.recently_recovered is True
    plm._process_map.pop(1)
    plm.replace_hung_processes()

    assert _replaced_process_ids(plm) == [1, 2]


def test_recovery_cooldown_still_protects_a_launch_started_after_the_recovery() -> None:
    """A launch that did not exist at the recovery is not judged inside the cooldown, however stale it reads."""
    first = _silent_sampling_slot(1, launch_identifier=11)
    plm = _make_plm(process_map=ProcessMap({1: first}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    plm.replace_hung_processes()
    plm._process_map[1] = _silent_sampling_slot(1, launch_identifier=21)
    plm.replace_hung_processes()

    assert _replaced_process_ids(plm) == [1]
    assert plm._replace_inference_process.call_args_list[0].args[0] is first  # type: ignore[attr-defined]


def test_recently_recovered_property() -> None:
    """Test the recently_recovered property getter and setter."""
    plm = _make_plm()
    assert plm.recently_recovered is False

    plm._recently_recovered = True
    assert plm.recently_recovered is True


def test_safety_processes_should_be_replaced_property() -> None:
    """Test the safety_processes_should_be_replaced property getter and setter."""
    plm = _make_plm()
    assert plm.safety_processes_should_be_replaced is False

    plm.safety_processes_should_be_replaced = True
    assert plm.safety_processes_should_be_replaced is True


def test_pause_and_restore_safety_on_gpu_toggles_override_and_arms_replacement() -> None:
    """Safety placement changes are owner-scoped and cannot chain before readiness.

    This is how a whole-card (single-residency) job frees the safety process's CUDA context: a context is
    only reclaimed by the process exiting, so the safety process is cycled to come back up off-GPU. The
    off-GPU process must reach readiness before a restore may open a second intentional replacement window.
    """
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]

    assert plm.is_safety_gpu_paused is False
    assert plm.pause_safety_on_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_safety_gpu_paused is True
    assert plm.safety_pause_owner is PauseOwner.WHOLE_CARD
    # The existing safety-replacement state machine was armed (so the on-GPU process is cycled off-GPU)...
    assert plm.safety_processes_should_be_replaced is True
    # ...and the cycle is marked intentional so its completion is not counted as a crash recovery.
    assert plm._safety_replacement_intentional is True
    # Idempotent: a second pause does nothing.
    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is False

    # A contrary request arriving before the cpu_only replacement is ready cannot chain another intentional
    # rebuild onto the first one's still-open suppression window.
    assert plm.restore_safety_on_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_safety_gpu_paused is True

    plm._replace_all_safety_process()
    plm._replace_all_safety_process()
    assert plm._safety_replacement_intentional_until_ready is True
    plm._process_map[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    plm._observe_safety_pool_readiness()

    assert plm.restore_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is False
    assert plm.restore_safety_on_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_safety_gpu_paused is False
    assert plm.safety_pause_owner is None
    assert plm._safety_replacement_intentional is True
    # Idempotent: restoring when not paused does nothing.
    assert plm.restore_safety_on_gpu(owner=PauseOwner.WHOLE_CARD) is False


def test_pause_safety_on_gpu_is_noop_when_safety_not_on_gpu() -> None:
    """With safety not configured on-GPU there is no context to free, so the pause is a no-op."""
    plm = _make_plm()  # _make_plm defaults safety_on_gpu to False
    assert plm.pause_safety_on_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_safety_gpu_paused is False


def test_pause_safety_on_gpu_refuses_a_fixed_multi_gpu_residency() -> None:
    """The lifecycle actuator backstop cannot move pinned safety off a card on a multi-GPU worker."""
    plm = _make_plm(device_indices=(0, 1))
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm._safety_pinned_card = 0
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]

    assert plm.safety_residency_fixed is True
    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is False
    assert plm.is_safety_gpu_paused is False
    assert plm.safety_gpu_pause_count == 0
    assert plm.safety_processes_should_be_replaced is False


def test_slow_healthy_safety_placement_respawn_cannot_advance_start_failure_breaker() -> None:
    """Contrary placement demand waits for readiness instead of chaining counted unready rebuilds."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]

    assert plm.pause_safety_on_gpu(owner=PauseOwner.RUNTIME_SAFETY_PLACEMENT) is True
    plm._replace_all_safety_process()
    plm._replace_all_safety_process()
    assert plm._safety_start_gate.consecutive_start_failures == 1

    for _ in range(10):
        assert plm.restore_safety_on_gpu(owner=PauseOwner.RUNTIME_SAFETY_PLACEMENT) is False

    assert plm._safety_start_gate.consecutive_start_failures == 1
    assert plm.safety_pool_start_failing is False

    plm._process_map[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    plm._observe_safety_pool_readiness()
    assert plm._safety_start_gate.consecutive_start_failures == 0


def test_post_process_lane_failing_every_start_shares_the_service_lane_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post-processing lane spaces out failed starts with the same backoff as the image-utilities lane.

    Every child the lane starts is already dead while still starting. The restarts follow the shared doubling
    delay, and each death is counted as a lane start failure. The lane's start function does not start it while the
    backoff holds, so no other call site can bypass the backoff.
    """
    frozen_time = _FrozenTime()
    monkeypatch.setattr(process_lifecycle_module, "time", frozen_time)
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = 1
    fake_ctx.Process.return_value.is_alive.return_value = False
    # The mocked bridge data reports the post-processing lane as available.
    plm = _make_plm(ctx=fake_ctx)
    plm._runtime_config.bridge_data.dry_run_skip_post_processing = False
    assert plm.start_post_process_processes() is True
    recoveries_before = plm._num_process_recoveries

    delays: list[float] = []
    failures = 0
    refused_while_held = 0
    failed_at = frozen_time.time()
    launches_seen = fake_ctx.Process.call_count
    for _ in range(int(_START_FAILURE_RUN_SECONDS / _TICK_SECONDS)):
        frozen_time.advance(_TICK_SECONDS)
        for process_info in list(plm._process_map.values()):
            if plm._reap_if_crashed(process_info):
                failures += 1
                failed_at = frozen_time.time()
        plm._replace_all_post_process_process()
        if fake_ctx.Process.call_count > launches_seen:
            launches_seen = fake_ctx.Process.call_count
            delays.append(frozen_time.time() - failed_at)
        elif plm._process_map.num_post_process_processes() == 0:
            assert plm.start_post_process_processes() is False
            refused_while_held += 1

    assert len(delays) >= 8, "the run reaches the backoff ceiling more than once"
    assert delays == _expected_start_delays(len(delays))
    assert refused_while_held > 0
    assert plm._num_process_recoveries == recoveries_before
    assert plm._num_lane_start_failures == failures


def test_pause_and_restore_post_process_lane_stops_and_restarts_it_for_whole_card() -> None:
    """A whole-card model stops the post-processing lane (freeing its context), then restarts it after.

    Unlike safety (which cycles cpu_only), the lane has no useful CPU fallback, so it is stopped outright:
    the per-tick start hook must stay a no-op while paused so the lane does not resurrect, and clearing the
    pause lets the next start bring it back. The pause/restart is marked intentional so it is not counted as
    a lane crash.
    """
    running_lane = make_mock_process_info(1, process_type=HordeProcessType.POST_PROCESS)
    plm = _make_plm(process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.post_processing_lane_enabled = True

    assert plm.is_post_process_gpu_paused is False
    assert plm.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_post_process_gpu_paused is True
    # The lane-replacement state machine was armed (to end the running lane) and marked intentional.
    assert plm.post_process_processes_should_be_replaced is True
    assert plm._post_process_replacement_intentional is True
    # Idempotent: a second pause does nothing.
    assert plm.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is False

    # The per-tick start hook must not resurrect the lane while it is paused.
    plm.start_post_process_processes()
    assert plm._process_map.num_post_process_processes() == 1  # only the still-ending original, no new start

    assert plm.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_post_process_gpu_paused is False
    # Idempotent: restoring when not paused does nothing.
    assert plm.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is False


def test_restore_post_process_lane_starts_it_when_none_running() -> None:
    """Restoring after a whole-card pause must itself relaunch the lane.

    By restore time the replacement state machine has already ended and deleted the paused lane process
    and consumed its flag (its final start call was suppressed by the pause gate), and the bring-up
    callers are one-shot latches. If the restore did not start the lane directly, no code path would
    ever bring it back, and every post-processing job for the rest of the session would queue against a
    lane that never returns.
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = None

    plm = _make_plm(ctx=fake_ctx)
    plm._runtime_config.bridge_data.post_processing_lane_enabled = True
    plm._runtime_config.bridge_data.dry_run_skip_post_processing = False

    assert plm.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    # The paused-lane teardown already ran to completion: no lane process remains in the map.
    assert plm._process_map.num_post_process_processes() == 0

    assert plm.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm._process_map.num_post_process_processes() == 1


def test_pause_post_process_lane_is_noop_when_lane_disabled() -> None:
    """With the dedicated lane disabled there is no lane to stop, so the pause is a no-op."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.post_processing_lane_available = False
    assert plm.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_post_process_gpu_paused is False


def test_post_process_lane_spawns_only_when_config_makes_it_available() -> None:
    """The lane spawns exactly when the configuration reports a lane is available.

    Whether a lane exists (the ``dedicated_post_processing`` setting, or disaggregation forcing it on) is
    decided by the bridge data's ``post_processing_lane_available``; the lifecycle only acts on that answer.
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = None

    plm = _make_plm(ctx=fake_ctx)
    plm._runtime_config.bridge_data.dry_run_skip_post_processing = False

    plm._runtime_config.bridge_data.post_processing_lane_available = False
    assert plm.post_process_lane_enabled() is False
    assert plm.start_post_process_processes() is False
    assert plm._process_map.num_post_process_processes() == 0

    plm._runtime_config.bridge_data.post_processing_lane_available = True
    assert plm.post_process_lane_enabled() is True
    assert plm.start_post_process_processes() is True
    assert plm._process_map.num_post_process_processes() == 1


def test_pause_and_restore_vae_lane_stops_and_restarts_it_for_whole_card() -> None:
    """A whole-card model stops the disaggregation VAE lane (freeing its context), then restarts it after.

    Mirrors the post-processing lane's whole-card yield: the lane is stopped outright (its CUDA context is
    only reclaimable by the process exiting), the per-tick start hook stays a no-op while paused, and the
    pause/restart is marked intentional so it is not counted as a lane crash.
    """
    running_lane = make_mock_process_info(1, process_type=HordeProcessType.VAE_LANE)
    plm = _make_plm(process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True

    assert plm.is_vae_lane_gpu_paused is False
    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_vae_lane_gpu_paused is True
    # The lane-replacement state machine was armed (to end the running lane) and marked intentional.
    assert plm.vae_lane_processes_should_be_replaced is True
    assert plm._vae_lane_replacement_intentional is True
    # Idempotent: a second pause does nothing.
    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is False

    # The per-tick start hook must not resurrect the lane while it is paused.
    plm.start_vae_lane_processes()
    assert plm._process_map.num_vae_lane_processes() == 1  # only the still-ending original, no new start

    assert plm.restore_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_vae_lane_gpu_paused is False
    # Idempotent: restoring when not paused does nothing.
    assert plm.restore_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is False


def test_recycle_lane_process_arms_each_lane_type_as_intentional() -> None:
    """The operator recycle lever arms each service lane's replacement machine, marked intentional.

    A recycle routes through the same end -> respawn machine a crash would, but as a deliberate cycle: the
    intentional flag keeps its completion out of the crash-recovery count so a commit-charge reset is never
    read as a lane crash.
    """
    post_process = make_mock_process_info(1, process_type=HordeProcessType.POST_PROCESS)
    component = make_mock_process_info(2, process_type=HordeProcessType.COMPONENT)
    vae_lane = make_mock_process_info(3, process_type=HordeProcessType.VAE_LANE)
    utilities = make_mock_process_info(4, process_type=HordeProcessType.UTILITIES)
    plm = _make_plm(
        process_map=ProcessMap({1: post_process, 2: component, 3: vae_lane, 4: utilities}),
    )

    assert plm.recycle_lane_process(post_process) is True
    assert plm.post_process_processes_should_be_replaced is True
    assert plm._post_process_replacement_intentional is True

    assert plm.recycle_lane_process(component) is True
    assert plm._component_processes_should_be_replaced is True
    assert plm._component_lane_replacement_intentional is True

    assert plm.recycle_lane_process(vae_lane) is True
    assert plm.vae_lane_processes_should_be_replaced is True
    assert plm._vae_lane_replacement_intentional is True

    assert plm.recycle_lane_process(utilities) is True
    assert plm.utilities_processes_should_be_replaced is True
    assert plm._utilities_replacement_intentional is True


def test_recycle_lane_process_rejects_non_lane_process_types() -> None:
    """The recycle lever is a lane-only path: inference and safety processes are not recyclable through it."""
    inference = make_mock_process_info(1, process_type=HordeProcessType.INFERENCE)
    safety = make_mock_process_info(0, process_type=HordeProcessType.SAFETY)
    plm = _make_plm(process_map=ProcessMap({0: safety, 1: inference}))

    assert plm.recycle_lane_process(inference) is False
    assert plm.recycle_lane_process(safety) is False
    # No lane replacement machine was armed by the rejected calls.
    assert plm.post_process_processes_should_be_replaced is False
    assert plm._component_processes_should_be_replaced is False
    assert plm.vae_lane_processes_should_be_replaced is False
    assert plm.utilities_processes_should_be_replaced is False


def test_recycle_vae_lane_respawns_through_start_path_without_counting_a_recovery() -> None:
    """A recycled VAE lane ends, drains, and respawns through the boot start path, not as a crash recovery.

    Drives the replacement machine to completion and asserts a fresh lane process exists afterward while the
    crash-recovery count stays put (the recycle is intentional).
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = None

    running_lane = make_mock_process_info(1, process_type=HordeProcessType.VAE_LANE)
    plm = _make_plm(ctx=fake_ctx, process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True
    plm._runtime_config.bridge_data.dry_run_skip_inference = False
    recoveries_before = plm._num_process_recoveries

    assert plm.recycle_lane_process(running_lane) is True

    # Drive the end -> delete -> start machine to completion.
    for _ in range(4):
        plm._replace_all_vae_lane_process()

    assert plm._process_map.num_vae_lane_processes() == 1  # a fresh lane came up
    assert plm.vae_lane_processes_should_be_replaced is False  # machine finished
    assert plm._vae_lane_replacement_intentional is False  # intentional flag consumed
    assert plm._num_process_recoveries == recoveries_before  # not counted as a crash recovery


def test_restore_vae_lane_starts_it_when_none_running() -> None:
    """Restoring after a whole-card pause must itself relaunch the VAE lane.

    By restore time the replacement state machine has already ended and deleted the paused lane and
    consumed its flag, and the bring-up callers are one-shot latches. If the restore did not start the lane
    directly, every VAE stage for the rest of the session would queue against a lane that never returns.
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = None

    plm = _make_plm(ctx=fake_ctx)
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True
    plm._runtime_config.bridge_data.dry_run_skip_inference = False

    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    # No lane was running when paused, so nothing remains in the map.
    assert plm._process_map.num_vae_lane_processes() == 0

    assert plm.restore_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm._process_map.num_vae_lane_processes() == 1


def test_pause_vae_lane_is_noop_when_disaggregation_disabled() -> None:
    """With disaggregation disabled the VAE lane never runs, so the pause is a no-op."""
    plm = _make_plm()  # _make_plm defaults enable_pipeline_disaggregation to False
    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_vae_lane_gpu_paused is False


def test_post_process_lane_pause_ownership_is_isolated() -> None:
    """A ladder-owned PP pause is not lifted by a whole-card restore, and vice versa: only the owner clears it.

    The two initiators of a lane pause (the whole-card residency and the reclaim ladder) must not clear each
    other's hold. A ladder pause cleared by the residency completion loop (which has no grant to complete)
    would be the original wedge; a residency pause cleared by the ladder's unwind would restart the lane while
    a heavy model still needs the card.
    """
    running_lane = make_mock_process_info(1, process_type=HordeProcessType.POST_PROCESS)
    plm = _make_plm(process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.post_processing_lane_enabled = True

    # A ladder-owned pause records the ladder as owner and refuses a whole-card restore.
    assert plm.pause_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.post_process_pause_owner is PauseOwner.RECLAIM_LADDER
    assert plm.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_post_process_gpu_paused is True
    # The ladder's own restore clears it.
    assert plm.restore_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.is_post_process_gpu_paused is False
    assert plm.post_process_pause_owner is None

    # Symmetric: a whole-card pause refuses a ladder unwind and is cleared only by the whole-card restore.
    assert plm.pause_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.post_process_pause_owner is PauseOwner.WHOLE_CARD
    assert plm.restore_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is False
    assert plm.is_post_process_gpu_paused is True
    assert plm.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD) is True
    assert plm.is_post_process_gpu_paused is False


def test_vae_lane_pause_ownership_is_isolated() -> None:
    """The VAE lane honors the same pause ownership: only the initiating owner's restore clears it."""
    running_lane = make_mock_process_info(1, process_type=HordeProcessType.VAE_LANE)
    plm = _make_plm(process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True

    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.vae_lane_pause_owner is PauseOwner.RECLAIM_LADDER
    assert plm.restore_vae_lane_off_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_vae_lane_gpu_paused is True
    assert plm.restore_vae_lane_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.is_vae_lane_gpu_paused is False


def test_reclaim_owned_lane_and_safety_rungs_do_not_inflate_the_recovery_count() -> None:
    """Every reclaim-owned rung that ends a process is an intentional teardown, not a crash recovery.

    The save-our-ship escalation now reaches these rungs to relieve the resource condition under a wedge, and it
    can reach several of them in one episode. If any counted as a process recovery, the rolling
    runaway-recovery ceiling would trip on the remedy itself and park the worker that was recovering.
    """
    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 12345
    fake_ctx.Process.return_value.exitcode = None

    process_map = ProcessMap(
        {
            1: make_mock_process_info(1, process_type=HordeProcessType.POST_PROCESS),
            2: make_mock_process_info(2, process_type=HordeProcessType.VAE_LANE),
            3: make_mock_process_info(3, process_type=HordeProcessType.COMPONENT),
        },
    )
    plm = _make_plm(ctx=fake_ctx, process_map=process_map)
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]  # avoid spawning a real process
    plm._runtime_config.bridge_data.post_processing_lane_enabled = True
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm._runtime_config.bridge_data.dry_run_skip_inference = False
    before = plm._num_process_recoveries

    assert plm.pause_post_process_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.pause_vae_lane_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.pause_component_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is True

    # Drive each replacement machine through its end -> delete -> completion branches.
    for _ in range(4):
        plm._replace_all_post_process_process()
        plm._replace_all_vae_lane_process()
        plm._replace_all_component_process()
        plm._replace_all_safety_process()

    assert plm._num_process_recoveries == before
    assert plm._safety_recovery_history == []


def test_component_lane_pause_ownership_is_isolated() -> None:
    """The component lane honors the same pause ownership: only the initiating owner's restore clears it."""
    running_lane = make_mock_process_info(1, process_type=HordeProcessType.COMPONENT)
    plm = _make_plm(process_map=ProcessMap({1: running_lane}))
    plm._runtime_config.bridge_data.enable_pipeline_disaggregation = True

    assert plm.pause_component_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.component_pause_owner is PauseOwner.RECLAIM_LADDER
    assert plm.restore_component_off_gpu(owner=PauseOwner.WHOLE_CARD) is False
    assert plm.is_component_gpu_paused is True
    assert plm.restore_component_off_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.is_component_gpu_paused is False


def _captured_safety_cpu_only(plm: ProcessLifecycleManager) -> bool:
    """Start a safety process with a mocked spawn and return the cpu_only arg it was launched with."""
    # A real integer pid so the owned-process ledger event validates (it records os_pid).
    plm._new_process = Mock(return_value=Mock(pid=12345))  # type: ignore[method-assign]
    plm.start_safety_processes()
    # The safety entry point's positional args are (pid, queue, pipe, lock, launch_id, cpu_only).
    return bool(plm._new_process.call_args.kwargs["args"][5])


def test_safety_forced_cpu_only_on_cpu_install_even_with_safety_on_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU-only torch build has no CUDA device, so the safety process must come up off-GPU.

    Without this the safety models load on 'cuda' and raise during init; the configured safety_on_gpu=true
    must be overridden by the install reality.
    """
    monkeypatch.setattr(
        "horde_worker_regen.process_management.lifecycle.process_lifecycle.is_cpu_only_install",
        lambda: True,
    )
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True

    assert _captured_safety_cpu_only(plm) is True


def test_safety_on_gpu_respected_on_gpu_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a GPU install with safety_on_gpu=true and no pause, the safety process comes up on-GPU."""
    monkeypatch.setattr(
        "horde_worker_regen.process_management.lifecycle.process_lifecycle.is_cpu_only_install",
        lambda: False,
    )
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True

    assert _captured_safety_cpu_only(plm) is False


def _two_card_plm(*, permissions: dict[int, bool]) -> ProcessLifecycleManager:
    """A two-card lifecycle manager whose cards include the given per-card safety_on_gpu permissions."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = any(permissions.values())
    plm._card_runtimes.clear()
    for index, permitted in sorted(permissions.items()):
        card_config = make_mock_bridge_data(safety_on_gpu=permitted)
        plm._card_runtimes.update(
            make_test_card_runtimes(device_indices=(index,), config=card_config, mask_kind="cuda"),
        )
    return plm


def test_safety_comes_up_off_gpu_when_no_card_permits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """safety_on_gpu is a per-card permission: with every card withholding it, safety runs off-GPU."""
    monkeypatch.setattr(
        "horde_worker_regen.process_management.lifecycle.process_lifecycle.is_cpu_only_install",
        lambda: False,
    )
    plm = _two_card_plm(permissions={0: False, 1: False})

    assert plm.safety_on_gpu_permitted is False
    assert _captured_safety_cpu_only(plm) is True


def test_safety_is_pinned_to_a_permitted_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """A desired card that withholds the permission is not used; the permitted card hosts safety instead."""
    monkeypatch.setattr(
        "horde_worker_regen.process_management.lifecycle.process_lifecycle.is_cpu_only_install",
        lambda: False,
    )
    plm = _two_card_plm(permissions={0: False, 1: True})
    plm.set_desired_safety_card(0)

    assert plm.safety_permitted_card_indices == frozenset({1})
    assert _captured_safety_cpu_only(plm) is False
    assert plm.safety_gpu_card_index() == 1


def test_withdrawn_permission_moves_safety_off_its_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reload that takes the permission away from safety's own card pauses it off-GPU, once."""
    monkeypatch.setattr(
        "horde_worker_regen.process_management.lifecycle.process_lifecycle.is_cpu_only_install",
        lambda: False,
    )
    plm = _two_card_plm(permissions={0: True})
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    plm._safety_pinned_card = 0

    assert plm.demote_safety_from_unpermitted_card() is False  # still permitted: nothing to do

    plm._card_runtimes[0].config.safety_on_gpu = False

    assert plm.demote_safety_from_unpermitted_card() is True
    assert plm.is_safety_gpu_paused is True
    assert plm.safety_pause_owner is PauseOwner.RUNTIME_SAFETY_PLACEMENT
    assert plm.demote_safety_from_unpermitted_card() is False  # already off the card


def test_intentional_safety_cycle_not_counted_as_recovery() -> None:
    """A whole-card safety pause/restore cycle completing must not bump recoveries or the crash-loop breaker.

    Otherwise a burst of whole-card jobs cycling safety off/on reads as a safety crash loop and trips
    save-our-ship (the observed instability after the overflow fix).
    """
    plm = _make_plm()
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]  # avoid spawning a real process on completion

    # Drive the replacement state machine to its completion branch with the intentional flag set.
    plm._safety_replacement_intentional = True
    plm._safety_processes_should_be_replaced = True
    plm._safety_processes_ending = True  # already in the ending phase; map is empty so it completes now
    before = plm._num_process_recoveries

    plm._replace_all_safety_process()

    assert plm._num_process_recoveries == before  # not counted as a recovery
    assert plm._safety_recovery_history == []  # crash-loop breaker not fed
    assert plm._safety_replacement_intentional is False  # consumed
    assert plm._safety_replacement_intentional_until_ready is True

    plm._process_map[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    plm._observe_safety_pool_readiness()
    assert plm._safety_replacement_intentional_until_ready is False
    plm._process_map.clear()

    # A crash-driven rebuild (flag clear) DOES count.
    plm._safety_processes_should_be_replaced = True
    plm._safety_processes_ending = True
    plm._replace_all_safety_process()
    assert plm._num_process_recoveries == before + 1
    assert len(plm._safety_recovery_history) == 1


def test_intentional_safety_replacement_startup_churn_not_counted_as_recovery() -> None:
    """Safety replacements before the new safety process is loaded remain part of the placement change."""
    plm = _make_plm()
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    before = plm._num_process_recoveries

    plm._safety_replacement_intentional = True
    plm._safety_processes_should_be_replaced = True
    plm._safety_processes_ending = True
    plm._replace_all_safety_process()

    assert plm._num_process_recoveries == before
    assert plm._safety_replacement_intentional_until_ready is True

    plm._process_map[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.PROCESS_STARTING,
        process_type=HordeProcessType.SAFETY,
    )
    plm._safety_processes_should_be_replaced = True
    plm._safety_processes_ending = True
    plm._replace_all_safety_process()

    assert plm._num_process_recoveries == before
    assert plm._safety_recovery_history == []
    assert plm._safety_replacement_intentional_until_ready is True


def test_soft_reset_safety_rebuild_not_counted_as_recovery() -> None:
    """A Save-our-ship soft reset rebuilding the (healthy) safety pool must not bump recoveries.

    The soft reset rebuilds both pools to give a wedged worker a clean start; the safety pool is usually
    healthy collateral, so counting its deliberate rebuild double-counts a single wedge (two process
    recoveries from one soft reset, when only the inference slot was actually wedged). Like the inference
    rebuild, it is a supervised rebuild: it clears the safety crash-loop history and is not a crash
    recovery.
    """
    plm = _make_plm()
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    plm.end_safety_processes = Mock()  # type: ignore[method-assign]
    plm._safety_recovery_history = [time.time()]  # stale history a deliberate rebuild must clear
    before = plm._num_process_recoveries

    plm.rebuild_safety_pool(reason="soft reset #1")
    # Drive the replacement state machine to completion (empty map => it finishes on the next tick).
    plm._replace_all_safety_process()

    assert plm._num_process_recoveries == before  # the deliberate rebuild is not a crash recovery
    assert plm._safety_recovery_history == []  # crash-loop breaker reset, mirroring rebuild_inference_pool
    assert plm._safety_replacement_intentional is False  # consumed


def test_a_placement_move_is_a_deliberate_safety_rebuild_until_its_replacement_is_ready() -> None:
    """The window covers ending the old process, the empty pool, and the replacement's startup."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    assert plm.safety_rebuild_is_deliberate is False

    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    assert plm.safety_rebuild_is_deliberate is True

    plm._replace_all_safety_process()
    plm._replace_all_safety_process()
    plm._process_map[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.PROCESS_STARTING,
        process_type=HordeProcessType.SAFETY,
    )
    assert plm.safety_rebuild_is_deliberate is True

    plm._process_map[0].last_process_state = HordeProcessState.WAITING_FOR_JOB
    plm._observe_safety_pool_readiness()
    assert plm.safety_rebuild_is_deliberate is False


def test_a_soft_reset_is_a_deliberate_safety_rebuild() -> None:
    """A supervised rebuild cycles a healthy pool on purpose."""
    plm = _make_plm()
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    plm.end_safety_processes = Mock()  # type: ignore[method-assign]

    plm.rebuild_safety_pool(reason="soft reset #1")

    assert plm.safety_rebuild_is_deliberate is True


def test_a_crashed_safety_process_is_not_a_deliberate_rebuild() -> None:
    """A crash respawn has to prove it can start before intake trusts it."""
    safety = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.JOB_RECEIVED,
        process_type=HordeProcessType.SAFETY,
    )
    safety.mp_process.is_alive.return_value = False
    plm = _make_plm(process_map=ProcessMap({0: safety}))
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    plm.end_safety_processes = Mock()  # type: ignore[method-assign]

    assert plm._reap_if_crashed(safety) is True

    assert plm.safety_processes_should_be_replaced is True
    assert plm.safety_rebuild_is_deliberate is False


def test_a_child_that_dies_inside_a_placement_move_ends_the_deliberate_window() -> None:
    """A replacement that crashes on start is a failing pool, whatever began the rebuild."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    plm.end_safety_processes = Mock()  # type: ignore[method-assign]
    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    plm._replace_all_safety_process()
    plm._replace_all_safety_process()
    replacement = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.PROCESS_STARTING,
        process_type=HordeProcessType.SAFETY,
    )
    replacement.mp_process.is_alive.return_value = False
    plm._process_map[0] = replacement

    assert plm._reap_if_crashed(replacement) is True

    assert plm.safety_rebuild_is_deliberate is False


def test_a_start_failure_streak_is_not_a_deliberate_rebuild() -> None:
    """Rebuilds that never reach readiness stop reading as placement churn once the streak is futile."""
    plm = _make_plm()
    plm._runtime_config.bridge_data.safety_on_gpu = True
    plm.start_safety_processes = Mock()  # type: ignore[method-assign]
    assert plm.pause_safety_on_gpu(owner=PauseOwner.RECLAIM_LADDER) is True
    for _ in range(SAFETY_CRASH_LOOP_MAX_START_FAILURES):
        plm._safety_start_gate.record_start_failure(time.time())

    assert plm.safety_pool_start_failing is True
    assert plm.safety_rebuild_is_deliberate is False


def test_end_safety_processes_stops_starting_process_and_marks_intent() -> None:
    """Shutdown must send END_PROCESS even if safety has not reached WAITING_FOR_JOB yet."""
    safety = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.PROCESS_STARTING,
        process_type=HordeProcessType.SAFETY,
    )
    plm = _make_plm(process_map=ProcessMap({0: safety}))

    assert safety.end_intended is False

    plm.end_safety_processes()

    assert safety.end_intended is True
    assert safety.last_process_state == HordeProcessState.PROCESS_ENDING
    safety.pipe_connection.send.assert_called_once()  # type: ignore[attr-defined]
    sent = safety.pipe_connection.send.call_args.args[0]  # pyrefly: ignore
    assert sent.control_flag == HordeControlFlag.END_PROCESS


def _patch_spawn_with_stub(plm: ProcessLifecycleManager) -> None:
    """Replace real process spawning with a stub that adds an idle mock process to the map."""

    def _fake_start(pid: int, *, device_index: int = 0) -> HordeProcessInfo:
        info = make_mock_process_info(pid, model_name=None, process_type=HordeProcessType.INFERENCE)
        info.device_index = device_index
        plm._process_map[pid] = info
        plm.num_processes_launched += 1
        return info

    plm._start_inference_process = _fake_start  # type: ignore[method-assign]


def test_allocate_inference_pid_picks_lowest_free() -> None:
    """The pid allocator returns the lowest unused slot id, reusing freed ones."""
    process_map = ProcessMap(
        {
            0: make_mock_process_info(0, process_type=HordeProcessType.SAFETY),
            1: make_mock_process_info(1, model_name=None),
        },
    )
    plm = _make_plm(process_map=process_map)
    assert plm._allocate_inference_pid() == 2

    process_map.pop(1)
    assert plm._allocate_inference_pid() == 1


def test_scale_up_starts_processes_up_to_ceiling() -> None:
    """Scaling up spawns processes, bounded by max_inference_processes."""
    plm = _make_plm()  # max_inference_processes=2
    _patch_spawn_with_stub(plm)

    assert plm.scale_inference_processes(2) == 2
    assert plm._process_map.num_inference_processes() == 2
    # Inference processes occupy the range from 1 upward; slot 0 is reserved for the safety process.
    assert sorted(plm._process_map.keys()) == [1, 2]

    # Requests beyond the launched ceiling are capped.
    assert plm.scale_inference_processes(5) == 2


def test_scale_down_stops_idle_processes() -> None:
    """Scaling down ends idle inference processes and removes them from the map."""
    plm = _make_plm()
    _patch_spawn_with_stub(plm)
    plm.scale_inference_processes(2)
    before = dict(plm._process_map)

    assert plm.scale_inference_processes(1) == 1
    assert plm._process_map.num_inference_processes() == 1
    retired_pid = (set(before) - set(plm._process_map)).pop()
    retired_process = before[retired_pid]
    assert plm._process_map.is_retired_launch(
        retired_process.process_id,
        retired_process.process_launch_identifier,
    )


def test_scale_down_never_kills_busy_processes() -> None:
    """A busy (mid-inference) process is retained even when scaling toward zero."""
    busy = make_mock_process_info(0, model_name="m", state=HordeProcessState.INFERENCE_STARTING)
    idle = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
    plm = _make_plm(process_map=ProcessMap({0: busy, 1: idle}))

    plm.scale_inference_processes(0)

    remaining = list(plm._process_map.keys())
    assert remaining == [0]  # the busy process survives


def test_pid_reused_after_scale_down_then_up() -> None:
    """A slot freed by scaling down is reused on the next scale up (no collision)."""
    plm = _make_plm()
    _patch_spawn_with_stub(plm)
    plm.scale_inference_processes(2)  # pids 1, 2 (slot 0 reserved for safety)
    plm.scale_inference_processes(1)  # removes an idle slot
    plm.scale_inference_processes(2)  # re-allocates the freed slot

    assert sorted(plm._process_map.keys()) == [1, 2]


def test_stuck_starting_safety_arms_replacement() -> None:
    """A safety process stuck in PROCESS_STARTING must actually arm its replacement.

    Regression: the stuck-detection used to call `_replace_all_safety_process()` without first
    setting the flag it gates on, so the safety branch was a silent no-op that logged "replacing it"
    forever while leaving the wedged process in place.
    """
    safety = make_mock_process_info(
        0, model_name=None, state=HordeProcessState.PROCESS_STARTING, process_type=HordeProcessType.SAFETY
    )
    # Age the process's last-seen timestamps so the elapsed-time check trips against timeout=0.
    safety.last_received_timestamp = time.time() - 1000
    safety.last_heartbeat_timestamp = time.time() - 1000
    plm = _make_plm(process_map=ProcessMap({0: safety}))

    assert plm.safety_processes_should_be_replaced is False
    replaced = plm._check_and_replace_process(safety, 0.0, HordeProcessState.PROCESS_STARTING, "stuck")

    assert replaced is True
    assert plm.safety_processes_should_be_replaced is True


def test_a_booting_slot_that_beats_is_not_reaped_as_stuck_starting() -> None:
    """A cold start longer than ``preload_timeout`` survives as long as the child keeps reporting in.

    The child has no heartbeat and no intermediate state to announce while it initialises, so its only
    liveness signal is a repeat of ``PROCESS_STARTING``. Without counting that, a slow cold start is reaped
    and respawned into the same window, and the slot never reaches the point where it can serve work.
    """
    booting = make_mock_process_info(1, model_name=None, state=HordeProcessState.PROCESS_STARTING)
    booting.last_received_timestamp = time.time() - 1000
    booting.last_heartbeat_timestamp = time.time() - 1000
    process_map = ProcessMap({1: booting})
    plm = _make_plm(process_map=process_map)
    replace = Mock()
    plm._replace_inference_process = replace  # type: ignore[method-assign]

    assert plm._check_and_replace_process(booting, 150.0, HordeProcessState.PROCESS_STARTING, "stuck") is True, (
        "a slot that has genuinely gone silent while starting is still reaped"
    )
    replace.assert_called_once()

    replace.reset_mock()
    process_map.note_liveness_report(1)

    assert plm._check_and_replace_process(booting, 150.0, HordeProcessState.PROCESS_STARTING, "stuck") is False
    replace.assert_not_called()


def test_stuck_utilities_lane_arms_its_replacement() -> None:
    """A utilities lane meeting a timeout condition must actually be replaced, not just announced.

    The watchdog iterates every process in the map, so the lane reaches the timeout conditions like any
    other child. Without a branch of its own the timeout was logged and recorded while the wedged lane was
    left in place.
    """
    utilities = make_mock_process_info(
        3,
        model_name=None,
        state=HordeProcessState.PROCESS_STARTING,
        process_type=HordeProcessType.UTILITIES,
    )
    utilities.last_received_timestamp = time.time() - 1000
    utilities.last_heartbeat_timestamp = time.time() - 1000
    plm = _make_plm(process_map=ProcessMap({3: utilities}))

    assert plm.utilities_processes_should_be_replaced is False
    replaced = plm._check_and_replace_process(utilities, 0.0, HordeProcessState.PROCESS_STARTING, "stuck")

    assert replaced is True
    assert plm.utilities_processes_should_be_replaced is True


def test_stuck_starting_names_the_startup_crash_this_launch_wrote() -> None:
    """A child that died before its log opened leaves its cause only in the startup backstop.

    The parent sees a process that never reported ready; both the "replacing it" line and the recovery
    diagnostics include the exception so the reader is not left with a bare "stuck starting".
    """
    from loguru import logger

    from horde_worker_regen.process_management.lifecycle.child_crash_capture import write_startup_crash

    safety = make_mock_process_info(
        0, model_name=None, state=HordeProcessState.PROCESS_STARTING, process_type=HordeProcessType.SAFETY
    )
    safety.spawned_at = time.time() - 1
    safety.last_received_timestamp = time.time() - 1000
    safety.last_heartbeat_timestamp = time.time() - 1000
    plm = _make_plm(process_map=ProcessMap({0: safety}))
    try:
        raise OSError("The paging file is too small for this operation to complete. (os error 1455)")
    except OSError as error:
        write_startup_crash(
            "safety_0",
            error,
            os_pid=safety.os_pid,
            launch_identifier=safety.process_launch_identifier,
        )

    captured: list[str] = []
    handler_id = logger.add(lambda message: captured.append(str(message)), level="ERROR")
    try:
        assert plm._check_and_replace_process(safety, 0.0, HordeProcessState.PROCESS_STARTING, "stuck") is True
    finally:
        logger.remove(handler_id)

    expected = "OSError: The paging file is too small for this operation to complete. (os error 1455)"
    replacing = [line for line in captured if "replacing it" in line]
    diagnostics = [line for line in captured if "Recovery diagnostics for process 0" in line]
    assert replacing and expected in replacing[0]
    assert diagnostics and f"startup_crash='{expected}'" in diagnostics[0]


def test_stuck_starting_ignores_a_startup_crash_from_an_earlier_launch() -> None:
    """The backstop is appended across launches, so a crash older than this launch is not its cause."""
    from loguru import logger

    from horde_worker_regen.process_management.lifecycle.child_crash_capture import write_startup_crash

    try:
        raise OSError("an earlier launch's crash")
    except OSError as error:
        write_startup_crash("safety_0", error, os_pid=1, launch_identifier=0)
    safety = make_mock_process_info(
        0, model_name=None, state=HordeProcessState.PROCESS_STARTING, process_type=HordeProcessType.SAFETY
    )
    safety.spawned_at = time.time() + 1
    safety.last_received_timestamp = time.time() - 1000
    safety.last_heartbeat_timestamp = time.time() - 1000
    plm = _make_plm(process_map=ProcessMap({0: safety}))

    captured: list[str] = []
    handler_id = logger.add(lambda message: captured.append(str(message)), level="ERROR")
    try:
        assert plm._check_and_replace_process(safety, 0.0, HordeProcessState.PROCESS_STARTING, "stuck") is True
    finally:
        logger.remove(handler_id)

    assert not any("earlier launch" in line for line in captured)
    assert not any("startup_crash=" in line for line in captured)


def test_operation_timeout_uses_state_duration_not_recent_liveness() -> None:
    """Operation replacement is bounded by time in state, not by heartbeat silence.

    A child emits liveness while blocked in a long operation (loading a checkpoint into VRAM). That should
    keep the worker from looking globally unresponsive, but it must not make the operation unkillable if it
    exceeds the configured operation timeout.
    """
    loading = make_mock_process_info(0, model_name="m", state=HordeProcessState.PRELOADING_MODEL)
    now = time.time()
    loading.last_process_state_started_at = now - 1000
    loading.last_received_timestamp = now
    loading.last_heartbeat_timestamp = now
    plm = _make_plm(process_map=ProcessMap({0: loading}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    replaced = plm._check_and_replace_process(
        loading,
        120.0,
        HordeProcessState.PRELOADING_MODEL,
        "stuck loading",
        use_state_duration=True,
    )

    assert replaced is True
    plm._replace_inference_process.assert_called_once_with(loading, preload_deadline_exceeded=True)


def test_silence_timeout_still_uses_recent_liveness_by_default() -> None:
    """Non-operation checks keep their existing silence-based behavior."""
    loading = make_mock_process_info(0, model_name="m", state=HordeProcessState.PRELOADING_MODEL)
    now = time.time()
    loading.last_process_state_started_at = now - 1000
    loading.last_received_timestamp = now
    loading.last_heartbeat_timestamp = now
    plm = _make_plm(process_map=ProcessMap({0: loading}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    replaced = plm._check_and_replace_process(
        loading,
        120.0,
        HordeProcessState.PRELOADING_MODEL,
        "stuck loading",
    )

    assert replaced is False
    plm._replace_inference_process.assert_not_called()


def test_alchemy_state_timeout_replaces_a_live_heartbeating_lane() -> None:
    """A backend wedged in alchemy is bounded by state age even while its heartbeat thread stays alive."""
    lane = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.ALCHEMY_STARTING,
        process_type=HordeProcessType.POST_PROCESS,
    )
    lane.last_process_state_started_at = time.time() - 600.0
    lane.last_received_timestamp = time.time()
    lane.last_heartbeat_timestamp = time.time()
    plm = _make_plm(process_map=ProcessMap({0: lane}))
    plm._initiate_post_process_replacement = Mock()  # type: ignore[method-assign]
    plm._replace_all_post_process_process = Mock()  # type: ignore[method-assign]

    assert plm.replace_hung_processes() is True

    plm._initiate_post_process_replacement.assert_called_once_with()
    plm._replace_all_post_process_process.assert_called_once_with()


def test_alchemy_state_timeout_replaces_a_live_heartbeating_safety_lane() -> None:
    """The same hard form bound applies to CLIP/caption alchemy hosted by the safety child."""
    lane = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.ALCHEMY_STARTING,
        process_type=HordeProcessType.SAFETY,
    )
    lane.last_process_state_started_at = time.time() - 600.0
    lane.last_received_timestamp = time.time()
    lane.last_heartbeat_timestamp = time.time()
    plm = _make_plm(process_map=ProcessMap({0: lane}))
    plm._initiate_safety_replacement = Mock()  # type: ignore[method-assign]
    plm._replace_all_safety_process = Mock()  # type: ignore[method-assign]

    assert plm.replace_hung_processes() is True

    plm._initiate_safety_replacement.assert_called_once_with()
    plm._replace_all_safety_process.assert_called_once_with()


def test_reap_if_crashed_recovers_dead_inference() -> None:
    """A dead inference child (no longer alive) is recovered without waiting on a state timer."""
    dead = make_mock_process_info(1, model_name=None, state=HordeProcessState.PROCESS_STARTING)
    dead.mp_process.is_alive.return_value = False
    dead.mp_process.exitcode = 1  # pyrefly: ignore
    plm = _make_plm(process_map=ProcessMap({1: dead}))
    plm._replace_inference_process = Mock()  # type: ignore[method-assign]

    assert plm._reap_if_crashed(dead) is True
    plm._replace_inference_process.assert_called_once_with(dead)


def test_reap_if_crashed_recovers_dead_safety() -> None:
    """A dead safety child arms the safety-replacement state machine."""
    dead = make_mock_process_info(
        0, model_name=None, state=HordeProcessState.PROCESS_STARTING, process_type=HordeProcessType.SAFETY
    )
    dead.mp_process.is_alive.return_value = False
    dead.mp_process.exitcode = -9  # pyrefly: ignore
    plm = _make_plm(process_map=ProcessMap({0: dead}))

    assert plm._reap_if_crashed(dead) is True
    assert plm.safety_processes_should_be_replaced is True


def test_reap_if_crashed_ignores_live_and_intentionally_ended_processes() -> None:
    """A live process, or one we deliberately ended, is never reaped as a crash."""
    live = make_mock_process_info(1, model_name=None, state=HordeProcessState.PROCESS_STARTING)
    plm = _make_plm(process_map=ProcessMap({1: live}))
    assert plm._reap_if_crashed(live) is False

    # A dead slot whose end the supervisor *intended* (shutdown/scale-down/replacement) is left alone,
    # even though its OS process has exited and it reports an ending state.
    intended = make_mock_process_info(2, model_name=None, state=HordeProcessState.PROCESS_ENDING)
    intended.mp_process.is_alive.return_value = False
    intended.end_intended = True
    assert plm._reap_if_crashed(intended) is False


def test_reap_if_crashed_recovers_unintended_ended_process() -> None:
    """A dead slot reporting an ending state that we did *not* intend is recovered, not left wedged.

    The soak wedge: a child exited during preload and reported PROCESS_ENDED via its graceful shutdown
    path (it was never sent END_PROCESS), so state alone is indistinguishable from an intended end. With
    intent tracked separately, the reaper recovers it.
    """
    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]

    crashed = make_mock_process_info(3, model_name=None, state=HordeProcessState.PROCESS_ENDED)
    crashed.mp_process.is_alive.return_value = False
    crashed.mp_process.exitcode = 0  # pyrefly: ignore
    plm._process_map[3] = crashed
    assert crashed.end_intended is False

    assert plm._reap_if_crashed(crashed) is True
    plm._start_inference_process.assert_called_once_with(3, device_index=0)
    assert plm._num_process_recoveries == 1


def test_oom_kill_is_labelled_oom_and_spares_the_slot_crash_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``-9`` exit while system RAM is critically low is an OS OOM kill, not a slot crash or hang.

    When the kernel OOM-killer terminates an inference process (``exitcode=-9``) while system RAM is at or
    below the danger floor, the current reaper labels it "inference process replaced (crashed or hung)":
    (a) misleading, because the process was fine (the *host* ran out of memory) and (b) harmful, because
    it feeds the per-slot crash-loop breaker, which would quarantine a perfectly healthy slot for a host-wide
    RAM problem no slot teardown can fix.

    A ``-9`` exit with critically-low system RAM should be labelled an OS OOM kill (a recoverable resource
    failure) and kept out of the per-slot crash-loop history. The host-memory governor and pop throttle
    address the cause, not slot quarantine. A ``-9`` with healthy RAM stays an ordinary crash (covered by
    ``test_crash_replacement_still_counts_as_a_recovery``).
    """
    import psutil

    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]

    # Spy on the real ledger's record (a full Mock ledger would break _log_recovery_diagnostics, which
    # reads recent_actions); capture the PROCESS_REPLACED reason while still recording for real.
    recorded: list[dict[str, object]] = []
    real_record = plm._action_ledger.record

    def _capture(*args: object, **kwargs: object) -> object:
        recorded.append(kwargs)
        return real_record(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(plm._action_ledger, "record", _capture)

    # The host is out of RAM: ~0.9 GB available of 31.3 GiB (well below any sane danger floor).
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: Mock(available=int(900 * 1024 * 1024), total=int(31.3 * 1024 * 1024 * 1024), percent=97.0),
    )

    killed = make_mock_process_info(
        1,
        model_name="Flux.1-Schnell fp8 (Compact)",
        state=HordeProcessState.PRELOADING_MODEL,
    )
    killed.mp_process = Mock(is_alive=Mock(return_value=False), exitcode=-9, pid=100001)
    plm._process_map[1] = killed

    plm._replace_inference_process(killed)

    reason = next(str(k["reason"]) for k in recorded if "reason" in k)
    assert "crashed or hung" not in reason, "an OS OOM-kill must not be mislabelled a slot crash or hang"
    assert "oom" in reason.lower() or "out of memory" in reason.lower(), (
        "a -9 exit with critically-low system RAM should be labelled an OS OOM kill"
    )
    # A host-RAM OOM is not slot sickness: repeated OOM kills must not quarantine an otherwise-healthy slot.
    assert plm._slot_recovery_history.get(1, []) == [], "OS OOM kills must not feed the per-slot crash-loop breaker"


_NATIVE_ACCESS_VIOLATION_EXITCODE = 3221225477


@pytest.mark.parametrize(
    ("state", "exitcode", "low_host_ram", "intentional_reason", "recorded"),
    [
        pytest.param(
            HordeProcessState.INFERENCE_STARTING,
            _NATIVE_ACCESS_VIOLATION_EXITCODE,
            False,
            None,
            True,
            id="sampling-native-crash",
        ),
        pytest.param(HordeProcessState.INFERENCE_PRIMED, 1, False, None, True, id="primed-native-crash"),
        pytest.param(HordeProcessState.INFERENCE_STARTING, -9, True, None, False, id="os-oom-kill"),
        pytest.param(
            HordeProcessState.INFERENCE_STARTING,
            _NATIVE_ACCESS_VIOLATION_EXITCODE,
            False,
            "operator reload",
            False,
            id="deliberate-replacement",
        ),
        pytest.param(
            HordeProcessState.PRELOADING_MODEL,
            _NATIVE_ACCESS_VIOLATION_EXITCODE,
            False,
            None,
            False,
            id="preload-crash",
        ),
        pytest.param(HordeProcessState.INFERENCE_STARTING, None, False, None, False, id="hang-still-alive"),
        pytest.param(HordeProcessState.INFERENCE_STARTING, 0, False, None, False, id="clean-exit"),
    ],
)
def test_a_native_crash_while_sampling_records_its_model(
    monkeypatch: pytest.MonkeyPatch,
    state: HordeProcessState,
    exitcode: int | None,
    low_host_ram: bool,
    intentional_reason: str | None,
    recorded: bool,
) -> None:
    """A child that dies natively while staged or sampling marks its model as having crashed a child natively.

    An OS OOM kill, a deliberate replacement, a hang and a clean exit are not that child's own native crash, and
    a crash during preload is a load failure counted per model already.
    """
    import psutil

    plm = _make_plm()
    plm._end_inference_process = Mock()  # type: ignore[method-assign]
    plm._start_inference_process = Mock()  # type: ignore[method-assign]
    available_mb = 900 if low_host_ram else 24 * 1024
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: Mock(available=int(available_mb * 1024 * 1024), total=int(32 * 1024 * 1024 * 1024), percent=50.0),
    )
    child = make_mock_process_info(1, model_name="sampled_model", state=state)
    child.mp_process = Mock(is_alive=Mock(return_value=exitcode is None), exitcode=exitcode, pid=100001)
    plm._process_map[1] = child

    plm._replace_inference_process(child, intentional_reason=intentional_reason)

    assert plm.model_has_crashed_a_child_natively("sampled_model") is recorded
    assert plm.model_has_crashed_a_child_natively("another_model") is False
    assert plm.is_model_load_quarantined("sampled_model") is False, "the record never feeds the quarantine"


class TestPagedSlowdownWatchdog:
    """The last reclaim rung: a crawling sampler is replaced once the card is wedged over the paging cliff.

    A paged sampling process keeps emitting steps, so its heartbeat stays fresh and the silence-based hang
    watchdog never trips; the card is lost for minutes. The kill is the terminal reclaim rung, gated on
    device-level truth rather than per-PID attribution: the card has been continuously SATURATED past the
    kill horizon, the verified reclaim ladder has exhausted itself without relieving it, and the slot is
    crawling (its per-step floor tripped, or its whole-job elapsed grade reached WARN). The per-PID PDH
    victim map no longer gates anything: WDDM demotes the least-recently-touched allocator, so the slow slot
    and the demoted slot are usually different pids, making that gate structurally unsatisfiable.
    """

    def _crawling_slot(
        self,
        *,
        per_step_floor_tripped: bool = True,
        slowdown_level: int = 0,
        expected_seconds: float = 10.0,
        elapsed_seconds: float = 40.0,
    ) -> HordeProcessInfo:
        proc = make_mock_process_info(1, model_name="Flux.1", state=HordeProcessState.INFERENCE_STARTING)
        proc.current_job_slowdown_level = slowdown_level
        proc.current_job_per_step_floor_tripped = per_step_floor_tripped
        proc.current_job_expected_sampling_seconds = expected_seconds
        proc.current_first_step_at = time.time() - elapsed_seconds
        proc.last_heartbeat_timestamp = time.time()
        proc.last_received_timestamp = time.time()
        proc.last_heartbeat_type = HordeHeartbeatType.INFERENCE_STEP
        proc.last_current_step = 5
        proc.last_total_steps = 8
        return proc

    @staticmethod
    def _arm_saturation(plm: ProcessLifecycleManager, *, seconds: float = 15.0, unresolved: bool = True) -> None:
        plm._device_saturation_duration_provider = lambda _device_index: seconds
        plm._saturation_unresolved_provider = lambda _device_index: unresolved

    @staticmethod
    def _set_device_reading(plm: ProcessLifecycleManager, *, free_mb: float) -> None:
        reading = DeviceMemoryReading(
            free_mb=free_mb,
            total_mb=16376.0,
            source=DeviceMemorySourceKind.NVML,
            provenance=ReadingProvenance.DEVICE_WIDE,
        )
        plm._device_reading_provider = lambda _device_index: reading

    def _replaced(self, proc: HordeProcessInfo, *, free_mb: float | None = None) -> bool:
        """Run one watchdog pass over a saturated card holding ``proc`` and return whether it was replaced."""
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm)
        if free_mb is not None:
            self._set_device_reading(plm, free_mb=free_mb)
        plm.replace_hung_processes()
        return bool(plm._replace_inference_process.called)

    def test_paging_kill_spares_final_step_despite_latched_crawl(self) -> None:
        """A slot that reported its last step is decoding, and the crawl signals it latched while sampling stay set.

        Replacing it reclaims nothing the finished sample still holds, and discards an image that is about to
        return.
        """
        proc = self._crawling_slot()
        proc.last_heartbeat_type = HordeHeartbeatType.PIPELINE_STATE_CHANGE
        proc.last_current_step = 8

        assert self._replaced(proc) is False

    def test_paging_kill_spares_pipeline_beat_with_later_pass_position(self) -> None:
        """After the first pass ends, later beats are pipeline beats, whatever step position they report."""
        proc = self._crawling_slot()
        proc.last_heartbeat_type = HordeHeartbeatType.PIPELINE_STATE_CHANGE
        proc.last_current_step = 2

        assert self._replaced(proc) is False

    @pytest.mark.parametrize(
        ("current_step", "total_steps"),
        [
            pytest.param(None, None, id="no-position"),
            pytest.param(0, 8, id="before-the-first-step"),
            pytest.param(5, None, id="no-total"),
            pytest.param(5, 0, id="empty-schedule"),
        ],
    )
    def test_paging_kill_requires_known_positive_sampling_position(
        self,
        current_step: int | None,
        total_steps: int | None,
    ) -> None:
        """Without a known position inside the schedule, the silence and stuck-step watchdogs own the slot."""
        proc = self._crawling_slot()
        proc.last_current_step = current_step
        proc.last_total_steps = total_steps

        assert self._replaced(proc) is False

    def test_paging_kill_vetoed_by_raw_recovery_before_governor_debounce(self) -> None:
        """A reading above the hard floor spares the slot while the debounced saturation episode is still open.

        The governor leaves SATURATED only after consecutive samples, so the episode outlives the memory that a
        sibling's unload or a paused lane has just returned.
        """
        proc = self._crawling_slot()

        assert self._replaced(proc, free_mb=2499.0) is False

    def test_paging_kill_proceeds_on_a_reading_under_the_hard_floor(self) -> None:
        """A reading that still shows the card under the hard floor leaves the kill as it was."""
        proc = self._crawling_slot()

        assert self._replaced(proc, free_mb=120.0) is True

    def test_saturated_exhausted_and_crawling_slot_is_replaced(self) -> None:
        """All three device-level gates met (SATURATED past horizon, ladder exhausted, slot crawling) replace it."""
        proc = self._crawling_slot()
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_called_once()
        assert plm._replace_inference_process.call_args.args[0] is proc
        reason = plm._replace_inference_process.call_args.kwargs["resource_fault_reason"]
        assert "SATURATED" in reason and "4.0x" in reason
        assert plm._paging_victim_replacements == 1

    def test_warn_grade_satisfies_the_crawl_condition(self) -> None:
        """The whole-job WARN elapsed grade also counts as crawling, even without a per-step-floor trip."""
        proc = self._crawling_slot(per_step_floor_tripped=False, slowdown_level=2)
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_called_once()
        assert plm._paging_victim_replacements == 1

    def test_not_saturated_long_enough_is_not_replaced(self) -> None:
        """A card that has not been SATURATED past the kill horizon does not reach the last rung."""
        proc = self._crawling_slot()
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm, seconds=3.0)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()
        assert plm._paging_victim_replacements == 0

    def test_ladder_not_exhausted_is_not_replaced(self) -> None:
        """While the reclaim ladder is still yielding (not exhausted), a softer rung owns the card, not a kill."""
        proc = self._crawling_slot()
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm, unresolved=False)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()
        assert plm._paging_victim_replacements == 0

    def test_not_crawling_is_not_replaced(self) -> None:
        """A saturated, ladder-exhausted card with a slot that is NOT crawling leaves the slot alone.

        The slot is well within its expected sampling time (no per-step-floor trip and no WARN grade), so the
        elapsed-ratio grader also leaves it below WARN.
        """
        proc = self._crawling_slot(per_step_floor_tripped=False, slowdown_level=0, elapsed_seconds=5.0)
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()
        assert plm._paging_victim_replacements == 0

    def test_pdh_victim_map_no_longer_gates(self) -> None:
        """With every device-level gate met, the slot is replaced even though the PDH victim map is empty.

        This is the crux of the rework: the old contract required the slot's own pid in the paging-victim
        set, which the LRU physics made structurally unsatisfiable. That gate is gone; the map is hint-only.
        """
        proc = self._crawling_slot()
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        plm._wddm_paging_victims_provider = lambda _max_age: {}
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_called_once()

    def test_pdh_victim_pid_alone_does_not_replace(self) -> None:
        """The per-PID paging attribution alone (device not saturated/exhausted) never triggers the kill now."""
        proc = self._crawling_slot()
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        plm._wddm_paging_victims_provider = lambda _max_age: {proc.os_pid: 512.0}
        # Device-level gates left at their non-firing defaults (0s saturation, ladder not exhausted).

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()
        assert plm._paging_victim_replacements == 0

    def test_idle_slot_is_never_replaced(self) -> None:
        """A slot that is not actively sampling (not INFERENCE_STARTING) is never the last rung."""
        proc = self._crawling_slot()
        proc.last_process_state = HordeProcessState.WAITING_FOR_JOB
        plm = _make_plm(process_map=ProcessMap({1: proc}))
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()

    async def test_replaced_job_takes_the_degraded_retry_path(self) -> None:
        """The killed job faults as a resource failure, so it earns the one degraded/isolated retry."""
        plm = _make_plm()
        plm._end_inference_process = Mock()  # type: ignore[method-assign]
        plm._start_inference_process = Mock()  # type: ignore[method-assign]
        plm._job_tracker.set_retry_policy(2)

        job = make_job_pop_response(model="Flux.1")
        await plm._job_tracker.record_popped_job(job)
        await plm._job_tracker.mark_inference_started(job)

        proc = self._crawling_slot()
        proc.last_job_referenced = job
        plm._process_map[1] = proc
        self._arm_saturation(plm)

        plm.replace_hung_processes()

        assert plm._paging_victim_replacements == 1
        assert plm._job_tracker.is_degraded_dispatch_pending(job) is True


class _FakeClock:
    """A hand-advanceable clock shared by the aux coordinator, the supervisor, and the recovery coordinator."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class TestGiveUpDefersToAuxPrefetch:
    """Save-our-ship give-up defers to a head-of-queue job whose auxiliary prefetch is still in flight."""

    def _wedged_recovery_coordinator(
        self,
        *,
        job_tracker: JobTracker,
        head_aux_prefetch_in_flight: object,
        clock: _FakeClock,
    ) -> WorkerRecoveryCoordinator:
        """A recovery coordinator over a ready-but-structurally-wedged pool with one idle inference lane."""
        ready_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({1: ready_lane})

        lifecycle = Mock()
        lifecycle._num_process_recoveries = 0
        lifecycle.has_pending_inference_starts.return_value = False
        lifecycle.pending_gpu_starts_backing_off.return_value = False
        lifecycle.has_pending_safety_starts.return_value = False
        lifecycle.quarantined_inference_slots = frozenset()
        lifecycle.num_inference_slots_retired = 0
        lifecycle.safety_pool_failing = False

        dispatcher = Mock()
        dispatcher.get_deadlock_snapshot.return_value.indicates_structural_wedge.return_value = True

        scheduler = Mock()
        scheduler.head_model_materializing.return_value = False
        scheduler.whole_card_residency_grace_active.return_value = False
        scheduler.whole_card_governor_defer_active.return_value = False
        scheduler.heavy_head_load_grace_active.return_value = False
        scheduler.ram_reclaim_cycle_grace_active.return_value = False
        scheduler.dispatch_hold_liveness_active.return_value = False
        scheduler.governance_healthy_but_held.return_value = False
        scheduler.unload_post_process_models_from_vram.return_value = False
        # No reclaim candidates: this harness is about the aux-prefetch deferral, so the escalation must not be
        # diverted into a constructive remedy.
        scheduler.build_reclaim_ladder_candidates.return_value = LadderCandidates(device_index=None)
        scheduler.head_reclaim_shortfall_mb.return_value = None

        bridge_data = Mock()
        bridge_data.max_threads = 1
        bridge_data.preload_timeout = 150.0

        return WorkerRecoveryCoordinator(
            state=WorkerState(),
            runtime_config=make_test_runtime_config(bridge_data=bridge_data),
            job_tracker=job_tracker,
            process_map=process_map,
            process_lifecycle=lifecycle,
            message_dispatcher=dispatcher,
            inference_scheduler=scheduler,
            action_ledger=ActionLedger(),
            reserve_ledger=CommittedReserveLedger(),
            bridge_data_provider=lambda: bridge_data,
            max_inference_processes_provider=lambda: 1,
            terminal_recovery_callback=lambda: RecoveryDisposition.RESTART_PROCESS,
            head_aux_prefetch_in_flight=head_aux_prefetch_in_flight,
            recovery_supervisor=RecoverySupervisor(clock=clock),
            clock=clock,
        )

    async def test_pending_lora_job_is_not_given_up_before_its_prefetch_deadline(self) -> None:
        """The head LoRA job survives the in-flight window, then progresses when the deadline serves it.

        Give-up defers to the coordinator's live deadline throughout the in-flight window. Once the deadline is
        reached with nothing in flight, the coordinator serves the job without its never-in-flight reference
        (prepared and dispatchable), a strictly stronger liveness outcome than a fault: give-up must never fault a
        job the deadline scan just salvaged.
        """
        clock = _FakeClock()
        tracker = JobTracker(clock=clock)
        job = make_job_pop_response(
            "resident_model",
            loras=[LorasPayloadEntry(name="styleA", model=1.0, clip=1.0, is_version=False)],
        )
        await track_popped_job_async(tracker, job)

        aux = AuxPrefetchCoordinator(
            job_tracker=tracker,
            state=WorkerState(),
            prefetch_sender=lambda _entries, _pins: None,
            download_timeout_provider=lambda: 100.0,
            clock=clock,
        )
        aux.on_job_popped(job)  # arms the deadline at now + 100

        def head_aux_prefetch_in_flight() -> bool:
            in_progress = set(tracker.jobs_in_progress)
            head = next((j for j in tracker.jobs_pending_inference if j not in in_progress), None)
            if head is None or head.id_ is None or tracker.are_job_aux_models_prepared(head):
                return False
            return aux.has_live_deadline(head.id_)

        coordinator = self._wedged_recovery_coordinator(
            job_tracker=tracker,
            head_aux_prefetch_in_flight=head_aux_prefetch_in_flight,
            clock=clock,
        )

        # Drive save-our-ship across the whole in-flight window (well past every soft-reset/give-up grace).
        # The prefetch is in flight, so give-up must never fault the head: it stays pending and unclaimed.
        assert coordinator._head_recovery_in_flight() is True
        for _ in range(40):
            clock.now += 2.0
            aux.scan_deadlines()
            coordinator.run_recovery_supervisor()
            assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE, "give-up faulted a job still prefetching"
        assert coordinator._head_recovery_in_flight() is True

        # Past the deadline the coordinator serves the job without its never-in-flight reference. Mirroring the
        # production tick (deadline scan, then give-up), the job progresses (prepared and dispatchable) and
        # give-up does not fault the job the scan just salvaged.
        clock.now = 1_000.0 + 101.0
        aux.scan_deadlines()
        coordinator.run_recovery_supervisor()
        assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
        assert tracker.are_job_aux_models_prepared(job) is True
        assert coordinator._head_recovery_in_flight() is False

    async def test_give_up_faults_the_head_when_no_prefetch_is_in_flight(self) -> None:
        """Contrast: with no in-flight prefetch to defer to, the same wedge does give up on the head.

        Proves the deferral is load-bearing rather than a no-op: identical pool/wedge state faults the head
        once nothing reports an in-flight prefetch.
        """
        clock = _FakeClock()
        tracker = JobTracker()
        job = make_job_pop_response(
            "resident_model",
            loras=[LorasPayloadEntry(name="styleA", model=1.0, clip=1.0, is_version=False)],
        )
        await track_popped_job_async(tracker, job)

        coordinator = self._wedged_recovery_coordinator(
            job_tracker=tracker,
            head_aux_prefetch_in_flight=lambda: False,
            clock=clock,
        )

        for _ in range(40):
            clock.now += 2.0
            coordinator.run_recovery_supervisor()
            if tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT:
                break
        assert tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT, "give-up should fault a head with no prefetch"


class TestNoJobsEvidenceDoesNotDisableTheReaper:
    """A "no jobs available" verdict must only excuse idle slots, and only while it is fresh.

    The flag exists so a genuine lull in horde work does not churn healthy, idle processes. It is not
    evidence about a slot wedged in startup, preload, or post-processing, and it says nothing at all once
    the pop loop has stopped producing attempts: a pool whose every slot is wedged in startup silences the
    popper (it never reaches the horde), which freezes the flag at its last value and would otherwise leave
    the only remedy for that wedge permanently disabled.
    """

    _STALE_ATTEMPT_AGE_SECONDS = POP_NO_JOBS_EVIDENCE_WINDOW_SECONDS + 60.0

    @staticmethod
    def _silent_slot(process_id: int, state: HordeProcessState, *, silent_for: float) -> HordeProcessInfo:
        """Build an inference slot that has been in ``state`` and silent for ``silent_for`` seconds."""
        proc = make_mock_process_info(process_id, model_name="stable_diffusion", state=state)
        stamp = time.time() - silent_for
        proc.last_received_timestamp = stamp
        proc.last_heartbeat_timestamp = stamp
        proc.last_process_state_started_at = stamp
        return proc

    def _plm_with_stuck_slots(
        self,
        state: HordeProcessState,
        *,
        last_pop_no_jobs_available: bool,
        attempt_age_seconds: float,
        silent_for: float = 600.0,
    ) -> ProcessLifecycleManager:
        """Build a lifecycle manager whose two inference slots are both stuck in ``state``."""
        process_map = ProcessMap(
            {
                0: self._silent_slot(0, state, silent_for=silent_for),
                1: self._silent_slot(1, state, silent_for=silent_for),
            },
        )
        plm = _make_plm(process_map=process_map)
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        plm._state.last_pop_no_jobs_available = last_pop_no_jobs_available
        plm._state.conclude_image_pop(time.time() - attempt_age_seconds, empty=last_pop_no_jobs_available)
        return plm

    def test_slots_wedged_in_startup_are_reaped_despite_stale_no_jobs_evidence(self) -> None:
        """The closed deadlock: every slot wedged starting, no pop attempts, so no-jobs evidence is stale."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.PROCESS_STARTING,
            last_pop_no_jobs_available=True,
            attempt_age_seconds=self._STALE_ATTEMPT_AGE_SECONDS,
        )

        plm.replace_hung_processes()

        assert plm._replace_inference_process.call_count == 2

    def test_slots_wedged_preloading_are_reaped_despite_stale_no_jobs_evidence(self) -> None:
        """Same wedge one state later: a stalled preload is not something the no-jobs flag speaks to."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.PRELOADING_MODEL,
            last_pop_no_jobs_available=True,
            attempt_age_seconds=self._STALE_ATTEMPT_AGE_SECONDS,
        )

        plm.replace_hung_processes()

        assert plm._replace_inference_process.call_count == 2

    def test_startup_wedge_is_reaped_even_while_the_no_jobs_evidence_is_fresh(self) -> None:
        """A live no-jobs verdict excuses idleness, never a slot that cannot finish starting."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.PROCESS_STARTING,
            last_pop_no_jobs_available=True,
            attempt_age_seconds=1.0,
        )

        plm.replace_hung_processes()

        assert plm._replace_inference_process.call_count == 2

    def test_idle_slots_are_spared_while_the_no_jobs_evidence_is_fresh(self) -> None:
        """The flag's legitimate purpose: a no-work lull must not churn healthy, idle processes."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.WAITING_FOR_JOB,
            last_pop_no_jobs_available=True,
            attempt_age_seconds=1.0,
        )

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_not_called()

    def test_idle_slots_are_reaped_once_the_no_jobs_evidence_stales(self) -> None:
        """Without a recent attempt the flag no longer excuses anything, idleness included."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.WAITING_FOR_JOB,
            last_pop_no_jobs_available=True,
            attempt_age_seconds=self._STALE_ATTEMPT_AGE_SECONDS,
        )

        plm.replace_hung_processes()

        assert plm._replace_inference_process.call_count == 2

    def test_idle_slots_are_reaped_when_the_flag_is_unset(self) -> None:
        """Unchanged behaviour for a worker the horde is feeding: silent idle slots are still reaped."""
        plm = self._plm_with_stuck_slots(
            HordeProcessState.WAITING_FOR_JOB,
            last_pop_no_jobs_available=False,
            attempt_age_seconds=1.0,
        )

        plm.replace_hung_processes()

        assert plm._replace_inference_process.call_count == 2


def test_scale_down_spares_the_slot_the_caller_named() -> None:
    """A slot named as the caller's own is excluded from victim selection, so a sibling is taken instead.

    ``protected_model`` spares lanes already carrying the model. A whole-card head that is staged nowhere
    carries it on no lane, so the empty idle slot chosen to load it into is otherwise a legal victim of the
    teardown its own residency ordered, and the load is then addressed to a slot the pool no longer has.
    """
    target = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
    sibling = make_mock_process_info(1, model_name="other", state=HordeProcessState.WAITING_FOR_JOB)
    plm = _make_plm(process_map=ProcessMap({0: target, 1: sibling}))

    plm.scale_inference_processes(1, protected_model="flux_model", spared_process_id=0)

    assert list(plm._process_map.keys()) == [0]


def test_scale_down_spares_a_slot_that_owns_a_dispatched_job() -> None:
    """A slot holding execution ownership is serving, so the teardown takes an unowned slot instead.

    A disaggregated sampler is pinned and granted ownership before the sample stage is sent, so it sits in
    ``WAITING_FOR_JOB`` through the text-encode lane while its job is in flight. Selecting victims on the
    child's reported state alone kills the pinned sampler of a running job.
    """
    owner = make_mock_process_info(0, model_name="juggernaut", state=HordeProcessState.WAITING_FOR_JOB)
    owner.record_inference_ownership(make_job_pop_response(model="juggernaut"), attempt_ordinal=0)
    idle = make_mock_process_info(1, model_name="other", state=HordeProcessState.WAITING_FOR_JOB)
    plm = _make_plm(process_map=ProcessMap({0: owner, 1: idle}))

    plm.scale_inference_processes(1, protected_model="flux_model")

    assert list(plm._process_map.keys()) == [0]


def test_pressure_scale_down_spares_a_slot_that_owns_a_dispatched_job() -> None:
    """The RAM-pressure victim search honours execution ownership too, even when the owner is the best fit."""
    owner = make_mock_process_info(0, model_name="juggernaut", state=HordeProcessState.WAITING_FOR_JOB)
    owner.record_inference_ownership(make_job_pop_response(model="juggernaut"), attempt_ordinal=0)
    owner.ram_usage_bytes = 4 * 1024 * 1024 * 1024
    idle = make_mock_process_info(1, model_name="other", state=HordeProcessState.WAITING_FOR_JOB)
    idle.ram_usage_bytes = 8 * 1024 * 1024 * 1024
    plm = _make_plm(process_map=ProcessMap({0: owner, 1: idle}))

    victim = plm._select_inference_process_to_scale_down(
        disallowed_processes=[],
        pressure_shortfall_mb=1024.0,
    )

    assert victim is not None
    assert victim.process_id == 1


def test_scale_down_without_a_named_slot_is_unchanged() -> None:
    """With nothing named, victim selection keeps its prior behaviour and takes the first eligible slot."""
    first = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
    second = make_mock_process_info(1, model_name="other", state=HordeProcessState.WAITING_FOR_JOB)
    plm = _make_plm(process_map=ProcessMap({0: first, 1: second}))

    plm.scale_inference_processes(1, protected_model="flux_model")

    assert list(plm._process_map.keys()) == [1]


class TestSafetyReadinessLatency:
    """What one safety placement flip costs the worker, measured rather than assumed.

    Placement policy prices its dwells from this: an eviction that leaves the worker without an on-GPU safety
    process for the length of a rebuild has to be justified by pressure that lasted about that long, and the
    only honest source for "about that long" is what this host's rebuilds actually take.
    """

    def test_an_untimed_host_prices_a_flip_at_the_floor(self) -> None:
        """Before any rebuild has been timed the flip is priced at the cold-start floor, never at zero."""
        plm = _make_plm()
        assert plm.safety_readiness_latency_seconds() == SAFETY_READINESS_LATENCY_FLOOR_SECONDS

    def test_a_slow_host_prices_its_own_rebuilds(self) -> None:
        """A measured rebuild above the floor is what the flip costs from then on."""
        plm = _make_plm()
        plm._record_safety_readiness_latency(120.0)
        assert plm.safety_readiness_latency_seconds() == pytest.approx(120.0)

    def test_a_fast_host_still_pays_the_floor(self) -> None:
        """A rebuild faster than the floor does not make a flip cheap enough to spend on a transient."""
        plm = _make_plm()
        plm._record_safety_readiness_latency(1.0)
        assert plm.safety_readiness_latency_seconds() == SAFETY_READINESS_LATENCY_FLOOR_SECONDS

    def test_one_pathological_rebuild_cannot_price_an_unbounded_dwell(self) -> None:
        """The ceiling keeps a stuck start from leaving placement unable to respond to the card at all."""
        plm = _make_plm()
        plm._record_safety_readiness_latency(SAFETY_READINESS_LATENCY_CEILING_SECONDS * 10.0)
        assert plm.safety_readiness_latency_seconds() == SAFETY_READINESS_LATENCY_CEILING_SECONDS

    def test_the_average_tracks_successive_rebuilds(self) -> None:
        """Later rebuilds move the figure, so a host that warms its caches is not priced at its cold start."""
        plm = _make_plm()
        plm._record_safety_readiness_latency(200.0)
        first = plm.safety_readiness_latency_seconds()
        plm._record_safety_readiness_latency(60.0)
        assert plm.safety_readiness_latency_seconds() < first

    def test_readiness_times_the_start_that_preceded_it(self) -> None:
        """The interval measured is spawn to the first readiness after it, and it is consumed once."""
        plm = _make_plm()
        plm._process_map[0] = make_mock_process_info(
            0,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.SAFETY,
        )
        plm._safety_start_initiated_at = time.time() - 75.0

        plm._observe_safety_pool_readiness()
        assert plm.safety_readiness_latency_seconds() == pytest.approx(75.0, abs=2.0)

        # A second observation with no start in between measures nothing new.
        plm._observe_safety_pool_readiness()
        assert plm.safety_readiness_latency_seconds() == pytest.approx(75.0, abs=2.0)


class TestEnvironmentFatalCrashSurfacing:
    """A child crash whose cause is a host-environment failure is named to the operator, once.

    The breakers and the recovery ladder bound the respawns and end in the abandon-ship exit, but their
    logs narrate the mechanism (replacements, quarantines, soft resets); the actual cause sits in a
    per-slot startup log. Matching a known environment-fatal fragment surfaces the cause and its remedy
    as a single CRITICAL line instead.
    """

    def _critical_lines(self) -> tuple[list[str], int]:
        from loguru import logger

        captured: list[str] = []
        handler_id = logger.add(lambda message: captured.append(str(message)), level="CRITICAL")
        return captured, handler_id

    def test_driver_loss_is_named_once_with_its_remedy(self) -> None:
        """A missing-driver crash logs the cause and remedy once, however many respawns repeat it."""
        from loguru import logger

        plm = _make_plm()
        captured, handler_id = self._critical_lines()
        try:
            signature = (
                "RuntimeError: Found no NVIDIA driver on your system. Please check that you have an "
                "NVIDIA GPU and installed a driver"
            )
            plm._surface_environment_fatal_crash(signature)
            plm._surface_environment_fatal_crash(signature)
        finally:
            logger.remove(handler_id)

        remedy_lines = [line for line in captured if "host-environment failure" in line]
        assert len(remedy_lines) == 1
        assert "reboot the host or reinstall the driver" in remedy_lines[0]

    def test_an_ordinary_crash_signature_is_not_escalated(self) -> None:
        """A crash that is not a known host-environment failure gets no operator-facing escalation."""
        from loguru import logger

        plm = _make_plm()
        captured, handler_id = self._critical_lines()
        try:
            plm._surface_environment_fatal_crash("ModuleNotFoundError: No module named 'made_up_dependency'")
        finally:
            logger.remove(handler_id)

        assert [line for line in captured if "host-environment failure" in line] == []


class TestStructuralInferenceStartShortfall:
    """A deferred inference start its card can never make room for takes its bounded outcome at once."""

    @staticmethod
    def _lifecycle_with_standing_floor(*, room_mb: float) -> tuple[ProcessLifecycleManager, float]:
        """Return a two-card lifecycle whose stalled card has a standing floor leaving ``room_mb``, and the floor."""
        lifecycle = _two_card_lifecycle(_Cards())
        lifecycle._card_runtimes[_STALLED_CARD].config.vram_admission_noise_mb = None
        floor_mb = _RETIREMENT_CARD_TOTAL_MB - admission_margin_mb(_RETIREMENT_CARD_TOTAL_MB) - room_mb
        lifecycle.set_standing_floor_provider(
            lambda device_index: floor_mb if device_index == _STALLED_CARD else None,
        )
        return lifecycle, floor_mb

    def test_a_structural_shortfall_retires_the_slot_on_the_next_drain(self) -> None:
        """No wait for the no-progress window: the first drain retires the slot and says why, with both numbers."""
        from loguru import logger

        lifecycle, _floor_mb = self._lifecycle_with_standing_floor(room_mb=677.0)
        _bring_up_the_pool(lifecycle)
        required_mb = lifecycle._gpu_start_required_free_mb(_STALLED_CARD)
        assert required_mb > 677.0
        warnings: list[str] = []
        sink_id = logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
        try:
            lifecycle.drain_pending_gpu_starts()
        finally:
            logger.remove(sink_id)

        assert lifecycle.has_pending_inference_starts() is False
        assert lifecycle.num_inference_slots_retired == 1
        assert lifecycle._card_runtimes[_STALLED_CARD].target_process_count == 0
        events = _retirement_events(lifecycle)
        assert len(events) == 1
        assert "structural shortfall" in events[0].reason
        assert any(
            "structural shortfall" in message
            and f"needs {required_mb:.0f}MB" in message
            and "at most 677MB" in message
            for message in warnings
        )

    def test_a_drainable_shortfall_keeps_the_slot_pending(self) -> None:
        """Room the card could still give back leaves the start waiting on headroom."""
        lifecycle, _floor_mb = self._lifecycle_with_standing_floor(room_mb=4000.0)
        _bring_up_the_pool(lifecycle)
        assert lifecycle._gpu_start_required_free_mb(_STALLED_CARD) < 4000.0

        lifecycle.drain_pending_gpu_starts()

        assert lifecycle.has_pending_inference_starts() is True
        assert lifecycle.num_inference_slots_retired == 0
        assert _retirement_events(lifecycle) == []


class TestInferenceLaneFaultStreak:
    """A process whose jobs keep failing is replaced, while a model failing everywhere stays with the model systems.

    A process can be left with a CUDA context that fails every job it runs while its sibling on the same card
    succeeds. The per-model breakers never see it, because the failures spread across whichever models the process
    is given, so the process has to be judged on its own results.
    """

    @staticmethod
    def _outcome(
        model: str | None,
        *,
        faulted: bool = True,
        cuda_context_fault: bool = False,
        resource_failure: bool = False,
        process_id: int = 2,
        launch_identifier: int = 0,
    ) -> process_lifecycle_module.InferenceLaneOutcome:
        return process_lifecycle_module.InferenceLaneOutcome(
            process_id=process_id,
            launch_identifier=launch_identifier,
            model=model,
            faulted=faulted,
            cuda_context_fault=cuda_context_fault,
            resource_failure=resource_failure,
        )

    @staticmethod
    def _lane_plm() -> tuple[ProcessLifecycleManager, HordeProcessInfo, list[str]]:
        lane = make_mock_process_info(2, model_name="Anima-Turbo-v1.1")
        plm = _make_plm(process_map=ProcessMap({2: lane}))
        plm._end_inference_process = Mock()  # type: ignore[method-assign]
        plm._start_inference_process = Mock()  # type: ignore[method-assign]
        reasons: list[str] = []
        plm.set_process_recovery_observer(lambda _info, reason: reasons.append(reason))
        return plm, lane, reasons

    def test_a_cuda_context_fault_replaces_the_process_on_its_first_occurrence(self) -> None:
        """One CUDA runtime error flags the process, and the replacement feeds the crash-loop history."""
        plm, _lane, reasons = self._lane_plm()

        plm.record_inference_lane_outcome(self._outcome("Anima-Turbo-v1.1", cuda_context_fault=True))
        assert plm._replace_faulting_inference_lanes() is True

        assert reasons == ["inference process replaced (CUDA context fault)"]
        assert len(plm._slot_recovery_history.get(2, [])) == 1

    def test_consecutive_faults_across_models_replace_the_process(self) -> None:
        """Faults across two models reach the threshold and replace the process, labelled with the streak."""
        plm, _lane, reasons = self._lane_plm()
        threshold = process_lifecycle_module.INFERENCE_LANE_FAULT_STREAK_THRESHOLD

        for index in range(threshold - 1):
            plm.record_inference_lane_outcome(self._outcome(f"model_{index % 2}", resource_failure=True))
            assert plm._replace_faulting_inference_lanes() is False
        plm.record_inference_lane_outcome(self._outcome("model_0", resource_failure=True))

        assert plm._replace_faulting_inference_lanes() is True
        assert reasons == [
            f"inference process replaced (fault streak: {threshold} consecutive faults across 2 models)"
        ]

    def test_one_model_failing_repeatedly_is_left_to_the_model_systems(self) -> None:
        """A streak on a single model never replaces the process, however long it runs."""
        plm, _lane, _reasons = self._lane_plm()

        for _ in range(process_lifecycle_module.INFERENCE_LANE_FAULT_STREAK_THRESHOLD * 2):
            plm.record_inference_lane_outcome(self._outcome("Krea2-Turbo_fp8"))

        assert plm._replace_faulting_inference_lanes() is False

    def test_a_success_clears_the_streak(self) -> None:
        """A completed job between faults resets the count, so scattered faults never add up."""
        plm, _lane, _reasons = self._lane_plm()
        threshold = process_lifecycle_module.INFERENCE_LANE_FAULT_STREAK_THRESHOLD

        for index in range(threshold - 1):
            plm.record_inference_lane_outcome(self._outcome(f"model_{index}"))
        plm.record_inference_lane_outcome(self._outcome("model_ok", faulted=False))
        plm.record_inference_lane_outcome(self._outcome("model_9"))

        assert plm._replace_faulting_inference_lanes() is False

    def test_a_replacement_launch_starts_a_fresh_streak(self) -> None:
        """Faults recorded against an earlier launch of the slot do not count toward its replacement."""
        plm, _lane, _reasons = self._lane_plm()
        threshold = process_lifecycle_module.INFERENCE_LANE_FAULT_STREAK_THRESHOLD

        for index in range(threshold - 1):
            plm.record_inference_lane_outcome(self._outcome(f"model_{index}", launch_identifier=0))
        plm.record_inference_lane_outcome(self._outcome("model_9", launch_identifier=1))

        assert plm._inference_lanes_due_replacement == {}

    def test_a_flag_for_a_launch_that_is_gone_replaces_nothing(self) -> None:
        """A slot already replaced for another reason is not replaced a second time on a stale flag."""
        plm, lane, reasons = self._lane_plm()
        plm.record_inference_lane_outcome(self._outcome("Anima-Turbo-v1.1", cuda_context_fault=True))
        lane.process_launch_identifier = 1

        assert plm._replace_faulting_inference_lanes() is False
        assert reasons == []

    def test_repeated_context_faults_quarantine_the_slot(self) -> None:
        """Context-fault replacements count toward the crash-loop breaker like any other slot failure."""
        plm, _lane, reasons = self._lane_plm()

        for launch in range(process_lifecycle_module.CRASH_LOOP_MAX_REPLACEMENTS + 1):
            lane = make_mock_process_info(2, model_name="Anima-Turbo-v1.1")
            lane.process_launch_identifier = launch
            plm._process_map[2] = lane
            plm.record_inference_lane_outcome(
                self._outcome("Anima-Turbo-v1.1", cuda_context_fault=True, launch_identifier=launch),
            )
            plm._replace_faulting_inference_lanes()

        assert 2 in plm._quarantined_inference_slots
        assert reasons[-1].startswith("inference slot quarantined (crash loop:")

    def test_the_hung_process_sweep_replaces_a_flagged_process(self) -> None:
        """The control loop's per-tick sweep is where a flagged process is replaced."""
        plm, lane, _reasons = self._lane_plm()
        plm._replace_inference_process = Mock()  # type: ignore[method-assign]
        plm.record_inference_lane_outcome(self._outcome("Anima-Turbo-v1.1", cuda_context_fault=True))

        plm.replace_hung_processes()

        plm._replace_inference_process.assert_called_once_with(lane, lane_fault_reason="CUDA context fault")


class TestGpuStartReadsOutstandingReservations:
    """A GPU start is priced on the free reading net of outstanding reservations, and books its own context.

    A start judged on the raw free reading takes room another admission has already been granted and has not
    yet allocated, and an admission judged after the start cannot see the context the child is about to form.
    Each admitted start therefore holds one context in the shared reservation ledger until its child reports or
    its own reported reservation has grown by that much.
    """

    _CARD_TOTAL_MB = 24_564.0
    _CONTEXT_MB = 243.0

    def _post_process_plm(self, *, free_mb: float, outstanding_mb: float) -> ProcessLifecycleManager:
        fake_ctx = Mock()
        fake_ctx.get_start_method.return_value = "spawn"
        fake_ctx.Pipe.return_value = (Mock(), Mock())
        fake_ctx.Process.return_value.pid = 12345
        fake_ctx.Process.return_value.exitcode = None
        plm = _make_plm(
            ctx=fake_ctx,
            device_free_mb_provider=lambda _device_index: free_mb,
            device_total_vram_mb_provider=lambda _device_index: self._CARD_TOTAL_MB,
            gpu_start_context_mb_provider=lambda: self._CONTEXT_MB,
        )
        plm._runtime_config.bridge_data.post_processing_lane_available = True
        plm._runtime_config.bridge_data.dry_run_skip_post_processing = False
        plm.set_outstanding_reservations_mb_provider(lambda _device_index: outstanding_mb)
        return plm

    def test_a_post_process_start_defers_on_room_a_reservation_holds(self) -> None:
        """Free VRAM well above the requirement is not room when an outstanding reservation claims it."""
        probe = self._post_process_plm(free_mb=0.0, outstanding_mb=0.0)
        required_mb = probe._gpu_start_required_free_mb(0)
        plm = self._post_process_plm(free_mb=required_mb + 2000.0, outstanding_mb=2500.0)

        assert plm.start_post_process_processes() is False

        assert plm._process_map.num_post_process_processes() == 0
        (pending,) = plm._pending_gpu_starts.values()
        assert pending.process_type is HordeProcessType.POST_PROCESS
        assert "2500MB reserved" in pending.reason

    def test_a_post_process_start_goes_with_no_reservation(self) -> None:
        """The same reading with nothing reserved starts the lane."""
        probe = self._post_process_plm(free_mb=0.0, outstanding_mb=0.0)
        required_mb = probe._gpu_start_required_free_mb(0)
        plm = self._post_process_plm(free_mb=required_mb + 2000.0, outstanding_mb=0.0)

        assert plm.start_post_process_processes() is True

        assert plm._process_map.num_post_process_processes() == 1
        assert plm._pending_gpu_starts == {}

    @staticmethod
    def _manager_with_post_process_lane(free_mb: float) -> tuple[HordeWorkerProcessManager, HordeProcessInfo]:
        """Return a manager whose post-processing lane was just admitted, and the starting lane."""
        manager = make_testable_process_manager(device_free_mb=free_mb)
        fake_ctx = manager._process_lifecycle._ctx
        fake_ctx.Pipe.return_value = (Mock(), Mock())  # type: ignore[attr-defined]
        fake_ctx.Process.return_value.pid = 12345  # type: ignore[attr-defined]
        fake_ctx.Process.return_value.exitcode = None  # type: ignore[attr-defined]
        bridge_data = manager._process_lifecycle._runtime_config.bridge_data
        bridge_data.post_processing_lane_available = True
        bridge_data.dry_run_skip_post_processing = False
        assert manager._process_lifecycle.start_post_process_processes() is True
        (lane,) = [
            process_info
            for process_info in manager._process_map.values()
            if process_info.process_type is HordeProcessType.POST_PROCESS
        ]
        assert lane.last_process_state is HordeProcessState.PROCESS_STARTING
        return manager, lane

    @staticmethod
    def _planned_overlay_mb(manager: HordeWorkerProcessManager) -> float:
        """Return the outstanding reservations the arbiter prices card 0's admissions against this cycle."""
        return manager._inference_scheduler.build_vram_arbiter_device_state(
            None,
            device_reading=manager.latest_device_reading(0),
        ).planned_unmaterialized_mb

    def test_an_admitted_start_is_outstanding_until_its_reservation_grows_by_a_context(self) -> None:
        """The arbiter and the start gate both see the lane's context until the child's own report covers it."""
        manager, lane = self._manager_with_post_process_lane(free_mb=20_000.0)
        context_mb = manager._process_lifecycle._gpu_start_context_mb()
        assert context_mb > 0.0

        assert self._planned_overlay_mb(manager) == pytest.approx(context_mb)
        assert manager._process_lifecycle._outstanding_reservations_mb(0) == pytest.approx(context_mb)

        lane.process_reserved_mb = int(context_mb / 2)
        assert self._planned_overlay_mb(manager) == pytest.approx(context_mb - int(context_mb / 2))

        lane.process_reserved_mb = int(context_mb) + 1
        assert self._planned_overlay_mb(manager) == pytest.approx(0.0)
        assert manager._process_lifecycle._outstanding_reservations_mb(0) == pytest.approx(0.0)

    def test_an_admitted_start_stops_being_outstanding_once_the_child_reports(self) -> None:
        """A child past starting drops its booking by omission, with no reservation reported at all."""
        manager, lane = self._manager_with_post_process_lane(free_mb=20_000.0)
        context_mb = manager._process_lifecycle._gpu_start_context_mb()
        assert self._planned_overlay_mb(manager) == pytest.approx(context_mb)

        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB

        assert manager._process_lifecycle._outstanding_reservations_mb(0) == pytest.approx(0.0)
        assert self._planned_overlay_mb(manager) == pytest.approx(0.0)

    def test_an_inference_start_waits_on_a_starting_post_process_lane(self) -> None:
        """Room for one context goes to the lane admitted first; the inference start waits until the lane reports."""
        probe = make_testable_process_manager(device_free_mb=20_000.0)
        context_mb = probe._process_lifecycle._gpu_start_context_mb()
        required_mb = probe._process_lifecycle._gpu_start_required_free_mb(0)
        manager, lane = self._manager_with_post_process_lane(free_mb=required_mb + 0.5 * context_mb)
        lifecycle = manager._process_lifecycle
        inference_pid = lifecycle._allocate_inference_pid()

        assert lifecycle._request_inference_process_start(inference_pid, device_index=0, reason="pool") is False, (
            "the inference start was priced on the raw free reading and took the starting lane's context"
        )
        assert inference_pid not in manager._process_map

        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        assert lifecycle.drain_pending_gpu_starts() == 1
        assert manager._process_map[inference_pid].process_type is HordeProcessType.INFERENCE
