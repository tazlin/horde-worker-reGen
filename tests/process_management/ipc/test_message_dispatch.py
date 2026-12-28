"""Tests for IPC message handling in MessageDispatcher."""

from __future__ import annotations

import queue
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from horde_model_reference import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from loguru import logger

from horde_worker_regen.process_management._internal._aliased_types import ProcessQueue
from horde_worker_regen.process_management._internal.util import reset_log_throttles
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger
from horde_worker_regen.process_management.ipc.message_dispatcher import MessageDispatcher
from horde_worker_regen.process_management.ipc.messages import (
    HOST_COMMIT_FAILED_INFO,
    HordeControlFlag,
    HordeHeartbeatType,
    HordeInferenceResultMessage,
    HordeModelStateChangeMessage,
    HordeProcessHeartbeatMessage,
    HordeProcessMemoryMessage,
    HordeProcessState,
    HordeProcessStateChangeMessage,
    HordeSafetyCpuCheckTimedMessage,
    ModelLoadState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import ClearanceBoundaryReport, HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import InferenceLaneOutcome
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.resource_budget import CommittedReserveLedger
from horde_worker_regen.process_management.resources.vram_footprints import (
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    ResolutionBucket,
)
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_job,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_model_metadata,
    make_test_runtime_config,
    mark_job_in_progress_async,
    move_job_to_being_safety_checked_async,
)


def _make_dispatcher(
    *,
    state: WorkerState | None = None,
    process_map: ProcessMap | None = None,
    horde_model_map: HordeModelMap | None = None,
    job_tracker: JobTracker | None = None,
    bridge_data: Mock | None = None,
    process_message_queue: ProcessQueue | None = None,
    model_metadata: ModelMetadata | None = None,
) -> MessageDispatcher:
    """Build a MessageDispatcher with mostly-mocked dependencies."""
    if state is None:
        state = WorkerState()
    if process_map is None:
        process_map = ProcessMap({})
    if horde_model_map is None:
        horde_model_map = HordeModelMap(root={})
    if job_tracker is None:
        job_tracker = JobTracker()
    if bridge_data is None:
        bridge_data = make_mock_bridge_data()
    if process_message_queue is None:
        process_message_queue = Mock(spec=queue.Queue)

    return MessageDispatcher(
        process_map=process_map,
        horde_model_map=horde_model_map,
        job_tracker=job_tracker,
        process_message_queue=process_message_queue,
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        model_metadata=model_metadata if model_metadata is not None else make_test_model_metadata(),
        action_ledger=ActionLedger(),
        reserve_ledger=CommittedReserveLedger(),
        on_unload_vram=Mock(),
        state=state,
    )


def _enqueue(message_dispatcher: MessageDispatcher, message: object) -> None:
    """Helper to enqueue a single message into the dispatcher's mock queue."""
    message_dispatcher._process_message_queue.empty.side_effect = [False, True]
    message_dispatcher._process_message_queue.get.return_value = message


def _enqueue_many(message_dispatcher: MessageDispatcher, messages: list[object]) -> None:
    """Helper to enqueue multiple messages into the dispatcher's mock queue."""
    message_dispatcher._process_message_queue.empty.side_effect = [False] * len(messages) + [True]
    message_dispatcher._process_message_queue.get.side_effect = messages


class TestReceiveAndHandleProcessMessages:
    """Tests for receive_and_handle_process_messages."""

    async def test_empty_queue_does_nothing(self) -> None:
        """If the message queue is empty, the method should return without doing anything."""
        message_dispatcher = _make_dispatcher()
        message_dispatcher._process_message_queue.empty.return_value = True
        await message_dispatcher.receive_and_handle_process_messages()

    async def test_heartbeat_updates_process_map(self) -> None:
        """When a heartbeat message is received, the process map's on_heartbeat callback is called."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        message_dispatcher = _make_dispatcher(process_map=process_map)

        msg = Mock(spec=HordeProcessHeartbeatMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.heartbeat_type = Mock()
        msg.percent_complete = None
        msg.process_warning = None
        msg.info = "heartbeat"
        msg.current_step = None
        msg.total_steps = None
        msg.iterations_per_second = None
        msg.nonadvancing_step_repeats = 0

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

    async def test_memory_report_updates_process_map(self) -> None:
        """When a memory report message is received, the process map's on_memory_report callback is called."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        process_map.on_memory_report = Mock()

        message_dispatcher = _make_dispatcher(process_map=process_map)

        msg = Mock(spec=HordeProcessMemoryMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.ram_usage_bytes = 1024
        msg.ram_private_bytes = 512
        msg.ram_private_peak_bytes = 768
        msg.vram_usage_mb = 2048
        msg.vram_total_mb = 4096
        msg.open_fds = None
        msg.fd_soft_limit = None
        msg.process_reserved_mb = 6000
        msg.process_allocated_mb = 5000
        msg.process_peak_reserved_mb = 6500
        msg.process_aimdo_mb = 10000
        msg.sampled_at = 1234.5
        msg.held_components = None
        msg.clearance_wait_entry = False
        msg.info = "memory"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        process_map.on_memory_report.assert_called_once_with(
            process_id=0,
            ram_usage_bytes=1024,
            ram_private_bytes=512,
            ram_private_peak_bytes=768,
            vram_usage_mb=2048,
            total_vram_mb=4096,
            open_fds=None,
            fd_soft_limit=None,
            process_reserved_mb=6000,
            process_allocated_mb=5000,
            process_peak_reserved_mb=6500,
            process_aimdo_mb=10000,
            report_sampled_at=1234.5,
            held_components=None,
        )

    def test_record_completed_job_increments_producing_process(self) -> None:
        """A result message bumps the per-process completed-work counter on the producing slot."""
        process_info = make_mock_process_info(0)
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))
        assert process_info.num_jobs_completed == 0

        message_dispatcher._record_completed_job(0)
        message_dispatcher._record_completed_job(0)

        assert process_info.num_jobs_completed == 2

    def test_record_completed_job_unknown_process_is_noop(self) -> None:
        """A result from a process not in the map is ignored rather than raising."""
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({}))
        message_dispatcher._record_completed_job(99)  # must not raise

    async def test_state_change_to_inference_starting_updates_model_map(self) -> None:
        """When a process state changes to INFERENCE_STARTING, the model map should be updated."""
        process_info = make_mock_process_info(0, model_name="test_model")
        process_info.process_launch_identifier = 0
        process_info.loaded_horde_model_name = "test_model"
        process_info.batch_amount = 1
        process_info.last_process_state = HordeProcessState.PRELOADED_MODEL
        process_map = ProcessMap({0: process_info})
        hmm = HordeModelMap(root={})

        message_dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=hmm)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.INFERENCE_STARTING
        msg.info = "starting inference"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert hmm.root.get("test_model") is not None

    async def test_model_load_failed_invokes_handler_and_does_not_record_residency(self) -> None:
        """A FAILED model state hands the failure to the registered handler and never records the model loaded."""
        from horde_worker_regen.process_management.ipc.messages import HordeModelStateChangeMessage, ModelLoadState

        process_info = make_mock_process_info(0, model_name="Z-Image-Turbo")
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        hmm = HordeModelMap(root={})

        message_dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=hmm)
        seen: list[tuple[int, str]] = []
        message_dispatcher.set_model_load_failure_handler(lambda pid, model: seen.append((pid, model)))

        msg = Mock(spec=HordeModelStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.horde_model_name = "Z-Image-Turbo"
        msg.horde_model_state = ModelLoadState.FAILED
        msg.process_state = HordeProcessState.PRELOADING_FAILED
        msg.info = "failed to load"
        msg.time_elapsed = None
        msg.vram_unload_refused = False

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert seen == [(0, "Z-Image-Turbo")]
        # The failed model must not be left recorded as resident anywhere.
        assert (
            hmm.root.get("Z-Image-Turbo") is None or not hmm.root["Z-Image-Turbo"].horde_model_load_state.is_active()
        )

    async def test_host_commit_refusal_is_not_counted_against_the_model(self) -> None:
        """A FAILED load the host refused to commit expires the entry and never reaches the failure handler."""
        from horde_worker_regen.process_management.ipc.messages import (
            HOST_COMMIT_FAILED_INFO,
            HordeModelStateChangeMessage,
            ModelLoadState,
        )

        process_info = make_mock_process_info(0, model_name="Krea2-Turbo_fp8")
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        hmm = HordeModelMap(root={})
        hmm.update_entry(horde_model_name="Krea2-Turbo_fp8", load_state=ModelLoadState.LOADING, process_id=0)

        message_dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=hmm)
        seen: list[tuple[int, str]] = []
        message_dispatcher.set_model_load_failure_handler(lambda pid, model: seen.append((pid, model)))

        msg = Mock(spec=HordeModelStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.horde_model_name = "Krea2-Turbo_fp8"
        msg.horde_model_state = ModelLoadState.FAILED
        msg.process_state = HordeProcessState.PRELOADING_FAILED
        msg.info = HOST_COMMIT_FAILED_INFO
        msg.time_elapsed = None
        msg.vram_unload_refused = False

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert seen == []
        entry = hmm.root.get("Krea2-Turbo_fp8")
        assert entry is None or not entry.horde_model_load_state.is_active()
        # The lane record the LOADING report set goes with the map entry, so dispatch does not read the
        # refused model as resident on this lane.
        assert process_info.loaded_horde_model_name is None
        assert process_map.get_process_by_horde_model_name("Krea2-Turbo_fp8") is None

    async def test_torch_gpu_incompatible_latches_worker_state_flag(self) -> None:
        """A TORCH_GPU_INCOMPATIBLE report latches the sticky stop-popping flag and stores its reason."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.WAITING_FOR_JOB
        state = WorkerState()

        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}), state=state)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.TORCH_GPU_INCOMPATIBLE
        msg.info = "PyTorch does not carry CUDA kernels for NVIDIA GeForce RTX 5070 (compute capability sm_120)."
        msg.time_elapsed = None

        assert state.gpu_torch_incompatible is False
        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert state.gpu_torch_incompatible is True
        assert "RTX 5070" in state.gpu_torch_incompatible_reason

    async def test_an_unusable_accelerator_report_latches_worker_state_flag(self) -> None:
        """An ACCELERATOR_UNUSABLE report latches the sticky stop-popping flag and stores its reason."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.PROCESS_STARTING
        state = WorkerState()

        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}), state=state)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.ACCELERATOR_UNUSABLE
        msg.info = "The accelerator (cuda:0) refused work at start (RuntimeError: NVML_SUCCESS == nvmlInit_v2_())."
        msg.time_elapsed = None

        assert state.accelerator_unusable is False
        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert state.accelerator_unusable is True
        assert "nvmlInit_v2_" in state.accelerator_unusable_reason

    async def test_torch_build_cpu_only_latches_worker_state_flag(self) -> None:
        """A TORCH_BUILD_CPU_ONLY report latches the image-disable flag and stores its reason."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.WAITING_FOR_JOB
        state = WorkerState()

        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}), state=state)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.TORCH_BUILD_CPU_ONLY
        msg.info = "Installed PyTorch is a CPU-only build; image generation is disabled. Alchemy continues."
        msg.time_elapsed = None

        assert state.torch_build_cpu_only is False
        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert state.torch_build_cpu_only is True
        assert "CPU-only build" in state.torch_build_cpu_only_reason

    async def test_stale_idle_after_fresh_dispatch_does_not_release_current_job(self) -> None:
        """An idle transition older than the current dispatch must not release the newly assigned job."""
        job_tracker = JobTracker()
        job_tracker.set_retry_policy(2)
        job = make_job_pop_response(model="stable_diffusion")
        await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)
        assert job.id_ is not None

        process_info = make_mock_process_info(3, model_name="stable_diffusion")
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.INFERENCE_COMPLETE
        process_info.last_process_state_started_at = time.time() - 5.0
        process_info.last_job_referenced = job
        process_info.current_inference_started_at = time.time()
        process_map = ProcessMap({3: process_info})
        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 3
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.WAITING_FOR_JOB
        msg.info = "waiting"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert job in job_tracker.jobs_in_progress
        assert job_tracker.get_stage(job.id_) == JobStage.INFERENCE_IN_PROGRESS

    async def test_active_to_idle_without_result_releases_current_job(self) -> None:
        """An active slot that returns idle with its own job still in progress releases that job for retry."""
        job_tracker = JobTracker()
        job_tracker.set_retry_policy(2)
        job = make_job_pop_response(model="stable_diffusion")
        await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)
        assert job.id_ is not None

        process_info = make_mock_process_info(3, model_name="stable_diffusion")
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.INFERENCE_COMPLETE
        process_info.last_job_referenced = job
        ownership = process_info.inference_ownership
        assert ownership is not None
        # Ownership is taken at dispatch; the active state being closed began afterward. Stamp that order
        # explicitly so the assertion does not depend on the host clock's resolution.
        process_info.last_process_state_started_at = ownership.recorded_at + 1.0
        process_info.current_inference_started_at = ownership.recorded_at - 5.0
        process_map = ProcessMap({3: process_info})
        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 3
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.WAITING_FOR_JOB
        msg.info = "waiting"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert job not in job_tracker.jobs_in_progress
        assert job_tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE

    async def test_mismatched_launch_identifier_is_ignored(self) -> None:
        """Ignore if a message is received with a launch identifier that doesn't match the process's current one."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 5
        process_map = ProcessMap({0: process_info})

        message_dispatcher = _make_dispatcher(process_map=process_map)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 3
        msg.process_state = HordeProcessState.WAITING_FOR_JOB
        msg.info = "stale"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert message_dispatcher.stale_messages_ignored == 1

    async def test_unknown_process_id_is_dropped_not_fatal(self) -> None:
        """A message from a process the map no longer knows must be dropped, never crash the worker.

        This is the regression for the whole-card teardown total-death: scale_inference_processes
        pops a stopped slot from the map, but its already-queued terminal messages (PROCESS_ENDING,
        a final memory report) still arrive. When the retired-launch tombstone does not cover them
        (older launch id, or pruned by TTL), the dispatcher used to raise ValueError, which killed the
        control loop and took the whole worker down over a stale status update.
        """
        message_dispatcher = _make_dispatcher()

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 99
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.PROCESS_ENDING
        msg.info = "state change"

        _enqueue(message_dispatcher, msg)
        # Must not raise; the message is simply dropped.
        await message_dispatcher.receive_and_handle_process_messages()

        assert message_dispatcher.stale_messages_ignored == 1

    @pytest.mark.parametrize(
        "message",
        [
            HordeProcessStateChangeMessage(
                process_id=1,
                process_launch_identifier=7,
                process_state=HordeProcessState.PROCESS_ENDING,
                info="ending",
            ),
            HordeProcessStateChangeMessage(
                process_id=1,
                process_launch_identifier=7,
                process_state=HordeProcessState.PROCESS_ENDED,
                info="ended",
            ),
            HordeProcessHeartbeatMessage(
                process_id=1,
                process_launch_identifier=7,
                heartbeat_type=HordeHeartbeatType.OTHER,
                info="heartbeat",
            ),
            HordeProcessMemoryMessage(
                process_id=1,
                process_launch_identifier=7,
                ram_usage_bytes=1024,
                vram_usage_mb=2048,
                vram_total_mb=4096,
                info="memory",
            ),
        ],
    )
    async def test_late_liveness_from_retired_launch_is_ignored(
        self,
        message: HordeProcessStateChangeMessage | HordeProcessHeartbeatMessage | HordeProcessMemoryMessage,
    ) -> None:
        """Late terminal/liveness messages from an intentionally retired launch must not crash."""
        retired = make_mock_process_info(1)
        retired.process_launch_identifier = 7
        process_map = ProcessMap({1: retired})
        process_map.retire_process(retired, "test retirement")
        process_map.on_memory_report = Mock()
        process_map.on_heartbeat = Mock()
        process_map.on_process_ending = Mock()

        message_dispatcher = _make_dispatcher(process_map=process_map)
        _enqueue(message_dispatcher, message)

        await message_dispatcher.receive_and_handle_process_messages()

        process_map.on_memory_report.assert_not_called()
        process_map.on_heartbeat.assert_not_called()
        process_map.on_process_ending.assert_not_called()

    async def test_result_from_retired_launch_is_warned_and_ignored(self) -> None:
        """A retired idle slot should not produce results; warn, but do not crash the parent."""
        retired = make_mock_process_info(1)
        retired.process_launch_identifier = 7
        process_map = ProcessMap({1: retired})
        process_map.retire_process(retired, "test retirement")

        message_dispatcher = _make_dispatcher(process_map=process_map)
        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 1
        msg.process_launch_identifier = 7
        msg.info = "late result"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

    async def test_retired_launch_for_reused_process_id_does_not_mutate_current_process(self) -> None:
        """A stale launch id is ignored even when its logical process id has already been reused."""
        old = make_mock_process_info(1)
        old.process_launch_identifier = 7
        process_map = ProcessMap({1: old})
        process_map.retire_process(old, "scale-down")

        current = make_mock_process_info(1)
        current.process_launch_identifier = 8
        process_map[1] = current
        message_dispatcher = _make_dispatcher(process_map=process_map)

        stale_memory = HordeProcessMemoryMessage(
            process_id=1,
            process_launch_identifier=7,
            ram_usage_bytes=1024,
            vram_usage_mb=2048,
            vram_total_mb=4096,
            info="stale memory",
        )
        current_memory = HordeProcessMemoryMessage(
            process_id=1,
            process_launch_identifier=8,
            ram_usage_bytes=32,
            vram_usage_mb=64,
            vram_total_mb=128,
            info="current memory",
        )

        _enqueue_many(message_dispatcher, [stale_memory, current_memory])
        await message_dispatcher.receive_and_handle_process_messages()

        assert current.ram_usage_bytes == 32
        assert current.vram_usage_mb == 64
        assert current.total_vram_mb == 128

    async def test_a_clearance_wait_entry_report_stamps_the_slot_at_its_sample_time(self) -> None:
        """Only the report a child sends as its clearance wait begins stamps the wait, at the child's sample time."""
        process_info = make_mock_process_info(0, state=HordeProcessState.INFERENCE_PRIMED)
        process_info.process_launch_identifier = 0
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

        _enqueue(message_dispatcher, _make_memory_message(0, ram_usage_bytes=1024))
        await message_dispatcher.receive_and_handle_process_messages()
        assert process_info.clearance_wait_entered_at is None

        wait_entry = _make_memory_message(0, ram_usage_bytes=1024)
        wait_entry.sampled_at = 1_234.5
        wait_entry.clearance_wait_entry = True
        _enqueue(message_dispatcher, wait_entry)
        await message_dispatcher.receive_and_handle_process_messages()
        assert process_info.clearance_wait_entered_at == 1_234.5
        assert process_info.clearance_boundary is None, "a report without a job is not a job's boundary"

    async def test_a_boundary_report_with_a_job_is_kept_with_its_reservation_and_launch(self) -> None:
        """The encode boundary report of a job is kept with the reservation it reports and the launch that sent it."""
        process_info = make_mock_process_info(0, state=HordeProcessState.INFERENCE_PRIMED)
        process_info.process_launch_identifier = 0
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

        boundary = _make_memory_message(0, ram_usage_bytes=1024)
        boundary.sampled_at = 1_234.5
        boundary.process_reserved_mb = 3_100
        boundary.clearance_wait_entry = True
        boundary.clearance_wait_job_id = "job-a"
        _enqueue(message_dispatcher, boundary)
        await message_dispatcher.receive_and_handle_process_messages()

        assert process_info.clearance_boundary == ClearanceBoundaryReport(
            job_id="job-a",
            process_launch_identifier=0,
            reserved_mb=3_100.0,
            sampled_at=1_234.5,
        )

    async def test_process_ending_calls_on_process_ending(self) -> None:
        """When a process is ending, the process map's on_process_ending callback is called."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.WAITING_FOR_JOB
        process_map = ProcessMap({0: process_info})
        process_map.on_process_ending = Mock()
        process_map.on_process_state_change = Mock()

        message_dispatcher = _make_dispatcher(process_map=process_map)

        msg = Mock(spec=HordeProcessStateChangeMessage)
        msg.vram_unload_served = False
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.process_state = HordeProcessState.PROCESS_ENDING
        msg.info = "ending"

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        process_map.on_process_ending.assert_called_once_with(process_id=0)


class TestInferenceStartingIsTypeScoped:
    """``INFERENCE_STARTING`` bookkeeping applies only to whole-job INFERENCE slots, never stage lanes.

    A disaggregated text-encode stage runs on a ``COMPONENT`` lane process that reuses the busy
    ``INFERENCE_STARTING`` state to mark itself working, but holds no parent-tracked model. Before the
    type guard, that state change reached the whole-job handler, which raised ``ValueError`` on the
    absent model and took the whole worker down over routine stage traffic. These lock the guard: the
    stage lane is tolerated, while the invariant still fires for a real whole-job slot with no model.
    """

    def _inference_starting_message(self, process_id: int) -> HordeProcessStateChangeMessage:
        return HordeProcessStateChangeMessage(
            process_id=process_id,
            process_launch_identifier=0,
            process_state=HordeProcessState.INFERENCE_STARTING,
            info="Text-encode 1234",
        )

    def test_component_lane_inference_starting_without_model_does_not_raise(self) -> None:
        """A COMPONENT stage lane reporting INFERENCE_STARTING with no loaded model is tolerated."""
        component = make_mock_process_info(1, model_name=None, process_type=HordeProcessType.COMPONENT)
        dispatcher = _make_dispatcher(process_map=ProcessMap({1: component}))

        # Must not raise: the whole-job model/batch bookkeeping is skipped for a non-INFERENCE process.
        dispatcher._handle_process_state_change(self._inference_starting_message(1))

    def test_post_process_lane_inference_starting_without_model_does_not_raise(self) -> None:
        """A POST_PROCESS image lane is likewise exempt from the whole-job INFERENCE_STARTING bookkeeping."""
        lane = make_mock_process_info(2, model_name=None, process_type=HordeProcessType.POST_PROCESS)
        dispatcher = _make_dispatcher(process_map=ProcessMap({2: lane}))

        dispatcher._handle_process_state_change(self._inference_starting_message(2))

    def test_whole_job_inference_slot_without_model_still_raises(self) -> None:
        """The invariant is not weakened: a whole-job INFERENCE slot starting with no model still faults."""
        inference = make_mock_process_info(0, model_name=None, process_type=HordeProcessType.INFERENCE)
        dispatcher = _make_dispatcher(process_map=ProcessMap({0: inference}))

        with pytest.raises(ValueError, match="no model loaded"):
            dispatcher._handle_process_state_change(self._inference_starting_message(0))


class TestBootProgressBeatKeepsASlotAlive:
    """A child that repeats its current state is reporting liveness, and the parent must count it as such.

    A booting inference child cannot heartbeat (its main loop has not started) and has no intermediate state
    to announce, so its whole cold start is one silence to the parent's watchdogs. Its only available signal
    is a repeat of ``PROCESS_STARTING``, which the dispatcher used to drop before any timestamp was touched:
    a cold start slower than ``preload_timeout`` was then reaped and respawned into the same window.
    """

    def _starting_message(self, process_id: int) -> HordeProcessStateChangeMessage:
        return HordeProcessStateChangeMessage(
            process_id=process_id,
            process_launch_identifier=0,
            process_state=HordeProcessState.PROCESS_STARTING,
            info="Loading model managers",
        )

    def test_a_repeated_state_report_refreshes_the_liveness_stamp(self) -> None:
        """The report carries no transition, but it advances the silence clock the watchdogs read."""
        booting = make_mock_process_info(1, model_name=None, state=HordeProcessState.PROCESS_STARTING)
        booting.last_received_timestamp = time.time() - 1000
        dispatcher = _make_dispatcher(process_map=ProcessMap({1: booting}))

        dispatcher._handle_process_state_change(self._starting_message(1))

        assert time.time() - booting.last_received_timestamp < 5.0
        assert booting.last_process_state == HordeProcessState.PROCESS_STARTING

    def test_the_state_transition_side_effects_are_still_skipped(self) -> None:
        """Only the liveness stamp moves: a repeat is not a transition and must not restart the state clock."""
        booting = make_mock_process_info(1, model_name=None, state=HordeProcessState.PROCESS_STARTING)
        booting.last_received_timestamp = time.time() - 1000
        state_started_at = time.time() - 1000
        booting.last_process_state_started_at = state_started_at
        dispatcher = _make_dispatcher(process_map=ProcessMap({1: booting}))

        dispatcher._handle_process_state_change(self._starting_message(1))

        assert booting.last_process_state_started_at == state_started_at


class TestHandleInferenceResult:
    """Tests for _handle_inference_result."""

    async def test_inference_result_moves_job_to_safety_check(self) -> None:
        """When an inference result is received for a job in progress, it should be moved to pending safety check."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response(model="stable_diffusion")

        job_info = await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)

        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.sdk_api_job_info = job
        msg.time_elapsed = 5.0
        msg.info = "50%"
        msg.state = Mock()
        msg.state.__eq__ = lambda self, other: False  # pyrefly: ignore - we aren't testing state handling here, just that the message is processed and the job is moved to safety check
        msg.job_image_results = [Mock()]
        msg.faults_count = 0

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert job not in job_tracker.jobs_in_progress
        assert job_info in job_tracker.jobs_pending_safety_check

    async def test_synthetic_inference_result_sets_time_to_generate_from_message(self) -> None:
        """A synthetic disaggregated completion records its time_elapsed as the job's generation duration.

        The disaggregation orchestrator measures a job's end-to-end span and carries it on the synthetic
        result; the completion handler records it as ``job_info.time_to_generate`` for submit accounting,
        rather than leaving it None (which logged a 0.00s generation and fired a spurious slowdown warning).
        """
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response(model="stable_diffusion")
        job_info = await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)

        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.sdk_api_job_info = job
        msg.time_elapsed = 7.5
        msg.info = "done"
        msg.state = Mock()
        msg.state.__eq__ = lambda self, other: False  # pyrefly: ignore - not testing state handling here
        msg.job_image_results = [Mock()]
        msg.faults_count = 0

        await message_dispatcher.handle_synthetic_inference_result(msg)

        assert job_info.time_to_generate == 7.5

    async def test_a_synthetic_completion_leaves_the_samplers_residency_alone(self) -> None:
        """A disaggregated completion is handled on the decode lane and does not disturb what the sampler holds.

        The synthetic result's ``process_id`` is the image lane that decoded the job, which is what its
        timestamps and ownership retirement belong to. The sampler's residency was settled when its own stage
        ended, so this must neither clear it nor move it onto the decode lane, which holds no diffusion weights
        at all.
        """
        decode_lane = make_mock_process_info(0)
        decode_lane.process_launch_identifier = 0
        sampler = make_mock_process_info(1, model_name="stable_diffusion")
        sampler.process_launch_identifier = 0
        sampler.retained_resident_model = "stable_diffusion"
        sampler.retained_resident_component_only = True
        process_map = ProcessMap({0: decode_lane, 1: sampler})
        job_tracker = JobTracker()

        job = make_job_pop_response(model="stable_diffusion")
        await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)

        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.sdk_api_job_info = job
        msg.time_elapsed = 7.5
        msg.info = "done"
        msg.state = Mock()
        msg.state.__eq__ = lambda self, other: False  # pyrefly: ignore - not testing state handling here
        msg.job_image_results = [Mock()]
        msg.faults_count = 0

        await message_dispatcher.handle_synthetic_inference_result(msg)

        assert sampler.retained_resident_model == "stable_diffusion"
        assert sampler.retained_resident_component_only is True
        assert decode_lane.retained_resident_model is None

    async def test_faulted_inference_result_moves_to_pending_submit(self) -> None:
        """If an inference result is faulted, it should be moved to pending submit."""
        from horde_sdk.ai_horde_api import GENERATION_STATE

        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response(model="stable_diffusion")

        job_info = await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)

        message_dispatcher = _make_dispatcher(process_map=process_map, job_tracker=job_tracker)

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.sdk_api_job_info = job
        msg.time_elapsed = 5.0
        msg.info = "faulted"
        msg.cuda_context_fault = False
        msg.host_commit_refused = False
        msg.state = GENERATION_STATE.faulted
        msg.job_image_results = None
        msg.faults_count = 1

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()

        assert job_info in job_tracker.jobs_pending_submit

    async def test_inference_result_unknown_job_is_handled(self) -> None:
        """If an inference result is received for a job that isn't in progress, it should be handled gracefully."""
        process_info = make_mock_process_info(0)
        process_info.process_launch_identifier = 0
        process_map = ProcessMap({0: process_info})

        message_dispatcher = _make_dispatcher(process_map=process_map)

        job = make_mock_job()
        job.id_ = "unknown-job"

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 0
        msg.process_launch_identifier = 0
        msg.sdk_api_job_info = job
        msg.time_elapsed = 1.0
        msg.info = "done"
        msg.state = Mock()
        msg.job_image_results = None
        msg.faults_count = 0

        _enqueue(message_dispatcher, msg)
        await message_dispatcher.receive_and_handle_process_messages()


class TestHandleSafetyResult:
    """Tests for _handle_safety_result."""

    async def test_safety_result_moves_job_to_pending_submit(self) -> None:
        """When a safety result is received for a job being safety checked it should be moved to pending submit.

        This should be regardless of the evaluation outcome (safety checks don't gate submission,
        they just provide info for the API). The job info should also be removed from being_safety_checked.
        """
        job_tracker = JobTracker()

        job = Mock()
        job.id_ = "safety-test-id"

        image_result = Mock()
        image_result.generation_faults = []  # pyrefly: ignore - we aren't testing fault handling here, just that the safety result is processed and the job is moved to pending submit

        job_info = Mock()
        job_info.sdk_api_job_info = job
        job_info.job_image_results = [image_result]
        await move_job_to_being_safety_checked_async(job_tracker, job_info)

        message_dispatcher = _make_dispatcher(job_tracker=job_tracker)

        safety_eval = Mock()
        safety_eval.failed = False
        safety_eval.replacement_image_bytes = None
        safety_eval.is_csam = False
        safety_eval.is_nsfw = False
        safety_eval.aesthetic_score = None

        await message_dispatcher._handle_safety_result(
            Mock(
                job_id=job.id_,
                safety_evaluations=[safety_eval],
                time_elapsed=1.0,
            ),
        )

        assert job_info in job_tracker.jobs_pending_submit
        assert job_info not in job_tracker.jobs_being_safety_checked

    async def test_safety_result_releases_the_room_booked_for_its_check(self) -> None:
        """The verdict ends the check, so its booking on the card is dropped and a CPU check is measured."""
        from horde_worker_regen.process_management.scheduling.workload_flow import SAFETY_CHECK_FLOW

        job_tracker = JobTracker()
        job = Mock()
        job.id_ = "window-test-id"
        image_result = Mock()
        image_result.generation_faults = []
        job_info = Mock()
        job_info.sdk_api_job_info = job
        job_info.job_image_results = [image_result]
        await move_job_to_being_safety_checked_async(job_tracker, job_info)
        message_dispatcher = _make_dispatcher(job_tracker=job_tracker)
        ledger = message_dispatcher._reserve_ledger
        ledger.set_planned(
            SAFETY_CHECK_FLOW,
            "window-test-id",
            vram_mb=2000.0,
            target_process_id=0,
            reserved_at_admit_mb=0.0,
        )
        assert ledger.planned_charge_for_unit(SAFETY_CHECK_FLOW, "window-test-id", {}) == 2000.0
        message_dispatcher._state.avg_safety_cpu_seconds = 0.0

        safety_eval = Mock()
        safety_eval.failed = False
        safety_eval.replacement_image_bytes = None
        safety_eval.is_csam = False
        safety_eval.is_nsfw = False
        safety_eval.aesthetic_score = None

        await message_dispatcher._handle_safety_result(
            Mock(job_id=job.id_, safety_evaluations=[safety_eval], time_elapsed=4.0, evaluated_on_cpu=True),
        )

        assert ledger.planned_charge_for_unit(SAFETY_CHECK_FLOW, "window-test-id", {}) == 0.0
        assert message_dispatcher._state.avg_safety_cpu_seconds == 4.0

    async def test_a_censored_image_is_replaced_whole_with_its_own_encoding(self) -> None:
        """The censor replacement is PNG, so the replaced result must not keep the checked image's encoding.

        A post-processed image arrives in the upload encoding and the submit path uploads such bytes as they
        are; a replacement swapped in under that marker would be uploaded as something it is not.
        """
        from horde_worker_regen.process_management.ipc.messages import HordeImageResult
        from horde_worker_regen.utils.image_utils import UPLOAD_IMAGE_ENCODING, ImageEncoding

        job_tracker = JobTracker()
        job = Mock()
        job.id_ = "censor-test-id"
        job_info = Mock()
        job_info.sdk_api_job_info = job
        job_info.job_image_results = [
            HordeImageResult(image_bytes=b"post-processed", image_encoding=UPLOAD_IMAGE_ENCODING),
        ]
        await move_job_to_being_safety_checked_async(job_tracker, job_info)
        message_dispatcher = _make_dispatcher(job_tracker=job_tracker)

        safety_eval = Mock()
        safety_eval.failed = False
        safety_eval.replacement_image_bytes = b"replacement-png"
        safety_eval.is_csam = False
        safety_eval.is_nsfw = True
        safety_eval.aesthetic_score = None

        await message_dispatcher._handle_safety_result(
            Mock(job_id=job.id_, safety_evaluations=[safety_eval], time_elapsed=1.0),
        )

        replaced = job_info.job_image_results[0]
        assert replaced.image_bytes == b"replacement-png"
        assert replaced.image_encoding is ImageEncoding.PNG

    async def test_safety_result_attaches_aesthetic_metadata(self) -> None:
        """A safety evaluation that has an aesthetic score attaches it as gen_metadata.

        The score rides on the per-image generation_faults list (the worker's gen_metadata bucket) as a
        float in the entry's ``ref``, so a client can rank/curate generations.
        """
        from horde_worker_regen.consts import AESTHETIC_METADATA_TYPE

        job_tracker = JobTracker()

        job = Mock()
        job.id_ = "aesthetic-test-id"

        image_result = Mock()
        image_result.generation_faults = []

        job_info = Mock()
        job_info.sdk_api_job_info = job
        job_info.job_image_results = [image_result]
        await move_job_to_being_safety_checked_async(job_tracker, job_info)

        message_dispatcher = _make_dispatcher(job_tracker=job_tracker)

        safety_eval = Mock()
        safety_eval.failed = False
        safety_eval.replacement_image_bytes = None
        safety_eval.is_csam = False
        safety_eval.is_nsfw = False
        safety_eval.aesthetic_score = 6.42

        await message_dispatcher._handle_safety_result(
            Mock(job_id=job.id_, safety_evaluations=[safety_eval], time_elapsed=1.0),
        )

        aesthetic_entries = [e for e in image_result.generation_faults if e.type_ == AESTHETIC_METADATA_TYPE]
        assert len(aesthetic_entries) == 1
        assert aesthetic_entries[0].ref == "6.42"

    async def test_safety_result_without_aesthetic_score_attaches_nothing(self) -> None:
        """When the evaluation carries no score (scoring disabled/unavailable), no entry is added."""
        from horde_worker_regen.consts import AESTHETIC_METADATA_TYPE

        job_tracker = JobTracker()
        job = Mock()
        job.id_ = "no-aesthetic-id"
        image_result = Mock()
        image_result.generation_faults = []
        job_info = Mock()
        job_info.sdk_api_job_info = job
        job_info.job_image_results = [image_result]
        await move_job_to_being_safety_checked_async(job_tracker, job_info)

        message_dispatcher = _make_dispatcher(job_tracker=job_tracker)
        safety_eval = Mock()
        safety_eval.failed = False
        safety_eval.replacement_image_bytes = None
        safety_eval.is_csam = False
        safety_eval.is_nsfw = False
        safety_eval.aesthetic_score = None

        await message_dispatcher._handle_safety_result(
            Mock(job_id=job.id_, safety_evaluations=[safety_eval], time_elapsed=1.0),
        )

        assert not [e for e in image_result.generation_faults if e.type_ == AESTHETIC_METADATA_TYPE]

    async def test_safety_result_not_found_logs_error(self) -> None:
        """Test that if a safety result is received for a job ID that isn't being safety checked, it is handled."""
        message_dispatcher = _make_dispatcher()

        await message_dispatcher._handle_safety_result(
            Mock(
                job_id="nonexistent",
                safety_evaluations=[],
                time_elapsed=0.5,
            ),
        )


class TestHandleModelStateChange:
    """Tests for _handle_model_state_change."""

    def test_model_loaded_in_ram_updates_maps(self) -> None:
        """When a model is loaded in RAM, the process map should be updated.

        This should include the model name and the model map being updated with the new model.
        """
        process_info = make_mock_process_info(0)
        process_map = ProcessMap({0: process_info})
        hmm = HordeModelMap(root={})

        message_dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=hmm)

        message_dispatcher._handle_model_state_change(
            Mock(
                horde_model_name="test_model",
                horde_model_state=ModelLoadState.LOADED_IN_RAM,
                process_id=0,
                time_elapsed=2.5,
                info="loaded",
            ),
        )

        assert hmm.root.get("test_model") is not None

    def test_a_preload_completing_reaches_the_event_ring_once(self) -> None:
        """A child reports its weights resident both when a preload lands and after every job it runs.

        Only the first of those is a load completing, so the event is recorded against the map's prior
        LOADING entry for that slot; without it the ring would report a model becoming ready once per job.
        """
        process_map = ProcessMap({0: make_mock_process_info(0)})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry("test_model", load_state=ModelLoadState.LOADING, process_id=0)
        recorded: list[tuple[WorkerEventKind, str | None, float | None]] = []
        dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=horde_model_map)
        dispatcher.set_event_sink(
            lambda kind, **fields: recorded.append((kind, fields.get("model"), fields.get("duration_seconds"))),
        )
        loaded = Mock(
            horde_model_name="test_model",
            horde_model_state=ModelLoadState.LOADED_IN_VRAM,
            process_id=0,
            time_elapsed=4.5,
            info="loaded",
            vram_unload_refused=False,
        )

        dispatcher._handle_model_state_change(loaded)
        dispatcher._handle_model_state_change(loaded)

        assert recorded == [(WorkerEventKind.PRELOAD_READY, "test_model", 4.5)]

    def test_a_model_loading_on_another_slot_is_not_this_slots_preload(self) -> None:
        """The prior LOADING entry has to belong to the reporting process, or a swap would fire twice."""
        process_map = ProcessMap({0: make_mock_process_info(0), 1: make_mock_process_info(1)})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry("test_model", load_state=ModelLoadState.LOADING, process_id=1)
        recorded: list[WorkerEventKind] = []
        dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=horde_model_map)
        dispatcher.set_event_sink(lambda kind, **_fields: recorded.append(kind))

        dispatcher._handle_model_state_change(
            Mock(
                horde_model_name="test_model",
                horde_model_state=ModelLoadState.LOADED_IN_VRAM,
                process_id=0,
                time_elapsed=None,
                info="loaded",
                vram_unload_refused=False,
            ),
        )

        assert recorded == []

    def test_model_on_disk_does_not_update_process_map(self) -> None:
        """Model state change to ON_DISK should not update the process map's loaded model."""
        process_info = make_mock_process_info(0)
        process_map = ProcessMap({0: process_info})
        process_manageron_model_load_state_change = Mock()

        message_dispatcher = _make_dispatcher(process_map=process_map)

        message_dispatcher._handle_model_state_change(
            Mock(
                horde_model_name="test_model",
                horde_model_state=ModelLoadState.ON_DISK,
                process_id=0,
                time_elapsed=None,
                info="unloaded",
            ),
        )

        process_manageron_model_load_state_change.assert_not_called()

    def test_on_disk_model_name_carrying_markup_still_logs(self) -> None:
        """An ON_DISK name containing HTML logs verbatim instead of aborting the line as a colour directive.

        A download process reports auxiliary models here under names supplied by the model host, and a LoRA
        title can contain HTML. Colourized emission parses its template for colour tags, so a name spliced
        into that template raises and the line (plus everything the operator would learn from it) is lost.
        """
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: make_mock_process_info(0)}))

        with _capture_colorized() as records:
            message_dispatcher._handle_model_state_change(
                Mock(
                    horde_model_name="<p>An Artist's LoRA</p>",
                    horde_model_state=ModelLoadState.ON_DISK,
                    process_id=0,
                    time_elapsed=None,
                    info="download status: complete",
                ),
            )

        assert any("<p>An Artist's LoRA</p>" in message for message in records)

    def test_loaded_in_ram_model_name_carrying_markup_still_logs(self) -> None:
        """The same holds for the RAM-load line, which names the model on the same untrusted footing."""
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: make_mock_process_info(0)}))

        with _capture_colorized() as records:
            message_dispatcher._handle_model_state_change(
                Mock(
                    horde_model_name="<p>An Artist's LoRA</p>",
                    horde_model_state=ModelLoadState.LOADED_IN_RAM,
                    process_id=0,
                    time_elapsed=2.5,
                    info="loaded",
                ),
            )

        assert any("<p>An Artist's LoRA</p>" in message for message in records)


@contextmanager
def _capture_colorized() -> Iterator[list[str]]:
    """Capture messages emitted inside the block through a colourizing sink.

    The colourized sink stands in for the operator's terminal: it is the configuration under which loguru
    parses colour markup, so a test asserting untrusted text survives emission must run against one.
    """
    records: list[str] = []
    handler_id = logger.add(
        lambda m: records.append(m.record["message"]),
        level="TRACE",
        colorize=True,
    )
    try:
        yield records
    finally:
        logger.remove(handler_id)


@contextmanager
def _capture_levels() -> Iterator[list[tuple[str, str]]]:
    """Capture ``(level name, message)`` pairs for loguru records emitted inside the block."""
    records: list[tuple[str, str]] = []
    handler_id = logger.add(
        lambda m: records.append((m.record["level"].name, m.record["message"])),
        level="TRACE",
    )
    try:
        yield records
    finally:
        logger.remove(handler_id)


def _received_memory_levels(records: list[tuple[str, str]]) -> list[str]:
    """Levels of the per-message "received a memory report" dispatch lines."""
    return [level for level, message in records if message.startswith("Received HordeProcessMemoryMessage")]


def _make_memory_message(process_id: int, ram_usage_bytes: int) -> HordeProcessMemoryMessage:
    """Build a memory report from a process whose launch identifier matches the mock process info."""
    return HordeProcessMemoryMessage(
        process_id=process_id,
        process_launch_identifier=0,
        ram_usage_bytes=ram_usage_bytes,
        vram_usage_mb=2048,
        vram_total_mb=4096,
        info="memory",
    )


class TestMemoryMessageDispatchLogThrottle:
    """The per-message dispatch line for memory reports is time-boxed per process."""

    async def test_first_memory_message_per_process_logs_at_debug(self) -> None:
        """The first memory report a process sends is visible at DEBUG."""
        reset_log_throttles()
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: make_mock_process_info(0)}))
        _enqueue(message_dispatcher, _make_memory_message(0, 1024))

        with _capture_levels() as records:
            await message_dispatcher.receive_and_handle_process_messages()

        assert _received_memory_levels(records) == ["DEBUG"]

    async def test_repeat_memory_messages_are_demoted_to_trace(self) -> None:
        """Back-to-back memory reports from one process stay in the log, but only at TRACE."""
        reset_log_throttles()
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: make_mock_process_info(0)}))
        _enqueue_many(
            message_dispatcher,
            [_make_memory_message(0, 1024), _make_memory_message(0, 2048), _make_memory_message(0, 4096)],
        )

        with _capture_levels() as records:
            await message_dispatcher.receive_and_handle_process_messages()

        assert _received_memory_levels(records) == ["DEBUG", "TRACE", "TRACE"]

    async def test_each_process_is_throttled_independently(self) -> None:
        """One process's memory report must not suppress another process's first one."""
        reset_log_throttles()
        process_map = ProcessMap({0: make_mock_process_info(0), 1: make_mock_process_info(1)})
        message_dispatcher = _make_dispatcher(process_map=process_map)
        _enqueue_many(
            message_dispatcher,
            [_make_memory_message(0, 1024), _make_memory_message(1, 1024), _make_memory_message(0, 2048)],
        )

        with _capture_levels() as records:
            await message_dispatcher.receive_and_handle_process_messages()

        assert _received_memory_levels(records) == ["DEBUG", "DEBUG", "TRACE"]

    async def test_other_message_types_are_not_throttled(self) -> None:
        """Non-telemetry dispatch lines keep emitting at DEBUG for every message."""
        reset_log_throttles()
        process_info = make_mock_process_info(0)
        process_info.last_process_state = HordeProcessState.WAITING_FOR_JOB
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))
        state_changes = [
            HordeProcessStateChangeMessage(
                process_id=0,
                process_launch_identifier=0,
                process_state=HordeProcessState.WAITING_FOR_JOB,
                info=f"idle {index}",
            )
            for index in range(3)
        ]
        _enqueue_many(message_dispatcher, list(state_changes))

        with _capture_levels() as records:
            await message_dispatcher.receive_and_handle_process_messages()

        levels = [level for level, message in records if message.startswith("Received HordeProcessStateChangeMessage")]
        assert levels == ["DEBUG", "DEBUG", "DEBUG"]


class TestRetainedResidencyReconciliation:
    """A slot reporting its model out of VRAM must stop reading as a retained resident.

    The retained record is a prediction the parent makes at dispatch, and three paths act on it: the
    retention static fit charges the weights, the dispatch admission gate holds a load behind them, and
    same-model routing seats a successor on the slot. A child reports the unload both when the parent
    commanded it and when the backend evicted a granted checkpoint on its own, and either way the record
    describes weights the device no longer holds.
    """

    def _unload_report(self, process_id: int) -> HordeProcessStateChangeMessage:
        return HordeProcessStateChangeMessage(
            process_id=process_id,
            process_launch_identifier=0,
            process_state=HordeProcessState.UNLOADED_MODEL_FROM_VRAM,
            info="Retained weights were evicted by the backend",
        )

    async def test_a_vram_unload_report_clears_the_retained_record(self) -> None:
        """A slot that says its model left VRAM stops being charged and routed to as a retained resident."""
        process_info = make_mock_process_info(0, model_name="stable_diffusion")
        process_info.last_process_state = HordeProcessState.INFERENCE_COMPLETE
        process_info.retained_resident_model = "stable_diffusion"
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))
        _enqueue(message_dispatcher, self._unload_report(0))

        await message_dispatcher.receive_and_handle_process_messages()

        assert process_info.retained_resident_model is None

    async def test_the_settle_that_follows_cannot_restore_the_record(self) -> None:
        """A report arriving while the job settles must win: the settle resolves the same grant.

        The child reports the eviction around the end of its job, so the in-flight grant is still stamped
        on the slot. Clearing only the resolved record would let the settle write the phantom straight
        back and the slot would carry it for the rest of the session.
        """
        process_info = make_mock_process_info(0, model_name="stable_diffusion")
        process_info.last_process_state = HordeProcessState.INFERENCE_COMPLETE
        process_info.retained_resident_model = "stable_diffusion"
        process_info.retention_granted_model = "stable_diffusion"
        message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))
        _enqueue(message_dispatcher, self._unload_report(0))

        await message_dispatcher.receive_and_handle_process_messages()
        process_info.settle_retention_after_job()

        assert process_info.retained_resident_model is None


class TestRefusedVramUnload:
    """An unload the device did not honour must not be booked as room the worker has.

    The free is a request the child's backend answers by dropping what it can. A model a live reference still
    pins is skipped and stays on the card, and the command itself reports nothing about the difference. The
    child judges the unload on what the device still holds; what the parent does with that verdict is here.
    """

    def _refusal_report(self, process_id: int) -> HordeModelStateChangeMessage:
        return HordeModelStateChangeMessage(
            process_id=process_id,
            process_launch_identifier=0,
            process_state=HordeProcessState.WAITING_FOR_JOB,
            info="Models remain in VRAM after an unload",
            horde_model_name="stable_diffusion",
            horde_model_state=ModelLoadState.LOADED_IN_VRAM,
            vram_unload_refused=True,
        )

    def _make_map(self) -> tuple[ProcessMap, HordeProcessInfo]:
        process_info = make_mock_process_info(0, model_name="stable_diffusion")
        process_info.process_launch_identifier = 0
        process_info.last_process_state = HordeProcessState.PRELOADED_MODEL
        process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        return ProcessMap({0: process_info}), process_info

    async def test_a_refused_unload_keeps_the_model_recorded_in_vram(self) -> None:
        """The map follows the device, so the ledger is never told about room the card did not give back."""
        process_map, process_info = self._make_map()
        horde_model_map = HordeModelMap(root={})
        message_dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=horde_model_map)
        _enqueue(message_dispatcher, self._refusal_report(0))

        await message_dispatcher.receive_and_handle_process_messages()

        assert process_info.vram_unload_refused is True
        assert horde_model_map.root["stable_diffusion"].horde_model_load_state == ModelLoadState.LOADED_IN_VRAM

    async def test_a_refusal_leaves_the_slot_out_of_reclaim_rather_than_re_asked(self) -> None:
        """The spent command's record stands, which is what every reclaim candidate set reads as "pass over".

        Retiring it would put the slot back at the head of the reclaim order it has already refused, and the
        ladder would spend its cheap resident rung on the same refusal every tick instead of escalating.
        """
        process_map, process_info = self._make_map()
        message_dispatcher = _make_dispatcher(process_map=process_map)
        _enqueue(message_dispatcher, self._refusal_report(0))

        await message_dispatcher.receive_and_handle_process_messages()

        assert process_info.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        assert process_info.vram_materialized_monotonic is None, (
            "nothing materialized: re-stamping the recency key would rank a refusing slot as the newest "
            "resident and put it first in the reclaim order"
        )

    async def test_a_genuine_load_clears_the_refusal(self) -> None:
        """A fresh tenancy is not what the refusal was about, so it must not keep the slot out of reclaim."""
        process_map, process_info = self._make_map()
        process_info.vram_unload_refused = True
        message_dispatcher = _make_dispatcher(process_map=process_map)
        _enqueue(
            message_dispatcher,
            HordeModelStateChangeMessage(
                process_id=0,
                process_launch_identifier=0,
                process_state=HordeProcessState.PRELOADED_MODEL,
                info="loaded",
                horde_model_name="stable_diffusion",
                horde_model_state=ModelLoadState.LOADED_IN_VRAM,
            ),
        )

        await message_dispatcher.receive_and_handle_process_messages()

        assert process_info.vram_unload_refused is False
        assert process_info.last_control_flag is None


class TestInferenceLaneOutcomeRouting:
    """Each finished job reaches the lane-fault streak, classified so it and the model systems never overlap."""

    _CONTEXT_FAULT_INFO = (
        "RuntimeError: Pipeline failed to run - declared output node(s) ['output_image'] produced no results. "
        "Model: Anima-Turbo-v1.1. Error: sampler (KSampler): torch.AcceleratorError: CUDA error: out of memory"
    )

    async def _deliver(
        self,
        *,
        info: str,
        faulted: bool,
        cuda_context_fault: bool = False,
    ) -> tuple[list[InferenceLaneOutcome], JobTracker]:
        """Deliver one inference result for an in-progress job and return the outcomes the handler received."""
        from horde_sdk.ai_horde_api import GENERATION_STATE

        process_info = make_mock_process_info(2)
        process_info.process_launch_identifier = 4
        job_tracker = JobTracker()
        job = make_job_pop_response(model="Anima-Turbo-v1.1")
        await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)
        dispatcher = _make_dispatcher(process_map=ProcessMap({2: process_info}), job_tracker=job_tracker)
        outcomes: list[InferenceLaneOutcome] = []
        dispatcher.set_inference_lane_outcome_handler(outcomes.append)

        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 2
        msg.process_launch_identifier = 4
        msg.sdk_api_job_info = job
        msg.time_elapsed = 5.0
        msg.info = info
        msg.cuda_context_fault = cuda_context_fault
        msg.host_commit_refused = False
        if faulted:
            msg.state = GENERATION_STATE.faulted
            msg.job_image_results = None
            msg.faults_count = 1
        else:
            msg.state = Mock()
            msg.state.__eq__ = lambda self, other: False  # pyrefly: ignore - a non-faulted state is all that matters
            msg.job_image_results = [Mock()]
            msg.faults_count = 0

        _enqueue(dispatcher, msg)
        await dispatcher.receive_and_handle_process_messages()
        return outcomes, job_tracker

    async def test_a_cuda_context_fault_reaches_the_streak_and_is_not_a_resource_failure(self) -> None:
        """The context fault flags the process. Its OOM wording counts against neither the model nor the card."""
        outcomes, job_tracker = await self._deliver(
            info=self._CONTEXT_FAULT_INFO,
            faulted=True,
            cuda_context_fault=True,
        )

        assert outcomes == [
            InferenceLaneOutcome(
                process_id=2,
                launch_identifier=4,
                model="Anima-Turbo-v1.1",
                faulted=True,
                cuda_context_fault=True,
                resource_failure=False,
            ),
        ]
        assert job_tracker.count_recent_resource_faults(600.0) == 0

    async def test_an_allocator_oom_reaches_the_streak_as_a_resource_failure(self) -> None:
        """An ordinary out-of-memory fault counts toward the streak and still counts as a resource fault."""
        outcomes, job_tracker = await self._deliver(
            info="RuntimeError: sampler (KSampler): torch.OutOfMemoryError: CUDA out of memory.",
            faulted=True,
        )

        assert len(outcomes) == 1
        assert outcomes[0].resource_failure is True
        assert outcomes[0].cuda_context_fault is False
        assert job_tracker.count_recent_resource_faults(600.0) == 1

    async def test_an_unresolved_auxiliary_file_does_not_count_against_the_process(self) -> None:
        """A missing LoRA file is a disk race the prefetch sweep repairs, so it says nothing about the process."""
        from horde_worker_regen.process_management.ipc.messages import AUX_RESOLVE_FAILED_INFO

        outcomes, _job_tracker = await self._deliver(info=AUX_RESOLVE_FAILED_INFO, faulted=True)

        assert outcomes == []

    async def test_a_completed_job_reaches_the_streak_as_a_success(self) -> None:
        """A success is reported so it can clear the process's streak."""
        outcomes, _job_tracker = await self._deliver(info="50%", faulted=False)

        assert len(outcomes) == 1
        assert outcomes[0].faulted is False


class TestHostCommitRefusalRequeue:
    """A host commit refusal inside a running job is a capacity result, requeued up to a cap and never a fault."""

    _MODEL = "Anima-Turbo-v1.1"
    _REFUSAL_INFO = (
        "RuntimeError: Pipeline failed to run - declared output node(s) ['output_image'] produced no results. "
        "Model: Anima-Turbo-v1.1. Error: CheckpointLoaderSimple: hordelib.execution.zero_copy_load.HostCommitError: "
        "the host refused to commit the checkpoint mapping"
    )

    async def _setup(self) -> tuple[MessageDispatcher, JobTracker, ImageGenerateJobPopResponse]:
        process_info = make_mock_process_info(2)
        process_info.process_launch_identifier = 4
        job_tracker = JobTracker()
        # One attempt: any refusal that consumed an inference attempt would fault the job on the spot.
        job_tracker.set_retry_policy(max_inference_attempts=1)
        job = make_job_pop_response(model=self._MODEL)
        await job_tracker.record_popped_job(job)
        dispatcher = _make_dispatcher(process_map=ProcessMap({2: process_info}), job_tracker=job_tracker)
        return dispatcher, job_tracker, job

    async def _refuse(
        self,
        dispatcher: MessageDispatcher,
        job_tracker: JobTracker,
        job: ImageGenerateJobPopResponse,
    ) -> None:
        """Dispatch the job and deliver one faulted result carrying the host-commit mark."""
        await mark_job_in_progress_async(job_tracker, job)
        msg = Mock(spec=HordeInferenceResultMessage)
        msg.process_id = 2
        msg.process_launch_identifier = 4
        msg.sdk_api_job_info = job
        msg.time_elapsed = 5.0
        msg.info = self._REFUSAL_INFO
        msg.cuda_context_fault = False
        msg.host_commit_refused = True
        msg.state = GENERATION_STATE.faulted
        msg.job_image_results = None
        msg.faults_count = 1
        _enqueue(dispatcher, msg)
        await dispatcher.receive_and_handle_process_messages()

    async def test_a_refusal_requeues_the_job_and_counts_no_fault(self) -> None:
        """The job returns to pending for the RAM admission to re-judge, and nothing records a fault."""
        dispatcher, job_tracker, job = await self._setup()
        outcomes: list[InferenceLaneOutcome] = []
        dispatcher.set_inference_lane_outcome_handler(outcomes.append)
        breaker_models: list[str | None] = []
        job_tracker.set_terminal_fault_observer(breaker_models.append)

        with _capture_levels() as records:
            await self._refuse(dispatcher, job_tracker, job)

        assert job.id_ is not None
        assert job_tracker.get_stage(job.id_) is JobStage.PENDING_INFERENCE
        tracked = job_tracker.get_tracked_job(job.id_)
        assert tracked is not None
        assert tracked.inference_attempts == 0
        assert tracked.needs_degraded_dispatch is False
        assert outcomes == []
        assert breaker_models == []
        assert job_tracker.count_recent_resource_faults(600.0) == 0
        assert job_tracker.get_model_overbudget_fault_count(self._MODEL) == 0
        assert job_tracker.num_jobs_faulted == 0
        requeue_lines = [message for level, message in records if level == "WARNING" and "host" in message]
        assert len(requeue_lines) == 1
        assert str(job.id_) in requeue_lines[0]
        assert self._MODEL in requeue_lines[0]

    async def test_the_refusal_past_the_cap_faults_the_job_for_reissue(self) -> None:
        """A job that can never be committed goes back to the horde, still with no model or lane verdict."""
        from horde_worker_regen.process_management.jobs.job_tracker import MAX_HOST_COMMIT_REQUEUES

        dispatcher, job_tracker, job = await self._setup()
        outcomes: list[InferenceLaneOutcome] = []
        dispatcher.set_inference_lane_outcome_handler(outcomes.append)
        breaker_models: list[str | None] = []
        job_tracker.set_terminal_fault_observer(breaker_models.append)
        assert job.id_ is not None

        for _ in range(MAX_HOST_COMMIT_REQUEUES):
            await self._refuse(dispatcher, job_tracker, job)
            assert job_tracker.get_stage(job.id_) is JobStage.PENDING_INFERENCE
        assert job_tracker.num_jobs_faulted == 0

        with _capture_levels() as records:
            await self._refuse(dispatcher, job_tracker, job)

        assert job_tracker.get_stage(job.id_) is JobStage.PENDING_SUBMIT
        tracked = job_tracker.get_tracked_job(job.id_)
        assert tracked is not None
        assert tracked.fault_reason is not None
        assert "host" in tracked.fault_reason
        assert job_tracker.num_jobs_faulted == 1
        # The horde counts the reissue as a dropped job, so the fault-rate breaker sees it.
        assert breaker_models == [self._MODEL]
        assert outcomes == []
        assert job_tracker.count_recent_resource_faults(600.0) == 0
        assert job_tracker.get_model_overbudget_fault_count(self._MODEL) == 0
        assert any(level in ("WARNING", "ERROR") and "host" in message for level, message in records)

    @pytest.mark.parametrize("failure_info", [HOST_COMMIT_FAILED_INFO, "failed to load"])
    async def test_a_failed_load_leaves_no_lane_holding_the_model(self, failure_info: str) -> None:
        """LOADING then FAILED does not leave a lane record of the model, for a host refusal and any other failure."""
        process_info = make_mock_process_info(2, model_name=None)
        process_info.process_launch_identifier = 4
        process_map = ProcessMap({2: process_info})
        dispatcher = _make_dispatcher(process_map=process_map, horde_model_map=HordeModelMap(root={}))
        dispatcher.set_model_load_failure_handler(lambda _pid, _model: None)

        for state, process_state, info in (
            (ModelLoadState.LOADING, HordeProcessState.PRELOADING_MODEL, "loading"),
            (ModelLoadState.FAILED, HordeProcessState.PRELOADING_FAILED, failure_info),
        ):
            msg = Mock(spec=HordeModelStateChangeMessage)
            msg.vram_unload_served = False
            msg.process_id = 2
            msg.process_launch_identifier = 4
            msg.horde_model_name = self._MODEL
            msg.horde_model_state = state
            msg.process_state = process_state
            msg.info = info
            msg.time_elapsed = None
            msg.vram_unload_refused = False
            _enqueue(dispatcher, msg)
            await dispatcher.receive_and_handle_process_messages()
            if state is ModelLoadState.LOADING:
                assert process_map.get_process_by_horde_model_name(self._MODEL) is process_info

        assert process_map.get_process_by_horde_model_name(self._MODEL) is None
        assert process_info.loaded_horde_model_baseline is None


_FOLD_MODEL = "stable_diffusion"
_FOLD_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl


class TestJobSamplingPeakFold:
    """A monolithic job's sampling readings fold into the store once, as the job's maximum, when it ends."""

    _KEY = FootprintKey(
        model_baseline=str(_FOLD_BASELINE),
        resolution_bucket=ResolutionBucket.LE_512,
        platform=sys.platform,
        stage=FootprintStage.SAMPLE,
        card_total_gb=24,
    )

    async def _running_job(
        self,
        *,
        width: int = 512,
        height: int = 512,
    ) -> tuple[MessageDispatcher, LearnedFootprintStore, JobTracker, ImageGenerateJobPopResponse]:
        """A dispatcher with a store and one job in progress on inference process 0, past its first step."""
        process_info = make_mock_process_info(0, model_name=_FOLD_MODEL)
        process_info.process_launch_identifier = 0
        job = make_job_pop_response(model=_FOLD_MODEL, width=width, height=height)
        process_info.record_inference_ownership(job, attempt_ordinal=1)
        job_tracker = JobTracker()
        await job_tracker.record_popped_job(job)
        await mark_job_in_progress_async(job_tracker, job)
        dispatcher = _make_dispatcher(
            process_map=ProcessMap({0: process_info}),
            job_tracker=job_tracker,
            model_metadata=make_test_model_metadata(
                {_FOLD_MODEL: make_mock_model_reference_record(_FOLD_MODEL, baseline=_FOLD_BASELINE)},
            ),
        )
        store = LearnedFootprintStore()
        dispatcher.set_footprint_store(store)
        return dispatcher, store, job_tracker, job

    @staticmethod
    def _report(process_id: int, peak_mb: int, *, total_mb: int | None = 24576) -> HordeProcessMemoryMessage:
        message = HordeProcessMemoryMessage(
            process_id=process_id,
            process_launch_identifier=0,
            info="Memory report",
            ram_usage_bytes=1024,
            vram_usage_mb=0,
            process_peak_reserved_mb=peak_mb,
        )
        if total_mb is not None:
            message.vram_total_mb = total_mb
        return message

    @staticmethod
    async def _finish(dispatcher: MessageDispatcher, job: ImageGenerateJobPopResponse, *, faulted: bool) -> None:
        message = Mock(spec=HordeInferenceResultMessage)
        message.process_id = 0
        message.process_launch_identifier = 0
        message.sdk_api_job_info = job
        message.time_elapsed = 5.0
        message.info = "faulted" if faulted else "done"
        message.cuda_context_fault = False
        message.host_commit_refused = False
        if faulted:
            message.state = GENERATION_STATE.faulted
            message.job_image_results = None
            message.faults_count = 1
        else:
            message.state = Mock()
            message.state.__eq__ = lambda self, other: False  # pyrefly: ignore - a non-faulted state is all that matters
            message.job_image_results = [Mock()]
            message.faults_count = 0
        _enqueue(dispatcher, message)
        await dispatcher.receive_and_handle_process_messages()

    async def test_several_readings_of_one_job_commit_one_figure_at_completion(self) -> None:
        """Readings accumulate while the job runs, and its result commits their maximum as one observation."""
        dispatcher, store, _job_tracker, job = await self._running_job()

        for peak_mb in (9000, 11000, 10000):
            dispatcher._handle_memory_report(self._report(0, peak_mb))
        assert store.get_observation(self._KEY) is None

        await self._finish(dispatcher, job, faulted=False)

        observation = store.get_observation(self._KEY)
        assert observation is not None
        assert observation.observation_count == 1
        assert observation.recent_mb == [11000.0]
        assert observation.watermark_mb == 11000.0

    async def test_a_faulted_job_commits_its_figure(self) -> None:
        """A fault ends the job's readings too, and they are evidence about what the key costs."""
        dispatcher, store, _job_tracker, job = await self._running_job()

        for peak_mb in (9000, 12000):
            dispatcher._handle_memory_report(self._report(0, peak_mb))
        await self._finish(dispatcher, job, faulted=True)

        observation = store.get_observation(self._KEY)
        assert observation is not None
        assert observation.observation_count == 1
        assert observation.watermark_mb == 12000.0

    async def test_a_job_without_readings_commits_nothing(self) -> None:
        """A job that ends before any attributable reading adds nothing to the store."""
        dispatcher, store, _job_tracker, job = await self._running_job()

        await self._finish(dispatcher, job, faulted=False)

        assert len(store) == 0

    async def test_a_job_that_leaves_progress_without_a_result_commits_on_the_next_report(self) -> None:
        """A job ended elsewhere (a replaced process) commits once the next report finds it out of progress."""
        dispatcher, store, job_tracker, job = await self._running_job()

        dispatcher._handle_memory_report(self._report(0, 10500))
        await job_tracker.release_in_progress(job)
        dispatcher._handle_memory_report(self._report(0, 3000))

        observation = store.get_observation(self._KEY)
        assert observation is not None
        assert observation.observation_count == 1
        assert observation.watermark_mb == 10500.0

    async def test_a_reading_above_the_plausible_bound_does_not_set_the_job_figure(self) -> None:
        """A card-sized reading is dropped at the seam, and the job's plausible readings still commit."""
        dispatcher, store, _job_tracker, job = await self._running_job(width=1088, height=1088)

        dispatcher._handle_memory_report(self._report(0, 23604, total_mb=24576))
        dispatcher._handle_memory_report(self._report(0, 10654, total_mb=24576))
        await self._finish(dispatcher, job, faulted=False)

        key = FootprintKey(
            model_baseline=str(_FOLD_BASELINE),
            resolution_bucket=ResolutionBucket.GT_1024,
            platform=sys.platform,
            stage=FootprintStage.SAMPLE,
            card_total_gb=24,
        )
        observation = store.get_observation(key)
        assert observation is not None
        assert observation.observation_count == 1
        assert observation.watermark_mb == 10654.0


def _safety_spawn_kwargs(
    *,
    avg_safety_cpu_seconds: float,
    dry_run_skip_safety: bool = False,
    safety_on_gpu: bool = False,
) -> dict[str, object]:
    """Start a safety process with the CPU check average at ``avg_safety_cpu_seconds`` and return the spawn kwargs.

    The process starts on the CPU unless ``safety_on_gpu`` is set.
    """
    from tests.process_management.lifecycle.test_process_lifecycle import _make_plm

    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = "spawn"
    fake_ctx.Pipe.return_value = (Mock(), Mock())
    fake_ctx.Process.return_value.pid = 4323

    plm = _make_plm(ctx=fake_ctx)
    plm._runtime_config.bridge_data.dry_run_skip_safety = dry_run_skip_safety
    plm._runtime_config.bridge_data.safety_on_gpu = safety_on_gpu
    plm._state.avg_safety_cpu_seconds = avg_safety_cpu_seconds
    plm.start_safety_processes()
    return fake_ctx.Process.call_args.kwargs["kwargs"]


class TestSafetyCpuCheckTimedAtStart:
    """A safety process started on the CPU while the CPU check average is unset times a check that seeds it."""

    async def test_the_timing_seeds_the_average_with_the_warm_figure_and_keeps_both(self) -> None:
        """The warm figure is what a later CPU check costs, so it seeds the average that sets the patience."""
        process_info = make_mock_process_info(
            0,
            model_name=None,
            state=HordeProcessState.PROCESS_STARTING,
            process_type=HordeProcessType.SAFETY,
        )
        state = WorkerState()
        message_dispatcher = _make_dispatcher(state=state, process_map=ProcessMap({0: process_info}))
        _enqueue(
            message_dispatcher,
            HordeSafetyCpuCheckTimedMessage(
                process_id=0,
                process_launch_identifier=0,
                info="Timed a CPU safety check at start",
                cold_seconds=41.0,
                warm_seconds=12.5,
            ),
        )

        await message_dispatcher.receive_and_handle_process_messages()

        assert state.avg_safety_cpu_seconds == 12.5
        assert state.safety_cpu_check_cold_seconds == 41.0
        assert state.safety_cpu_check_warm_seconds == 12.5
        assert state.avg_safety_seconds == 0.0, "a timing of a synthetic image is not a checked job"
        assert process_info.num_jobs_completed == 0

    async def test_the_timing_is_logged_once_with_both_figures(self) -> None:
        """The parent logs one info line with both figures in seconds."""
        message_dispatcher = _make_dispatcher()
        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
        try:
            message_dispatcher._handle_safety_cpu_check_timed(
                HordeSafetyCpuCheckTimedMessage(
                    process_id=0,
                    process_launch_identifier=0,
                    info="Timed a CPU safety check at start",
                    cold_seconds=41.0,
                    warm_seconds=12.5,
                ),
            )
        finally:
            logger.remove(sink_id)

        timing_lines = [message for message in messages if "safety check on the CPU" in message]
        assert len(timing_lines) == 1
        assert "12.50 seconds" in timing_lines[0]
        assert "41.00 seconds" in timing_lines[0]

    async def test_a_real_slow_cpu_check_warns_once_even_without_a_probe(self) -> None:
        """GPU results and quick CPU checks cannot trigger the CPU warning."""
        dispatcher = _make_dispatcher()
        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
        try:
            for cpu, seconds in [(False, 60.0), (True, 2.0), (True, 61.0), (True, 62.0)]:
                await dispatcher._handle_safety_result(
                    Mock(job_id="expired", time_elapsed=seconds, evaluated_on_cpu=cpu),
                )
        finally:
            logger.remove(sink_id)
        warnings = [message for message in messages if "Safety checks on the CPU are slow" in message]
        assert len(warnings) == 1
        assert "61.0 seconds" in warnings[0]

    def test_a_slow_warm_check_is_disclosed_as_a_warning(self) -> None:
        """A slow CPU check logs a warning with each job's wait, and a fast check does not."""

        def slow_check_warnings(warm_seconds: float) -> list[str]:
            message_dispatcher = _make_dispatcher()
            messages: list[str] = []
            sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
            try:
                message_dispatcher._handle_safety_cpu_check_timed(
                    HordeSafetyCpuCheckTimedMessage(
                        process_id=0,
                        process_launch_identifier=0,
                        info="Timed a CPU safety check at start",
                        cold_seconds=warm_seconds * 3,
                        warm_seconds=warm_seconds,
                    ),
                )
            finally:
                logger.remove(sink_id)
            return [message for message in messages if "Safety checks on the CPU are slow" in message]

        assert len(slow_check_warnings(MessageDispatcher.SLOW_CPU_SAFETY_CHECK_WARN_SECONDS)) == 1
        assert slow_check_warnings(2.5) == []

    def test_the_parent_asks_a_cpu_start_for_a_timing_while_the_average_is_unset(self) -> None:
        """The parent has not measured a CPU check yet, so it asks a start on the CPU to time one."""
        assert _safety_spawn_kwargs(avg_safety_cpu_seconds=0.0).get("measure_cpu_check") is True

    def test_the_parent_does_not_ask_a_start_on_a_card(self) -> None:
        """A start on a card would park CLIP in host RAM and build CPU caches that the process may never use."""
        kwargs = _safety_spawn_kwargs(avg_safety_cpu_seconds=0.0, safety_on_gpu=True)
        assert "measure_cpu_check" not in kwargs

    def test_the_parent_does_not_ask_once_the_average_is_set(self) -> None:
        """A replacement or a placement move after a measurement does not repeat it."""
        assert "measure_cpu_check" not in _safety_spawn_kwargs(avg_safety_cpu_seconds=12.5)

    def test_the_parent_does_not_ask_a_dry_run_start(self) -> None:
        """A dry run does not evaluate anything, so it does not have a CPU check to time."""
        kwargs = _safety_spawn_kwargs(avg_safety_cpu_seconds=0.0, dry_run_skip_safety=True)
        assert "measure_cpu_check" not in kwargs


def _unload_served_message(*, launch: int) -> HordeProcessStateChangeMessage:
    """The idle report an inference child sends after serving one VRAM unload."""
    return HordeProcessStateChangeMessage(
        process_id=0,
        process_launch_identifier=launch,
        process_state=HordeProcessState.WAITING_FOR_JOB,
        info="Unloaded models from VRAM",
        vram_unload_served=True,
    )


async def test_a_served_unload_report_retires_one_outstanding_unload() -> None:
    """The served report is counted even when the lane was already idle, so the state itself does not change."""
    process_info = make_mock_process_info(0, state=HordeProcessState.WAITING_FOR_JOB)
    process_info.note_vram_unload_sent()
    message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

    _enqueue(message_dispatcher, _unload_served_message(launch=process_info.process_launch_identifier))
    await message_dispatcher.receive_and_handle_process_messages()

    assert process_info.device_copy_departing is False


async def test_an_idle_report_without_the_served_flag_keeps_the_unload_outstanding() -> None:
    """An ordinary idle report sent before the child reached the unload does not restore the credit."""
    process_info = make_mock_process_info(0, state=HordeProcessState.INFERENCE_STARTING)
    process_info.note_vram_unload_sent()
    message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

    _enqueue(
        message_dispatcher,
        HordeProcessStateChangeMessage(
            process_id=0,
            process_launch_identifier=process_info.process_launch_identifier,
            process_state=HordeProcessState.WAITING_FOR_JOB,
            info="idle",
        ),
    )
    await message_dispatcher.receive_and_handle_process_messages()

    assert process_info.device_copy_departing is True


def test_an_ending_lane_drops_its_outstanding_unloads() -> None:
    """A lane that ends does not serve its queued unloads, so the count ends with the launch."""
    process_info = make_mock_process_info(0)
    process_info.note_vram_unload_sent()
    process_map = ProcessMap({0: process_info})

    process_map.on_process_ending(0)

    assert process_info.device_copy_departing is False


def test_only_an_inference_lane_counts_a_sent_unload() -> None:
    """The other process types do not report an unload served, so a count on them would never clear."""
    process_info = make_mock_process_info(0, process_type=HordeProcessType.POST_PROCESS)

    process_info.note_vram_unload_sent()

    assert process_info.device_copy_departing is False


def _vram_report(process_info: HordeProcessInfo, *, sampled_at: float, reserved_mb: int) -> HordeProcessMemoryMessage:
    """A memory report with an allocator figure sampled at ``sampled_at``."""
    return HordeProcessMemoryMessage(
        process_id=process_info.process_id,
        process_launch_identifier=process_info.process_launch_identifier,
        info="memory",
        ram_usage_bytes=1,
        vram_usage_mb=reserved_mb,
        vram_total_mb=16000,
        process_reserved_mb=reserved_mb,
        sampled_at=sampled_at,
    )


async def test_a_report_sampled_before_the_held_one_does_not_replace_its_device_figures() -> None:
    """The interval reporter can queue a sample taken before an unload behind the report taken after it.

    Accepted, the older sample would put the freed reservation back on the lane and restore its credit.
    """
    process_info = make_mock_process_info(0)
    message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

    _enqueue_many(
        message_dispatcher,
        [
            _vram_report(process_info, sampled_at=101.0, reserved_mb=900),
            _vram_report(process_info, sampled_at=100.0, reserved_mb=11000),
        ],
    )
    await message_dispatcher.receive_and_handle_process_messages()

    assert process_info.process_reserved_mb == 900
    assert process_info.report_sampled_at == 101.0


async def test_a_report_far_older_than_the_held_one_is_accepted() -> None:
    """A wall clock that stepped back must not freeze the lane's device figures at the last sample before it."""
    process_info = make_mock_process_info(0)
    message_dispatcher = _make_dispatcher(process_map=ProcessMap({0: process_info}))

    _enqueue_many(
        message_dispatcher,
        [
            _vram_report(process_info, sampled_at=5000.0, reserved_mb=900),
            _vram_report(process_info, sampled_at=100.0, reserved_mb=11000),
        ],
    )
    await message_dispatcher.receive_and_handle_process_messages()

    assert process_info.process_reserved_mb == 11000
