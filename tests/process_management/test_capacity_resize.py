"""Production control boundaries for capacity increases on a drained worker."""

from __future__ import annotations

import asyncio
import multiprocessing
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from horde_worker_regen.process_management.ipc.inference_gate import ResizableInferenceGate
from horde_worker_regen.process_management.ipc.supervisor_channel import SupervisorCommand, SupervisorControlMessage
from horde_worker_regen.process_management.jobs import alchemy_popper
from tests.process_management.conftest import make_job_pop_response, make_testable_process_manager
from tests.process_management.jobs.test_job_popping import _make_popper, _make_process_map_with_available_processes


def test_capacity_change_requires_pause_and_returns_correlated_refusal() -> None:
    """An active intake must keep its original gate and concurrency ceiling."""
    manager = make_testable_process_manager()
    manager._state.supervisor_paused = False
    original = manager._runtime_config.max_threads_ceiling
    manager._apply_resize_capacity(
        SupervisorControlMessage(
            command=SupervisorCommand.RESIZE_CAPACITY,
            device_index=0,
            target_threads=2,
            request_id="request",
        )
    )
    assert manager._capacity_change is not None
    assert not manager._capacity_change.accepted
    assert manager._capacity_change.request_id == "request"
    assert manager._runtime_config.max_threads_ceiling == original


def test_paused_capacity_growth_uses_normal_lifecycle_and_preserves_existing_gate() -> None:
    """A drained change updates shared capacity and uses existing process scaling."""
    manager = make_testable_process_manager()
    manager._state.supervisor_paused = True
    gate = ResizableInferenceGate(1, ctx=multiprocessing.get_context("spawn"))
    manager._card_runtimes[0] = replace(manager._card_runtimes[0], inference_semaphore=gate, total_vram_mb=24576)
    manager._process_lifecycle.scale_inference_processes = Mock(return_value=3)
    manager._apply_resize_capacity(
        SupervisorControlMessage(
            command=SupervisorCommand.RESIZE_CAPACITY,
            device_index=0,
            target_threads=2,
        )
    )
    assert manager._capacity_change is not None and manager._capacity_change.accepted
    assert manager._card_runtimes[0].inference_semaphore is gate
    assert gate.capacity == 2
    assert manager._runtime_config.max_threads_ceiling >= 2
    assert gate.acquire(block=False) and gate.acquire(block=False)
    assert not gate.acquire(block=False)
    gate.release()
    gate.release()
    manager._process_lifecycle.scale_inference_processes.assert_called_once()


def test_held_permit_rejects_change_and_work_can_continue() -> None:
    """A refused change must leave the current capacity usable after the holder finishes."""
    manager = make_testable_process_manager()
    manager._state.supervisor_paused = True
    gate = ResizableInferenceGate(1, ctx=multiprocessing.get_context("spawn"))
    manager._card_runtimes[0] = replace(manager._card_runtimes[0], inference_semaphore=gate)
    gate.acquire()
    manager._apply_resize_capacity(
        SupervisorControlMessage(
            command=SupervisorCommand.RESIZE_CAPACITY,
            device_index=0,
            target_threads=3,
        )
    )
    assert manager._capacity_change is not None and not manager._capacity_change.accepted
    assert gate.capacity == 1
    gate.release()
    assert gate.acquire(block=False)
    gate.release()


@pytest.mark.parametrize("annotation", [True, False], ids=["annotation", "strip"])
async def test_resize_waits_for_utility_work_through_submit(annotation: bool) -> None:
    """A utility handoff must never expose a drained worker, even with no inference children."""
    manager = make_testable_process_manager()
    manager._state.supervisor_paused = True
    gate = ResizableInferenceGate(1, ctx=multiprocessing.get_context("spawn"))
    card = replace(manager._card_runtimes[0], inference_semaphore=gate, total_vram_mb=24576)
    manager._card_runtimes[0] = card
    controller = Mock(has_outstanding_grants=False)
    manager._clearance_controllers[0] = controller
    scale = Mock(return_value=3)
    manager._process_lifecycle.scale_inference_processes = scale
    ceiling = manager._runtime_config.max_threads_ceiling
    effective = manager._runtime_config.effective_max_threads
    command = SupervisorControlMessage(
        command=SupervisorCommand.RESIZE_CAPACITY, device_index=0, target_threads=2, request_id="utility"
    )

    def assert_held() -> None:
        manager._apply_resize_capacity(command)
        result = manager._capacity_change
        assert result is not None and result.request_id == "utility" and result.retryable and not result.accepted
        assert manager._card_runtimes[0] is card
        assert gate.capacity == gate.get_value() == 1
        assert manager._runtime_config.max_threads_ceiling == ceiling
        assert manager._runtime_config.effective_max_threads == effective
        controller.resize_slots.assert_not_called()
        scale.assert_not_called()

    tracker = manager._job_tracker
    job = make_job_pop_response()
    assert job.id_ is not None
    info = await tracker.record_popped_job(job)
    assert_held()
    if annotation:
        assert tracker.move_to_pending_annotation(job.id_, process_id=7)
        assert_held()
        assert tracker.resolve_annotation(job.id_, None)
        assert_held()
        tracker.handle_job_fault_now(job, retryable=False)
    else:
        await tracker.mark_inference_started(job)
        assert await tracker.queue_for_strip(info, from_post_processing=False)
        assert_held()
        await tracker.fault_post_inference_job(info, reason="strip failed")

    tracker.note_submit_in_flight(info)
    assert_held()
    await tracker.finalize_submitted(info)
    controller.has_outstanding_grants = True
    assert_held()
    controller.has_outstanding_grants = False
    manager._apply_resize_capacity(command)
    assert manager._capacity_change is not None and manager._capacity_change.accepted
    controller.resize_slots.assert_called_once()
    assert gate.capacity == 2


async def test_resize_waits_for_image_pop_and_source_preparation() -> None:
    """The API and media download can yield to a pause before the tracker sees the job."""
    manager = make_testable_process_manager()
    gate = ResizableInferenceGate(1, ctx=multiprocessing.get_context("spawn"))
    manager._card_runtimes[0] = replace(manager._card_runtimes[0], inference_semaphore=gate)
    job = make_job_pop_response()
    reasons = []

    async def pause_during_pop(*args: object) -> object:
        manager._state.supervisor_paused = True
        reasons.append(manager._resize_capacity_refusal(0, 2))
        return job

    popper = _make_popper(
        state=manager._state,
        job_tracker=manager._job_tracker,
        process_map=_make_process_map_with_available_processes(),
        horde_client_session=Mock(submit_request=AsyncMock(side_effect=pause_during_pop)),
    )
    popper._source_image_downloader.download_source_images = AsyncMock(side_effect=pause_during_pop)
    await popper.api_job_pop(urgent=True)
    assert reasons == ["an image or alchemy pop is still in flight"] * 2
    assert manager._state.capacity_pops_in_flight == 0
    assert manager._job_tracker.num_jobs_total == 1
    assert manager._resize_capacity_refusal(0, 2) == "accepted image or alchemy work has not finalized"


@pytest.mark.parametrize("cancelled", [True, False])
async def test_resize_overlapping_alchemy_pop(monkeypatch: pytest.MonkeyPatch, cancelled: bool) -> None:
    """An alchemy request can end in cancellation or hand a form off for fault submission."""
    manager = make_testable_process_manager(alchemist=True)
    gate = ResizableInferenceGate(1, ctx=multiprocessing.get_context("spawn"))
    manager._card_runtimes[0] = replace(manager._card_runtimes[0], inference_semaphore=gate)
    coordinator = manager._alchemy_coordinator
    monkeypatch.setattr(coordinator, "_should_pop", lambda: True)
    monkeypatch.setattr(alchemy_popper, "expand_offered_forms", lambda *_args, **_kwargs: ["nsfw"])
    coordinator.bridge_data.priority_usernames = []

    async def pause_during_pop(*args: object) -> object:
        manager._state.supervisor_paused = True
        assert manager._state.capacity_pops_in_flight == 2
        if cancelled:
            raise asyncio.CancelledError
        return Mock(forms=[Mock(id_="form", form="nsfw", source_image="source", r2_upload=None)])

    reasons = []

    async def failed_source(source: str) -> bytes:
        reasons.append(manager._resize_capacity_refusal(0, 2))
        raise OSError("source download failed")

    coordinator._api_sessions = Mock()
    coordinator._api_sessions.require_horde_client_session.return_value.submit_request = AsyncMock(
        side_effect=pause_during_pop
    )
    monkeypatch.setattr(coordinator, "_download_source_image", failed_source)
    with manager._state.track_capacity_pop():
        if cancelled:
            with pytest.raises(asyncio.CancelledError):
                await coordinator.api_alchemy_pop()
        else:
            await coordinator.api_alchemy_pop()
            assert reasons == ["an image or alchemy pop is still in flight"]
        assert manager._resize_capacity_refusal(0, 2) == "an image or alchemy pop is still in flight"
    assert manager._state.alchemy_forms_in_flight == coordinator.num_in_flight == int(not cancelled)
    if cancelled:
        assert manager._resize_capacity_refusal(0, 2) is None
    else:
        assert manager._resize_capacity_refusal(0, 2) == "accepted image or alchemy work has not finalized"
