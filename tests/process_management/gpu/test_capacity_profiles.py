"""How unequal image cards respond to live controls and configuration reloads."""

from __future__ import annotations

import multiprocessing
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from horde_sdk import RequestErrorResponse

from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.process_management.ipc.inference_gate import ResizableInferenceGate
from horde_worker_regen.process_management.ipc.supervisor_channel import SupervisorCommand, SupervisorControlMessage
from tests.process_management.conftest import make_test_mp_primitives, make_testable_process_manager
from tests.process_management.gpu.test_multi_gpu_pools import _system_resources
from tests.process_management.jobs.test_job_popping import _make_popper, _make_process_map_with_available_processes


async def test_unequal_caps_through_live_controls_and_reload() -> None:
    """A live reduction affects sampling while the pop advertises provisioned threads."""
    config = reGenBridgeData.model_validate(
        {
            "api_key": "0" * 22,
            "models_to_load": ["stable_diffusion", "modelB"],
            "max_threads": 2,
            "queue_size": 1,
            "gpu_sampling_lease_enabled": True,
            "gpu_overrides": {0: {"max_threads": 1}, 1: {"max_threads": 4}},
        }
    )
    primitives = make_test_mp_primitives((0, 1))
    gate = ResizableInferenceGate(3, ctx=multiprocessing.get_context("spawn"))
    primitives.inference_semaphores[0] = gate
    manager = make_testable_process_manager(
        bridge_data=config,  # type: ignore[arg-type]
        system_resources=replace(_system_resources((0, 48, "cuda"), (1, 48, "cuda")), total_ram_bytes=192 * 1024**3),
        mp_primitives=primitives,
    )
    manager._process_lifecycle.scale_inference_processes = Mock()
    manager._download_coordinator.reconcile_downloads = Mock()

    async def capture() -> tuple[int, ...]:
        session = Mock()
        session.submit_request = AsyncMock(return_value=RequestErrorResponse(message="no jobs"))
        popper = _make_popper(
            process_map=_make_process_map_with_available_processes(),
            horde_client_session=session,
            bridge_data=manager.bridge_data,  # type: ignore[arg-type]
            card_runtimes=manager._card_runtimes,
        )
        popper._runtime_config = manager._runtime_config
        await popper.api_job_pop(urgent=True)
        session.submit_request.assert_awaited_once()
        small, large = manager._build_card_snapshots()
        snapshot = manager._inference_scheduler.snapshot()
        for card in (small, large):
            assert card.live_max_concurrent_inference == snapshot.cards[card.device_index].max_concurrent_inference
        return (
            session.submit_request.call_args.args[0].threads,
            gate.capacity,
            manager._clearance_controllers[0].effective_slot_cap,
            manager._clearance_controllers[1].effective_slot_cap,
            small.target_process_count,
            manager._inference_scheduler.worker_wide_concurrency_ceiling(),
            manager._job_popper._card_job_budget(0),
            small.max_concurrent_inference,
            large.max_concurrent_inference,
            manager._build_worker_state_snapshot().config.max_threads,
        )

    initial = await capture()
    assert manager._capacity_workload_settings().card_profiles[0].provisioned_threads == 2
    manager._apply_set_concurrency(target_threads=1, target_processes=None)
    lowered = await capture()
    manager._state.supervisor_paused = True
    manager._apply_resize_capacity(
        SupervisorControlMessage(
            command=SupervisorCommand.RESIZE_CAPACITY,
            device_index=0,
            target_threads=3,
        )
    )
    assert manager._capacity_change is not None and manager._capacity_change.accepted
    resized = await capture()
    manager._apply_reloaded_bridge_data(config.model_copy(update={"stats_output_frequency": 31}))
    reloaded = await capture()
    manager._restart_card_earning_window_if_changed()
    restart = manager._build_worker_state_snapshot().card_earning.last_restart
    assert restart is not None and restart.changed_settings == ["card_profiles"]
    assert manager._capacity_workload_settings().card_profiles[0].provisioned_threads == 3
    # Wire threads, small gate, small and large lease limits, small process target,
    # scheduler total, small job budget, provisioned limits, supervisor's global value.
    assert [initial, lowered, resized, reloaded] == [
        (6, 3, 1, 4, 3, 5, 2, 2, 4, 2),
        (6, 3, 1, 3, 3, 4, 2, 2, 4, 1),
        (7, 4, 3, 4, 4, 7, 4, 3, 4, 4),
        (7, 4, 1, 4, 4, 5, 2, 3, 4, 2),
    ]


def test_explicit_lease_slots_still_limit_a_larger_override() -> None:
    """A per-card dispatch limit cannot raise an explicitly smaller grant limit."""
    config = reGenBridgeData.model_validate(
        {
            "api_key": "0" * 22,
            "models_to_load": ["stable_diffusion", "modelB"],
            "max_threads": 2,
            "gpu_sampling_lease_enabled": True,
            "gpu_sampling_lease_slots": 1,
            "gpu_overrides": {1: {"max_threads": 4}},
        }
    )
    manager = make_testable_process_manager(
        bridge_data=config,  # type: ignore[arg-type]
        system_resources=_system_resources((0, 48, "cuda"), (1, 48, "cuda")),
        mp_primitives=make_test_mp_primitives((0, 1)),
    )
    assert manager._inference_scheduler.worker_wide_concurrency_ceiling() == 6
    assert manager._clearance_controllers[1].effective_slot_cap == 1
    manager._apply_set_concurrency(target_threads=1, target_processes=None)
    assert manager._inference_scheduler.worker_wide_concurrency_ceiling() == 4
    assert manager._clearance_controllers[1].effective_slot_cap == 1
