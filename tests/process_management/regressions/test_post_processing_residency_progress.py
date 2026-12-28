"""Forward-progress contracts between whole-card residency and post-processing admission."""

from __future__ import annotations

import time
from unittest.mock import Mock

from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse

from horde_worker_regen.process_management.ipc.messages import HordeImageResult, HordeProcessState, ModelLoadState
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.resources.reclaim_ladder import (
    teardown_verification_settle_seconds,
    verification_settle_seconds,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import _MIN_HOLD_SECONDS
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_process_info,
    make_testable_process_manager,
    track_popped_job_async,
)
from tests.process_management.regressions.test_whole_card_grant_and_dispatch_gate import (
    _CARD16_TOTAL_MB,
    _FLUX16_ESTABLISH_FREE_NOW_MB,
    _FLUX_ESTABLISH_RESERVE_MB,
    _FLUX_MODEL,
    _FLUX_WEIGHTS_MB,
    _SDXL_A,
    _bridge_data,
    _forecast_16gb,
)
from tests.process_management.scheduling.test_inference_scheduling import _make_inference_scheduler
from tests.process_management.workers import test_post_process_orchestration as post_process_tests


def _scheduler_with_active_residency(
    *,
    job_tracker: JobTracker,
    established_seconds_ago: float = _MIN_HOLD_SECONDS + 1.0,
) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse]:
    """Build a held residency with an idle holder and an idle process for another model.

    The residency is aged past its minimum hold by default, so the contracts under test are the cooldown's
    and the lane's rather than the churn floor's; a caller wanting a fresh grant passes a smaller age.
    """
    holder = make_mock_process_info(
        1,
        model_name=_FLUX_MODEL,
        state=HordeProcessState.WAITING_FOR_JOB,
    )
    other = make_mock_process_info(
        2,
        model_name=_SDXL_A,
        state=HordeProcessState.WAITING_FOR_JOB,
    )
    for process in (holder, other):
        process.total_vram_mb = _CARD16_TOTAL_MB
        process.vram_usage_mb = 1200

    process_map = ProcessMap({1: holder, 2: other})
    model_map = HordeModelMap(root={})
    model_map.update_entry(
        horde_model_name=_FLUX_MODEL,
        load_state=ModelLoadState.LOADED_IN_VRAM,
        process_id=1,
    )
    model_map.update_entry(
        horde_model_name=_SDXL_A,
        load_state=ModelLoadState.LOADED_IN_VRAM,
        process_id=2,
    )
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        horde_model_map=model_map,
        bridge_data=_bridge_data(
            whole_card_residency_cooldown_seconds=45,
            whole_card_residency_safety_off_gpu=True,
        ),
        max_concurrent=1,
        max_inference=2,
    )
    holder_job = make_job_pop_response(_FLUX_MODEL)
    scheduler._whole_card_ledger.record_grant(
        None,
        model=_FLUX_MODEL,
        forecast=_forecast_16gb(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=_FLUX_ESTABLISH_RESERVE_MB,
            free_now_mb=_FLUX16_ESTABLISH_FREE_NOW_MB,
            wants_whole_card=True,
        ),
        cooldown_until=time.time() + 45,
        now=time.time() - established_seconds_ago,
    )
    return scheduler, holder_job


async def test_drained_residency_yields_to_ready_different_model_head() -> None:
    """A speculative cooldown must not park a ready queue head for another resident model."""
    tracker = JobTracker()
    scheduler, _holder_job = _scheduler_with_active_residency(job_tracker=tracker)
    next_job = make_job_pop_response(_SDXL_A)
    await track_popped_job_async(tracker, next_job)

    scheduler._restore_siblings_after_whole_card()

    assert scheduler.is_whole_card_residency_active() is False
    assert await scheduler.start_inference() is True
    assert next_job in tracker.jobs_in_progress


async def test_a_fresh_residency_is_not_released_early_for_a_ready_different_model_head() -> None:
    """The preemption that shortens a cooldown must not undo a teardown the worker only just paid for.

    Releasing respawns every sibling the establishment stopped and cycles safety back on-GPU, and the next
    heavy head pays the teardown again, so a residency preempted seconds after it was granted turns an
    alternating heavy/light queue into a continuous pool rebuild. The minimum hold denies the preemption
    until the actuation has been amortized, and then allows it.
    """
    tracker = JobTracker()
    scheduler, _holder_job = _scheduler_with_active_residency(job_tracker=tracker, established_seconds_ago=1.0)
    next_job = make_job_pop_response(_SDXL_A)
    await track_popped_job_async(tracker, next_job)

    scheduler._restore_siblings_after_whole_card()
    assert scheduler.is_whole_card_residency_active() is True, "a fresh grant must survive the ready head"

    scheduler._whole_card_ledger.state_for(None).min_hold_until = time.time() - 1.0
    scheduler._restore_siblings_after_whole_card()
    assert scheduler.is_whole_card_residency_active() is False, "past the floor the ready head preempts again"


async def test_residency_release_keeps_safety_off_until_pending_post_processing_drains() -> None:
    """Releasing a drained lease must not consume the room needed by accepted downstream work."""
    tracker = JobTracker()
    scheduler, _holder_job = _scheduler_with_active_residency(job_tracker=tracker)
    post_process_job = HordeJobInfo(
        sdk_api_job_info=make_job_pop_response(_FLUX_MODEL, post_processing=["RealESRGAN_x4plus"]),
        job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
        state=GENERATION_STATE.ok,
        time_popped=time.time(),
    )
    await tracker.queue_for_post_processing(post_process_job)
    scheduler._whole_card_ledger.state_for(None).cooldown_until = time.time() - 1
    scheduler._process_lifecycle.restore_safety_on_gpu = Mock(return_value=True)

    scheduler._restore_siblings_after_whole_card()

    assert scheduler.is_whole_card_residency_active() is False
    scheduler._process_lifecycle.restore_safety_on_gpu.assert_not_called()


async def test_post_processing_admission_applies_remaining_safety_reclaim(monkeypatch: object) -> None:
    """A deferred lane head applies the arbiter's safety reclaim when no idle model remains to evict."""
    monkeypatch.setattr(  # type: ignore[attr-defined]
        post_process_tests.post_process_orchestrator_module,
        "predict_job_post_processing_vram_mb",
        lambda *_args, **_kwargs: 6429.0,
    )
    process_manager = make_testable_process_manager(
        enable_vram_budget=True,
        safety_on_gpu=True,
        whole_card_residency_safety_off_gpu=True,
        post_processing_lane_enabled=True,
        vram_reserve_mb=1596,
        ram_reserve_mb=8192,
        device_free_mb=5000.0,
    )
    lane = post_process_tests._make_lane_process()
    safety = make_mock_process_info(
        8,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    idle_inference = make_mock_process_info(
        9,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
    )
    for process in (lane, safety, idle_inference):
        process.total_vram_mb = _CARD16_TOTAL_MB
        process.vram_usage_mb = 0
        process.process_reserved_mb = 0
        process.process_allocated_mb = 0
    safety.process_reserved_mb = 3000
    safety.process_allocated_mb = 3000
    process_manager._process_map.clear()
    process_manager._process_map.update({7: lane, 8: safety, 9: idle_inference})

    job_info = post_process_tests._make_pp_job_info(["RealESRGAN_x4plus"])
    await process_manager._job_tracker.queue_for_post_processing(job_info)
    clock = [1000.0]
    process_manager._post_process_orchestrator._clock = lambda: clock[0]
    process_manager._begin_vram_arbiter_cycle()

    await process_manager.start_post_processing()

    # A lane head climbs the plan one verified rung per settle: the idle slot's cache release comes first, so
    # the safety rung is not reached on the first deferral tick.
    assert job_info in process_manager._job_tracker.jobs_pending_post_processing
    assert process_manager._process_lifecycle.is_safety_gpu_paused is False

    for _ in range(3):
        if process_manager._process_lifecycle.is_safety_gpu_paused:
            break
        clock[0] += verification_settle_seconds() + 1.0
        process_manager._begin_vram_arbiter_cycle()
        await process_manager.start_post_processing()

    assert job_info in process_manager._job_tracker.jobs_pending_post_processing
    assert process_manager._process_lifecycle.is_safety_gpu_paused is True


async def _deferred_chain_beside_on_card_safety(
    monkeypatch: object,
    *,
    sampler_in_denoise: bool,
) -> tuple[object, HordeJobInfo, list[float]]:
    """Queue a chain that only the safety move can fit, beside an inference lane that may be sampling."""
    monkeypatch.setattr(  # type: ignore[attr-defined]
        post_process_tests.post_process_orchestrator_module,
        "predict_job_post_processing_vram_mb",
        lambda *_args, **_kwargs: 6429.0,
    )
    process_manager = make_testable_process_manager(
        enable_vram_budget=True,
        safety_on_gpu=True,
        whole_card_residency_safety_off_gpu=True,
        post_processing_lane_enabled=True,
        vram_reserve_mb=1596,
        ram_reserve_mb=8192,
        device_free_mb=5000.0,
    )
    lane = post_process_tests._make_lane_process()
    safety = make_mock_process_info(
        8,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    inference = make_mock_process_info(
        9,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
    )
    for process in (lane, safety, inference):
        process.total_vram_mb = _CARD16_TOTAL_MB
        process.vram_usage_mb = 0
        process.process_reserved_mb = 0
        process.process_allocated_mb = 0
    safety.process_reserved_mb = 3000
    safety.process_allocated_mb = 3000
    monkeypatch.setattr(inference, "is_sampling_owned_job", lambda: sampler_in_denoise)  # type: ignore[attr-defined]
    process_manager._process_map.clear()
    process_manager._process_map.update({7: lane, 8: safety, 9: inference})

    job_info = post_process_tests._make_pp_job_info(["RealESRGAN_x4plus"])
    await process_manager._job_tracker.queue_for_post_processing(job_info)
    clock = [1000.0]
    process_manager._post_process_orchestrator._clock = lambda: clock[0]
    return process_manager, job_info, clock


async def test_post_processing_admission_withholds_the_safety_move_while_a_sampler_can_finish(
    monkeypatch: object,
) -> None:
    """A deficit beside a lane in its denoise loop closes when that job ends, so safety stays on the card."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch, sampler_in_denoise=True
    )

    elapsed = 0.0
    while elapsed + verification_settle_seconds() + 1.0 < teardown_verification_settle_seconds():
        process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
        await process_manager.start_post_processing()  # type: ignore[attr-defined]
        clock[0] += verification_settle_seconds() + 1.0
        elapsed += verification_settle_seconds() + 1.0

    assert job_info in process_manager._job_tracker.jobs_pending_post_processing  # type: ignore[attr-defined]
    assert process_manager._process_lifecycle.is_safety_gpu_paused is False  # type: ignore[attr-defined]


async def test_post_processing_admission_moves_safety_once_the_deficit_outlasts_the_settle(
    monkeypatch: object,
) -> None:
    """Samplers that follow one another do not hold the move back past the teardown settle."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch, sampler_in_denoise=True
    )
    process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
    await process_manager.start_post_processing()  # type: ignore[attr-defined]
    assert process_manager._process_lifecycle.is_safety_gpu_paused is False  # type: ignore[attr-defined]

    clock[0] += teardown_verification_settle_seconds()
    for _ in range(3):
        if process_manager._process_lifecycle.is_safety_gpu_paused:  # type: ignore[attr-defined]
            break
        process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
        await process_manager.start_post_processing()  # type: ignore[attr-defined]
        clock[0] += verification_settle_seconds() + 1.0

    assert job_info in process_manager._job_tracker.jobs_pending_post_processing  # type: ignore[attr-defined]
    assert process_manager._process_lifecycle.is_safety_gpu_paused is True  # type: ignore[attr-defined]


async def test_post_processing_admission_moves_safety_at_once_with_no_sampler_on_the_card(
    monkeypatch: object,
) -> None:
    """With no lane sampling, nothing returns the room by itself, so the move is not held back."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch,
        sampler_in_denoise=False,
    )

    for _ in range(3):
        if process_manager._process_lifecycle.is_safety_gpu_paused:  # type: ignore[attr-defined]
            break
        process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
        await process_manager.start_post_processing()  # type: ignore[attr-defined]
        clock[0] += verification_settle_seconds() + 1.0

    assert clock[0] - 1000.0 < teardown_verification_settle_seconds() + verification_settle_seconds() + 1.0
    assert job_info in process_manager._job_tracker.jobs_pending_post_processing  # type: ignore[attr-defined]
    assert process_manager._process_lifecycle.is_safety_gpu_paused is True  # type: ignore[attr-defined]


async def test_post_processing_admission_does_not_hold_the_safety_move_into_the_chain_fault(
    monkeypatch: object,
) -> None:
    """A chain first refused late in its admission patience gets the move at once, sampler or not."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch, sampler_in_denoise=True
    )
    orchestrator_module = post_process_tests.post_process_orchestrator_module
    waited = orchestrator_module._ADMISSION_PATIENCE_SECONDS - 2 * teardown_verification_settle_seconds()
    process_manager._post_process_orchestrator._deferrals[str(job_info.sdk_api_job_info.id_)] = (  # type: ignore[attr-defined]
        orchestrator_module._DeferralRecord(first_deferred_at=clock[0] - waited, last_logged_at=clock[0])
    )

    moved_after: float | None = None
    for _ in range(3):
        process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
        await process_manager.start_post_processing()  # type: ignore[attr-defined]
        if process_manager._process_lifecycle.is_safety_gpu_paused:  # type: ignore[attr-defined]
            moved_after = clock[0] - 1000.0
            break
        clock[0] += verification_settle_seconds() + 1.0

    assert job_info in process_manager._job_tracker.jobs_pending_post_processing  # type: ignore[attr-defined]
    assert moved_after is not None
    assert moved_after < teardown_verification_settle_seconds()


async def test_a_held_safety_move_does_not_start_the_idle_reclaim_sweep(
    monkeypatch: object,
) -> None:
    """The held rung stays on the plan, so the sweep kept for a chain without a plan is not requested."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch, sampler_in_denoise=True
    )
    sweeps: list[object] = []
    monkeypatch.setattr(  # type: ignore[attr-defined]
        process_manager._post_process_orchestrator,  # type: ignore[attr-defined]
        "_request_vram_reclaim",
        lambda *args, **_kwargs: sweeps.append(args) or False,
    )

    process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
    await process_manager.start_post_processing()  # type: ignore[attr-defined]

    assert job_info in process_manager._job_tracker.jobs_pending_post_processing  # type: ignore[attr-defined]
    assert process_manager._process_lifecycle.is_safety_gpu_paused is False  # type: ignore[attr-defined]
    assert sweeps == []


async def test_a_tick_that_only_holds_the_safety_move_is_not_recorded_as_a_reclaim_attempt(
    monkeypatch: object,
) -> None:
    """A recorded attempt enables the service-lane borrow, so a tick that ran no rung does not record one."""
    process_manager, job_info, clock = await _deferred_chain_beside_on_card_safety(
        monkeypatch, sampler_in_denoise=True
    )
    process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
    await process_manager.start_post_processing()  # type: ignore[attr-defined]
    record = process_manager._post_process_orchestrator._deferrals[str(job_info.sdk_api_job_info.id_)]  # type: ignore[attr-defined]
    record.admission_reclaim_attempted = False
    record.reclaim_requested = False

    clock[0] += verification_settle_seconds() + 1.0
    process_manager._begin_vram_arbiter_cycle()  # type: ignore[attr-defined]
    await process_manager.start_post_processing()  # type: ignore[attr-defined]

    assert process_manager._process_lifecycle.is_safety_gpu_paused is False  # type: ignore[attr-defined]
    assert record.admission_reclaim_attempted is False
    assert record.reclaim_requested is False
