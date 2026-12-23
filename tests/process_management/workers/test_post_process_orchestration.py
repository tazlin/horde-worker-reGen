"""Tests for the dedicated post-processing lane: dispatch, result handling, recovery, and chain parity."""

from __future__ import annotations

import time
from unittest.mock import Mock

import pytest
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.generation_parameters.alchemy.consts import is_strip_background_form
from horde_sdk.worker.chaining import CHAIN_NODE_STATE

from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeImageResult,
    HordePostProcessControlMessage,
    HordePostProcessResultMessage,
    HordeProcessState,
    ModelLoadState,
)
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import PostProcessingFaultCause
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import PauseOwner
from horde_worker_regen.process_management.process_manager import HordeWorkerProcessManager
from horde_worker_regen.process_management.resources import reclaim_ladder as reclaim_ladder_module
from horde_worker_regen.process_management.resources.vram_arbiter import (
    ActuatorCommand,
    ActuatorCommandKind,
    DeviceVramState,
    MeasuredVramSnapshot,
)
from horde_worker_regen.process_management.scheduling.clearance_lease import ClearanceController, GrantState
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from horde_worker_regen.process_management.scheduling.workload_flow import POST_PROCESS_RESERVE_FLOW
from horde_worker_regen.process_management.workers import post_process_orchestrator as post_process_orchestrator_module
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_process_info,
    make_testable_process_manager,
    track_popped_job_async,
)


def _make_pp_job_info(post_processing: list[str] | None = None) -> HordeJobInfo:
    """Build a HordeJobInfo for a job requesting post-processing, carrying one raw image result."""
    job = make_job_pop_response(post_processing=post_processing or ["RealESRGAN_x4plus"])
    return HordeJobInfo(
        sdk_api_job_info=job,
        job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
        state=GENERATION_STATE.ok,
        censored=False,
        time_popped=time.time(),
    )


def _mark_on_card(process_manager: HordeWorkerProcessManager, *, model: str, process_id: int) -> None:
    """Record ``model`` as in VRAM on ``process_id``, since only an on-card copy is an eviction candidate."""
    process_manager._horde_model_map.update_entry(
        model, load_state=ModelLoadState.LOADED_IN_VRAM, process_id=process_id
    )


def _make_lane_process(process_id: int = 7) -> Mock:
    return make_mock_process_info(
        process_id,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.POST_PROCESS,
    )


class _TwoRungRig:
    """A full card whose PP plan is the idle slot's cache release, then the coldest-resident eviction."""

    def __init__(
        self,
        *,
        process_manager: HordeWorkerProcessManager,
        actuator: Mock,
        lane: HordeProcessInfo,
        job_info: HordeJobInfo,
        clock: list[float],
    ) -> None:
        self.process_manager = process_manager
        self.orchestrator = process_manager._post_process_orchestrator
        self.actuator = actuator
        self.lane = lane
        self.job_info = job_info
        self.clock = clock

    @classmethod
    async def build(
        cls,
        monkeypatch: object,
        *,
        enable_vram_budget: bool,
        release_acts: bool = True,
    ) -> _TwoRungRig:
        """Seat the lane and one idle resident, price a 4000 MB chain on a full card, and queue the job."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 4000.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=enable_vram_budget, vram_reserve_mb=1500)
        actuator = Mock()
        actuator.release_cache.return_value = release_acts
        actuator.evict_coldest_idle_model.return_value = True
        orchestrator = process_manager._post_process_orchestrator
        orchestrator._vram_actuator = actuator
        clock = [100.0]
        orchestrator._clock = lambda: clock[0]
        lane = _make_lane_process()
        idle_inference = make_mock_process_info(3, model_name="cold-model", state=HordeProcessState.WAITING_FOR_JOB)
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane, 3: idle_inference})
        _mark_on_card(process_manager, model="cold-model", process_id=3)
        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)
        rig = cls(process_manager=process_manager, actuator=actuator, lane=lane, job_info=job_info, clock=clock)
        rig.install_card(device_free_mb=2000.0)
        return rig

    def install_card(self, *, device_free_mb: float) -> None:
        """Freeze a 24 GB card with ``device_free_mb`` free and the idle slot 3 into the arbiter."""
        card = DeviceVramState(
            total_vram_mb=24000.0,
            baseline_mb=0.0,
            committed_vram_mb=0.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            device_free_mb=device_free_mb,
            idle_process_ids=frozenset({3}),
        )
        self.process_manager._vram_arbiter.begin_cycle(
            MeasuredVramSnapshot(devices={self.lane.device_index or 0: card}),
        )

    def assert_one_eviction_for_the_chain(self) -> None:
        """Assert one single-step eviction on the lane's card, carrying the chain's shortfall.

        The 4000 MB chain against the 2000 MB free card lacks at least the difference, since the noise margin
        only adds to it.
        """
        self.actuator.evict_coldest_idle_model.assert_called_once()
        call = self.actuator.evict_coldest_idle_model.call_args
        assert call.args == (self.lane.device_index,)
        assert call.kwargs["shortfall_mb"] >= 4000.0 - 2000.0


class TestStartPostProcessing:
    """Dispatch of pending post-processing jobs to the lane."""

    async def test_no_pending_jobs_returns_early(self) -> None:
        """With nothing queued, the orchestrator does nothing."""
        process_manager = make_testable_process_manager()
        await process_manager.start_post_processing()

    async def test_no_lane_process_leaves_job_pending(self) -> None:
        """A queued job requests lane startup and stays pending until a lane is available."""
        process_manager = make_testable_process_manager()
        process_manager._process_lifecycle.start_post_process_processes = Mock(return_value=False)  # type: ignore[method-assign]
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        process_manager._process_lifecycle.start_post_process_processes.assert_called_once()
        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info not in process_manager._job_tracker.jobs_being_post_processed

    async def test_absent_lane_ages_job_out_to_no_image_fault(self) -> None:
        """With no lane process (and no deliberate pause), a pending job's patience clock starts.

        The orchestrator asks lifecycle to restore the lane, but if the lane still is not present after that
        request the job must age out rather than wait forever. Once the patience window elapses the job is
        reported faulted without images so the horde reissues it to another worker.
        """
        process_manager = make_testable_process_manager()
        process_manager._process_lifecycle.start_post_process_processes = Mock(return_value=False)  # type: ignore[method-assign]
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()
        orchestrator = process_manager._post_process_orchestrator
        key = str(job_info.sdk_api_job_info.id_)
        assert key in orchestrator._deferrals

        # Push the record past the patience window: the next pass must fault the job without images.
        orchestrator._deferrals[key].first_deferred_at -= (
            post_process_orchestrator_module._ADMISSION_PATIENCE_SECONDS + 1.0
        )
        await process_manager.start_post_processing()

        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None

    async def test_breaker_disabled_pending_job_faults_without_images(self) -> None:
        """A job already queued for post-processing when the breaker flips is not left pending."""
        process_manager = make_testable_process_manager()
        process_manager._state.post_processing_disabled_by_breaker = True
        process_manager._state.post_processing_disabled_reason = "post-processing disabled by test"
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None

    async def test_breaker_trip_faults_pending_but_leaves_active_best_effort(self) -> None:
        """Already-popped PP work is bounded after the breaker flips.

        Pending jobs are faulted on the next orchestrator pass; an active lane job is left alone so it can
        finish best-effort. If it does not return, the post-processing orphan watchdog owns the bounded fault.
        """
        process_manager = make_testable_process_manager(
            post_processing_fault_threshold=1,
            post_processing_fault_window_seconds=1800,
        )
        pending_job = _make_pp_job_info()
        active_job = _make_pp_job_info()
        tracker = process_manager._job_tracker
        await tracker.queue_for_post_processing(pending_job)
        await tracker.queue_for_post_processing(active_job)
        await tracker.begin_post_processing(active_job)

        for _ in range(2):
            tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.VRAM_OVERCOMMIT)
        process_manager._apply_post_processing_fault_breaker()
        await process_manager.start_post_processing()

        assert pending_job in tracker.jobs_pending_submit
        assert pending_job.state == GENERATION_STATE.faulted
        assert pending_job.job_image_results is None
        assert active_job in tracker.jobs_being_post_processed

    async def test_whole_card_paused_lane_does_not_age_jobs_out(self) -> None:
        """During a whole-card residency pause the patience clock stays unarmed.

        A residency pause has a live restore path (the residency completion loop restarts the lane when the
        card is released), so jobs wait for the real lane rather than being immediately faulted during the
        residency window.
        """
        process_manager = make_testable_process_manager()
        process_manager._process_lifecycle._post_process_gpu_paused = True
        process_manager._process_lifecycle._post_process_pause_owner = PauseOwner.WHOLE_CARD
        process_manager._post_process_orchestrator._whole_card_residency_active = lambda: True  # type: ignore[method-assign]
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        orchestrator = process_manager._post_process_orchestrator
        assert str(job_info.sdk_api_job_info.id_) not in orchestrator._deferrals
        assert job_info in process_manager._job_tracker.jobs_pending_post_processing

    async def test_reclaim_ladder_paused_lane_arms_the_patience_clock(self) -> None:
        """A reclaim-ladder pause does NOT suppress the patience clock, so a stranded job can age out.

        Unlike a residency pause, a ladder pause has no bounded restore guarantee (the ladder only restores
        the lane if the card recovers to HEALTHY, which may never happen), so a job behind it must run the
        liveness countdown and eventually take the raw-image fallback rather than wait forever. This is the
        wedge fix: the ladder pause is owned by the ladder, and the liveness floor treats it as unservable.
        """
        process_manager = make_testable_process_manager()
        process_manager._process_lifecycle._post_process_gpu_paused = True
        process_manager._process_lifecycle._post_process_pause_owner = PauseOwner.RECLAIM_LADDER
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()
        orchestrator = process_manager._post_process_orchestrator
        key = str(job_info.sdk_api_job_info.id_)
        assert key in orchestrator._deferrals

        # Past the patience window the stranded job faults without images (the existing raw-image fallback).
        orchestrator._deferrals[key].first_deferred_at -= (
            post_process_orchestrator_module._ADMISSION_PATIENCE_SECONDS + 1.0
        )
        await process_manager.start_post_processing()
        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None

    async def test_a_deficit_lane_pause_names_the_chains_job_as_its_beneficiary(self) -> None:
        """A lane pause the chain's plan takes is booked for the chain's job, so the ladder holds it for the chain.

        Booked with no beneficiary, the HEALTHY unwind restores the lane on the next sample, which the pause
        itself produces, a lane cold start per deferral.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        orchestrator = process_manager._post_process_orchestrator
        engine = process_manager._reclaim_ladder
        engine.record_lane_pause = Mock(wraps=engine.record_lane_pause)  # type: ignore[method-assign]
        orchestrator._vram_actuator = Mock(pause_utilities_lane=Mock(return_value=True))
        verdict = Mock(
            required_actuations=(ActuatorCommand(kind=ActuatorCommandKind.PAUSE_UTILITIES_LANE, device_index=0),),
            measured=Mock(headroom_mb=None),
        )

        acted = orchestrator._execute_next_actuation(
            verdict=verdict,
            applied=set(),
            post_process_process=lane,
            now=0.0,
            job_id="job-pp",
        )

        assert acted is not None and acted.kind is ActuatorCommandKind.PAUSE_UTILITIES_LANE
        engine.record_lane_pause.assert_called_once()
        assert engine.record_lane_pause.call_args.kwargs["beneficiary"] == "job-pp"

    async def test_chain_waits_while_sampling_holds_a_tight_card(self) -> None:
        """With sampling in progress and co-residency unaffordable, the chain is not dispatched.

        Co-running a chain against active sampling on a card that cannot hold both peaks silently
        demand-pages both sides for the whole overlap; the chain waits for the card instead. The
        patience record arms so a never-idle card still ages the job out to a no-image fault.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        sampling_process = make_mock_process_info(
            3,
            model_name="AlbedoBase XL (SDXL)",
            state=HordeProcessState.INFERENCE_STARTING,
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane, 3: sampling_process})
        orchestrator = process_manager._post_process_orchestrator
        orchestrator._sampling_coresidency_check = lambda reserve_mb: False

        sampling_job = make_job_pop_response(model="AlbedoBase XL (SDXL)")
        await track_popped_job_async(process_manager._job_tracker, sampling_job)
        await process_manager._job_tracker.mark_inference_started(sampling_job, device_index=None)

        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        lane.pipe_connection.send.assert_not_called()
        assert str(job_info.sdk_api_job_info.id_) in orchestrator._deferrals

    async def test_sampling_blocked_chain_does_not_hold_back_later_fittable_work(
        self,
        monkeypatch: object,
    ) -> None:
        """A chain waiting for sampling to finish does not idle the lane when later work can share the card."""

        def _estimate_peak(job: object, _baseline_name: object) -> float:
            post_processing = getattr(getattr(job, "payload", None), "post_processing", [])
            if "RealESRGAN_x4plus" in post_processing:
                return 5000.0
            return 1000.0

        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            _estimate_peak,
        )
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        sampling_process = make_mock_process_info(
            3,
            model_name="AlbedoBase XL (SDXL)",
            state=HordeProcessState.INFERENCE_STARTING,
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane, 3: sampling_process})
        orchestrator = process_manager._post_process_orchestrator
        orchestrator._sampling_coresidency_check = lambda reserve_mb: reserve_mb < 2000.0

        sampling_job = make_job_pop_response(model="AlbedoBase XL (SDXL)")
        await track_popped_job_async(process_manager._job_tracker, sampling_job)
        await process_manager._job_tracker.mark_inference_started(sampling_job, device_index=None)

        blocked_job = _make_pp_job_info(["RealESRGAN_x4plus"])
        fittable_job = _make_pp_job_info(["CodeFormers"])
        await process_manager._job_tracker.queue_for_post_processing(blocked_job)
        await process_manager._job_tracker.queue_for_post_processing(fittable_job)

        await process_manager.start_post_processing()

        assert blocked_job in process_manager._job_tracker.jobs_pending_post_processing
        assert fittable_job in process_manager._job_tracker.jobs_being_post_processed
        assert str(blocked_job.sdk_api_job_info.id_) in orchestrator._deferrals
        assert str(fittable_job.sdk_api_job_info.id_) not in orchestrator._deferrals
        sent = lane.pipe_connection.send.call_args.args[0]
        assert sent.job_id == fittable_job.sdk_api_job_info.id_

    async def test_lane_takes_no_chain_while_it_owes_the_turn(self) -> None:
        """With the card's next turn owed to a held job, the idle lane leaves its pending chain waiting.

        The wait is queueing, so it arms no patience record, and the chain is dispatched on the first scan
        after the turn is spent.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})
        orchestrator = process_manager._post_process_orchestrator
        asked_about: list[int | None] = []
        owed = True

        def _lane_yields_turn(device_index: int | None) -> bool:
            asked_about.append(device_index)
            return owed

        orchestrator._lane_yields_turn = _lane_yields_turn

        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert asked_about == [lane.device_index]
        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        lane.pipe_connection.send.assert_not_called()
        assert str(job_info.sdk_api_job_info.id_) not in orchestrator._deferrals

        owed = False
        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_being_post_processed

    async def test_time_spent_queued_for_the_lane_is_not_counted_against_a_chain(self) -> None:
        """A chain that waited for a sampler keeps its patience while the lane yields a turn or runs a chain.

        A chain the arbiter refused on its own price keeps aging through the same stretch, so it still reaches
        its fault while other work holds the lane.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})
        orchestrator = process_manager._post_process_orchestrator
        orchestrator._lane_yields_turn = lambda _device_index: True
        clock = [100.0]
        orchestrator._clock = lambda: clock[0]

        queued = _make_pp_job_info()
        refused = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(queued)
        await process_manager._job_tracker.queue_for_post_processing(refused)
        queued_key = str(queued.sdk_api_job_info.id_)
        refused_key = str(refused.sdk_api_job_info.id_)
        orchestrator._deferrals[queued_key] = post_process_orchestrator_module._DeferralRecord(
            first_deferred_at=100.0,
            last_logged_at=100.0,
        )
        orchestrator._deferrals[refused_key] = post_process_orchestrator_module._DeferralRecord(
            first_deferred_at=100.0,
            last_logged_at=100.0,
            refused_by_arbiter=True,
        )

        await process_manager.start_post_processing()
        clock[0] += post_process_orchestrator_module._ADMISSION_PATIENCE_SECONDS + 1.0
        await process_manager.start_post_processing()

        assert queued in process_manager._job_tracker.jobs_pending_post_processing
        assert orchestrator._deferrals[queued_key].first_deferred_at == clock[0]
        assert refused not in process_manager._job_tracker.jobs_pending_post_processing
        assert refused_key not in orchestrator._deferrals

    async def test_chain_dispatches_when_coresidency_affordable(self) -> None:
        """On a card that can hold both peaks, sampling in progress does not delay the chain."""
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})
        orchestrator = process_manager._post_process_orchestrator
        orchestrator._sampling_coresidency_check = lambda reserve_mb: True

        sampling_job = make_job_pop_response(model="AlbedoBase XL (SDXL)")
        await track_popped_job_async(process_manager._job_tracker, sampling_job)
        await process_manager._job_tracker.mark_inference_started(sampling_job, device_index=None)

        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_being_post_processed

    @staticmethod
    async def _chain_behind_a_dispatched_job(grant: GrantState) -> tuple[HordeWorkerProcessManager, HordeJobInfo]:
        """A card that cannot hold the chain beside any sampling peak, one dispatched job, one pending chain.

        The dispatched job's lane is registered with the card's clearance controller in ``grant``: IDLE is a
        staged child waiting for clearance, CLEARED or SAMPLING a child the parent has released onto the card.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        sampler = make_mock_process_info(
            3, model_name="AlbedoBase XL (SDXL)", state=HordeProcessState.INFERENCE_PRIMED
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({3: sampler, 7: lane})
        controller = ClearanceController(device_index=0, slot_cap=1, tail_overlap=False)
        # The grant table is the controller's own state; a registered child reaches CLEARED only through a
        # clearance step this row does not drive.
        controller._grant_state[3] = grant
        process_manager._clearance_controllers = {0: controller}
        # The static card arithmetic admits on a card with no reported total; this row's card can hold the
        # chain beside nothing but an idle lane.
        process_manager._inference_scheduler.pp_sampling_coresidency_affordable = (  # type: ignore[method-assign]
            lambda *, sampling_peak_mb, pp_reserve_mb, device_index=None: sampling_peak_mb is None
        )
        dispatched_job = make_job_pop_response(model="AlbedoBase XL (SDXL)")
        await track_popped_job_async(process_manager._job_tracker, dispatched_job)
        await process_manager._job_tracker.mark_inference_started(dispatched_job, device_index=None)
        sampler.record_inference_ownership(dispatched_job, attempt_ordinal=1)
        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)
        return process_manager, job_info

    async def test_a_chain_is_not_held_behind_a_staged_job_awaiting_clearance(self) -> None:
        """A dispatched job whose lane holds no clearance grant does not price its peak against the chain.

        Under the clearance lease that job's clearance waits for the pending chain to drain, so holding the
        chain behind the job's sampling peak is a wait neither side ends until the child's lease-acquire
        timeout samples unpriced. The chain runs first and the card is the job's once it finishes.
        """
        process_manager, job_info = await self._chain_behind_a_dispatched_job(GrantState.IDLE)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_being_post_processed

    async def test_a_chain_is_held_behind_a_cleared_job(self) -> None:
        """A dispatched job whose lane has been cleared holds the chain, as a sampling one does."""
        process_manager, job_info = await self._chain_behind_a_dispatched_job(GrantState.CLEARED)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        assert str(job_info.sdk_api_job_info.id_) in process_manager._post_process_orchestrator._deferrals

    async def test_successful_dispatch_moves_job_and_sends_operations(self) -> None:
        """A successful dispatch moves the job to being-post-processed and sends images plus operations."""
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus", "GFPGAN"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_being_post_processed

        sent = lane.pipe_connection.send.call_args.args[0]
        assert isinstance(sent, HordePostProcessControlMessage)
        assert sent.job_id == job_info.sdk_api_job_info.id_
        assert sent.images_bytes == [b"raw-image"]
        assert sent.post_processing == ["RealESRGAN_x4plus", "GFPGAN"]

    async def test_a_dispatched_chain_retires_the_lanes_served_unload(self) -> None:
        """The chain is the lane's last command, so a sweep may ask for the chain's modules back later.

        A served VRAM unload left standing on the lane reads as one in flight to the sweep, which would then
        never unload the modules the chain loads.
        """
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_being_post_processed
        assert lane.last_control_flag == HordeControlFlag.START_POST_PROCESS

    async def test_dispatch_carries_the_jobs_facefixer_strength(self) -> None:
        """The control message sets the payload's face-fixer strength for the lane."""
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["GFPGAN"])
        job = job_info.sdk_api_job_info
        job_info.sdk_api_job_info = job.model_copy(
            update={"payload": job.payload.model_copy(update={"facefixer_strength": 0.35})},
        )
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        sent = lane.pipe_connection.send.call_args.args[0]
        assert isinstance(sent, HordePostProcessControlMessage)
        assert sent.facefixer_strength == 0.35

    async def test_strip_background_is_dropped_from_the_post_processing_lane_pass(self) -> None:
        """Background removal has no in-graph path, so only the pure-torch transforms go to the lane."""
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus", "strip_background"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        sent = lane.pipe_connection.send.call_args.args[0]
        assert isinstance(sent, HordePostProcessControlMessage)
        assert sent.post_processing == ["RealESRGAN_x4plus"]
        assert all(not is_strip_background_form(form) for form in sent.post_processing)

    async def test_successful_dispatch_reserves_estimated_post_process_vram(self, monkeypatch: object) -> None:
        """Active post-processing is charged to the shared committed-VRAM ledger until its result arrives."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 1234.0,
        )
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert process_manager._reserve_ledger.total_vram_mb() == 1234.0
        assert process_manager._reserve_ledger.total_vram_mb_excluding(POST_PROCESS_RESERVE_FLOW) == 0.0

    async def test_dispatch_defers_and_reclaims_when_post_process_peak_would_overcommit(
        self,
        monkeypatch: object,
    ) -> None:
        """An arbiter-deferred post-processing start is held after asking the scheduler to reclaim idle VRAM.

        The lane's memory admission is the VRAM arbiter's: a crafted over-committed cycle defers the chain's
        4000 MB peak, so the job stays pending, its reserve is not booked, and the one-shot idle-VRAM reclaim
        is issued.
        """
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 4000.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=True, vram_reserve_mb=1500)
        lane = _make_lane_process()
        idle_inference = make_mock_process_info(
            3,
            model_name="cold-model",
            state=HordeProcessState.WAITING_FOR_JOB,
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane, 3: idle_inference})

        # The lane's card is committed to capacity, so the arbiter defers the 4000 MB chain peak.
        over_committed = DeviceVramState(
            total_vram_mb=16000.0,
            baseline_mb=0.0,
            committed_vram_mb=16000.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
        )
        process_manager._vram_arbiter.begin_cycle(
            MeasuredVramSnapshot(devices={lane.device_index or 0: over_committed})
        )

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info not in process_manager._job_tracker.jobs_being_post_processed
        assert process_manager._reserve_ledger.total_vram_mb() == 0.0
        assert idle_inference.last_control_flag is not None
        assert lane.pipe_connection.send.call_count == 0

    async def test_post_processing_head_can_admit_against_reality_after_reclaim_exhausts(
        self,
        monkeypatch: object,
    ) -> None:
        """A PP drain-head can take the arbiter's reality admit when the card physically has room.

        The inference scheduler may be holding new sampling because this PP job needs the next drain window.
        In that state the PP request is the head of its own drain queue; pricing it as a generic non-head
        request disables the arbiter's foreign-pressure reality admit and can leave both sides waiting.
        """
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 5000.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=True, vram_reserve_mb=1500)
        lane = _make_lane_process()
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        # Capacity is (24000 - 1000) - 1200 = 21800MB. The ledger identity rejects
        # 18000 + 5000, but own committed load fits and the truthful free reading can seat the PP chain.
        foreign_pressure = DeviceVramState(
            total_vram_mb=24000.0,
            baseline_mb=1000.0,
            committed_vram_mb=18000.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            device_free_mb=8000.0,
        )
        process_manager._vram_arbiter.begin_cycle(
            MeasuredVramSnapshot(devices={lane.device_index or 0: foreign_pressure})
        )

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_being_post_processed
        assert lane.pipe_connection.send.call_count == 1

    async def test_non_fitting_chain_evicts_the_coldest_idle_resident_and_spares_the_lane(
        self,
        monkeypatch: object,
    ) -> None:
        """A deferred chain's ladder includes the coldest-resident rung and the scheduler unloads that one model.

        The idle inference slot's model is the only reclaimable tenant on the full card, so the verdict names
        the single-step eviction. It reaches the scheduler's ``evict_coldest_idle_model``, the idle resident is
        unloaded, and the post-processing lane the chain is waiting for receives nothing.
        """
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 4000.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=True, vram_reserve_mb=1500)
        scheduler = process_manager._inference_scheduler
        evict_spy = Mock(wraps=scheduler.evict_coldest_idle_model)
        scheduler.evict_coldest_idle_model = evict_spy  # type: ignore[method-assign]
        lane = _make_lane_process()
        idle_inference = make_mock_process_info(
            3,
            model_name="cold-model",
            state=HordeProcessState.WAITING_FOR_JOB,
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane, 3: idle_inference})
        _mark_on_card(process_manager, model="cold-model", process_id=3)

        full_card = DeviceVramState(
            total_vram_mb=24000.0,
            baseline_mb=0.0,
            committed_vram_mb=0.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            device_free_mb=2000.0,
        )
        process_manager._vram_arbiter.begin_cycle(MeasuredVramSnapshot(devices={lane.device_index or 0: full_card}))

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        evict_spy.assert_called_once()
        assert evict_spy.call_args.args == (lane.device_index,)
        # The 4000 MB chain against the 2000 MB free card lacks at least the difference, since noise only adds to it.
        assert evict_spy.call_args.kwargs["shortfall_mb"] >= 4000.0 - 2000.0
        assert job_info in process_manager._job_tracker.jobs_pending_post_processing
        idle_inference.pipe_connection.send.assert_called_once()
        unload_message = idle_inference.pipe_connection.send.call_args.args[0]
        assert unload_message.control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        assert unload_message.horde_model_name == "cold-model"
        lane.pipe_connection.send.assert_not_called()
        assert lane.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM

    async def test_budget_off_runs_one_acting_rung_and_dispatches_on_the_same_tick(self, monkeypatch: object) -> None:
        """With the VRAM budget off a non-fitting verdict is advisory: one rung runs and the chain dispatches.

        The plan is the idle slot's cache release, then the coldest-resident eviction. Only the cheaper rung runs,
        the job dispatches in the same pass, and no deferral record (patience clock, throttled warning) is opened.
        """
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=False)

        await rig.process_manager.start_post_processing()

        rig.actuator.release_cache.assert_called_once_with(3)
        rig.actuator.evict_coldest_idle_model.assert_not_called()
        assert rig.job_info in rig.process_manager._job_tracker.jobs_being_post_processed
        assert rig.lane.pipe_connection.send.call_count == 1
        assert rig.orchestrator._deferrals == {}
        assert rig.process_manager._reserve_ledger.total_vram_mb() == 4000.0

    async def test_deferral_climbs_one_rung_per_settle(self, monkeypatch: object) -> None:
        """The cache release runs first; the eviction waits out the settle and runs only if the job still misses."""
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=True)
        settle = reclaim_ladder_module.verification_settle_seconds()

        await rig.process_manager.start_post_processing()
        rig.actuator.release_cache.assert_called_once_with(3)
        rig.actuator.evict_coldest_idle_model.assert_not_called()

        rig.clock[0] += settle / 2
        await rig.process_manager.start_post_processing()
        rig.actuator.evict_coldest_idle_model.assert_not_called()

        rig.clock[0] += settle
        await rig.process_manager.start_post_processing()
        rig.assert_one_eviction_for_the_chain()
        rig.actuator.release_cache.assert_called_once_with(3)
        assert rig.job_info in rig.process_manager._job_tracker.jobs_pending_post_processing

    async def test_job_the_cache_release_made_fit_never_reaches_the_eviction(self, monkeypatch: object) -> None:
        """The verdict is re-priced each tick, so once the cheap rung frees room the job dispatches instead."""
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=True)

        await rig.process_manager.start_post_processing()
        rig.actuator.release_cache.assert_called_once_with(3)

        rig.install_card(device_free_mb=21000.0)
        rig.clock[0] += reclaim_ladder_module.verification_settle_seconds() + 1.0
        await rig.process_manager.start_post_processing()

        rig.actuator.evict_coldest_idle_model.assert_not_called()
        assert rig.job_info in rig.process_manager._job_tracker.jobs_being_post_processed

    async def test_no_op_rung_falls_through_to_the_next_on_the_same_tick(self, monkeypatch: object) -> None:
        """A cache release that frees nothing is marked tried, and the eviction runs in the same pass."""
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=True, release_acts=False)

        await rig.process_manager.start_post_processing()

        rig.actuator.release_cache.assert_called_once_with(3)
        rig.assert_one_eviction_for_the_chain()

    async def test_an_eviction_that_acted_is_retaken_after_the_settle(self, monkeypatch: object) -> None:
        """Each acting eviction removes a different resident, so a job still short takes another one per settle."""
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=True, release_acts=False)
        settle = reclaim_ladder_module.verification_settle_seconds()

        await rig.process_manager.start_post_processing()
        rig.assert_one_eviction_for_the_chain()

        rig.clock[0] += settle / 2
        await rig.process_manager.start_post_processing()
        assert rig.actuator.evict_coldest_idle_model.call_count == 1

        rig.clock[0] += settle
        await rig.process_manager.start_post_processing()
        assert rig.actuator.evict_coldest_idle_model.call_count == 2

    async def test_an_eviction_that_evicted_nothing_stays_tried(self, monkeypatch: object) -> None:
        """An eviction that found nothing to unload is not retaken, so the deferral cannot spin on an empty card."""
        rig = await _TwoRungRig.build(monkeypatch, enable_vram_budget=True, release_acts=False)
        rig.actuator.evict_coldest_idle_model.return_value = False

        await rig.process_manager.start_post_processing()
        rig.clock[0] += 2 * reclaim_ladder_module.verification_settle_seconds()
        await rig.process_manager.start_post_processing()

        assert rig.actuator.evict_coldest_idle_model.call_count == 1

    async def test_chain_over_lane_cap_faults_clean_without_dispatch(self, monkeypatch: object) -> None:
        """A chain estimated above the lane's cap is faulted at the gate, never dispatched into an OOM.

        On a small card the lane's allocator guard cannot host a large upscale/face-fix peak no matter how
        idle the card is; dispatching it would only burn the patience window on a guaranteed in-lane OOM.
        The job is faulted without images (breaker-counted) so the horde reissues it to a larger worker.
        """
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 6429.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=True, vram_reserve_mb=2048)
        lane = _make_lane_process()
        # 8GB card -> guard clamps to 4096MB; a 6429MB chain can never fit the lane here.
        lane.total_vram_mb = 8192
        lane.vram_usage_mb = 2000
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info not in process_manager._job_tracker.jobs_pending_post_processing
        assert job_info in process_manager._job_tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None
        assert process_manager._reserve_ledger.total_vram_mb() == 0.0
        assert lane.pipe_connection.send.call_count == 0

    async def test_chain_within_lane_cap_on_headroom_card_dispatches(self, monkeypatch: object) -> None:
        """The same large chain dispatches on a card whose guard is sized to host it."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            post_process_orchestrator_module,
            "predict_job_post_processing_vram_mb",
            lambda *_args, **_kwargs: 6429.0,
        )
        process_manager = make_testable_process_manager(enable_vram_budget=True, vram_reserve_mb=2048)
        lane = _make_lane_process()
        # 24GB card -> guard 8192MB hosts the 6429MB chain, with ample free VRAM for the headroom check.
        lane.total_vram_mb = 24576
        lane.vram_usage_mb = 2000
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info(["RealESRGAN_x4plus"])
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert job_info in process_manager._job_tracker.jobs_being_post_processed
        assert process_manager._reserve_ledger.total_vram_mb() == 6429.0
        assert lane.pipe_connection.send.call_count == 1

    async def test_send_failure_on_live_lane_flags_replacement(self) -> None:
        """A failed send to a live, loaded lane process arms the lane-replacement state machine."""
        process_manager = make_testable_process_manager()
        lane = make_mock_process_info(
            7,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.POST_PROCESS,
            safe_send_returns=False,
        )
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        job_info = _make_pp_job_info()
        await process_manager._job_tracker.queue_for_post_processing(job_info)

        await process_manager.start_post_processing()

        assert process_manager._process_lifecycle.post_process_processes_should_be_replaced
        assert job_info in process_manager._job_tracker.jobs_pending_post_processing


class TestColdestIdleResidentSelection:
    """The scheduler's read-only predicate agrees with the selection its coldest-resident rung acts on."""

    @staticmethod
    async def _scheduler_with_slot(*, slot_condition: str) -> tuple[InferenceScheduler, HordeProcessInfo]:
        """Seat one inference slot holding ``resident-model`` under ``slot_condition`` and return the scheduler."""
        process_manager = make_testable_process_manager()
        state = HordeProcessState.INFERENCE_PRIMED if slot_condition == "busy" else HordeProcessState.WAITING_FOR_JOB
        slot = make_mock_process_info(3, model_name="resident-model", state=state)
        process_manager._process_map.clear()
        process_manager._process_map.update({3: slot, 7: _make_lane_process()})
        _mark_on_card(process_manager, model="resident-model", process_id=3)
        tracker = process_manager._job_tracker
        if slot_condition == "unloading":
            slot.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        if slot_condition in ("pending_model", "in_progress_model"):
            job = make_job_pop_response("resident-model")
            await track_popped_job_async(tracker, job)
            if slot_condition == "in_progress_model":
                await tracker.mark_inference_started(job)
        return process_manager._inference_scheduler, slot

    @pytest.mark.parametrize(
        ("slot_condition", "evictable"),
        [
            pytest.param("idle", True, id="idle_resident"),
            pytest.param("busy", False, id="busy_slot"),
            pytest.param("in_progress_model", False, id="in_progress_model"),
            pytest.param("pending_model", False, id="pending_model"),
            pytest.param("unloading", False, id="already_unloading"),
        ],
    )
    async def test_predicate_matches_selection(self, *, slot_condition: str, evictable: bool) -> None:
        """The predicate is True exactly when the selection names the slot, and never names the lane."""
        scheduler, slot = await self._scheduler_with_slot(slot_condition=slot_condition)

        candidate = scheduler._coldest_idle_resident(0)

        assert scheduler.has_evictable_idle_resident(0) is evictable
        assert (candidate is not None) is evictable
        if candidate is not None:
            assert candidate.process_id == slot.process_id
            assert candidate.model_name == "resident-model"

    async def test_chain_reclaim_stays_on_the_target_card(self) -> None:
        """A hold permits local reclaim even with a smaller follower, without evicting the sibling copy."""
        manager = make_testable_process_manager()
        manager._process_map.clear()
        for card in (0, 1):
            pid = card + 3
            manager._process_map[pid] = make_mock_process_info(
                pid, model_name="shared", device_index=card, state=HordeProcessState.WAITING_FOR_JOB
            )
            _mark_on_card(manager, model="shared", process_id=pid)
        tracker = manager._job_tracker
        held = make_job_pop_response("shared", width=1024, height=1024)
        await track_popped_job_async(tracker, held)
        await track_popped_job_async(tracker, make_job_pop_response("shared", width=512, height=512))
        scheduler = manager._inference_scheduler
        assert not scheduler.has_evictable_idle_resident(0)
        scheduler._dispatch_holds.note_pp_defer(str(held.id_), deferred=True)
        assert scheduler.has_evictable_idle_resident(0)
        assert scheduler.evict_coldest_idle_model(0, shortfall_mb=1)
        assert manager._process_map[3].last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        assert manager._process_map[4].last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        scheduler._dispatch_holds.note_pp_defer(str(held.id_), deferred=False)
        assert not scheduler.has_evictable_idle_resident(1)


class TestPostProcessResultHandling:
    """The dispatcher's handling of lane results."""

    async def _job_being_post_processed(self, process_manager: object) -> HordeJobInfo:
        job_info = _make_pp_job_info()
        tracker = process_manager._job_tracker  # type: ignore[attr-defined]
        await tracker.queue_for_post_processing(job_info)
        await tracker.begin_post_processing(job_info)
        return job_info

    async def test_ok_result_adopts_images_and_moves_to_safety(self) -> None:
        """A successful result replaces the raw images and queues the job for safety."""
        process_manager = make_testable_process_manager()
        job_info = await self._job_being_post_processed(process_manager)

        processed = HordeImageResult(image_bytes=b"post-processed")
        message = HordePostProcessResultMessage(
            process_id=7,
            process_launch_identifier=0,
            info="done",
            time_elapsed=1.0,
            job_id=job_info.sdk_api_job_info.id_,
            job_image_results=[processed],
            state=GENERATION_STATE.ok,
        )

        await process_manager._message_dispatcher._handle_post_process_result(message)

        assert job_info in process_manager._job_tracker.jobs_pending_safety_check
        assert job_info.job_image_results == [processed]

    async def _finish_line(self, **measurements: object) -> tuple[str, str]:
        from loguru import logger

        process_manager = make_testable_process_manager()
        job_info = await self._job_being_post_processed(process_manager)
        message = HordePostProcessResultMessage(
            process_id=7,
            process_launch_identifier=0,
            info="done",
            time_elapsed=3.856,
            job_id=job_info.sdk_api_job_info.id_,
            job_image_results=[HordeImageResult(image_bytes=b"post-processed")],
            state=GENERATION_STATE.ok,
            **measurements,  # type: ignore[arg-type]
        )
        lines: list[str] = []
        sink_id = logger.add(lambda record: lines.append(record.record["message"]), level="INFO")
        try:
            await process_manager._message_dispatcher._handle_post_process_result(message)
        finally:
            logger.remove(sink_id)
        finished = [line for line in lines if line.startswith("Post-processing finished for job")]
        assert len(finished) == 1
        return finished[0], str(job_info.sdk_api_job_info.id_)[:8]

    async def test_finish_line_carries_the_lane_measurements(self) -> None:
        """A result with the lane's measurements extends the finish line with the chain and encode split."""
        line, short_id = await self._finish_line(
            chain_seconds=2.5,
            encode_seconds=0.314,
            output_width=2048,
            output_height=1536,
            operations=["GFPGAN", "RealESRGAN_x4plus"],
        )

        assert line == (
            f"Post-processing finished for job {short_id} in 3.86 seconds on process 7 "
            "(chain 2.50s, encode 0.31s, 2048x1536, GFPGAN, RealESRGAN_x4plus)."
        )

    async def test_finish_line_without_measurements_is_unchanged(self) -> None:
        """A result without the lane's measurements logs the plain finish line."""
        line, short_id = await self._finish_line()

        assert line == f"Post-processing finished for job {short_id} in 3.86 seconds on process 7."

    async def test_result_releases_post_process_vram_reserve(self) -> None:
        """The active post-processing reserve is released when the lane returns a result."""
        process_manager = make_testable_process_manager()
        job_info = await self._job_being_post_processed(process_manager)
        process_manager._reserve_ledger.set(
            POST_PROCESS_RESERVE_FLOW,
            str(job_info.sdk_api_job_info.id_),
            vram_mb=1234.0,
        )

        processed = HordeImageResult(image_bytes=b"post-processed")
        message = HordePostProcessResultMessage(
            process_id=7,
            process_launch_identifier=0,
            info="done",
            time_elapsed=1.0,
            job_id=job_info.sdk_api_job_info.id_,
            job_image_results=[processed],
            state=GENERATION_STATE.ok,
        )

        await process_manager._message_dispatcher._handle_post_process_result(message)

        assert process_manager._reserve_ledger.total_vram_mb() == 0.0

    async def test_faulted_result_reports_no_image_fault(self) -> None:
        """A faulted result clears images and reaches submit as a fault."""
        process_manager = make_testable_process_manager()
        job_info = await self._job_being_post_processed(process_manager)

        message = HordePostProcessResultMessage(
            process_id=7,
            process_launch_identifier=0,
            info="post-processing failed",
            time_elapsed=1.0,
            job_id=job_info.sdk_api_job_info.id_,
            job_image_results=None,
            state=GENERATION_STATE.faulted,
        )

        await process_manager._message_dispatcher._handle_post_process_result(message)

        assert job_info in process_manager._job_tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None

    async def test_only_resource_class_faults_feed_the_breaker_window(self) -> None:
        """The over-commit window counts a lane OOM and ignores a failure that says nothing about VRAM.

        The counter drives a VRAM reclaim and, sustained, the breaker that disables post-processing
        worker-wide. A loader raising (a module or model file that will not read) is a fault the card
        cannot be blamed for and reclaim cannot fix.
        """
        process_manager = make_testable_process_manager()
        tracker = process_manager._job_tracker

        loader_failure = await self._job_being_post_processed(process_manager)
        await process_manager._message_dispatcher._handle_post_process_result(
            HordePostProcessResultMessage(
                process_id=7,
                process_launch_identifier=0,
                info="post-processing failed",
                time_elapsed=1.0,
                job_id=loader_failure.sdk_api_job_info.id_,
                job_image_results=None,
                state=GENERATION_STATE.faulted,
                fault_is_resource_class=False,
                fault_reason="RuntimeError: model_loader (UpscaleModelLoader): ModuleNotFoundError",
            ),
        )
        assert tracker.count_recent_post_processing_faults(60.0) == 0

        oom = await self._job_being_post_processed(process_manager)
        await process_manager._message_dispatcher._handle_post_process_result(
            HordePostProcessResultMessage(
                process_id=7,
                process_launch_identifier=0,
                info="post-processing failed",
                time_elapsed=1.0,
                job_id=oom.sdk_api_job_info.id_,
                job_image_results=None,
                state=GENERATION_STATE.faulted,
                fault_is_resource_class=True,
                fault_reason="RuntimeError: CUDA out of memory",
            ),
        )
        assert tracker.count_recent_post_processing_faults(60.0) == 1

    async def test_faulted_result_preserves_oom_reason(self) -> None:
        """A lane OOM is submitted as a no-image fault with the real allocator text in metadata."""
        process_manager = make_testable_process_manager()
        job_info = await self._job_being_post_processed(process_manager)
        fault_reason = "RuntimeError: CUDA out of memory. 4.00 GiB allowed"

        message = HordePostProcessResultMessage(
            process_id=7,
            process_launch_identifier=0,
            info="generic post-processing wrapper",
            time_elapsed=1.0,
            job_id=job_info.sdk_api_job_info.id_,
            job_image_results=None,
            state=GENERATION_STATE.faulted,
            fault_is_resource_class=True,
            fault_reason=fault_reason,
        )

        await process_manager._message_dispatcher._handle_post_process_result(message)

        faults = await process_manager._job_tracker.get_faults_for_job(job_info.sdk_api_job_info.id_)
        assert faults
        assert fault_reason in (faults[-1].ref or "")

        # The same text is kept on the tracked job, which is what puts it in the job's metrics record.
        tracked = process_manager._job_tracker.get_tracked_job(job_info.sdk_api_job_info.id_)
        assert tracked is not None
        assert tracked.fault_reason == fault_reason


class TestPostProcessOrphanRecovery:
    """The watchdog for jobs whose lane result will never return."""

    async def test_orphan_is_requeued_after_grace(self) -> None:
        """A job stuck being post-processed past the grace is requeued for a fresh attempt."""
        process_manager = make_testable_process_manager()
        coordinator = process_manager._recovery_coordinator
        job_info = _make_pp_job_info()
        tracker = process_manager._job_tracker
        await tracker.queue_for_post_processing(job_info)
        await tracker.begin_post_processing(job_info)

        job_id = job_info.sdk_api_job_info.id_
        process_manager._reserve_ledger.set(POST_PROCESS_RESERVE_FLOW, str(job_id), vram_mb=1234.0)
        coordinator.orphan_post_process_since[job_id] = time.time() - (
            coordinator.ORPHAN_POST_PROCESS_GRACE_SECONDS + 1
        )

        await coordinator.reconcile_orphaned_post_process_jobs()

        assert job_info in tracker.jobs_pending_post_processing
        assert coordinator.post_process_requeue_count[job_id] == 1
        assert process_manager._reserve_ledger.total_vram_mb() == 0.0

    async def test_orphan_faults_without_images_after_budget(self) -> None:
        """Once the requeue budget is spent, the job is reported faulted without images."""
        process_manager = make_testable_process_manager()
        coordinator = process_manager._recovery_coordinator
        job_info = _make_pp_job_info()
        tracker = process_manager._job_tracker
        await tracker.queue_for_post_processing(job_info)
        await tracker.begin_post_processing(job_info)

        job_id = job_info.sdk_api_job_info.id_
        process_manager._reserve_ledger.set(POST_PROCESS_RESERVE_FLOW, str(job_id), vram_mb=1234.0)
        coordinator.orphan_post_process_since[job_id] = time.time() - (
            coordinator.ORPHAN_POST_PROCESS_GRACE_SECONDS + 1
        )
        coordinator.post_process_requeue_count[job_id] = coordinator.POST_PROCESS_REQUEUE_MAX

        await coordinator.reconcile_orphaned_post_process_jobs()

        assert job_info in tracker.jobs_pending_submit
        assert job_info.state == GENERATION_STATE.faulted
        assert job_info.job_image_results is None
        assert tracker.count_recent_post_processing_faults(60.0) == 1
        assert process_manager._reserve_ledger.total_vram_mb() == 0.0


class TestLaneWatchdogReap:
    """A lane process silent mid-job is replaced and feeds the post-processing breaker."""

    def test_silent_lane_process_is_flagged_and_feeds_breaker(self) -> None:
        """The stuck-state check on a POST_PROCESS process arms replacement and counts the fault."""
        process_manager = make_testable_process_manager()
        lane = _make_lane_process()
        lane.last_process_state = HordeProcessState.POST_PROCESSING
        silent_for = 120.0
        lane.last_received_timestamp = time.time() - silent_for
        lane.last_heartbeat_timestamp = time.time() - silent_for
        process_manager._process_map.clear()
        process_manager._process_map.update({7: lane})

        replaced = process_manager._process_lifecycle._check_and_replace_process(
            lane,
            60.0,
            HordeProcessState.POST_PROCESSING,
            "seems to be stuck post processing",
        )

        assert replaced
        assert process_manager._process_lifecycle.post_process_processes_should_be_replaced
        assert process_manager._job_tracker.count_recent_post_processing_faults(60.0) == 1


class TestChainParity:
    """The chain context mirrors the job's queue-stage walk."""

    async def test_full_post_processing_walk_completes_chain(self) -> None:
        """A popped job with post-processing walks every chain stage to COMPLETED at finalize."""
        process_manager = make_testable_process_manager()
        tracker = process_manager._job_tracker

        job = make_job_pop_response(post_processing=["RealESRGAN_x4plus"])
        await track_popped_job_async(tracker, job)
        tracked = tracker.get_tracked_job(job.id_)
        assert tracked is not None
        assert tracked.chain_context is not None
        assert set(tracked.chain_context.snapshot()) == {"generate", "post_process", "safety_check", "submit"}

        await tracker.mark_inference_started(job)
        assert tracked.chain_context.snapshot()["generate"] == CHAIN_NODE_STATE.EXECUTING

        job_info = HordeJobInfo(
            sdk_api_job_info=job,
            job_image_results=[HordeImageResult(image_bytes=b"raw")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=time.time(),
        )
        await tracker.release_in_progress(job)
        await tracker.queue_for_post_processing(job_info)
        snapshot = tracked.chain_context.snapshot()
        assert snapshot["generate"] == CHAIN_NODE_STATE.COMPLETED
        assert snapshot["post_process"] == CHAIN_NODE_STATE.READY

        await tracker.begin_post_processing(job_info)
        assert tracked.chain_context.snapshot()["post_process"] == CHAIN_NODE_STATE.EXECUTING

        taken = await tracker.take_being_post_processed(job.id_)
        assert taken is job_info
        await tracker.queue_for_safety_post_processed(job_info)
        snapshot = tracked.chain_context.snapshot()
        assert snapshot["post_process"] == CHAIN_NODE_STATE.COMPLETED

        await tracker.begin_safety_check(job_info)
        assert tracked.chain_context.snapshot()["safety_check"] == CHAIN_NODE_STATE.EXECUTING

        await tracker.take_being_safety_checked(job.id_)
        await tracker.queue_for_submit(job_info)
        assert tracked.chain_context.snapshot()["safety_check"] == CHAIN_NODE_STATE.COMPLETED

        chain_context = tracked.chain_context
        await tracker.finalize_submitted(job_info)
        assert all(state == CHAIN_NODE_STATE.COMPLETED for state in chain_context.snapshot().values())
        assert chain_context.is_finished
        assert not chain_context.has_failed

    async def test_no_post_processing_flow_skips_pp_stage(self) -> None:
        """A job without post-processing gets a chain with no post-process node."""
        process_manager = make_testable_process_manager()
        tracker = process_manager._job_tracker

        job = make_job_pop_response()
        await track_popped_job_async(tracker, job)
        tracked = tracker.get_tracked_job(job.id_)
        assert tracked is not None
        assert tracked.chain_context is not None
        assert set(tracked.chain_context.snapshot()) == {"generate", "safety_check", "submit"}

    async def test_terminal_fault_fails_chain(self) -> None:
        """A job that finalizes faulted marks the executing chain stage failed and skips downstream."""
        process_manager = make_testable_process_manager()
        tracker = process_manager._job_tracker

        job = make_job_pop_response()
        await track_popped_job_async(tracker, job)
        tracked = tracker.get_tracked_job(job.id_)
        assert tracked is not None
        assert tracked.chain_context is not None
        chain_context = tracked.chain_context

        await tracker.mark_inference_started(job)

        job_info = HordeJobInfo(
            sdk_api_job_info=job,
            job_image_results=None,
            state=GENERATION_STATE.faulted,
            censored=False,
            time_popped=time.time(),
        )
        await tracker.release_in_progress(job)
        await tracker.queue_for_submit(job_info)
        await tracker.finalize_submitted(job_info)

        snapshot = chain_context.snapshot()
        assert snapshot["generate"] == CHAIN_NODE_STATE.FAILED
        assert snapshot["safety_check"] == CHAIN_NODE_STATE.SKIPPED
        assert snapshot["submit"] == CHAIN_NODE_STATE.SKIPPED
        assert chain_context.has_failed
