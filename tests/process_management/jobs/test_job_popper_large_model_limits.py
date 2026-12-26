"""Integration of the large-model pop limiters into JobPopper's offer filtering.

These exercise ``_apply_large_model_pop_limits`` on a real JobPopper: the offered model set is filtered by
the governor using the popper's live process map (loaded models), job tracker (queue + idle escape), and the
injected whole-card residency-lease accessor. The named VRAM-heavy checkpoints classify as large without any
model metadata, so these use those names directly.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import Mock

from loguru import logger

from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.messages import HordeProcessState
from horde_worker_regen.process_management.jobs.job_popper import JobPopper
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.scheduling.governance.whole_card import ReleasedTeardownCopies
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_process_info,
    make_test_api_sessions,
    make_test_runtime_config,
    track_popped_job_async,
)

_FLUX = "Flux.1-Schnell fp8 (Compact)"
_CASCADE = "Stable Cascade 1.0"
_SMALL = "stable_diffusion"


def _make_popper(
    *,
    process_map: ProcessMap | None = None,
    job_tracker: JobTracker | None = None,
    bridge_data: Mock | None = None,
    whole_card_residency_active: Callable[[], bool] | None = None,
    withheld_pop_claim_model: Callable[[], str | None] | None = None,
    pop_claim_pacing_exempt: Callable[[str], bool] | None = None,
    released_teardown_copies: Callable[[], ReleasedTeardownCopies] | None = None,
    clock: Callable[[], float] | None = None,
) -> JobPopper:
    """A JobPopper with mostly-mocked dependencies, for exercising the large-model offer filter."""
    return JobPopper(
        state=WorkerState(),
        process_map=process_map if process_map is not None else ProcessMap({}),
        job_tracker=job_tracker if job_tracker is not None else JobTracker(),
        shutdown_manager=Mock(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data or make_mock_bridge_data()),
        api_sessions=make_test_api_sessions(horde_client_session=Mock(), aiohttp_session=Mock()),
        max_inference_processes=2,
        max_concurrent_inference_processes=1,
        whole_card_residency_active=whole_card_residency_active,
        withheld_pop_claim_model=withheld_pop_claim_model,
        pop_claim_pacing_exempt=pop_claim_pacing_exempt,
        released_teardown_copies=released_teardown_copies,
        clock=clock,
    )


class TestLowEarningPacingFiltersOffer:
    """A model whose claim the scheduler withholds leaves the offer, whatever the two large-model durations are."""

    @staticmethod
    def _messages() -> tuple[list[str], int]:
        """Return a list that collects INFO loguru messages, and the sink id to remove."""
        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
        return messages, sink_id

    async def test_a_withheld_model_leaves_the_offer_and_the_start_is_logged(self) -> None:
        """The withheld model leaves the offer and one line names it, the interval and the setting."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        bridge_data = make_mock_bridge_data()
        popper = _make_popper(job_tracker=job_tracker, bridge_data=bridge_data, withheld_pop_claim_model=lambda: _FLUX)
        messages, sink_id = self._messages()
        try:
            first = popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data)
            second = popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data)
        finally:
            logger.remove(sink_id)

        assert first == {_SMALL}
        assert second == {_SMALL}
        assert messages == [
            f"Not asking the horde for {_FLUX} for now, since it earns below the rest of the card. The jobs for it "
            "already taken finish first. The worker asks for it again 180s after they finish "
            "(whole_card_low_earning_return_seconds), or sooner when the horde has no work for the other models or "
            "the worker has no work at all."
        ]
        (status,) = popper.low_earning_pacing_status()
        assert status.model == _FLUX
        assert status.returns_at is None

    async def test_an_empty_answer_returns_the_model_and_says_why(self) -> None:
        """An empty answer to the offer that left the model out returns it, with the cause on the line."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        bridge_data = make_mock_bridge_data()
        popper = _make_popper(job_tracker=job_tracker, bridge_data=bridge_data, withheld_pop_claim_model=lambda: _FLUX)
        popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data)
        messages, sink_id = self._messages()
        try:
            popper._note_paced_pop_outcome(popped_model=None)
        finally:
            logger.remove(sink_id)

        assert messages == [f"Asking the horde for {_FLUX} again, because the horde had no work for the other models."]
        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_an_exempt_model_is_returned_at_once(self) -> None:
        """A paced model that the policy or an exemption now holds the card for is offered again."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        bridge_data = make_mock_bridge_data()
        exempt = {"now": False}
        popper = _make_popper(
            job_tracker=job_tracker,
            bridge_data=bridge_data,
            withheld_pop_claim_model=lambda: None if exempt["now"] else _FLUX,
            pop_claim_pacing_exempt=lambda _model: exempt["now"],
        )
        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL}

        exempt["now"] = True

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_without_the_providers_nothing_is_paced(self) -> None:
        """A popper wired without the scheduler's readings offers as before."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        bridge_data = make_mock_bridge_data()
        popper = _make_popper(job_tracker=job_tracker, bridge_data=bridge_data)

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}
        assert popper.low_earning_pacing_status() == ()


def _process_map_with_loaded(model_name: str) -> ProcessMap:
    proc = make_mock_process_info(0, model_name=model_name, state=HordeProcessState.WAITING_FOR_JOB)
    return ProcessMap({0: proc})


class TestSwitchThrottleFiltersOffer:
    """A different large model is dropped from the offer while one is already loaded."""

    async def test_different_large_model_withheld_small_models_kept(self) -> None:
        """With Flux in play and the switch throttle on, Cascade is dropped from the offer; Flux/small stay."""
        bridge_data = make_mock_bridge_data(large_model_switch_min_seconds=30)
        # A queued Flux job keeps the worker non-idle (so the idle escape does not fire) and marks Flux as the
        # large model in play.
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=job_tracker,
            bridge_data=bridge_data,
        )

        result = popper._apply_large_model_pop_limits({_SMALL, _CASCADE, _FLUX}, bridge_data)

        assert result == {_SMALL, _FLUX}, "the different large model (Cascade) must be withheld; Flux/small kept"

    async def test_disabled_by_default_offers_everything(self) -> None:
        """With the default config (both limiters off) every model is offered."""
        bridge_data = make_mock_bridge_data()  # switch=0, reentry=-1 inheriting cooldown 0 -> both disabled
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX))
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=job_tracker,
            bridge_data=bridge_data,
        )

        result = popper._apply_large_model_pop_limits({_SMALL, _CASCADE, _FLUX}, bridge_data)

        assert result == {_SMALL, _CASCADE, _FLUX}


class TestIdleEscapeAtPopper:
    """A worker holding no local work offers large models even mid-window."""

    def test_idle_worker_offers_all_models(self) -> None:
        """A resident large model with an empty local queue does not suppress the offer (idle escape)."""
        bridge_data = make_mock_bridge_data(large_model_switch_min_seconds=30)
        # Flux is resident but the local queue is empty (num_jobs_total == 0): the idle escape fires.
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=JobTracker(),
            bridge_data=bridge_data,
        )

        result = popper._apply_large_model_pop_limits({_SMALL, _CASCADE, _FLUX}, bridge_data)

        assert result == {_SMALL, _CASCADE, _FLUX}


_REENTRY_SECONDS = 180


class _Clock:
    """A settable clock for the popper."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _released(*process_ids: int, model: str = _FLUX, count: int = 1) -> Callable[[], ReleasedTeardownCopies]:
    """Return a provider that reports ``model`` released ``count`` times and left on the lanes ``process_ids``."""
    copies = ReleasedTeardownCopies(process_ids=frozenset(process_ids), releases_by_model={model: count})
    return lambda: copies


class TestReentryAfterATeardownRelease:
    """A released teardown residency opens the re-entry cooldown while its model's weights stay on a lane.

    The re-entry cooldown inherits the residency cooldown, and the switch throttle is off, as by default.
    """

    @staticmethod
    def _bridge_data() -> Mock:
        return make_mock_bridge_data(whole_card_residency_cooldown_seconds=_REENTRY_SECONDS)

    @staticmethod
    async def _tracker_with_a_job_for(model: str) -> JobTracker:
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(model))
        return job_tracker

    async def test_the_released_model_leaves_the_offer_while_other_work_is_queued(self) -> None:
        """With the weights still on a lane, every very-large model is withheld until the cooldown passes."""
        bridge_data = self._bridge_data()
        clock = _Clock()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=clock,
        )

        at_the_release = popper._apply_large_model_pop_limits({_SMALL, _FLUX, _CASCADE}, bridge_data)
        clock.now += _REENTRY_SECONDS - 1
        late_in_the_cooldown = popper._apply_large_model_pop_limits({_SMALL, _FLUX, _CASCADE}, bridge_data)
        clock.now += 2
        past_the_cooldown = popper._apply_large_model_pop_limits({_SMALL, _FLUX, _CASCADE}, bridge_data)

        assert at_the_release == {_SMALL}
        assert late_in_the_cooldown == {_SMALL}
        assert past_the_cooldown == {_SMALL, _FLUX, _CASCADE}

    async def test_a_loaded_model_that_no_release_left_stays_in_the_offer(self) -> None:
        """Control: without a release the loaded model is in play, and the cooldown does not open."""
        bridge_data = self._bridge_data()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    def test_an_idle_worker_is_offered_the_released_model(self) -> None:
        """A worker that does not hold any work is offered everything at the release."""
        bridge_data = self._bridge_data()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=JobTracker(),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_a_queued_job_for_the_released_model_keeps_the_model_in_the_offer(self) -> None:
        """A queued job taken before the release keeps its model in play, so later jobs for it join its residency."""
        bridge_data = self._bridge_data()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=await self._tracker_with_a_job_for(_FLUX),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_a_copy_on_a_lane_that_no_release_left_keeps_the_model_in_play(self) -> None:
        """A model released on one lane and loaded on another lane can serve a job in place there."""
        bridge_data = self._bridge_data()
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=_FLUX, state=HordeProcessState.WAITING_FOR_JOB),
                1: make_mock_process_info(1, model_name=_FLUX, state=HordeProcessState.WAITING_FOR_JOB),
            },
        )
        popper = _make_popper(
            process_map=process_map,
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_another_very_large_model_in_play_holds_the_cooldown_closed(self) -> None:
        """A different very-large model loaded on its own lane stays in play after a release."""
        bridge_data = self._bridge_data()
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=_FLUX, state=HordeProcessState.WAITING_FOR_JOB),
                1: make_mock_process_info(1, model_name=_CASCADE, state=HordeProcessState.WAITING_FOR_JOB),
            },
        )
        popper = _make_popper(
            process_map=process_map,
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX, _CASCADE}, bridge_data) == {
            _SMALL,
            _FLUX,
            _CASCADE,
        }

    async def test_a_release_of_a_model_outside_the_very_large_tier_does_not_open_the_cooldown(self) -> None:
        """The limiters act on the very-large tier, so a smaller model's teardown release is not counted."""
        bridge_data = self._bridge_data()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_SMALL),
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0, model=_SMALL),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL, _FLUX}

    async def test_a_release_opens_the_cooldown_after_the_weights_have_left_the_lane(self) -> None:
        """A release still opens the cooldown when no pop cycle observed it and the model is off every lane."""
        bridge_data = self._bridge_data()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_SMALL),
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(),
            clock=_Clock(),
        )

        assert popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data) == {_SMALL}

    async def test_the_status_reads_the_cooldown_as_open_while_the_weights_stay_on_the_lane(self) -> None:
        """The governor status reports the re-entry cooldown as active for its whole duration."""
        bridge_data = self._bridge_data()
        clock = _Clock()
        popper = _make_popper(
            process_map=_process_map_with_loaded(_FLUX),
            job_tracker=await self._tracker_with_a_job_for(_SMALL),
            bridge_data=bridge_data,
            released_teardown_copies=_released(0),
            clock=clock,
        )
        popper._apply_large_model_pop_limits({_SMALL, _FLUX}, bridge_data)

        midway = popper.large_model_governor_status(now=clock.now + 60, residency_active=False)
        afterwards = popper.large_model_governor_status(now=clock.now + _REENTRY_SECONDS + 1, residency_active=False)

        assert midway.reentry_active is True
        assert midway.reentry_remaining_seconds == _REENTRY_SECONDS - 60
        assert afterwards.reentry_active is False


class TestReentryDurationResolution:
    """The -1 sentinel inherits the whole-card residency cooldown; explicit values win."""

    def test_negative_inherits_residency_cooldown(self) -> None:
        """A -1 re-entry value resolves to the configured whole-card residency cooldown."""
        bridge_data = make_mock_bridge_data(
            large_model_switch_min_seconds=5,
            large_model_reentry_cooldown_seconds=-1,
            whole_card_residency_cooldown_seconds=45,
        )
        popper = _make_popper(bridge_data=bridge_data)
        assert popper._resolve_large_model_pop_durations(bridge_data) == (5.0, 45.0)

    def test_explicit_value_overrides(self) -> None:
        """A non-negative re-entry value is used as-is, not the residency cooldown."""
        bridge_data = make_mock_bridge_data(
            large_model_switch_min_seconds=0,
            large_model_reentry_cooldown_seconds=20,
            whole_card_residency_cooldown_seconds=45,
        )
        popper = _make_popper(bridge_data=bridge_data)
        assert popper._resolve_large_model_pop_durations(bridge_data) == (0.0, 20.0)


class TestServiceabilityMaxPowerCap:
    """A model the card fits only at reduced size lowers the pop's ``max_power`` instead of leaving the offer."""

    def _popper_with_card(self, *, total_vram_mb: float, baseline_mb: float, max_power: int) -> JobPopper:
        from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE

        from tests.process_management.conftest import (
            make_mock_model_reference_record,
            make_test_card_runtimes,
            make_test_model_metadata,
        )

        bridge_data = make_mock_bridge_data(image_models_to_load=["sdxl_model", "sd15_model"], max_power=max_power)
        metadata = make_test_model_metadata(
            {
                "sdxl_model": make_mock_model_reference_record(
                    "sdxl_model",
                    baseline=KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl,
                ),
                "sd15_model": make_mock_model_reference_record(
                    "sd15_model",
                    baseline=KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1,
                ),
            },
        )
        popper = JobPopper(
            state=WorkerState(),
            process_map=ProcessMap({}),
            job_tracker=JobTracker(),
            shutdown_manager=Mock(),
            runtime_config=make_test_runtime_config(bridge_data=bridge_data),
            api_sessions=make_test_api_sessions(horde_client_session=Mock(), aiohttp_session=Mock()),
            max_inference_processes=2,
            max_concurrent_inference_processes=1,
            model_metadata=metadata,
            admission_baseline_provider=lambda _device: baseline_mb,
        )
        popper._card_runtimes = make_test_card_runtimes(config=bridge_data, total_vram_mb=total_vram_mb)
        return popper

    def test_constrained_model_caps_pop_max_power_and_logs_once(self) -> None:
        """SDXL on a tight 8GB card lowers max_power to the largest fitting size; the cap is logged once."""
        popper = self._popper_with_card(total_vram_mb=8192.0, baseline_mb=2048.0, max_power=64)

        capped = popper._serviceability_max_power_cap({"sdxl_model", "sd15_model"}, 64, popper._card_runtimes)

        assert 8 <= capped < 64
        assert popper._serviceability_cap_logged == {"sdxl_model": capped}
        again = popper._serviceability_max_power_cap({"sdxl_model", "sd15_model"}, 64, popper._card_runtimes)
        assert again == capped

    def test_fitting_models_leave_max_power_alone(self) -> None:
        """A card with room for the max_power job keeps the configured max_power."""
        popper = self._popper_with_card(total_vram_mb=24576.0, baseline_mb=1024.0, max_power=64)

        assert popper._serviceability_max_power_cap({"sdxl_model", "sd15_model"}, 64, popper._card_runtimes) == 64
        assert popper._serviceability_cap_logged == {}


class TestConstrainedModelLane(TestServiceabilityMaxPowerCap):
    """The popper lanes a constrained model onto its own capped pop; the other models keep their max_power."""

    def test_full_size_pops_keep_the_configured_max_power_and_the_constrained_pop_comes_round(self) -> None:
        """SDXL constrained on 8 GB beside a fitting SD15: SD15 pops at 64, SDXL gets its own capped pop."""
        popper = self._popper_with_card(total_vram_mb=8192.0, baseline_mb=2048.0, max_power=64)
        sdxl_cap = popper._serviceability_max_power_cap({"sdxl_model"}, 64, popper._card_runtimes)
        assert sdxl_cap < 64

        pops = [
            popper._shape_offer_for_serviceability(
                {"sdxl_model", "sd15_model"},
                64,
                popper._card_runtimes,
                idle_fill_wanted=False,
            )
            for _ in range(4)
        ]

        assert pops[:3] == [({"sd15_model"}, 64)] * 3, "the unconstrained model pops at the configured size"
        assert pops[3] == ({"sdxl_model"}, sdxl_cap), "the constrained model rides its own capped pop"

    def test_a_fitting_offer_is_untouched(self) -> None:
        """A card that fits every model at max_power advertises the whole offer at the configured size."""
        popper = self._popper_with_card(total_vram_mb=24576.0, baseline_mb=1024.0, max_power=64)
        shaped = popper._shape_offer_for_serviceability(
            {"sdxl_model", "sd15_model"},
            64,
            popper._card_runtimes,
            idle_fill_wanted=False,
        )
        assert shaped == ({"sdxl_model", "sd15_model"}, 64)


class TestWholeCardModelOffer:
    """A whole-card model is offered at the configured ``max_power`` on a card of its recommended class."""

    def _popper_with_card(self, *, total_vram_mb: float, baseline_mb: float, max_power: int) -> JobPopper:
        from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE

        from tests.process_management.conftest import (
            make_mock_model_reference_record,
            make_test_card_runtimes,
            make_test_model_metadata,
        )

        bridge_data = make_mock_bridge_data(image_models_to_load=["krea_model", "sd15_model"], max_power=max_power)
        metadata = make_test_model_metadata(
            {
                "krea_model": make_mock_model_reference_record(
                    "krea_model",
                    baseline=KNOWN_IMAGE_GENERATION_BASELINE.krea2_turbo,
                ),
                "sd15_model": make_mock_model_reference_record(
                    "sd15_model",
                    baseline=KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1,
                ),
            },
        )
        popper = JobPopper(
            state=WorkerState(),
            process_map=ProcessMap({}),
            job_tracker=JobTracker(),
            shutdown_manager=Mock(),
            runtime_config=make_test_runtime_config(bridge_data=bridge_data),
            api_sessions=make_test_api_sessions(horde_client_session=Mock(), aiohttp_session=Mock()),
            max_inference_processes=2,
            max_concurrent_inference_processes=1,
            model_metadata=metadata,
            admission_baseline_provider=lambda _device: baseline_mb,
        )
        popper._card_runtimes = make_test_card_runtimes(config=bridge_data, total_vram_mb=total_vram_mb)
        return popper

    def test_krea_on_a_16gb_card_keeps_the_configured_max_power(self) -> None:
        """The resident co-fit would cap Krea at 17 behind a 2 GB baseline; the whole-card regime offers it at 32."""
        popper = self._popper_with_card(total_vram_mb=16375.0, baseline_mb=2087.0, max_power=32)

        shaped = popper._shape_offer_for_serviceability(
            {"krea_model", "sd15_model"},
            32,
            popper._card_runtimes,
            idle_fill_wanted=False,
        )

        assert shaped == ({"krea_model", "sd15_model"}, 32)
        assert popper._serviceability_cap_logged == {}
        assert popper._last_pop_reduced_max_power is None


class TestConstrainedLaneUnderAClaim(TestServiceabilityMaxPowerCap):
    """A whole-card claim pins its model through the lane, and a reduced-size pop is remembered as such."""

    def test_the_claimed_constrained_model_rides_its_capped_pop_first(self) -> None:
        """With the constrained model claimed, the first pop is its capped pop, not a full-size pop without it."""
        popper = self._popper_with_card(total_vram_mb=8192.0, baseline_mb=2048.0, max_power=64)
        sdxl_cap = popper._serviceability_max_power_cap({"sdxl_model"}, 64, popper._card_runtimes)

        shaped = popper._shape_offer_for_serviceability(
            {"sdxl_model", "sd15_model"},
            64,
            popper._card_runtimes,
            idle_fill_wanted=True,
            pinned_model="sdxl_model",
        )

        assert shaped == ({"sdxl_model"}, sdxl_cap)
        assert popper._last_pop_reduced_max_power == sdxl_cap

    def test_a_full_size_pop_is_not_remembered_as_reduced(self) -> None:
        """The unconstrained models' pop goes out at the configured size and leaves no reduced-size mark."""
        popper = self._popper_with_card(total_vram_mb=8192.0, baseline_mb=2048.0, max_power=64)

        shaped = popper._shape_offer_for_serviceability(
            {"sdxl_model", "sd15_model"},
            64,
            popper._card_runtimes,
            idle_fill_wanted=False,
        )

        assert shaped == ({"sd15_model"}, 64)
        assert popper._last_pop_reduced_max_power is None
