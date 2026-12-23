"""Tests for A6.3 per-card unservable fault streaks.

A model's over-budget fault streak is keyed by the card it ran on, so a model the small card cannot run does
not stop the big card from being offered it. The popper holds a model back only when *every* card that serves
it has flagged it unservable. A single-GPU host keys streaks under None, identical to the prior model-only
keying.
"""

from __future__ import annotations

import pytest

from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.jobs.job_popper import _select_models_for_pop
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_test_card_runtimes,
    track_popped_job_async,
)

_THRESHOLD = 3


def _card(*, device_index: int, models: list[str]) -> CardRuntime:
    """A CardRuntime whose effective config serves the given models."""
    config = make_mock_bridge_data(image_models_to_load=models)
    return make_test_card_runtimes(device_indices=(device_index,), config=config)[device_index]


def _build_streak(job_tracker: JobTracker, model: str, *, device_index: int | None, count: int) -> None:
    """Drive a model's over-budget streak on a card to ``count`` consecutive faults."""
    for _ in range(count):
        job_tracker._record_resource_fault(model, device_index=device_index)


class TestPerCardStreakKeying:
    """Fault streaks accrue and clear per card."""

    def test_streak_is_isolated_per_card(self) -> None:
        """Faults on card 1 do not raise card 0's streak; the unfiltered read is the worst card."""
        job_tracker = JobTracker()
        _build_streak(job_tracker, "model", device_index=1, count=3)

        assert job_tracker.get_model_overbudget_fault_count("model", device_index=1) == 3
        assert job_tracker.get_model_overbudget_fault_count("model", device_index=0) == 0
        # The unfiltered (worker-wide) read is the worst card's streak.
        assert job_tracker.get_model_overbudget_fault_count("model") == 3

    def test_success_clears_only_its_card(self) -> None:
        """A result on card 1 clears card 1's streak while card 0's persists."""
        job_tracker = JobTracker()
        _build_streak(job_tracker, "model", device_index=0, count=2)
        _build_streak(job_tracker, "model", device_index=1, count=3)

        job_tracker.record_model_inference_success("model", device_index=1)

        assert job_tracker.get_model_overbudget_fault_count("model", device_index=1) == 0
        assert job_tracker.get_model_overbudget_fault_count("model", device_index=0) == 2

    def test_single_gpu_streak_under_none_key(self) -> None:
        """With no card attribution the streak is worker-wide (the None key), as on a single-GPU host."""
        job_tracker = JobTracker()
        _build_streak(job_tracker, "model", device_index=None, count=3)

        assert job_tracker.get_model_overbudget_fault_count("model") == 3
        assert job_tracker.get_model_overbudget_fault_count("model", device_index=None) == 3
        job_tracker.record_model_inference_success("model")
        assert job_tracker.get_model_overbudget_fault_count("model") == 0


class TestPopperHoldbackAcrossCards:
    """The popper holds a model back only when every serving card finds it unservable."""

    def _select(self, *, job_tracker: JobTracker, card_runtimes: dict[int, CardRuntime], models: set[str]) -> set[str]:
        return (
            _select_models_for_pop(
                make_mock_bridge_data(),
                ProcessMap({}),
                job_tracker,
                max_inference_processes=4,
                last_pop_had_no_jobs=False,
                configured_models=models,
                card_runtimes=card_runtimes,
            )
            or set()
        )

    def test_kept_when_still_servable_on_one_card(self) -> None:
        """A model unservable on card 1 but served by an un-flagged card 0 keeps being advertised."""
        job_tracker = JobTracker()
        card_runtimes = {
            0: _card(device_index=0, models=["shared"]),
            1: _card(device_index=1, models=["shared"]),
        }
        # "shared" has faulted out on card 1 only; card 0 can still run it.
        _build_streak(job_tracker, "shared", device_index=1, count=_THRESHOLD)

        selected = self._select(job_tracker=job_tracker, card_runtimes=card_runtimes, models={"shared"})
        assert selected == {"shared"}

    def test_held_back_when_unservable_on_every_serving_card(self) -> None:
        """A model unservable on the only card that serves it is dropped from the advertised set."""
        job_tracker = JobTracker()
        card_runtimes = {
            0: _card(device_index=0, models=["big", "small"]),
            1: _card(device_index=1, models=["small"]),
        }
        # "big" is served only by card 0, and it has faulted out there.
        _build_streak(job_tracker, "big", device_index=0, count=_THRESHOLD)

        selected = self._select(
            job_tracker=job_tracker,
            card_runtimes=card_runtimes,
            models={"big", "small"},
        )
        assert selected == {"small"}


class TestOrphanPuntDoesNotPoisonStreak:
    """An orphan punt is a scheduling fault, never a per-card "locally unservable" verdict.

    The orphan watchdog punts a stranded in-progress job; that is a host-contention/ownership failure, not
    evidence the model cannot fit the card it was dispatched to. So even when the punted job was admitted
    over budget (which otherwise folds into a resource failure), the punt must not key that card's streak and
    de-list a model a capable card can still run. A genuine resource fault on the same model+card does key it.
    """

    async def test_over_budget_orphan_punt_does_not_key_its_card(self) -> None:
        """An over-budget job punted as a scheduling fault leaves its card's streak at zero."""
        job_tracker = JobTracker()  # one attempt by default, so this punt is terminal
        job = make_job_pop_response(model="big")
        await track_popped_job_async(job_tracker, job)
        await job_tracker.mark_inference_started(job, device_index=1)
        job_tracker.mark_admitted_over_budget(job)

        job_tracker.handle_job_fault_now(faulted_job=job, retryable=True, scheduling_fault=True)

        assert job_tracker.get_model_overbudget_fault_count("big", device_index=1) == 0
        assert job_tracker.get_model_overbudget_fault_count("big") == 0

    async def test_genuine_resource_fault_keys_its_card(self) -> None:
        """The contrast: a real resource fault on the same model+card does feed the per-card streak."""
        job_tracker = JobTracker()
        job = make_job_pop_response(model="big")
        await track_popped_job_async(job_tracker, job)
        await job_tracker.mark_inference_started(job, device_index=1)

        job_tracker.handle_job_fault_now(faulted_job=job, retryable=True, is_resource_failure=True)

        assert job_tracker.get_model_overbudget_fault_count("big", device_index=1) == 1


@pytest.mark.parametrize("hold", ["streak", "ceiling"])
async def test_targeted_offer_uses_the_target_breaker(hold: str) -> None:
    """A shared model stays in A's wire request when B alone fails, then returns on B's recovery."""
    from tests.process_management.jobs.test_job_popping import TestPerCardIntake

    tracker = JobTracker()
    session = TestPerCardIntake._session()
    popper = TestPerCardIntake._two_card_popper(
        large_card_queue_size=1, job_tracker=tracker, session=session, card_budgets={0: 15, 1: 15}
    )
    popper._runtime_config.bridge_data.image_models_to_load = []
    popper._card_runtimes[0].config.image_models_to_load = ["small-model"]
    popper._card_runtimes[1].config.max_power = 32
    if hold == "ceiling":
        tracker.hold_model_by_ceiling("small-model", device_index=1, candidate_mb=12000)
    else:
        _build_streak(tracker, "small-model", device_index=1, count=_THRESHOLD)

    await popper.api_job_pop(urgent=True)
    await popper.api_job_pop(urgent=True)
    requests = [call.args[0] for call in session.submit_request.call_args_list]
    assert [(request.models, request.max_pixels) for request in requests] == [(["small-model"], 64 * 64 * 8 * 64)]

    if hold == "ceiling":
        tracker.set_achievable_ceiling_provider(lambda _: 20000)
        tracker.release_recovered_ceiling_holds()
    else:
        tracker.record_model_inference_success("small-model", device_index=1)
    session.submit_request.reset_mock()
    await popper.api_job_pop(urgent=True)
    await popper.api_job_pop(urgent=True)
    requests = [call.args[0] for call in session.submit_request.call_args_list]
    assert [request.models for request in requests] == [["small-model"], ["small-model"]]
    assert requests[0].max_pixels > requests[1].max_pixels


@pytest.mark.parametrize("reads", [0, 1, 10])
def test_only_manager_maintenance_forgets_a_recovered_hold(reads: int) -> None:
    """Reading a transient rise never changes subsequent eligibility when the ceiling falls again."""
    tracker = JobTracker()
    ceiling = 20000
    tracker.set_achievable_ceiling_provider(lambda _: ceiling)
    tracker.hold_model_by_ceiling("shared", candidate_mb=12000, device_index=1)
    for _ in range(reads):
        assert not tracker.is_model_held_by_ceiling("shared", device_index=1)
    ceiling = 10000
    assert tracker.is_model_held_by_ceiling("shared", device_index=1)
    ceiling = 20000
    tracker.release_recovered_ceiling_holds()
    ceiling = 10000
    assert not tracker.is_model_held_by_ceiling("shared", device_index=1)


def test_collapsed_streak_and_multi_gpu_cooldown() -> None:
    """A real single-card host keeps its None streak, and an expired sibling streak no longer blocks."""
    tracker = JobTracker()
    _build_streak(tracker, "shared", device_index=None, count=_THRESHOLD)
    card = _card(device_index=1, models=["shared"])
    assert not TestPopperHoldbackAcrossCards()._select(job_tracker=tracker, card_runtimes={1: card}, models={"shared"})
    _build_streak(tracker, "shared", device_index=1, count=_THRESHOLD)
    tracker._model_last_overbudget_fault_time["shared", 1] = 1.0
    assert _select_models_for_pop(
        make_mock_bridge_data(unservable_model_cooldown_seconds=60),
        ProcessMap({}),
        tracker,
        max_inference_processes=1,
        last_pop_had_no_jobs=False,
        configured_models={"shared"},
        card_runtimes={1: card},
        multi_gpu_host=True,
    ) == {"shared"}


def test_fleet_governor_and_pool_agree_with_card_breakers() -> None:
    """A partial hold appears on the card alone. Every serving card held also blocks the pool."""
    from tests.process_management.conftest import make_testable_process_manager
    from tests.process_management.manager.test_model_pool_tick import _seed_demand, _set_availability

    manager = make_testable_process_manager(image_models_to_load=[])
    manager._card_runtimes.update({i: _card(device_index=i, models=["shared"]) for i in (0, 1)})
    _seed_demand(manager, "shared")
    _set_availability(manager, present={"shared"})

    for index in (1, 0):
        _build_streak(manager._job_tracker, "shared", device_index=index, count=_THRESHOLD)
        holds = [row.unservable_models for row in manager._build_card_snapshots()]
        assert holds == [(["shared"] if index == 0 else []), ["shared"]]
        readings = {row.name: row.active for row in manager._collect_pop_governor_readings(now=0.0)}
        assert readings["unservable_model_holdback"] is (index == 0)
        ranked = manager._build_pool_ranked_candidates(
            manager._model_demand_poller.latest(), manager.bridge_data.model_pool
        )
        assert [row.name for row in ranked or []] == (["shared"] if index == 1 else [])


def test_a_healthy_card_that_skips_the_model_cannot_mask_a_failed_sibling() -> None:
    """A skip removes the card from both offer membership and the set of serving cards."""
    from horde_worker_regen.process_management.gpu.gpu_pop_shaping import advertised_capabilities

    cards = {i: _card(device_index=i, models=["shared", "other"]) for i in (0, 1)}
    cards[0].config.image_models_to_skip = ["shared"]
    tracker = JobTracker()
    _build_streak(tracker, "shared", device_index=1, count=_THRESHOLD)
    assert advertised_capabilities({0: cards[0]}).models == {"other"}
    offered = set(advertised_capabilities(cards).models)
    assert offered == {"shared", "other"}
    assert TestPopperHoldbackAcrossCards()._select(job_tracker=tracker, card_runtimes=cards, models=offered) == {
        "other"
    }
