"""Tests for PopThrottler."""

from __future__ import annotations

import time
from collections.abc import Callable
from unittest.mock import Mock

import pytest
from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry
from loguru import logger

from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind, WorkerEventSink
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.scheduling.pop_throttler import (
    CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS,
    PopThrottler,
)
from tests.process_management.conftest import (
    make_mock_bridge_data,
    make_mock_job,
    mark_job_in_progress_async,
    track_popped_job_async,
)


def _make_throttler(
    *,
    job_tracker: JobTracker | None = None,
    default_pop_frequency: float = 1.0,
    error_pop_frequency: float = 5.0,
    on_event: WorkerEventSink | None = None,
    clock: Callable[[], float] | None = None,
) -> PopThrottler:
    if job_tracker is None:
        job_tracker = JobTracker()
    return PopThrottler(
        job_tracker=job_tracker,
        default_pop_frequency=default_pop_frequency,
        error_pop_frequency=error_pop_frequency,
        on_event=on_event,
        clock=clock,
    )


def _make_mock_job() -> Mock:
    """Create a standard mock job with a 1024×1024 image at 50 steps."""
    return make_mock_job(width=1024, height=1024, ddim_steps=50)


def _make_mock_job_with_lora() -> Mock:
    """Create a standard mock job that names one LoRA, so it waits for that file before dispatch."""
    return make_mock_job(
        width=1024,
        height=1024,
        ddim_steps=50,
        loras=[LorasPayloadEntry(name="storm_ref", is_version=False)],
    )


async def _track_mock_jobs(job_tracker: JobTracker, count: int) -> None:
    """Create *count* standard mock jobs and track them as popped."""
    for _ in range(count):
        await track_popped_job_async(job_tracker, _make_mock_job())


class TestPopFrequencyDefaults:
    """Constructor sets frequencies correctly."""

    def test_default_frequency_is_one_second(self) -> None:
        """By default, pop frequency should be 1 second."""
        throttler = _make_throttler()
        assert throttler.current_pop_frequency == 1.0

    def test_custom_default_frequency(self) -> None:
        """If we set a custom default frequency, it should be used initially."""
        throttler = _make_throttler(default_pop_frequency=2.5)
        assert throttler.current_pop_frequency == 2.5

    def test_custom_error_frequency(self) -> None:
        """If we set a custom error frequency, it should be used when on_pop_error is called."""
        throttler = _make_throttler(error_pop_frequency=10.0)
        throttler.on_pop_error()
        assert throttler.current_pop_frequency == 10.0


class TestIsPopTooSoon:
    """Timing gate: ensures minimum interval between pops."""

    def test_pop_immediately_after_last_is_too_soon(self) -> None:
        """If a pop is attempted immediately after the last one, it should be considered too soon."""
        throttler = _make_throttler(default_pop_frequency=1.0)
        assert throttler.is_pop_too_soon(time.time()) is True

    def test_pop_after_delay_is_not_too_soon(self) -> None:
        """When enough time has passed since the last pop, it should not be considered too soon."""
        throttler = _make_throttler(default_pop_frequency=1.0)
        past = time.time() - 2.0
        assert throttler.is_pop_too_soon(past) is False

    def test_pop_exactly_at_boundary_is_not_too_soon(self) -> None:
        """When elapsed == frequency, the pop should be allowed."""
        throttler = _make_throttler(default_pop_frequency=1.0)
        past = time.time() - 1.0
        # At boundary or just past, should not block
        assert throttler.is_pop_too_soon(past) is False

    def test_error_frequency_raises_the_gate(self) -> None:
        """After an error, the pop frequency should be higher, making it more likely that a pop is too soon."""
        throttler = _make_throttler(error_pop_frequency=5.0)
        throttler.on_pop_error()

        two_seconds_ago = time.time() - 2.0
        assert throttler.is_pop_too_soon(two_seconds_ago) is True

        six_seconds_ago = time.time() - 6.0
        assert throttler.is_pop_too_soon(six_seconds_ago) is False

    def test_zero_last_pop_time_always_allows(self) -> None:
        """First ever pop (last_pop_time == 0) should never be blocked."""
        throttler = _make_throttler()
        assert throttler.is_pop_too_soon(0.0) is False


class TestOnPopSuccess:
    """Success resets frequency to default."""

    def test_resets_to_default_after_error(self) -> None:
        """After an error has increased the pop frequency, a success should reset it to the default."""
        throttler = _make_throttler(default_pop_frequency=1.0, error_pop_frequency=5.0)
        throttler.on_pop_error()
        assert throttler.current_pop_frequency == 5.0

        throttler.on_pop_success()
        assert throttler.current_pop_frequency == 1.0

    def test_idempotent_when_already_at_default(self) -> None:
        """Calling on_pop_success when already at default frequency should keep it at default."""
        throttler = _make_throttler()
        throttler.on_pop_success()
        assert throttler.current_pop_frequency == 1.0


class TestOnPopError:
    """Error slows down pop frequency."""

    def test_switches_to_error_frequency(self) -> None:
        """After an error, the pop frequency should switch to the configured error_pop_frequency."""
        throttler = _make_throttler(error_pop_frequency=5.0)
        throttler.on_pop_error()
        assert throttler.current_pop_frequency == 5.0

    def test_multiple_errors_stay_at_error_frequency(self) -> None:
        """Multiple consecutive errors should not increase frequency beyond the configured error_pop_frequency."""
        throttler = _make_throttler(error_pop_frequency=5.0)
        throttler.on_pop_error()
        throttler.on_pop_error()
        throttler.on_pop_error()
        assert throttler.current_pop_frequency == 5.0


class TestBackoffEvents:
    """The event ring learns about the backoff posture, and only when it changes."""

    def test_the_ring_sees_one_entry_per_backoff_spell(self) -> None:
        """Both calls run on every pop, so an event per call would be one per second on a healthy worker."""
        recorded: list[tuple[WorkerEventKind, object]] = []
        throttler = _make_throttler(
            error_pop_frequency=5.0,
            on_event=lambda kind, **fields: recorded.append((kind, fields.get("duration_seconds"))),
        )

        throttler.on_pop_error()
        throttler.on_pop_error()
        throttler.on_pop_success()
        throttler.on_pop_success()

        assert recorded == [
            (WorkerEventKind.POP_BACKOFF_ENTERED, 5.0),
            (WorkerEventKind.POP_BACKOFF_LEFT, None),
        ]

    def test_a_worker_that_never_errored_records_nothing(self) -> None:
        """A successful pop on a worker that was not backing off is not a recovery from anything."""
        recorded: list[WorkerEventKind] = []
        throttler = _make_throttler(on_event=lambda kind, **_fields: recorded.append(kind))

        throttler.on_pop_success()

        assert recorded == []


class TestOnNoJobsAvailable:
    """Idle time tracking when the queue is empty."""

    def test_first_empty_poll_starts_tracking(self) -> None:
        """When the queue is empty for the first time, tracking should start."""
        throttler = _make_throttler()
        now = time.time()
        throttler.on_no_jobs_available(now, queue_empty=True)

        assert throttler._last_pop_no_jobs_available_time == now
        assert throttler._time_spent_no_jobs_available == 0.0  # first call: elapsed from self is 0

    def test_subsequent_empty_polls_accumulate_idle_time(self) -> None:
        """When multiple empty polls occur, idle time should accumulate."""
        throttler = _make_throttler()
        t1 = 1000.0
        throttler.on_no_jobs_available(t1, queue_empty=True)
        assert throttler._last_pop_no_jobs_available_time == t1

        t2 = 1003.0
        throttler.on_no_jobs_available(t2, queue_empty=True)
        assert throttler._time_spent_no_jobs_available == pytest.approx(3.0)
        assert throttler._last_pop_no_jobs_available_time == t2

    def test_non_empty_queue_does_not_track(self) -> None:
        """When queue has jobs, no idle time should accumulate."""
        throttler = _make_throttler()
        throttler.on_no_jobs_available(1000.0, queue_empty=False)

        assert throttler._last_pop_no_jobs_available_time == 0.0
        assert throttler._time_spent_no_jobs_available == 0.0

    def test_mixed_empty_and_nonempty_polls(self) -> None:
        """Only empty polls should contribute to idle time."""
        throttler = _make_throttler()

        # Empty poll starts tracking
        throttler.on_no_jobs_available(100.0, queue_empty=True)
        throttler.on_no_jobs_available(102.0, queue_empty=True)
        assert throttler._time_spent_no_jobs_available == pytest.approx(2.0)

        # A busy interval cannot be charged when the next idle poll arrives.
        throttler.on_no_jobs_available(105.0, queue_empty=False)
        throttler.on_no_jobs_available(120.0, queue_empty=True)
        assert throttler._time_spent_no_jobs_available == pytest.approx(2.0)


class TestOnJobPopped:
    """Job popped resets idle tracking."""

    def test_resets_idle_time_tracker(self) -> None:
        """When a job is popped, the idle time tracker should be reset."""
        throttler = _make_throttler()
        throttler.on_no_jobs_available(100.0, queue_empty=True)
        throttler.on_no_jobs_available(103.0, queue_empty=True)
        assert throttler._last_pop_no_jobs_available_time == 103.0

        throttler.end_no_jobs_interval()
        assert throttler._last_pop_no_jobs_available_time == 0.0


class TestShouldWaitForMegapixelsteps:
    """Megapixelstep wait logic; the most complex throttle path."""

    def _make_bridge_data(self, **overrides: object) -> Mock:
        return make_mock_bridge_data(**overrides)

    def test_no_wait_when_pending_below_threshold(self) -> None:
        """When pending MPS is low enough, no waiting should occur."""
        job_tracker = JobTracker()
        # No jobs in queue → pending MPS = 0
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data()

        assert throttler.should_wait_for_megapixelsteps(bd) is False

    def test_no_wait_resets_trigger_flag(self) -> None:
        """When we drop below threshold, the trigger flag must be cleared."""
        job_tracker = JobTracker()
        job_tracker._triggered_max_pending_megapixelsteps = True
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data()

        throttler.should_wait_for_megapixelsteps(bd)
        assert job_tracker._triggered_max_pending_megapixelsteps is False

    async def test_first_call_above_threshold_sets_trigger(self) -> None:
        """First time we're above max pending MPS, the trigger flag and time should be set."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(5)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data()

        # Add many large jobs to push pending MPS above threshold
        await _track_mock_jobs(job_tracker, 10)

        assert job_tracker.should_wait_for_pending_megapixelsteps() is True

        result = throttler.should_wait_for_megapixelsteps(bd)
        assert result is True
        assert job_tracker._triggered_max_pending_megapixelsteps is True
        assert job_tracker._triggered_max_pending_megapixelsteps_time > 0

    async def test_wait_preserves_first_standby_job(self) -> None:
        """Megapixelstep backpressure should not starve the first standby queue slot."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(15)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data(queue_size=1)

        active_job = await track_popped_job_async(job_tracker, _make_mock_job())
        await mark_job_in_progress_async(job_tracker, active_job)

        assert job_tracker.should_wait_for_pending_megapixelsteps() is True
        assert throttler.should_wait_for_megapixelsteps(bd) is False
        assert job_tracker._triggered_max_pending_megapixelsteps is False

        await track_popped_job_async(job_tracker, _make_mock_job())

        assert throttler.should_wait_for_megapixelsteps(bd) is True
        assert job_tracker._triggered_max_pending_megapixelsteps is True

    async def test_job_waiting_for_its_files_is_not_standby(self) -> None:
        """A queued job that cannot be dispatched until its LoRA arrives does not stop the worker popping."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(15)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data(queue_size=1)

        held_job = await track_popped_job_async(job_tracker, _make_mock_job_with_lora())

        assert job_tracker.job_requires_aux_preparation(held_job) is True
        assert job_tracker.should_wait_for_pending_megapixelsteps() is True
        assert throttler.should_wait_for_megapixelsteps(bd) is False
        assert job_tracker._triggered_max_pending_megapixelsteps is False

    async def test_ready_job_is_standby(self) -> None:
        """A queued job that can be dispatched now is standby, so the pause engages over the budget."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(15)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data(queue_size=1)

        ready_job = await track_popped_job_async(job_tracker, _make_mock_job())

        assert job_tracker.job_requires_aux_preparation(ready_job) is False
        assert job_tracker.should_wait_for_pending_megapixelsteps() is True
        assert throttler.should_wait_for_megapixelsteps(bd) is True

    async def test_ready_job_beside_a_held_job_is_standby(self) -> None:
        """One ready job is enough standby supply, so a held job beside it does not lift the pause."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(15)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data(queue_size=1)

        await track_popped_job_async(job_tracker, _make_mock_job_with_lora())
        await track_popped_job_async(job_tracker, _make_mock_job())

        assert throttler.should_wait_for_megapixelsteps(bd) is True

    async def test_returns_true_while_within_wait_period(self) -> None:
        """While within the calculated wait window, should keep returning True."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(5)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data()

        # Add jobs above threshold
        await _track_mock_jobs(job_tracker, 10)

        # First call sets the trigger
        throttler.should_wait_for_megapixelsteps(bd)
        # Second call should still wait (we just started)
        assert throttler.should_wait_for_megapixelsteps(bd) is True

    async def test_returns_false_after_wait_time_elapses(self) -> None:
        """After the calculated wait period, waiting should end."""
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(5)
        throttler = _make_throttler(job_tracker=job_tracker)
        bd = self._make_bridge_data()

        await _track_mock_jobs(job_tracker, 10)

        # Trigger the wait
        throttler.should_wait_for_megapixelsteps(bd)

        # Fast forward past wait time by backdating the trigger
        job_tracker._triggered_max_pending_megapixelsteps_time = time.time() - 1000

        assert throttler.should_wait_for_megapixelsteps(bd) is False
        assert not throttler.should_wait_for_megapixelsteps(bd), "a withheld offer keeps the turn"
        throttler.finish_worker_pause()
        assert job_tracker._triggered_max_pending_megapixelsteps is False
        assert throttler.should_wait_for_megapixelsteps(bd)
        throttler.set_intake_scope(per_card=True)
        assert not job_tracker._triggered_max_pending_megapixelsteps

    async def test_the_pause_runs_on_the_injected_clock(self) -> None:
        """The megapixelstep pause holds pops until the injected clock passes the end of the pause."""
        now = [50_000.0]
        job_tracker = JobTracker()
        job_tracker.set_performance_mode_thresholds(5)
        throttler = _make_throttler(job_tracker=job_tracker, clock=lambda: now[0])
        bd = self._make_bridge_data()
        await _track_mock_jobs(job_tracker, 10)

        assert throttler.should_wait_for_megapixelsteps(bd) is True
        pause_seconds = throttler.megapixelstep_wait_remaining(bd, now=now[0])
        assert pause_seconds is not None
        assert pause_seconds > 2.0

        now[0] += pause_seconds - 1.0
        assert throttler.should_wait_for_megapixelsteps(bd) is True

        now[0] += 2.0
        assert throttler.should_wait_for_megapixelsteps(bd) is False

    def test_the_frequency_gate_runs_on_the_injected_clock(self) -> None:
        """A pop is too soon until the injected clock has moved one pop interval past the last pop."""
        now = [50_000.0]
        throttler = _make_throttler(default_pop_frequency=1.0, clock=lambda: now[0])

        assert throttler.is_pop_too_soon(now[0]) is True
        now[0] += 1.5
        assert throttler.is_pop_too_soon(now[0] - 1.5) is False

    async def test_high_performance_mode_reduces_wait(self) -> None:
        """High performance mode should give a much shorter wait time than normal."""
        job_tracker = JobTracker()
        throttler = _make_throttler(job_tracker=job_tracker)

        bd_normal = self._make_bridge_data(high_performance_mode=False, moderate_performance_mode=False)
        bd_high = self._make_bridge_data(high_performance_mode=True)

        await _track_mock_jobs(job_tracker, 5)

        normal_wait = throttler._calculate_megapixelstep_wait(bd_normal)
        high_wait = throttler._calculate_megapixelstep_wait(bd_high)

        assert high_wait < normal_wait

    async def test_moderate_performance_mode_reduces_wait(self) -> None:
        """Moderate performance mode should give a shorter wait time than normal."""
        job_tracker = JobTracker()
        throttler = _make_throttler(job_tracker=job_tracker)

        await _track_mock_jobs(job_tracker, 5)

        bd_normal = self._make_bridge_data(high_performance_mode=False, moderate_performance_mode=False)
        bd_moderate = self._make_bridge_data(moderate_performance_mode=True, high_performance_mode=False)

        normal_wait = throttler._calculate_megapixelstep_wait(bd_normal)
        moderate_wait = throttler._calculate_megapixelstep_wait(bd_moderate)

        assert moderate_wait < normal_wait

    async def test_multi_thread_reduces_wait(self) -> None:
        """If multiple threads are allowed, the wait time should be reduced."""
        job_tracker = JobTracker()
        throttler = _make_throttler(job_tracker=job_tracker)

        await _track_mock_jobs(job_tracker, 5)

        bd_single = self._make_bridge_data(max_threads=1)
        bd_multi = self._make_bridge_data(max_threads=2)

        single_wait = throttler._calculate_megapixelstep_wait(bd_single)
        multi_wait = throttler._calculate_megapixelstep_wait(bd_multi)

        assert multi_wait < single_wait


class TestCalculateMegapixelstepWait:
    """Unit tests for the wait time calculation tiers."""

    def _make_throttler_with_pending(self, pending_mps: int) -> PopThrottler:
        """Make a throttler whose JobTracker reports the given pending MPS."""
        job_tracker = JobTracker()
        throttler = _make_throttler(job_tracker=job_tracker)
        # Patch get_pending_megapixelsteps to return exactly what we want
        job_tracker.get_pending_megapixelsteps = Mock(return_value=pending_mps)  # type: ignore[method-assign]
        return throttler

    def test_low_pending_tier(self) -> None:
        """Pending < 40 → factor 0.5."""
        throttler = self._make_throttler_with_pending(20)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == pytest.approx(10.0)

    def test_medium_pending_tier(self) -> None:
        """40 <= pending < 80 → factor 0.7."""
        throttler = self._make_throttler_with_pending(60)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == pytest.approx(42.0)

    def test_high_pending_tier(self) -> None:
        """Pending >= 80 → factor 0.8."""
        throttler = self._make_throttler_with_pending(100)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == pytest.approx(80.0)

    def test_zero_pending_gives_zero_wait(self) -> None:
        """If there are no pending jobs, the wait should be zero."""
        throttler = self._make_throttler_with_pending(0)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == 0.0

    def test_high_perf_clamps_small_wait_to_one(self) -> None:
        """High performance mode: if wait < 35 after scaling, clamp to 1."""
        throttler = self._make_throttler_with_pending(20)
        bd = make_mock_bridge_data(high_performance_mode=True, max_threads=1)
        wait = throttler._calculate_megapixelstep_wait(bd)
        # 20 * 0.5 * 0.2 = 2.0 < 35 → clamped to 1
        assert wait == 1.0

    def test_moderate_perf_clamps_small_wait_to_one(self) -> None:
        """Moderate performance mode: if wait < 20 after scaling, clamp to 1."""
        throttler = self._make_throttler_with_pending(20)
        bd = make_mock_bridge_data(moderate_performance_mode=True, high_performance_mode=False, max_threads=1)
        wait = throttler._calculate_megapixelstep_wait(bd)
        # 20 * 0.5 * 0.4 = 4.0 < 20 → clamped to 1
        assert wait == 1.0

    def test_boundary_at_40_uses_medium_tier(self) -> None:
        """Exactly 40 pending → medium tier (0.7)."""
        throttler = self._make_throttler_with_pending(40)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == pytest.approx(28.0)

    def test_boundary_at_80_uses_high_tier(self) -> None:
        """Exactly 80 pending → high tier (0.8)."""
        throttler = self._make_throttler_with_pending(80)
        bd = make_mock_bridge_data(max_threads=1)
        assert throttler._calculate_megapixelstep_wait(bd) == pytest.approx(64.0)


class TestConstantsIntegrity:
    """Guard against accidental changes to sentinel values."""

    def test_consecutive_failed_jobs_wait_is_positive(self) -> None:
        """CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS should be a positive number to ensure it actually causes a delay."""
        assert CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS > 0


class TestCardWaitsForMegapixelsteps:
    """The per-card megapixelstep pause reads one card's figures and keeps one timer per card."""

    def test_a_card_at_or_under_its_budget_is_not_paused(self) -> None:
        """A card whose pending megapixelsteps equal its budget keeps popping."""
        throttler = _make_throttler()
        config = make_mock_bridge_data(queue_size=1, max_threads=1)

        assert (
            throttler.card_waits_for_megapixelsteps(0, pending=15, budget=15, standby_jobs=1, config=config) is False
        )

    def test_the_standby_rule_reads_the_cards_own_queue_size(self) -> None:
        """Over budget without a standby job, a card with a queue keeps popping and a card without one pauses."""
        throttler = _make_throttler()
        with_queue = make_mock_bridge_data(queue_size=1, max_threads=1)
        without_queue = make_mock_bridge_data(queue_size=0, max_threads=1)

        assert (
            throttler.card_waits_for_megapixelsteps(0, pending=50, budget=15, standby_jobs=0, config=with_queue)
            is False
        )
        assert (
            throttler.card_waits_for_megapixelsteps(1, pending=50, budget=15, standby_jobs=0, config=without_queue)
            is True
        )

    def test_each_card_has_its_own_pause_on_the_injected_clock(self) -> None:
        """One card's pause elapses and releases one pop while the other card, paused later, still holds."""
        now = [80_000.0]
        throttler = _make_throttler(clock=lambda: now[0])
        config = make_mock_bridge_data(
            queue_size=1,
            max_threads=1,
            high_performance_mode=False,
            moderate_performance_mode=False,
        )

        def paused(card: int) -> bool:
            return throttler.card_waits_for_megapixelsteps(card, pending=50, budget=15, standby_jobs=1, config=config)

        assert paused(0) is True
        first_pause = throttler.card_megapixelstep_wait_remaining(0, pending=50, config=config, now=now[0])
        assert first_pause == pytest.approx(35.0)
        now[0] += 20.0
        assert paused(1) is True
        now[0] += 16.0

        assert paused(0) is False, "card 0's pause of 35 seconds elapsed, so one pop goes out for it"
        assert paused(1) is True, "card 1's pause started 16 seconds ago"
        assert not paused(0), "checking the gate does not consume the turn"
        throttler.finish_card_pause(0)
        assert paused(0) is True, "card 0 is still over its budget, so the next check starts a new pause"
        assert throttler.card_megapixelstep_wait_remaining(1, pending=50, config=config, now=now[0]) == pytest.approx(
            19.0,
        )

        throttler.set_intake_scope(per_card=False)
        assert throttler.card_megapixelstep_wait_remaining(1, pending=50, config=config, now=now[0]) is None

    def test_a_card_pause_logs_its_start_and_its_end(self) -> None:
        """A pause over two seconds logs one line when it starts and one when it elapses."""
        now = [80_000.0]
        throttler = _make_throttler(clock=lambda: now[0])
        config = make_mock_bridge_data(
            queue_size=1,
            max_threads=1,
            high_performance_mode=False,
            moderate_performance_mode=False,
        )

        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
        try:
            assert throttler.card_waits_for_megapixelsteps(1, pending=50, budget=15, standby_jobs=1, config=config)
            now[0] += 36.0
            assert not throttler.card_waits_for_megapixelsteps(
                1,
                pending=50,
                budget=15,
                standby_jobs=1,
                config=config,
            )
            throttler.finish_card_pause(1)
        finally:
            logger.remove(sink_id)

        assert any(message.startswith("Pausing job pops for card 1 for 35.0 seconds") for message in messages)
        assert "Job pops for card 1 resume after a 36.0 second megapixelstep pause." in messages
