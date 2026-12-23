"""Pop throttling logic: controls how frequently and when job pops can occur."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from loguru import logger

from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind, WorkerEventSink
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind

if TYPE_CHECKING:
    from horde_worker_regen.bridge_data.data_model import reGenBridgeData

CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS: int = 180
"""How long to pause job pops after too many consecutive failures."""
_CARD_PAUSE_LOG_FLOOR_SECONDS = 2.0
"""A card's megapixelstep pause of this length or shorter is not logged, since it ends within a pop cycle or two."""


class PopThrottler:
    """Decide whether a job pop should be skipped this cycle.

    Encapsulates timing state, failure-backoff, frequency gating, and
    the megapixelstep wait logic that was previously spread across
    ``JobPopper.api_job_pop``.
    """

    _job_tracker: JobTracker

    _default_pop_frequency: float
    _error_pop_frequency: float
    _current_pop_frequency: float

    _last_pop_no_jobs_available_time: float
    _time_spent_no_jobs_available: float
    _max_time_spent_no_jobs_available: float

    def __init__(
        self,
        *,
        job_tracker: JobTracker,
        default_pop_frequency: float = 1.0,
        error_pop_frequency: float = 5.0,
        on_event: WorkerEventSink | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialize with a job tracker, configurable pop frequencies, and an optional event sink.

        Args:
            job_tracker: The tracker whose queue the megapixelstep wait reads.
            default_pop_frequency: Seconds between pops while the horde is answering normally.
            error_pop_frequency: Seconds between pops while backing off after an error.
            on_event: Where the entry into and exit from error backoff is recorded; None records nothing.
            clock: Returns the current time for the frequency gate and the megapixelstep pause. None uses the
                wall clock.
        """
        self._clock: Callable[[], float] = clock if clock is not None else lambda: time.time()
        self._job_tracker = job_tracker
        self._default_pop_frequency = default_pop_frequency
        self._error_pop_frequency = error_pop_frequency
        self._current_pop_frequency = default_pop_frequency
        self._on_event = on_event

        self._last_pop_no_jobs_available_time = 0.0
        self._time_spent_no_jobs_available = 0.0
        self._max_time_spent_no_jobs_available = 0.0
        self._card_pause_started: dict[int, float] = {}
        """When each card's megapixelstep pause started, for each card whose pause has not yet been cleared."""

    @property
    def current_pop_frequency(self) -> float:
        """Return the current pop frequency in seconds."""
        return self._current_pop_frequency

    @property
    def is_in_error_backoff(self) -> bool:
        """Whether pops are currently slowed due to a recent error.

        While True, fast/urgent pop-ahead must not bypass the frequency gate; the worker is
        deliberately backing off the API after a failure.
        """
        return self._current_pop_frequency > self._default_pop_frequency

    def is_pop_too_soon(self, last_pop_time: float) -> bool:
        """Return True if not enough time has elapsed since the last pop."""
        return (self._clock() - last_pop_time) < self._current_pop_frequency

    def on_pop_success(self) -> None:
        """Reset frequency to default after a successful pop."""
        was_backing_off = self.is_in_error_backoff
        self._current_pop_frequency = self._default_pop_frequency
        # Both of these run on every pop, so the event is recorded on the change of posture rather than
        # on the call: a healthy worker calls this once a second.
        if was_backing_off and self._on_event is not None:
            self._on_event(WorkerEventKind.POP_BACKOFF_LEFT, workload=WorkloadKind.IMAGE_GENERATION)

    def on_pop_error(self) -> None:
        """Slow down pop frequency after an error."""
        was_backing_off = self.is_in_error_backoff
        self._current_pop_frequency = self._error_pop_frequency
        if not was_backing_off and self._on_event is not None:
            self._on_event(
                WorkerEventKind.POP_BACKOFF_ENTERED,
                workload=WorkloadKind.IMAGE_GENERATION,
                duration_seconds=self._error_pop_frequency,
            )

    def on_no_jobs_available(self, cur_time: float, *, queue_empty: bool) -> None:
        """Track idle time when no jobs are available."""
        if not queue_empty:
            self.end_no_jobs_interval()
        else:
            if self._last_pop_no_jobs_available_time == 0.0:
                self._last_pop_no_jobs_available_time = cur_time
            self._time_spent_no_jobs_available += cur_time - self._last_pop_no_jobs_available_time
            if self._time_spent_no_jobs_available > self._max_time_spent_no_jobs_available:
                self._max_time_spent_no_jobs_available = self._time_spent_no_jobs_available
            self._last_pop_no_jobs_available_time = cur_time

    def end_no_jobs_interval(self) -> None:
        """Stop accruing idle time until the next fresh empty answer."""
        self._last_pop_no_jobs_available_time = 0.0

    def should_wait_for_megapixelsteps(self, bridge_data: reGenBridgeData) -> bool:
        """Return True if job pops should be paused to let large jobs drain.

        Manages the internal trigger state on ``self._job_tracker`` and logs
        the first time a wait is initiated.
        """
        if self._should_preserve_standby_job(bridge_data):
            self._job_tracker.reset_megapixelstep_trigger()
            return False

        if not self._job_tracker.should_wait_for_pending_megapixelsteps():
            self._job_tracker.reset_megapixelstep_trigger()
            return False

        seconds_to_wait = self._calculate_megapixelstep_wait(bridge_data)

        if not self._job_tracker._triggered_max_pending_megapixelsteps:
            self._job_tracker._triggered_max_pending_megapixelsteps = True
            self._job_tracker._triggered_max_pending_megapixelsteps_time = self._clock()
            if seconds_to_wait > 2:
                logger.opt(ansi=True).info(
                    f"<fg #7dcea0><i>Pausing job pops for {round(seconds_to_wait, 2)} seconds "
                    "so some long running jobs can make some progress.</i></>",
                )
            logger.debug(
                "Paused job pops for pending megapixelsteps to decrease below "
                f"{self._job_tracker._max_pending_megapixelsteps}",
            )
            logger.debug(
                f"Pending megapixelsteps: {self._job_tracker.get_pending_megapixelsteps()} | "
                f"Max pending megapixelsteps: {self._job_tracker._max_pending_megapixelsteps} | "
                f"Scheduled to wait for {seconds_to_wait} seconds",
            )
            logger.debug(
                f"high_performance_mode: {bridge_data.high_performance_mode} | "
                f"moderate_performance_mode: {bridge_data.moderate_performance_mode}",
            )
            return True

        elapsed = self._clock() - self._job_tracker._triggered_max_pending_megapixelsteps_time
        return elapsed < seconds_to_wait

    def finish_worker_pause(self) -> None:
        """Consume the worker-wide turn only on transmission, or discard it after a scope change."""
        if self._job_tracker._triggered_max_pending_megapixelsteps:
            self._job_tracker.reset_megapixelstep_trigger()
            logger.debug("The megapixelstep pause ended, resuming job pops.")

    def set_intake_scope(self, *, per_card: bool) -> None:
        """Discard timers belonging to a previous configuration's inactive scope."""
        if per_card:
            self.finish_worker_pause()
        else:
            for card in tuple(self._card_pause_started):
                self.finish_card_pause(card)

    def megapixelstep_wait_remaining(self, bridge_data: reGenBridgeData, *, now: float) -> float | None:
        """Seconds the megapixelstep pause is still holding pops, or None when it is not engaged.

        Read-only: reads the trigger state :meth:`should_wait_for_megapixelsteps` set and recomputes the wait
        against the *current* pending megapixelsteps, so the estimate tracks the queue draining. Returns None
        when no wait is active (no trigger, or the wait has elapsed).
        """
        if not self._job_tracker._triggered_max_pending_megapixelsteps:
            return None
        elapsed = now - self._job_tracker._triggered_max_pending_megapixelsteps_time
        remaining = self._calculate_megapixelstep_wait(bridge_data) - elapsed
        return remaining if remaining > 0 else None

    def card_waits_for_megapixelsteps(
        self,
        card: int,
        *,
        pending: int,
        budget: int,
        standby_jobs: int,
        config: reGenBridgeData,
    ) -> bool:
        """Return whether pops for one card are paused so that the card's large jobs can drain.

        The per-card form of :meth:`should_wait_for_megapixelsteps`, for a worker that drives several cards.
        The rules are the same, read from the card's figures. The card is not paused while its queue size is
        above zero and it does not hold a standby job. Over its budget, a pause starts and runs for a time
        computed from the card's pending megapixelsteps and the card's effective config. When the pause
        elapses, the card remains open until a request is sent for it.

        Args:
            card: The card's device index.
            pending: The megapixelsteps of the held work charged to the card.
            budget: The card's megapixelstep budget.
            standby_jobs: How many of the card's jobs could be dispatched to a free lane.
            config: The card's effective config.
        """
        if not self.card_megapixelstep_pause_applies(
            pending=pending,
            budget=budget,
            standby_jobs=standby_jobs,
            config=config,
        ):
            self.finish_card_pause(card)
            return False
        seconds_to_wait = self._megapixelstep_wait_seconds(pending, config)
        started = self._card_pause_started.get(card)
        if started is None:
            self._card_pause_started[card] = self._clock()
            if seconds_to_wait > _CARD_PAUSE_LOG_FLOOR_SECONDS:
                logger.info(
                    f"Pausing job pops for card {card} for {round(seconds_to_wait, 2)} seconds so its "
                    f"long-running jobs can make progress ({pending} megapixelsteps charged to the card, "
                    f"budget {budget}).",
                )
            return True
        return self._clock() - started < seconds_to_wait

    def finish_card_pause(self, card: int) -> None:
        """Close a pause when the backlog drains or the card uses its turn."""
        started = self._card_pause_started.pop(card, None)
        if started is None:
            return
        elapsed = self._clock() - started
        if elapsed > _CARD_PAUSE_LOG_FLOOR_SECONDS:
            logger.info(f"Job pops for card {card} resume after a {round(elapsed, 2)} second megapixelstep pause.")

    @staticmethod
    def card_megapixelstep_pause_applies(
        *,
        pending: int,
        budget: int,
        standby_jobs: int,
        config: reGenBridgeData,
    ) -> bool:
        """Return whether a card's figures call for a megapixelstep pause.

        The card is over its budget, and it holds a standby job or its queue size is zero. The pause timer
        is separate. This check does not read or move it.
        """
        return pending > budget and not (config.queue_size > 0 and standby_jobs < 1)

    def card_megapixelstep_wait_remaining(
        self,
        card: int,
        *,
        pending: int,
        config: reGenBridgeData,
        now: float,
    ) -> float | None:
        """Seconds one card's megapixelstep pause still holds its pops, or None while the card is not paused."""
        started = self._card_pause_started.get(card)
        if started is None:
            return None
        remaining = self._megapixelstep_wait_seconds(pending, config) - (now - started)
        return remaining if remaining > 0 else None

    def _should_preserve_standby_job(self, bridge_data: reGenBridgeData) -> bool:
        """Return whether popping should continue to fill the first standby slot.

        Only a job that could be dispatched now is standby. A job waiting for its LoRA or textual-inversion
        files cannot take a free lane, so it does not stop the worker popping.
        """
        queue_size = bridge_data.queue_size
        if queue_size <= 0:
            return False

        return self._job_tracker.count_dispatchable_queued_jobs() < 1

    def _calculate_megapixelstep_wait(self, bridge_data: reGenBridgeData) -> float:
        """Calculate how many seconds to wait based on pending megapixelsteps and config."""
        return self._megapixelstep_wait_seconds(self._job_tracker.get_pending_megapixelsteps(), bridge_data)

    @staticmethod
    def _megapixelstep_wait_seconds(pending: int, bridge_data: reGenBridgeData) -> float:
        """Calculate the pause for ``pending`` megapixelsteps under one config, worker-wide or one card's."""
        if pending < 40:
            seconds_to_wait = pending * 0.5
        elif pending < 80:
            seconds_to_wait = pending * 0.7
        else:
            seconds_to_wait = pending * 0.8

        if bridge_data.max_threads > 1:
            seconds_to_wait *= 0.75

        if bridge_data.high_performance_mode:
            seconds_to_wait *= 0.2
            if seconds_to_wait < 35:
                seconds_to_wait = 1
        elif bridge_data.moderate_performance_mode:
            seconds_to_wait *= 0.4
            if seconds_to_wait < 20:
                seconds_to_wait = 1

        return seconds_to_wait
