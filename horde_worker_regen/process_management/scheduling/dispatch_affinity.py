"""Bounded affinity line-skips: let resident-model jobs pass a cold FIFO head under a time+count budget.

Under diverse traffic (many distinct models per hour), strict-FIFO dispatch forces an unload+stage+preload
cycle per job while the head's model is cold. The existing resident-model bypass only fires when the head's
model is forecast to load, so during the head's preload-defer windows a job whose model is already resident
sits idle behind the cold head. Letting the resident job pass keeps the card fed, but an unbounded bypass
could starve the head behind a steady stream of resident work.

This module bounds the bypass. A displaced head may be passed by resident-model jobs only while inside a
skip budget: a wall-clock window and a hard skip count, both keyed to the head's identity. When either bound
is reached the bypass stops and dispatch falls back to making room for the head, which never lost its queue
position. The bound is unconditional: there is no path that raises it to infinity. A ``max_skips`` of 0 is a
full off-switch (no affinity skips at all).

The budget is one of the two members of :class:`SchedulerBudget`, and
:func:`affinity_skip_disclosure` is where that member reaches a reader: the bypass holds the head without
returning any admission verdict, so the disclosure is the only runtime surface that names which budget is
spending the head's queue position.

Pure and table-testable; no scheduler/process imports. The scheduler owns the mutable ``AffinitySkipState``
and advances it only on committed dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass

from horde_worker_regen.process_management.scheduling.scheduler_budget import SchedulerBudget

_AFFINITY_MAX_SKIPS = 6
"""The hard ceiling on how many times one head may be passed by affinity line-skips before it reclaims."""

_DEFAULT_AFFINITY_TTL_SECONDS = 150.0
"""Assumed job ttl when the horde has not supplied one, used to size the skip budget conservatively."""

_AFFINITY_BUDGET_FRACTION = 0.2
"""Fraction of the job ttl a displaced head may spend being bypassed before it reclaims the slot."""

_AFFINITY_BUDGET_MIN_SECONDS = 15.0
"""Floor so a short ttl still allows at least one useful bypass window."""

_AFFINITY_BUDGET_MAX_SECONDS = 45.0
"""Ceiling so a long ttl does not let the head sit bypassed for an unbounded stretch."""

ANTI_STARVATION_TTL_FRACTION = 0.3
"""Fraction of a queued head's ttl past which resident-model bypass yields so the head's own preload runs.

The affinity skip budget measures from the head's first bypass, so it does not bound the head's total age
since it was popped: a head that waited in queue before its first skip can still be bypassed well past a
winnable window, and by the time it dispatches the horde has aborted it as too slow. This absolute age gate,
anchored at ``time_popped`` and the job's own ttl, closes that gap independently of the skip budget. Sized
below the affinity budget fraction so the head reclaims its slot with enough of the ttl left for its own
staging, sampling, and submission."""


def head_aged_past_anti_starvation(
    *,
    now: float,
    popped_at: float | None,
    ttl: float | None,
    fallback_ttl: float | None,
) -> bool:
    """Whether a queued head has waited past the anti-starvation fraction of its ttl and must not be bypassed.

    Measures the head's absolute age since pop against its own ttl (``ttl`` when the horde supplied one, else
    ``fallback_ttl``, the most recent ttl the worker saw). False when neither a ttl nor a pop time is known, so
    a job the horde gave no ttl keeps the pure skip-budget behaviour and is never forced off the bypass path.
    """
    effective_ttl = ttl if ttl is not None else fallback_ttl
    if effective_ttl is None or effective_ttl <= 0 or popped_at is None:
        return False
    return now - popped_at > ANTI_STARVATION_TTL_FRACTION * effective_ttl


@dataclass(frozen=True)
class AffinitySkipState:
    """The skip window for the currently-tracked displaced head.

    ``head_job_id`` names the head the window belongs to; a different head resets the window. ``first_skip_time``
    stamps the first committed skip against that head (the wall-clock budget runs from there), and ``skip_count``
    counts committed skips. The empty default (no head, zero skips) is the initial state before any bypass.
    """

    head_job_id: str | None = None
    first_skip_time: float = 0.0
    skip_count: int = 0


def fallback_ttl_seconds(recent_job_ttl: float | None) -> float:
    """Return the ttl a hold assumes for a job the horde gave none.

    The most recent horde-supplied ttl, or the default the skip budget is sized on when the worker has received none.
    """
    return recent_job_ttl if recent_job_ttl is not None else _DEFAULT_AFFINITY_TTL_SECONDS


def affinity_budget_seconds(recent_job_ttl: float | None) -> float:
    """Return the wall-clock seconds a displaced head may be bypassed, derived from the job ttl.

    The displaced head's worst case (the skip window, then its own staging/preload, sampling, and
    post-inference tail) must sit well inside the ttl or the head ages past its deadline and the horde aborts
    it. Spending only a fraction of the ttl on bypassing leaves most of it for the head's own load and run; the
    clamp keeps the window sane when the ttl is very short or very long.

    Args:
        recent_job_ttl: The most recent horde-supplied job ttl in seconds, or None if none was supplied.

    Returns:
        The budget in seconds, clamped to ``[_AFFINITY_BUDGET_MIN_SECONDS, _AFFINITY_BUDGET_MAX_SECONDS]``.
    """
    ttl = fallback_ttl_seconds(recent_job_ttl)
    budget = _AFFINITY_BUDGET_FRACTION * ttl
    return max(_AFFINITY_BUDGET_MIN_SECONDS, min(budget, _AFFINITY_BUDGET_MAX_SECONDS))


def utilities_lane_hold_expired(
    *,
    now: float,
    popped_at: float | None,
    ttl: float | None,
    recent_job_ttl: float | None,
    expected_sampling_seconds: float | None,
) -> bool:
    """Whether a job held for the image-utilities lane has run out of time to wait for it.

    The hold may last until the job's ttl from pop, less its expected sampling seconds, less the skip budget
    (:func:`affinity_budget_seconds`). This is longer than the anti-starvation share. That share exists to step a
    stuck head aside so its own preload can run, and a held job has not been offered a lane yet, so it does not
    need to step aside. What the job still needs once the lane serves its type is its sampling and the
    tail after it.

    The skip budget stands in for that tail (staging, decode, safety and submit). It is the module's existing
    allowance for a head's own work after a wait, sized from the ttl and clamped, and no measured
    finished-to-submit figure is available to the scheduler.

    With no expected sampling figure (a signature with neither a calibrated median nor a benchmark seed), the
    hold ends at the anti-starvation share (:func:`head_aged_past_anti_starvation`). Without a figure the time
    left after the wait is unknown, and the share is the bound the module already applies to a head whose
    remaining work it cannot price.

    A job with no ttl is measured against :func:`fallback_ttl_seconds`. A job with no pop time or with a ttl
    that is not positive is reported expired, so every hold has a bound. The caller faults an expired hold with
    the reason it uses for any extended-ControlNet job the worker cannot serve.

    Args:
        now: The current wall-clock time.
        popped_at: When the job was popped, or None when unknown.
        ttl: The job's horde-supplied ttl in seconds, or None.
        recent_job_ttl: The most recent horde-supplied ttl the worker received, or None.
        expected_sampling_seconds: The performance model's expected sampling seconds for the job, or None.
    """
    if popped_at is None:
        return True
    effective_ttl = ttl if ttl is not None else fallback_ttl_seconds(recent_job_ttl)
    if effective_ttl <= 0:
        return True
    if expected_sampling_seconds is None:
        return head_aged_past_anti_starvation(now=now, popped_at=popped_at, ttl=effective_ttl, fallback_ttl=None)
    deadline = popped_at + effective_ttl - expected_sampling_seconds - affinity_budget_seconds(recent_job_ttl)
    return now > deadline


def affinity_skip_allowed(
    state: AffinitySkipState,
    head_job_id: str | None,
    now: float,
    budget_seconds: float,
    max_skips: int,
) -> bool:
    """Whether a resident-model job may bypass the head named by ``head_job_id`` right now.

    A fresh head (one the window does not yet track) is always allowed a first bypass. A head already tracked
    is allowed only while it is under both bounds: fewer than ``max_skips`` committed skips and less than
    ``budget_seconds`` elapsed since its first skip. A ``max_skips`` of 0 (or a non-positive budget) is a full
    off-switch. A None head id (no dispatchable head) is never bypassable.

    Args:
        state: The current skip window.
        head_job_id: The identity of the FIFO head being considered for bypass.
        now: The current wall-clock time in seconds.
        budget_seconds: The wall-clock bypass budget from :func:`affinity_budget_seconds`.
        max_skips: The hard skip ceiling (0 disables affinity skips entirely).

    Returns:
        True if the head may be bypassed by a resident-model job, else False.
    """
    if head_job_id is None or max_skips <= 0 or budget_seconds <= 0:
        return False
    if state.head_job_id != head_job_id:
        return True
    if state.skip_count >= max_skips:
        return False
    return (now - state.first_skip_time) < budget_seconds


def record_affinity_skip(state: AffinitySkipState, head_job_id: str, now: float) -> AffinitySkipState:
    """Return the window advanced by one committed skip against ``head_job_id``.

    A skip against a head the window does not yet track starts a fresh window (count 1, budget clock starting
    now). A skip against the tracked head increments the count and keeps the original budget start, so the
    wall-clock budget always measures from the first skip.

    Args:
        state: The current skip window.
        head_job_id: The head that was just bypassed.
        now: The current wall-clock time in seconds.

    Returns:
        The advanced :class:`AffinitySkipState`.
    """
    if state.head_job_id != head_job_id:
        return AffinitySkipState(head_job_id=head_job_id, first_skip_time=now, skip_count=1)
    return AffinitySkipState(
        head_job_id=head_job_id,
        first_skip_time=state.first_skip_time,
        skip_count=state.skip_count + 1,
    )


def affinity_skip_disclosure(
    state: AffinitySkipState,
    *,
    now: float,
    budget_seconds: float,
    max_skips: int,
) -> str:
    """Return what the budget has spent on the tracked head, stamped with its enumerable name.

    Both bounds are reported because either alone ends the bypass, and the stamp names the budget doing the
    holding: a reader who sees a head being passed can otherwise only infer which rule is spending its queue
    position. Purely observed quantities, so this belongs to a formatted line and never to a compared reason.

    Args:
        state: The current skip window (its counters are what is reported).
        now: The current wall-clock time in seconds.
        budget_seconds: The wall-clock bypass budget from :func:`affinity_budget_seconds`.
        max_skips: The hard skip ceiling the count is measured against.

    Returns:
        The budget member, the committed skips against the ceiling, and the wall-clock window left.
    """
    remaining_seconds = max(0.0, budget_seconds - (now - state.first_skip_time))
    return (
        f"{SchedulerBudget.AFFINITY_LINE_SKIP.value} {state.skip_count}/{max_skips}, "
        f"remaining budget {remaining_seconds:.0f}s"
    )
