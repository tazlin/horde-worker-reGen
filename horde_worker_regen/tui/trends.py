"""Shared fixed-window trend helpers for dashboard sparkline data."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from horde_worker_regen.app_state import OverviewTrendWindow

if TYPE_CHECKING:
    from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerStateSnapshot

TREND_WINDOW_SECONDS: dict[OverviewTrendWindow, float | None] = {
    OverviewTrendWindow.FIVE_MINUTES: 5 * 60.0,
    OverviewTrendWindow.FIFTEEN_MINUTES: 15 * 60.0,
    OverviewTrendWindow.THIRTY_MINUTES: 30 * 60.0,
    OverviewTrendWindow.SIXTY_MINUTES: 60 * 60.0,
    OverviewTrendWindow.TWO_HOURS: 120 * 60.0,
    OverviewTrendWindow.ALL: None,
}


def trend_bounds(
    window: OverviewTrendWindow,
    *,
    now: float | None = None,
    session_start: float | None = None,
    epoch: float | None = None,
) -> tuple[float, float, float | None]:
    """Return ``(start, end, configured_seconds)`` for a selected trend window."""
    end = now if now is not None else time.time()
    configured = TREND_WINDOW_SECONDS[window]
    if configured is None:
        start = session_start if session_start is not None else epoch if epoch is not None else end
        if epoch is not None:
            start = max(start, epoch)
        return start, end, None
    start = end - configured
    if epoch is not None:
        start = max(start, epoch)
    return start, end, configured


def fixed_float_buckets(
    samples: Sequence[tuple[float, float]],
    window: OverviewTrendWindow,
    *,
    now: float | None = None,
    session_start: float | None = None,
    epoch: float | None = None,
    buckets: int = 48,
) -> list[float]:
    """Bucket timestamped float samples across the whole selected span, filling empty buckets with zero."""
    start, end, configured = trend_bounds(window, now=now, session_start=session_start, epoch=epoch)
    span = configured if configured is not None else max(end - start, 1.0)
    if buckets <= 0 or span <= 0:
        return []
    bucket_seconds = span / buckets
    totals = [0.0 for _ in range(buckets)]
    counts = [0 for _ in range(buckets)]
    for timestamp, value in samples:
        if timestamp < start or timestamp > end:
            continue
        index = min(buckets - 1, max(0, int((timestamp - start) / bucket_seconds)))
        totals[index] += value
        counts[index] += 1
    return [totals[index] / counts[index] if counts[index] else 0.0 for index in range(buckets)]


def fixed_ratio_deltas(
    samples: Sequence[tuple[float, float, float]],
    window: OverviewTrendWindow,
    *,
    now: float | None = None,
    session_start: float | None = None,
    epoch: float | None = None,
    buckets: int = 48,
) -> tuple[float | None, list[float], float]:
    """Return a windowed rate, bucketed numerator deltas, and sampled span for paired cumulative counters.

    Each sample is ``(timestamp, numerator_cumulative, denominator_cumulative)``. The rate is the numerator
    earned across the window divided by the *denominator* earned across it (times 3600). When the denominator
    is productive seconds, this yields an "active" rate that excludes idle/maintenance time inside the window
    rather than dividing by raw wall-clock. The bucket series is the per-bucket numerator delta (throughput
    shape), matching how the counter-delta sparklines read; empty buckets stay zero.
    """
    start, end, configured = trend_bounds(window, now=now, session_start=session_start, epoch=epoch)
    span = configured if configured is not None else max(end - start, 1.0)
    if buckets <= 0 or span <= 0:
        return None, [], 0.0
    bucket_seconds = span / buckets
    in_window = [
        (timestamp, numerator, denominator)
        for timestamp, numerator, denominator in samples
        if start <= timestamp <= end
    ]
    if len(in_window) < 2:
        return None, [0.0 for _ in range(buckets)], 0.0
    deltas = [0.0 for _ in range(buckets)]
    for previous, current in zip(in_window, in_window[1:], strict=False):
        numerator_delta = max(0.0, current[1] - previous[1])
        index = min(buckets - 1, max(0, int((current[0] - start) / bucket_seconds)))
        deltas[index] += numerator_delta
    numerator_total = max(0.0, in_window[-1][1] - in_window[0][1])
    denominator_total = max(0.0, in_window[-1][2] - in_window[0][2])
    sampled_span = max(in_window[-1][0] - in_window[0][0], 0.0)
    rate = (numerator_total / denominator_total * 3600.0) if denominator_total > 0 else None
    return rate, deltas, sampled_span


def fixed_counter_deltas(
    samples: Sequence[tuple[float, int]],
    window: OverviewTrendWindow,
    *,
    now: float | None = None,
    session_start: float | None = None,
    epoch: float | None = None,
    buckets: int = 48,
) -> tuple[float | None, list[float], float]:
    """Return jobs/hr, bucketed completion deltas, and sampled span for cumulative counter samples."""
    start, end, configured = trend_bounds(window, now=now, session_start=session_start, epoch=epoch)
    span = configured if configured is not None else max(end - start, 1.0)
    if buckets <= 0 or span <= 0:
        return None, [], 0.0
    bucket_seconds = span / buckets
    in_window = [(timestamp, count) for timestamp, count in samples if start <= timestamp <= end]
    if len(in_window) < 2:
        return None, [0.0 for _ in range(buckets)], 0.0
    deltas = [0.0 for _ in range(buckets)]
    for previous, current in zip(in_window, in_window[1:], strict=False):
        delta = max(0, current[1] - previous[1])
        index = min(buckets - 1, max(0, int((current[0] - start) / bucket_seconds)))
        deltas[index] += float(delta)
    completed = sum(deltas)
    rate_span = span if configured is not None else max(in_window[-1][0] - in_window[0][0], 1.0)
    sampled_span = max(in_window[-1][0] - in_window[0][0], 0.0)
    return (completed / rate_span * 3600.0 if rate_span > 0 else None), deltas, sampled_span


def trend_charts(snapshot: WorkerStateSnapshot, params: dict[str, str]) -> dict[str, Any]:
    """Bucket the same exact and decimated samples used by the terminal overview."""
    try:
        window = OverviewTrendWindow(params.get("window", "15m"))
    except ValueError:
        raise ValueError("Choose a trend window from the list.") from None
    result: dict[str, Any] = {"window": window, "windows": list(OverviewTrendWindow), "charts": []}
    history = snapshot.stats_history_backfill
    if not history:
        return result
    records = {s.timestamp: s for s in (*history.all_session_samples, *history.recent_samples)}
    latest = snapshot.latest_stats_sample
    if latest:
        records[latest.timestamp] = latest
    if len(records) < 2:
        return result
    series = [records[t] for t in sorted(records)]
    start = snapshot.session_start_time or series[0].timestamp
    end = snapshot.timestamp
    jobs, job_counts, _ = fixed_counter_deltas(
        [(s.timestamp, s.jobs_submitted) for s in series], window, now=end, session_start=start
    )
    kudos_history = [
        (s.timestamp, s.kudos_this_session, s.eligible_seconds_total)
        for s in series
        if s.kudos_this_session is not None
    ]
    earnings, kudos, _ = fixed_ratio_deltas(kudos_history, window, now=end, session_start=start)
    duty = [(s.timestamp, s.gpu_duty_percent) for s in series if s.gpu_duty_percent is not None]
    usage = fixed_float_buckets(duty, window, now=end, session_start=start)
    measured = fixed_float_buckets([(t, 1.0) for t, _ in duty], window, now=end, session_start=start)
    left, right, _ = trend_bounds(window, now=end, session_start=start)
    result["slice_seconds"] = max(1.0, right - left) / len(usage)
    charts = [("Requests submitted", job_counts, jobs, "per hour")]
    if len(kudos_history) > 1:
        charts.append(("Kudos earned", kudos, earnings, "per active hour"))
    if duty:
        charts.append(("GPU utilization", usage, duty[-1][1], "% at last reading"))
    result["charts"] = [
        {
            "heading": heading,
            "bars": values,
            "numbers": [v if seen else None for v, seen in zip(values, measured, strict=True)]
            if values is usage
            else values,
            "peak": max(values),
            "value": value,
            "units": units,
        }
        for heading, values, value, units in charts
    ]
    return result
