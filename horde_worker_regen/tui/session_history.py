"""Read and compare retained worker sessions for both dashboards."""

from __future__ import annotations

import math
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.tui.formatters import WORKLOAD_LABELS

analysis_lock = threading.Lock()


def _session_summary(paths: list[Path]) -> dict[str, float | None]:
    """Summarize exported completions across all roles without reading prompts or retaining raw rows."""
    from horde_worker_regen.analysis.session_duty import read_stats_payloads

    roles: Counter[str] = Counter()
    faults = completed = paid = duty_samples = 0
    kudos = duty = 0.0
    start = end = None
    for row in read_stats_payloads(paths):
        if row.get("event") == "stats_sample" and isinstance(sample := row.get("sample"), dict):
            stamp = sample.get("timestamp")
            if isinstance(stamp, (int, float)) and math.isfinite(stamp):
                start = stamp if start is None else min(start, stamp)
                end = stamp if end is None else max(end, stamp)
            busy = sample.get("gpu_duty_percent")
            if isinstance(busy, (int, float)) and 0 <= busy <= 100:
                duty_samples += 1
                duty += busy
        if row.get("event") != "job_completed" or not isinstance(job := row.get("job"), dict):
            continue
        if job.get("faulted"):
            faults += 1
            continue
        completed += 1
        roles[str(job.get("workload", WorkloadKind.IMAGE_GENERATION.value))] += 1
        reward = job.get("kudos_reward")
        if isinstance(reward, (int, float)) and math.isfinite(reward):
            kudos += reward
            paid += 1
    return {
        "Recorded minutes": (end - start) / 60 if end is not None and start is not None and end > start else None,
        "Requests delivered": completed,
        **{label: roles[kind.value] for kind, label in WORKLOAD_LABELS.items()},
        "Faults": faults,
        "Recorded kudos": kudos if paid else None,
        "Kudos per rewarded request": kudos / paid if paid else None,
        "Average GPU utilization (%)": duty / duty_samples if duty_samples else None,
    }


def session_history(params: dict[str, str]) -> dict[str, Any]:
    """Open at most two server-discovered retained sessions, only on explicit request."""
    from horde_worker_regen.analysis.session_duty import discover_stats_sessions
    from horde_worker_regen.stats_operations import default_stats_dir

    sessions = {
        key: paths
        for key, paths in reversed(discover_stats_sessions(default_stats_dir()))
        if not any(path.is_symlink() for path in paths)
    }
    chosen = params.get("session")
    reference = params.get("compare")
    values: list[dict[str, Any]] = []
    if chosen:
        if chosen not in sessions or (reference and reference not in sessions):
            raise ValueError("A selected session is no longer available. Reopen saved sessions.")
        if not analysis_lock.acquire(blocking=False):
            raise ValueError("An analysis is already running. Try again shortly.")
        try:
            selected = _session_summary(sessions[chosen])
            previous = _session_summary(sessions[reference]) if reference else {}
        finally:
            analysis_lock.release()
        for label, now in selected.items():
            old = previous.get(label)
            values.append(
                {
                    "label": label,
                    "now": now,
                    "previous": old,
                    "difference": now - old if now is not None and old is not None else None,
                }
            )
    return {"sessions": list(sessions), "chosen": chosen, "reference": reference, "values_by_metric": values}
