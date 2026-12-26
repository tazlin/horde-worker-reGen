"""Read-only operator projections and allowlisted local dashboard commands."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from horde_worker_regen import __version__
from horde_worker_regen.analysis.redaction import Redactor
from horde_worker_regen.app_state import AppStateStore, OverviewTrendWindow
from horde_worker_regen.benchmark.progress_channel import decode_plan_rows
from horde_worker_regen.dashboard.assessment_controls import AXIS_GROUPS, TIER_TOGGLES
from horde_worker_regen.dashboard.pages import Page
from horde_worker_regen.dashboard.wording import humanize
from horde_worker_regen.process_management.models.download_scheduler import DownloadPriorityPolicy
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.tui.benchmark_launcher import (
    BenchmarkOptions,
    BenchmarkSupervisor,
    apply_known_good_to_config,
    apply_suggested_to_config,
    record_suggested_as_known_good,
    suggested_config_overrides,
)
from horde_worker_regen.tui.config_form import load_config, load_revision
from horde_worker_regen.tui.formatters import WORKLOAD_LABELS, human_bytes
from horde_worker_regen.tui.log_tailer import LogFollower, default_log_dir, discover_bridge_logs_grouped
from horde_worker_regen.tui.recommendations import analyze
from horde_worker_regen.tui.trends import fixed_counter_deltas, fixed_float_buckets, fixed_ratio_deltas
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode

if TYPE_CHECKING:
    from horde_worker_regen.analysis.finding_kinds import Finding
    from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerStateSnapshot
    from horde_worker_regen.tui.attach import AttachedWorkerSupervisor


_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
_TIERS = tuple(toggle.tier.value for toggle in TIER_TOGGLES)
_AXES = tuple(toggle.axis.value for _, toggles in AXIS_GROUPS for toggle in toggles)
_benchmark = BenchmarkSupervisor()
_benchmark_lock = threading.RLock()
_analysis_lock = threading.Lock()
_NEEDS_FILES_MESSAGE = "Open the dashboard on the computer that runs the worker, from the worker's folder."


def benchmark_active() -> bool:
    """Update the benchmark's progress and return whether it is still being prepared or running."""
    with _benchmark_lock:
        _benchmark.tick()
        return _benchmark.is_active


def close() -> None:
    """Stop the browser-owned benchmark process tree when the server shuts down."""
    with _benchmark_lock:
        _benchmark.stop()


def _redactor() -> Redactor:
    data = load_config()
    keys = ("api_key", "civitai_api_token", "CIVIT_API_TOKEN", "text_backend_password")
    secrets = [str(data[k]) for k in keys if data.get(k)]
    for prefix in ("AIWORKER_", "AIWORKER_REGEN_", ""):
        secrets.extend(os.environ[prefix + k.upper()] for k in keys if os.getenv(prefix + k.upper()))
    return Redactor(secret_values=secrets)


def _logs(params: dict[str, str]) -> dict[str, Any]:
    paths = {
        item.path.name: item.path
        for group in discover_bridge_logs_grouped().values()
        for item in group
        if item.path.is_file() and not item.path.is_symlink()
    }
    name = params.get("file", next(iter(paths), ""))
    level = params.get("level", "")
    if (name and name not in paths) or (level and level not in _LEVELS):
        raise ValueError("Choose a log and level from the list.")
    needle = params.get("search", "")[:128]
    redactor = _redactor()
    lines: list[str] = []
    if name:
        for line in LogFollower(paths[name], tail_bytes=256 * 1024).poll():
            clean, _ = redactor.scrub(line)
            if level and f" | {level}" not in clean:
                continue
            if needle.casefold() in clean.casefold():
                lines.append(clean)
    return {
        "files": list(paths),
        "file": name,
        "levels": _LEVELS,
        "level": level,
        "search": needle,
        "lines": lines[-400:],
    }


def _finding(item: Finding, scrubber: Redactor) -> dict[str, str]:
    return {
        "severity": item.severity.value,
        "headline": scrubber.scrub(item.headline)[0],
        "action": scrubber.scrub(item.action)[0],
        "details": scrubber.scrub("\n".join([item.detail, *item.evidence]))[0],
    }


def _diagnostics(params: dict[str, str]) -> dict[str, Any]:
    from horde_worker_regen.analysis.diagnose import diagnose_views

    path = default_log_dir()
    if not path.exists() or not any(path.glob("bridge*.log")):
        return {"sessions": []}
    if not _analysis_lock.acquire(blocking=False):
        raise ValueError("Log analysis is already running. Try again shortly.")
    try:
        redactor = _redactor()
        results = diagnose_views(path, recent=None if params.get("history") == "all" else 3)
        return {
            "sessions": [
                {
                    "label": f"{d.session.log_kind.value.title()} #{d.session.index} · {d.session.end_reason}",
                    "findings": [_finding(f, redactor) for f in d.findings],
                }
                for d in reversed(results)
            ]
        }
    finally:
        _analysis_lock.release()


def _assessment(params: dict[str, str]) -> dict[str, Any]:
    from horde_worker_regen.benchmark.history import compare_reports, list_runs, load_report

    history = list_runs(Path("benchmark_results"))
    rows = [
        {
            "when": datetime.fromtimestamp(item.created_at).astimezone().strftime("%Y-%m-%d %H:%M"),
            "gpu": item.gpu_name,
            "passed": f"{item.levels_passed}/{item.levels_total}",
            "id": item.run_id,
            "findings": item.num_findings,
        }
        for item in history
    ]
    comparison = None
    report_text = ""
    if "run" in params:
        from horde_worker_regen.benchmark.capabilities.report_render import render_markdown

        index = next((i for i, item in enumerate(history) if item.run_id == params["run"]), None)
        if index is None:
            raise ValueError("Choose a run from the saved assessments.")
        report = load_report(Path(history[index].run_dir))
        if report is not None:
            report_text = _redactor().scrub(render_markdown(report))[0]
            previous = index + 1
            if params.get("compare"):
                previous = next((i for i, item in enumerate(history) if item.run_id == params["compare"]), -1)
                if previous < 0:
                    raise ValueError("Choose a comparison from the saved assessments.")
            if previous < len(history):
                older = load_report(Path(history[previous].run_dir))
                if older is not None:
                    comparison = compare_reports(older, report)

    saved = AppStateStore().load().last_known_good_settings
    _, revision = load_revision()
    with _benchmark_lock:
        active = benchmark_active()
        state = _benchmark.run_state
        suggestion = None
        if not active and _benchmark.report and state.suggestion_confirmed:
            suggestion = suggested_config_overrides(_benchmark.report.suggested_bridge_data)
        return {
            "history": rows,
            "report": report_text,
            "comparison": comparison,
            "selected_run": params.get("run"),
            "tiers": TIER_TOGGLES,
            "groups": AXIS_GROUPS,
            "active": active,
            "assessment_status": _benchmark.status.value,
            "revision": revision,
            "saved_digest": saved.config_digest if saved else None,
            "phase": state.startup_phase,
            "reason": state.stop_reason,
            "levels": list(state.levels.values()),
            "suggestion": suggestion,
            "run_id": state.run_id,
            "guidance": state.model_guidance,
            "decisions": state.suggestion_decisions,
        }


def _trends(snapshot: WorkerStateSnapshot, params: dict[str, str]) -> dict[str, Any]:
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
    charts = [("Requests submitted", job_counts, jobs, "per hour")]
    if len(kudos_history) > 1:
        charts.append(("Kudos earned", kudos, earnings, "per active hour"))
    if duty:
        charts.append(("GPU utilization", usage, duty[-1][1], "% at last reading"))
    result["charts"] = [
        {"heading": heading, "bars": values, "peak": max(values), "value": value, "units": units}
        for heading, values, value, units in charts
    ]
    return result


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


def _history(params: dict[str, str]) -> dict[str, Any]:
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
        if not _analysis_lock.acquire(blocking=False):
            raise ValueError("An analysis is already running. Try again shortly.")
        try:
            selected = _session_summary(sessions[chosen])
            previous = _session_summary(sessions[reference]) if reference else {}
        finally:
            _analysis_lock.release()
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


@dataclass(frozen=True)
class ToolRequest:
    """Represents one request for a tool page, with the attached host and its latest readings."""

    supervisor: AttachedWorkerSupervisor
    snapshot: WorkerStateSnapshot | None
    """The latest snapshot, or None while the host is disconnected or has not relayed one."""
    params: dict[str, str]
    files: bool
    """Whether the host confirmed the files beside this dashboard, so file-backed parts may be shown."""


def _control_view(request: ToolRequest) -> dict[str, Any]:
    snapshot = request.snapshot
    return {
        "auto_start": AppStateStore().load().auto_start_worker if request.files else None,
        "paused": snapshot.supervisor_paused if snapshot else False,
        "maintenance": snapshot.worker_details_maintenance if snapshot else False,
    }


def _downloads_view(request: ToolRequest) -> dict[str, Any]:
    status = request.snapshot.downloads if request.snapshot else None
    return {
        "downloads": status,
        "policies": list(DownloadPriorityPolicy),
        "active": (status.active or ([status.current] if status.current else [])) if status else [],
    }


def _stats_view(request: ToolRequest) -> dict[str, Any]:
    if request.params.get("history") == "1" and request.files:
        return {"history": _history(request.params)}
    snapshot = request.snapshot
    if snapshot is None:
        return {}
    return {
        "trends": _trends(snapshot, request.params),
        "totals": {WORKLOAD_LABELS.get(kind, kind.value): row for kind, row in snapshot.workload_totals.items()},
        "rollups": {
            "Models": snapshot.stats_model_rollups,
            "Model families": snapshot.stats_baseline_rollups,
            "Processing tasks": snapshot.stats_form_rollups,
        },
        "earnings": snapshot.card_earning.rows,
        "export": snapshot.stats_export.enabled,
        "size": human_bytes(snapshot.stats_export.bytes_in_stats_files),
        "warnings": snapshot.stats_export.warning_over_50_mib,
    }


def _gpus_view(request: ToolRequest) -> dict[str, Any]:
    snapshot = request.snapshot
    if snapshot is None:
        return {}
    return {
        "cards": snapshot.per_card,
        "duty": snapshot.gpu_utilization_mean_percent_per_card,
        "readings": snapshot.startup_context_readings,
    }


def _live_view(request: ToolRequest) -> dict[str, Any]:
    snapshot = request.snapshot
    if snapshot is None:
        return {}
    ram = snapshot.system_memory
    memory: dict[str, str] = {}
    if ram:
        memory = {"Installed": human_bytes(ram.total_bytes), "Available": human_bytes(ram.available_bytes)}
        memory.update({humanize(role): human_bytes(size) for role, size in ram.worker_rss_by_role.items()})
    return {"processes": snapshot.processes, "memory": memory}


def _insights_view(request: ToolRequest) -> dict[str, Any]:
    snapshot = request.snapshot
    if snapshot is None:
        return {"sessions": []}
    fake = request.supervisor.mode is WorkerProcessMode.FAKE
    scrubber = Redactor(secret_values=[]) if fake else _redactor()
    return {
        "sessions": [{"label": "", "findings": [_finding(item, scrubber) for item in analyze(snapshot)]}],
        "pool": snapshot.model_pool,
    }


_NEEDS_READINGS = frozenset({Page.DOWNLOADS, Page.STATS, Page.GPUS, Page.LIVE, Page.INSIGHTS})
"""Pages that show the worker's live readings, which are not available before the first snapshot."""

_VIEWS: dict[Page, Callable[[ToolRequest], dict[str, Any]]] = {
    Page.CONTROL: _control_view,
    Page.DOWNLOADS: _downloads_view,
    Page.STATS: _stats_view,
    Page.GPUS: _gpus_view,
    Page.LIVE: _live_view,
    Page.INSIGHTS: _insights_view,
    Page.LOGS: lambda request: _logs(request.params),
    Page.DIAGNOSTICS: lambda request: _diagnostics(request.params),
    Page.BENCHMARK: lambda request: _assessment(request.params),
}


def view(page: Page, supervisor: AttachedWorkerSupervisor, params: dict[str, str], *, files: bool) -> dict[str, Any]:
    """Build the template context for one tool page, keeping expensive reads off the poll path.

    Args:
        page: The tool page being rendered.
        supervisor: The attached worker host.
        params: The page's query string.
        files: Whether the host confirmed the files beside this dashboard. Without that, the parts of a
            page that read or write those files are left out.

    Returns:
        The page's values, with ``status``, ``running`` and ``waiting`` describing the worker. ``waiting``
        is set when the page shows live readings and the worker has not sent any yet.
    """
    ready = supervisor.connected and supervisor.lifecycle_resolved
    snapshot = supervisor.latest_snapshot if ready else None
    saved_sessions = page is Page.STATS and params.get("history") == "1" and files
    data: dict[str, Any] = {
        "status": supervisor.status.value if ready else "disconnected",
        "running": ready and supervisor.status is SupervisorStatus.RUNNING,
        "waiting": page in _NEEDS_READINGS and snapshot is None and not saved_sessions,
        "files": files,
    }
    data.update(_VIEWS[page](ToolRequest(supervisor, snapshot, params, files)))
    return data


def _options(payload: dict[str, Any], supervisor: AttachedWorkerSupervisor) -> BenchmarkOptions:
    tiers = payload.get("tiers")
    if not isinstance(tiers, list) or not tiers or any(t not in _TIERS for t in tiers):
        raise ValueError("Select at least one model family.")
    excluded = payload.get("exclude", [])
    if not isinstance(excluded, list) or any(axis not in _AXES for axis in excluded):
        raise ValueError("Choose checks from the assessment list.")
    minutes = payload.get("minutes")
    if minutes is not None and (
        isinstance(minutes, bool)
        or not isinstance(minutes, (int, float))
        or not 0 < minutes <= sys.float_info.max / 60
    ):
        raise ValueError("Enter a positive time limit in minutes or leave the field blank.")
    return BenchmarkOptions(
        tiers=list(dict.fromkeys(tiers)),
        process_mode=supervisor.mode.value,
        time_limit_minutes=minutes,
        excluded_capabilities=list(dict.fromkeys(excluded)),
        validate=payload.get("validate", True) is True,
        verbose=payload.get("verbose") is True,
        include_downloads=payload.get("downloads") is True,
        per_card=payload.get("per_card") is True,
    )


def _download_choices() -> dict[str, str]:
    """Resolve the saved selection on demand, rechecking it when the operator confirms."""
    from horde_worker_regen.tui.catalog_cache import CATALOG_CACHE
    from horde_worker_regen.tui.model_resolution import resolve_effective_models

    config = load_config()
    catalog = CATALOG_CACHE.ensure_loaded(want_popularity=True)
    result = resolve_effective_models(
        config.get("models_to_load") or [],
        config.get("models_to_skip") or [],
        catalog.catalog,
        load_large_models=bool(config.get("load_large_models")),
        only_on_disk=bool(config.get("only_models_on_disk")),
        popularity=catalog.popularity,
    )
    if not result.catalog_loaded or result.needs_resolve:
        raise ValueError("Could not resolve the configured models. Retry when the catalogue is available.")
    return {m.name: human_bytes(m.size_bytes) for m in result.included if not m.on_disk}


def _run_assessment(supervisor: AttachedWorkerSupervisor, payload: dict[str, Any]) -> dict[str, Any]:
    action = payload.get("action")
    if action == "plan":
        options = _options(payload, supervisor)
        try:
            result = subprocess.run(
                options.build_plan_command(), capture_output=True, text=True, timeout=90, check=False
            )
            if result.returncode:
                raise ValueError
            plan = decode_plan_rows(result.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            raise ValueError("Could not preview the benchmark. Review the worker logs and try again.") from None
        return {
            "message": "Review the estimated resources before running.",
            "plan": [
                {
                    "level": row.level_id,
                    "vram": row.estimated_vram_mb,
                    "disk": row.min_disk_free_gb,
                    "verdict": row.download_summary or row.verdict or ("Ready" if row.will_run else "Skipped"),
                }
                for row in plan
            ],
        }

    with _benchmark_lock:
        if action == "cancel" and benchmark_active():
            _benchmark.cancel()
            return {"message": "Benchmark cancelled."}
        if supervisor.status is not SupervisorStatus.STOPPED or supervisor.is_alive() or benchmark_active():
            raise ValueError("Stop the worker and wait for any assessment to finish first.")
        if action == "run":
            _benchmark.start(_options(payload, supervisor))
            return {"message": "Benchmark started."}
        revision = payload.get("revision")
        if supervisor.mode is not WorkerProcessMode.REAL or not isinstance(revision, str):
            raise ValueError("Reopen the assessment on a real worker before applying settings.")
        if action == "restore":
            saved = AppStateStore().load().last_known_good_settings
            if saved is None or saved.config_digest != payload.get("digest"):
                raise ValueError("The saved recommendation changed. Refresh the assessment.")
            apply_known_good_to_config(saved.config_snapshot, expected_revision=revision)
            return {"message": "Known-good settings restored. Start the worker when ready."}
        if (
            action == "apply"
            and _benchmark.report
            and _benchmark.run_state.suggestion_confirmed
            and payload.get("run_id") == _benchmark.run_state.run_id
        ):
            suggestion = _benchmark.report.suggested_bridge_data
            apply_suggested_to_config(suggestion, expected_revision=revision)
            record_suggested_as_known_good(suggestion, worker_version=__version__)
            return {"message": "Confirmed settings saved. Start the worker when ready."}
    raise ValueError("No matching assessment is available.")


@dataclass(frozen=True)
class _Command:
    """Represents one operator command that a tool page may send."""

    run: Callable[[AttachedWorkerSupervisor, dict[str, Any]], dict[str, Any] | bool]
    """Runs the command. A bool reports whether the host accepted a plain forwarded request."""
    needs_running: bool = True
    needs_files: bool = False
    """Whether the command reads or writes files beside the worker."""


def _set_auto_start(enabled: bool) -> Callable[[AttachedWorkerSupervisor, dict[str, Any]], dict[str, Any]]:
    def run(_supervisor: AttachedWorkerSupervisor, _payload: dict[str, Any]) -> dict[str, Any]:
        AppStateStore().set_auto_start_worker(enabled)
        return {
            "message": "The worker will start by itself next time."
            if enabled
            else "The worker will wait until you press Start."
        }

    return run


def _restart(supervisor: AttachedWorkerSupervisor, _payload: dict[str, Any]) -> dict[str, Any]:
    if benchmark_active():
        raise ValueError("Wait for the benchmark to finish.")
    supervisor.request_restart()
    return {"message": "Restarting. Jobs in progress finish first."}


def _missing_models(_supervisor: AttachedWorkerSupervisor, _payload: dict[str, Any]) -> dict[str, Any]:
    choices = _download_choices()
    return {
        "message": "Choose the models to download." if choices else "Every model you offer is already here.",
        "choices": choices,
    }


def _fetch_models(supervisor: AttachedWorkerSupervisor, payload: dict[str, Any]) -> dict[str, Any]:
    chosen = payload.get("models")
    if not isinstance(chosen, list) or not chosen or not all(isinstance(model, str) for model in chosen):
        raise ValueError("Choose at least one image model.")
    if not set(chosen).issubset(_download_choices()):
        raise ValueError("The list changed. Check for missing models again.")
    accepted = supervisor.request_downloads_only_hold() and supervisor.request_download_models(
        list(dict.fromkeys(chosen)), include_aux=payload.get("aux") is True
    )
    if not accepted:
        raise ValueError("The download request was interrupted. Check Worker controls before taking requests again.")
    return {"message": "Downloading. Choose Take requests again in Worker controls when the files are here."}


def _rate_limit(supervisor: AttachedWorkerSupervisor, payload: dict[str, Any]) -> bool:
    limit = payload.get("limit")
    if type(limit) is not int or not 0 <= limit <= 2**31 - 1:
        raise ValueError("Enter a whole number of KB/s, or 0 for no limit.")
    return supervisor.request_download_rate_limit(limit)


def _priority(supervisor: AttachedWorkerSupervisor, payload: dict[str, Any]) -> bool:
    if payload.get("policy") not in tuple(DownloadPriorityPolicy):
        raise ValueError("Choose a download order from the list.")
    return supervisor.request_set_download_priority_policy(DownloadPriorityPolicy(payload["policy"]))


_COMMANDS: dict[tuple[Page, str], _Command] = {
    (Page.CONTROL, "auto_on"): _Command(_set_auto_start(True), needs_running=False, needs_files=True),
    (Page.CONTROL, "auto_off"): _Command(_set_auto_start(False), needs_running=False, needs_files=True),
    (Page.CONTROL, "restart"): _Command(_restart),
    (Page.CONTROL, "pause"): _Command(lambda sup, _: sup.request_pause()),
    (Page.CONTROL, "resume"): _Command(lambda sup, _: sup.request_resume()),
    (Page.CONTROL, "reload"): _Command(lambda sup, _: sup.request_reload_config()),
    (Page.CONTROL, "download_only"): _Command(lambda sup, _: sup.request_downloads_only_hold()),
    (Page.CONTROL, "go_live"): _Command(lambda sup, _: sup.request_go_live()),
    (Page.CONTROL, "maintenance_on"): _Command(lambda sup, _: sup.request_set_server_maintenance(True)),
    (Page.CONTROL, "maintenance_off"): _Command(lambda sup, _: sup.request_set_server_maintenance(False)),
    (Page.DOWNLOADS, "choices"): _Command(_missing_models, needs_files=True),
    (Page.DOWNLOADS, "fetch"): _Command(_fetch_models, needs_files=True),
    (Page.DOWNLOADS, "rate"): _Command(_rate_limit),
    (Page.DOWNLOADS, "policy"): _Command(_priority),
    (Page.DOWNLOADS, "pause"): _Command(lambda sup, _: sup.request_pause_downloads()),
    (Page.DOWNLOADS, "resume"): _Command(lambda sup, _: sup.request_resume_downloads()),
    (Page.STATS, "export_on"): _Command(lambda sup, _: sup.request_set_stats_export(True)),
    (Page.STATS, "export_off"): _Command(lambda sup, _: sup.request_set_stats_export(False)),
}


def perform(
    page: Page, supervisor: AttachedWorkerSupervisor, payload: dict[str, Any], *, files: bool
) -> dict[str, Any]:
    """Run one operator command from a tool page on the attached supervisor.

    Args:
        page: The tool page that sent the command.
        supervisor: The attached worker host.
        payload: The command's ``action`` and its arguments.
        files: Whether the host confirmed the files beside this dashboard. A command that works on those
            files is refused without it.

    Returns:
        A ``message`` for the operator, and any values the page needs to continue.

    Raises:
        ValueError: The command is unknown, not possible now, or has an invalid argument. The message is
            written for the operator.
    """
    if not supervisor.connected or not supervisor.lifecycle_resolved:
        raise ValueError("Wait for the worker to reconnect.")
    if page is Page.BENCHMARK:
        if not files:
            raise ValueError(_NEEDS_FILES_MESSAGE)
        return _run_assessment(supervisor, payload)
    action = payload.get("action")
    command = _COMMANDS.get((page, action)) if isinstance(action, str) else None
    if command is None:
        raise ValueError("This page cannot do that.")
    if command.needs_files and not files:
        raise ValueError(_NEEDS_FILES_MESSAGE)
    if command.needs_running and supervisor.status is not SupervisorStatus.RUNNING:
        raise ValueError("Start the worker first.")
    result = command.run(supervisor, payload)
    if isinstance(result, dict):
        return result
    if not result:
        raise ValueError("The worker did not receive that. Check its connection and try again.")
    return {"message": "Sent. This page updates when the worker responds."}
